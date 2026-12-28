"""
    SimulationRun

This module sets a run up and drives it in time. A `Simulation` holds everything the next step
needs — the right-hand sides with their model, the state, the observables (what a step stores for
the next, such as the growth rates), the scheme's workspace, the step policy, the random stream
and the clock — and `advance!` takes one step of it.

The loop `run!` calls the callback you give it at the initial instant and after every step, for as long as
the callback returns `true`, so a run stops on what it shows rather than on a preset option. What
a run produces is what its callback collects: the state through `sim.state`, the observables
through their accessors on `sim.cache`.

- [`Simulation`](@ref) — assemble a run from a model, the conditions and the initial
  state (a [`GasPhase`](@ref GBGCloudPhysics.State.GasPhase) and a
  [`CondensedPhase`](@ref GBGCloudPhysics.State.CondensedPhase) per phase).
- [`advance!`](@ref), [`run!`](@ref) — one step; and the loop that observes and advances until the callback stops it.
- [`GlaciationCriterion`](@ref) — the test of glaciation on every model, for a callback that stops a run there.
- [`every_steps`](@ref), [`every_time`](@ref) — the cadence at which a callback acts.
- [`current_time`](@ref), [`current_step`](@ref) — the clock.
- [`predicted_stationary_state`](@ref) — the kinetic energy and dissipation a velocity forcing holds.
- [`write_simulation`](@ref), [`read_simulation`](@ref) — a run in an HDF5 file, to be continued.
"""
module SimulationRun

using Random: Xoshiro, default_rng
using Statistics: mean

using ..State: ParcelState, PhaseSample, LangevinState, GasPhase, CondensedPhase, Tracers
using ..Observables: liquid_water_mixing_ratio,
                     ice_water_mixing_ratio, ice_fraction, mean_water_supersaturation, supersaturation_invariant
using ..Generator: Conditions, ParcelModel, StationaryLangevin, NonstationaryLangevin, LangevinModel,
                   ParcelGenerator, LangevinGenerator, _liquid_water, _ice_water
using ..Cache: ParcelCache, LangevinCache, growth_rates, check_deposits, advance_epoch!
using ..Propagator: deposit!, allocate_buffers, step!, crosses, land_on_crossing, StepController, FixedStep, CFLStep,
                    error_norm, initial_step, step_factor!, accept_step!, reject_step!, order

# The direct numerical simulation's run
using GBGPeriodicFields: field_data, field_grid, field_tensor_order, npoints,
                         ScalarFieldPhysical, to_spectral!, reality_residual, field_scalar_type,
                         LalescuSpline, LagrangeSpline

using ..SimulationDomain: FixedDomain, _real_type, new_vector_field_spectral,
                          new_scalar_field_spectral, max_resolved_wavenumber, truncate_to_band!
using ..State: random_solenoidal_velocity_spectral!, random_scalar_spectral!,
               PhaseParticles, ParticleTraversal, rebuild_traversal!, DNSState
using ..Cache: DNSCache, check_deposits as check_field_deposits,
               velocity_at_droplets_trail, velocity_at_ice_trail, velocity_at_tracers_trail
using ..Forcing: AbstractForcing, NoForcing, DeferredForcing, StochasticOU, StochasticOUState, initial_forcing_state,
                 kinetic_energy_in_box_units, band_energy_fraction, _uncovered_reason, _stated_state, _stated_variance
using ..Generator: DNS, DNSGenerator
using ..Propagator: advect!, _carries_particles, _steps, _order_of_accuracy, AB
using ..Observables: max_speed, kinetic_energy, dissipation, scalar_variance, reynolds_box, reynolds_taylor

export Simulation, advance!, run!, GlaciationCriterion, every_steps, every_time, current_time, current_step,
       predicted_stationary_state, write_simulation, read_simulation


# `carry` is what rounding has added to `time` beyond the sum of the steps taken. It is taken off the
# next step whose addition rounds (compensated summation), so the reading keeps to the exact sum
# however long the run. A step of T − t given by hand is computed from the reading; where its addition
# is exact the carry waits and the run lands on T. HT has the same rule since its 0.4.1.
mutable struct Clock
  time  :: Float64
  step  :: Int
  carry :: Float64
end
Clock() = Clock(0.0, 0, 0.0)

# The clock's time and carry after a step Δt, the clock itself left as it is.
function _time_after(clock::Clock, Δt::Float64)
  t = clock.time + Δt
  (t - clock.time == Δt && t - Δt == clock.time) && return t, clock.carry
  increment = Δt - clock.carry
  t = clock.time + increment
  return t, (t - clock.time) - increment
end

function _advance_clock!(clock::Clock, Δt::Float64)
  clock.time, clock.carry = _time_after(clock, Δt)
  clock.step += 1
  return clock
end


"""
    Simulation(model; conditions, state = nothing, air = nothing, droplets = nothing,
               ice = nothing, rng = nothing)
    Simulation(model::DNS; conditions, state = nothing, air = nothing,
               droplets = nothing, ice = nothing, tracers = nothing, rng = nothing)

A run of `model` — a [`ParcelModel`](@ref GBGCloudPhysics.Generator.ParcelModel), a
[`StationaryLangevin`](@ref GBGCloudPhysics.Generator.StationaryLangevin), a
[`NonstationaryLangevin`](@ref GBGCloudPhysics.Generator.NonstationaryLangevin) or a
[`DNS`](@ref GBGCloudPhysics.Generator.DNS) — under `conditions` (a
[`Conditions`](@ref GBGCloudPhysics.Generator.Conditions)), ready to be advanced. A run is started
from an initial state (`air`, `droplets`, `ice` below), or continued from the state of an
earlier run. The observables at
the initial state are computed as the run is built, so a callback called before the first step
already finds them; the clock starts at zero. Advance the result with [`advance!`](@ref) or
[`run!`](@ref).

A model refuses what it cannot hold rather than drop it. The parcel model refuses a phase given
by its radii, positions, fluctuations or the air's supersaturation variance `var_s_w`; the Langevin
models refuse positions; a direct numerical simulation refuses fluctuations at the particles, the
air's `var_s_w` (the model holds the variance) and the air's tracer count `number_of_tracers` (its
tracers are a [`Tracers`](@ref GBGCloudPhysics.State.Tracers)). Read the state through
`sim.state`, the observables (the values a step stores for the next, see
[`Cache`](@ref GBGCloudPhysics.Cache)) through `sim.cache` with their accessors, and the clock
through [`current_time`](@ref) / [`current_step`](@ref).

# Arguments
- `model` — the model, with its numerical settings.
- `conditions` — the reference state, the coefficients evaluated there, and the growth laws.
- `air`, `droplets`, `ice` — a [`GasPhase`](@ref GBGCloudPhysics.State.GasPhase) and two
  [`CondensedPhase`](@ref GBGCloudPhysics.State.CondensedPhase)s: the initial state; an
  absent phase is `nothing`. `air` is required unless `state` is given, except on a direct
  numerical simulation, where a run without it carries the velocity alone.
- `tracers` — on a direct numerical simulation, particles without a condensed phase that the
  flow carries, a `Tracers`, or `nothing`.
- `state` — the state of an earlier run, to continue it. The parcel and the Langevin models take it
  alone; a direct numerical simulation also takes `air`, `droplets`, `ice` and `tracers` beside it,
  each replacing that part of the state or adding it. A state is refused that holds a phase
  with no particle or no positive concentration, tracers with radii or a concentration, or a
  mean supersaturation without its fluctuation field or the field without its mean.
- `rng` — the run's own random stream, a `Random.Xoshiro`, which the initial particles and fields
  and the Langevin noise are drawn from and which the run advances; by default a fresh one seeded
  from one draw of `Random.default_rng()`, so `Random.seed!` before the run reproduces it. The
  parcel model draws nothing and takes none.

# Examples
A mixed-phase cloud at 700 hPa and −15 °C, saturated over water:
```julia
conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# no updraft; droplets: 20 cm⁻³ of 5 μm; ice: 100 L⁻¹ of 1 μm
initial_state = (
  air      = GasPhase(s_w = 0.0),
  droplets = CondensedPhase(n = 20e6,  r = 5e-6, number_of_particles = 1000),
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6, number_of_particles = 1000))

parcel = Simulation(ParcelModel(); conditions, initial_state...)

model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
langevin = Simulation(model; conditions, initial_state...)
```

The initial state is passed as a
[keyword splat](https://docs.julialang.org/en/v1/manual/functions/#Keyword-Arguments) of the named
tuple `initial_state`, one keyword per entry. The parcel model reads one radius and the concentration of
each phase; `number_of_particles` is a Langevin model's sample size, which the parcel model,
holding no sample, does not read.

# Fields
- `generator` — the right-hand sides, holding the model and the conditions.
- `state` — the state, advanced in place.
- `cache`, `buffers` — the observables at the current state, and the scheme's working storage.
- `clock` — the elapsed time and the step count.
- `step_policy` — how the next step is chosen: a
  [`StepController`](@ref GBGCloudPhysics.Propagator.StepController) on the parcel, a
  [`FixedStep`](@ref GBGCloudPhysics.Propagator.FixedStep) on a Langevin model, a
  [`CFLStep`](@ref GBGCloudPhysics.Propagator.CFLStep) on a direct numerical simulation.
- `rng` — the run's random stream; `nothing` on the parcel.
- `domain` — the box and grid of a direct numerical simulation, the model's; `nothing` otherwise.
- `traversals` — on a direct numerical simulation, the
  [`ParticleTraversal`](@ref GBGCloudPhysics.State.ParticleTraversal) of each set of particles,
  `(; droplets, ice, tracers)`, an entry `nothing` for a set without one (the model's
  `traversal_mode = :none`, or the set absent); `nothing` otherwise.
"""
struct Simulation{G, S, C, B, P, R, D, X}
  generator   :: G
  state       :: S
  cache       :: C
  buffers     :: B
  clock       :: Clock
  step_policy :: P
  rng         :: R
  domain      :: D
  traversals  :: X
end

# The run's own random stream: a given `Xoshiro`, used and advanced as the run's; by default a fresh
# one seeded from one draw of the default stream, so seeding that reproduces the run. Anything
# else is refused: the run must own the stream its increments come from.
_run_rng(::Nothing) = Xoshiro(rand(default_rng(), UInt64))
_run_rng(rng::Xoshiro) = rng
_run_rng(rng) = throw(ArgumentError("`rng` must be a `Random.Xoshiro`, the run's own random stream, or omitted for a fresh one seeded from `Random.default_rng()`; got a $(typeof(rng))"))

# A continued run takes the state as it is: a description beside it would replace part of it, which
# only a direct numerical simulation does.
function _state_alone(state, air, droplets, ice)
  state === nothing && air === nothing &&
    throw(ArgumentError("give the initial state, `air` (with `droplets` and `ice`), or the `state` of an earlier run to continue"))
  state === nothing || (air === nothing && droplets === nothing && ice === nothing) ||
    throw(ArgumentError("a continued run takes the `state` as it is: give the state alone, or the initial state alone: `air`, `droplets` and `ice`"))
  return nothing
end

# The rules of presence a continued state keeps on the Langevin models and the DNS, as the
# descriptions keep them: a phase present holds its radii, a positive concentration and at least one
# particle, an absent one is `nothing`; the tracers carry neither radii nor a concentration.
_present_phase(::Nothing, name) = nothing
function _present_phase(phase, name)
  phase.r === nothing &&
    throw(ArgumentError("the given state's phase `$name` carries no radii: a condensed phase holds its radii and its concentration, " *
                        "the empty tracers go in `tracers`"))
  phase.n isa Real && isfinite(phase.n) && phase.n > 0 ||
    throw(ArgumentError("the given state's phase `$name` has the concentration $(phase.n): a phase present has a positive " *
                        "concentration, an absent one is `nothing`"))
  _number_of_particles(phase) ≥ 1 ||
    throw(ArgumentError("the given state's phase `$name` holds no particle: a phase present has at least one, an absent one is `nothing`"))
  return nothing
end
_number_of_particles(phase::PhaseSample) = length(phase.r)
_number_of_particles(phase::PhaseParticles) = npoints(phase.positions)
_empty_tracers(::Nothing) = nothing
_empty_tracers(tracers) = tracers.r === nothing && tracers.n === nothing ? nothing :
  throw(ArgumentError("the given state's `tracers` carry radii or a concentration: the tracers are empty, a set with " *
                      "radii goes in `droplets` or `ice`"))
function _presence(state)
  _present_phase(state.droplets, "droplets")
  _present_phase(state.ice, "ice")
  _empty_tracers(state.tracers)
  return nothing
end

# The water of a state, for the invariant: the mixing ratios of its two condensed phases.
_invariant(s_w, n_w, r_w, n_i, r_i, h, conditions) =
  supersaturation_invariant(s_w, liquid_water_mixing_ratio(n_w, r_w, conditions), ice_water_mixing_ratio(n_i, r_i, conditions),
                            h, conditions)

# ————————————————————————————————————————————————————————————————————————————————————————————————
# The parcel.

# The parcel's description of a phase: its one radius and its concentration; an absent phase holds
# no water, a radius and a concentration of zero.
_parcel_phase(::Nothing, ::Type{T}, name) where {T} = (zero(T), zero(T))
function _parcel_phase(phase::CondensedPhase, ::Type{T}, name) where {T}
  phase.r isa Real ||
    throw(ArgumentError("the parcel model follows one mean radius per phase: give `$name` one radius `r`; its radii one by one " *
                        "would be replaced by a radius that keeps the water and changes the sink, which goes with the mean radius"))
  phase.fluct_s_w === nothing && phase.positions === nothing ||
    throw(ArgumentError("the parcel model is well mixed, its particles neither placed nor in fluctuations: give `$name` without " *
                        "`fluct_s_w` and `positions`"))
  return (T(phase.r), T(phase.n))
end

function Simulation(model::ParcelModel{<:Any, T}; conditions::Conditions, state = nothing, air = nothing, droplets = nothing,
                    ice = nothing) where {T}
  _state_alone(state, air, droplets, ice)
  if state === nothing
    air.var_s_w === nothing && air.fluct_s_w === nothing && air.number_of_tracers === nothing ||
      throw(ArgumentError("the parcel model is well mixed: give the air without `var_s_w`, `fluct_s_w` and `number_of_tracers`"))
    r_w, n_w = _parcel_phase(droplets, T, "droplets")
    r_i, n_i = _parcel_phase(ice, T, "ice")
    state = ParcelState(T(air.s_w), r_w, r_i, T(air.h), n_w, n_i, T(air.u_vert))
  else
    state isa ParcelState{T} ||
      throw(ArgumentError("the parcel model of element type $T continues a `ParcelState{$T}`, got a $(typeof(state))"))
    # A phase is present with a positive concentration, or absent with no concentration and no radius.
    (state.n_w > 0 || (state.n_w == 0 && state.r_w == 0)) && (state.n_i > 0 || (state.n_i == 0 && state.r_i == 0)) ||
      throw(ArgumentError("the given state holds a phase with no concentration and a radius, or a negative concentration: " *
                          "a present phase has a positive concentration, an absent one a concentration and a radius of zero"))
  end
  # The invariant from the initial state, and the state's mean supersaturation then completed by
  # the closed form, as every step completes it: the two never disagree.
  s_w_inv = _invariant(state.s_w, state.n_w, state.r_w, state.n_i, state.r_i, state.h, conditions)
  sim = _assemble(model, conditions, state, s_w_inv, nothing, Clock())
  sim.step_policy.dt = initial_step(sim.generator, state, sim.cache; model.abstol, model.reltol,
                                    order = order(model.integration_scheme))
  return sim
end

# A run of the model on `state` with the invariant `s_w_inv`, at the clock `clock`: what a start, a
# continuation and a restore from a checkpoint share. The state's mean is completed by the closed form
# and the cache seeded at it.
function _assemble(model::ParcelModel, conditions::Conditions, state::ParcelState, s_w_inv, ::Nothing, clock::Clock)
  generator = ParcelGenerator(conditions, model, s_w_inv)
  state.s_w = mean_water_supersaturation(generator, state)
  cache = deposit!(ParcelCache(state), state, generator)          # the seeding deposit
  controller = StepController(model.reltol, model.abstol)
  return Simulation(generator, state, cache, allocate_buffers(model.integration_scheme, state), clock, controller, nothing,
                    nothing, nothing)
end

# ————————————————————————————————————————————————————————————————————————————————————————————————
# The Langevin models.

# A phase's sample, drawn from the run's stream; an absent phase is `nothing` and draws nothing.
_langevin_sample(::Nothing, from, rng, T) = nothing
_langevin_sample(phase::CondensedPhase, from, rng, T) = PhaseSample(phase; from..., rng, element_type = T)

# The water of a Langevin state, for the invariant; an absent phase holds none.
_langevin_invariant(state, conditions) =
  supersaturation_invariant(state.mean_s_w, _liquid_water(state.droplets, conditions, zero(state.mean_s_w)),
                            _ice_water(state.ice, conditions, zero(state.mean_s_w)), state.h, conditions)

_finite(::Nothing) = true
_finite(phase::PhaseSample) = (phase.r === nothing || all(isfinite, phase.r)) && all(isfinite, phase.fluct_s_w)

function _langevin_air(model::StationaryLangevin, air::GasPhase)
  air.fluct_s_w === nothing && air.number_of_tracers === nothing ||
    throw(ArgumentError("the stationary model holds no sample of the air, its variance being the model's: give the air without " *
                        "`fluct_s_w` and `number_of_tracers`"))
  air.var_s_w === nothing || air.var_s_w == model.var_s_w ||
    throw(ArgumentError("the air's `var_s_w` = $(air.var_s_w) is not the model's $(model.var_s_w): on the stationary model the " *
                        "variance is the model's; leave it out of the air"))
  return nothing
end
function _langevin_air(model::NonstationaryLangevin, air::GasPhase)
  (air.var_s_w === nothing) == (air.fluct_s_w === nothing) &&
    throw(ArgumentError("the nonstationary model starts the air's fluctuations from `var_s_w` or from the sample `fluct_s_w`: " *
                        "give exactly one"))
  air.fluct_s_w === nothing || air.fluct_s_w isa AbstractVector ||
    throw(ArgumentError("the nonstationary model's air sample `fluct_s_w` is a vector, one value per tracer"))
  air.number_of_tracers === nothing &&
    throw(ArgumentError("the nonstationary model samples the air with empty tracers: give the air's `number_of_tracers`, at least 2"))
  return nothing
end

# The sample the particles of a phase are drawn from: the stationary model's variance, or the air's
# — its stated variance, or its given sample, which the particles pick from.
_particle_fluctuations(model::StationaryLangevin, air) = (var_s_w = model.var_s_w, fluct_s_w = nothing)
_particle_fluctuations(model::NonstationaryLangevin, air) =
  air.fluct_s_w === nothing ? (var_s_w = air.var_s_w, fluct_s_w = nothing) : (var_s_w = nothing, fluct_s_w = air.fluct_s_w)

_tracer_sample(::StationaryLangevin, air, rng, T) = nothing
_tracer_sample(::NonstationaryLangevin, air, rng, T) = PhaseSample(air; rng, element_type = T)

_matching_tracers(::StationaryLangevin, state) = state.tracers === nothing ||
  throw(ArgumentError("the stationary model holds no tracers: the given state carries some, it is a nonstationary model's"))
_matching_tracers(::NonstationaryLangevin, state) = state.tracers !== nothing ||
  throw(ArgumentError("the nonstationary model samples the air with tracers: the given state carries none, it is a stationary model's"))


function Simulation(model::LangevinModel; conditions::Conditions, state = nothing, air = nothing, droplets = nothing,
                    ice = nothing, rng = nothing)
  T = model.element_type
  _state_alone(state, air, droplets, ice)
  rng = _run_rng(rng)
  if state === nothing
    _langevin_air(model, air)
    from = _particle_fluctuations(model, air)
    # Drawn in this order — the droplets, the ice, the air's sample — from the run's stream.
    w = _langevin_sample(droplets, from, rng, T)
    i = _langevin_sample(ice, from, rng, T)
    state = LangevinState(w, i, _tracer_sample(model, air, rng, T), T(air.s_w), T(air.h), T(air.u_vert))
  else
    state isa LangevinState && typeof(state.mean_s_w) === T ||
      throw(ArgumentError("a Langevin model of element type $T continues a `LangevinState` in $T, got a $(typeof(state))"))
    _matching_tracers(model, state)
    _presence(state)
  end
  return _assemble(model, conditions, state, _langevin_invariant(state, conditions), rng, Clock())
end

function _assemble(model::LangevinModel, conditions::Conditions, state::LangevinState, s_w_inv, rng::Xoshiro, clock::Clock)
  generator = LangevinGenerator(conditions, model, s_w_inv)
  state.mean_s_w = mean_water_supersaturation(generator, state)
  cache = deposit!(LangevinCache(state), state, generator)   # the seeding deposit
  return Simulation(generator, state, cache, allocate_buffers(model.integration_scheme, state), clock,
                    FixedStep(model.dt), rng, nothing, nothing)
end


"""
    current_time(sim)

The elapsed simulation time [s] of `sim`.
"""
current_time(sim::Simulation) = sim.clock.time

"""
    current_step(sim)

The number of steps `sim` has taken: the iterations of the time loop, counted from zero at the
initial instant.
"""
current_step(sim::Simulation) = sim.clock.step


"""
    advance!(sim; dt = nothing)

Advance `sim` by one step in place and return it. On a Langevin run the step is a single step of
`dt` (the run's fixed step unless one is given), after which the observables are recomputed at the
new state. On the parcel it is the next accepted step of the step-size control: the proposed step
is tried, then rejected and shortened until its embedded error estimate is a number and meets the
tolerances; the instant at which a phase evaporates completely is located and stepped to; the
observables are recomputed; and the next step size is proposed. Ten thousand rejections in a
row, or NaN at every step length, is an error.

A `dt` given here is taken as it stands: no error estimate, the step-size control's history
untouched. On the parcel and the Langevin models it can land a run exactly on an instant. A direct
numerical simulation under `AB(k)`, ``k ≥ 2``, extrapolates from earlier samples: it refuses a step
shorter than `sqrt(eps(element_type))` of the last, and any `dt` while the first samples gather
under `shortened_first_steps`. A step that leaves a non-finite state
is an error, raised after the observables are recomputed, so that they stand at the last finite
instant.

The observables are readable when this returns; the callback of [`run!`](@ref) reads them there.

# Arguments
- `sim` — the [`Simulation`](@ref).
- `dt` — a step [s] to take as given; `nothing` uses the run's own (the proposed step on the parcel, the fixed step on a Langevin run, the step the Courant number allows on a direct numerical simulation).
"""
function advance! end

function advance!(sim::Simulation{<:ParcelGenerator}; dt = nothing)
  x, generator, cache, controller = sim.state, sim.generator, sim.cache, sim.step_policy
  scheme = generator.model.integration_scheme
  t = sim.clock.time
  Δt = dt === nothing ? controller.dt : Float64(dt)
  isnan(Δt) && dt === nothing && _check_growth_rates(cache, t)     # no first step could be estimated
  Δt > 0 || throw(ArgumentError("the timestep must be positive, got $Δt"))
  if dt !== nothing                                                # a hand-fixed step: taken as given, no control touched
    _, squared_radii = step!(scheme, x, generator, sim.buffers, cache, Δt)
    return _commit!(sim, squared_radii, Δt)
  end
  attempts = 0
  while true
    estimate, squared_radii = step!(scheme, x, generator, sim.buffers, cache, Δt)
    err = error_norm(estimate, sim.buffers.start, x, controller.abstol, controller.reltol)
    q = step_factor!(controller, err, order(scheme))
    if err ≤ 1
      _commit!(sim, squared_radii, Δt)
      controller.dt = accept_step!(controller, err, Δt, q)          # the controller judges the full step
      return sim
    end
    copyto!(x, sim.buffers.start)                                  # the rejected step undone
    Δt = reject_step!(controller, Δt)
    isnan(err) && _check_shortened(cache, t, Δt)
    (attempts += 1) < 10^4 || error("no step accepted in 10^4 attempts at t = $t; the tolerances are unreasonable")
  end
end

# Whether a parcel step whose error was NaN is worth trying again at the shortened Δt: not where the
# growth rates at its start have no value, nor once Δt no longer moves the clock (decision 92).
function _check_shortened(cache, t, Δt)
  _check_growth_rates(cache, t)
  t + Δt == t &&
    error("no step accepted at t = $t: the growth rates or the supersaturation are not a number at every step tried, down to $Δt s")
  return nothing
end
function _check_growth_rates(cache, t)
  rates = growth_rates(cache)
  isfinite(rates.droplets) && isfinite(rates.ice) ||
    error("no step accepted at t = $t: the growth rates there are not finite (droplets $(rates.droplets), ice $(rates.ice) m²/s)")
  return nothing
end

# Commit an accepted parcel step: land on a crossing if there is one, advance the state and the
# clock, close the iteration with the deposit, and refuse to report a step that produced a
# non-finite state — after the deposit, so the cache is current at the last finite instant.
function _commit!(sim, squared_radii, Δt)
  x, generator, cache = sim.state, sim.generator, sim.cache
  taken = Δt
  if crosses(sim.buffers.start, squared_radii)
    taken = land_on_crossing(generator.model.integration_scheme, x, generator, sim.buffers, cache, Δt, squared_radii)
  end
  _advance_clock!(sim.clock, Float64(taken))
  advance_epoch!(cache)
  deposit!(cache, x, generator)                                    # the closing deposit
  check_deposits(cache)
  isfinite(x.r_w) && isfinite(x.r_i) && isfinite(x.s_w) ||
    error("the parcel state is not finite after the step to t = $(sim.clock.time) (r_w = $(x.r_w), r_i = $(x.r_i), s_w = $(x.s_w))")
  return sim
end

function advance!(sim::Simulation{<:LangevinGenerator}; dt = nothing)
  Δt = dt === nothing ? sim.step_policy.dt : Float64(dt)
  isfinite(Δt) && Δt > 0 || throw(ArgumentError("the timestep must be positive and finite, got $Δt"))
  step!(sim.generator.model.integration_scheme, sim.state, sim.generator, sim.buffers, sim.cache, sim.clock.time, Δt; rng = sim.rng)
  _advance_clock!(sim.clock, Δt)
  deposit!(sim.cache, sim.state, sim.generator)                      # the closing deposit
  check_deposits(sim.cache)
  x = sim.state
  _finite(x.droplets) && _finite(x.ice) && _finite(x.tracers) ||
    error("the ensemble is not finite after the step to t = $(sim.clock.time)")
  return sim
end


"""
    run!(callback, sim; kwargs...)
    run!(sim; kwargs...) do sim … end

Advance `sim` until the callback stops it, and return `sim`. Once at the initial instant, before any step is taken,
and again after every step, the run is handed to the `callback` as `callback(sim)`: it reads the
state and the observables, records whatever it wants, and returns `true` for the run to continue or
`false` for it to stop (any other return throws an `ArgumentError`). Only then is the next
[`advance!`](@ref) taken, with the keywords forwarded. A run of ``n`` steps therefore makes
``n + 1`` calls, the last of them after the final step.

The two signatures are one call. A
[`do` block](https://docs.julialang.org/en/v1/manual/functions/#Do-Block-Syntax-for-Function-Arguments)
written after `run!` *is* the `callback`, handed
over as the first argument: the name after `do` is its own argument, and the value the run reads is
the one its last line returns. Writing that `return` out costs nothing and says which function it
belongs to: it leaves the block and hands the value to `run!`, never the function the block was
written inside.

A run stops when the callback says so, not on a preset schedule: a time budget compares
[`current_time`](@ref) against a target ``T``, and the run stops at the first instant at or past
``T``, at most one step beyond it; a step budget compares [`current_step`](@ref); glaciation is
tested by [`GlaciationCriterion`](@ref); a budget and a criterion combine in one callback with `&&`.
The functions [`every_steps`](@ref) and [`every_time`](@ref) give the callback a cadence for what
it collects.

# Arguments
- `callback` — called as `callback(sim)` once at the initial instant and after every step, returning `true` to continue.
- `sim` — the [`Simulation`](@ref).
- `kwargs...` — the keywords forwarded to every `advance!`, passed as a
  [keyword splat](https://docs.julialang.org/en/v1/manual/functions/#Keyword-Arguments): `dt`, a
  fixed step [s] in place of the run's own.

# Examples
With `conditions` and `initial_state` as in `Simulation`:
```julia
sim = Simulation(ParcelModel(); conditions, initial_state...)
glaciated = GlaciationCriterion(; ice_fraction = 1)
run!(sim) do sim; !glaciated(sim) end             # to glaciation

model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
sim = Simulation(model; conditions, initial_state...)
radii = Float64[]

run!(sim) do sim
  r = sim.state.droplets.r
  push!(radii, cbrt(sum(x -> x^3, r) / length(r)))
  return current_step(sim) < 1000                 # its value: a 1000-step budget
end
```

The second run records ``\\langle r_\\text{w}^3 \\rangle^{1/3}`` [m], the cube root of the droplets'
mean cubed radius, at every instant, and stops itself after 1000 steps — 50 s at `dt = 0.05`.
"""
function run!(callback, sim::Simulation; kwargs...)
  while true
    keep = callback(sim)
    keep isa Bool ||
      throw(ArgumentError("the callback passed to `run!` must return a Bool — true to continue the run, " *
                          "false to stop it; it returned a $(typeof(keep))"))
    keep || break
    advance!(sim; kwargs...)
  end
  return sim
end


"""
    GlaciationCriterion(; ice_fraction)

The test of *glaciation*: `glaciated = GlaciationCriterion(; ice_fraction = 1)` builds it, and
`glaciated(sim)` returns `true` once the cloud of the run `sim` is glaciated — when no liquid water
is left, or when the ice holds at least the fraction `ice_fraction` of the condensed water,

```math
\\frac{\\mathrm{IWC}}{\\mathrm{LWC} + \\mathrm{IWC}} \\ge \\texttt{ice\\_fraction},
```

with ``\\mathrm{LWC}``, ``\\mathrm{IWC}`` [kg/m³] the liquid and ice water contents. A run to
glaciation is `run!(sim) do sim; !glaciated(sim) end`, the callback written as a
[`do` block](https://docs.julialang.org/en/v1/manual/functions/#Do-Block-Syntax-for-Function-Arguments). The liquid water running out with ice
present is glaciation; with the ice gone first, or no ice at all, it is the complete evaporation of
the cloud, at which the test returns `true` as well, so a run under it always ends.

On the parcel model `ice_fraction = 1` stops the run at the instant the mean droplet evaporates
completely, which the step locates. On the stochastic models and the DNS the last of the sampled
droplets is an extreme of the sample, and the instant it evaporates moves with the sample size,
while the ice fraction converges; there a threshold below 1, such as `0.99`, is the one that
converges.

The test is refused on a run without droplets, where it would hold from the start.

# Arguments
- `ice_fraction` — the fraction of the condensed water the ice must hold, in ``(0, 1]``.

# Examples
With `conditions` and `initial_state` as in [`Simulation`](@ref), the latter passed as a
[keyword splat](https://docs.julialang.org/en/v1/manual/functions/#Keyword-Arguments):
```julia
sim = Simulation(ParcelModel(); conditions, initial_state...)
glaciated = GlaciationCriterion(; ice_fraction = 1)

run!(sim) do sim
  return !glaciated(sim)                          # continue until glaciated
end

current_time(sim)                                 # the glaciation time [s]
```

# Fields
- `ice_fraction` — the threshold, in ``(0, 1]``, stored as a `Float64`.
"""
struct GlaciationCriterion
  ice_fraction :: Float64
  function GlaciationCriterion(ice_fraction::Real)
    0 < ice_fraction ≤ 1 ||
      throw(ArgumentError("the ice fraction at which a cloud is glaciated lies in (0, 1]; got $ice_fraction"))
    return new(Float64(ice_fraction))
  end
end
GlaciationCriterion(; ice_fraction) = GlaciationCriterion(ice_fraction)

function (criterion::GlaciationCriterion)(sim::Simulation)
  q_w, q_i = _condensed_water(sim)
  q_w > 0 || return true                                        # no liquid left: glaciated, or evaporated
  return ice_fraction(q_w, q_i) ≥ criterion.ice_fraction
end

# The test returned true for "continue" until 2026-12; passed to `run!` as it is, it would now stop a
# run at its first observation without a word, so that use is refused.
run!(::GlaciationCriterion, ::Simulation; kwargs...) =
  throw(ArgumentError("`GlaciationCriterion` returns `true` when the cloud is glaciated, and a callback of `run!` " *
                      "returns `true` to continue: write `glaciated = GlaciationCriterion(; ice_fraction = 1)` and " *
                      "`run!(sim) do sim; !glaciated(sim) end`"))

"""
    every_steps(n)

A test on a run that is `true` on every `n`-th step: the cadence a [`run!`](@ref) callback uses to
do something periodically, such as storing a snapshot or rebuilding the particles' traversal order
under the DNS model's `traversal_mode = :manual`. The argument `n` is the period in steps, a positive integer; the
returned function `fires(sim)` is `true` when [`current_step(sim)`](@ref current_step) is a
multiple of `n`, including at step `0`, the starting state. For a cadence in simulated time use
[`every_time`](@ref). The example's callback is written as a [`do` block](https://docs.julialang.org/en/v1/manual/functions/#Do-Block-Syntax-for-Function-Arguments).

# Examples
With `sim` a [`Simulation`](@ref):
```julia
sample = every_steps(50)
radii = Vector{Float64}[]
run!(sim) do s
  sample(s) && push!(radii, copy(s.state.droplets.r))
  current_time(s) < 100.0
end
```
"""
function every_steps(n::Integer)
  n >= 1 || throw(ArgumentError("`every_steps` needs a positive period in steps, got $n"))
  period = Int(n)
  return sim -> current_step(sim) % period == 0
end


"""
    every_time(period)

A test on a run that is `true` once each time the run passes a multiple of `period` [s] in
simulated time: the cadence a [`run!`](@ref) callback uses to do something at roughly fixed
intervals of time under an adaptive step. The returned function `fires(sim)` is `true` at the first
instant at or past each multiple ``0, \\Delta T, 2\\Delta T, \\ldots`` of the period ``\\Delta T``, at the
starting state first, so it fires within one step past each multiple, to the clock's rounding. A step that passes two multiples fires once, and the next firing is at the next
multiple ahead. The test keeps its own record of the next multiple, so it serves one run: make a
fresh one per run. For a cadence in steps use [`every_steps`](@ref). The example's callback is
written as a [`do` block](https://docs.julialang.org/en/v1/manual/functions/#Do-Block-Syntax-for-Function-Arguments).

# Examples
With `sim` a [`Simulation`](@ref):
```julia
sample = every_time(1.0)
t, s_w = Float64[], Float64[]
run!(sim) do s
  sample(s) && (push!(t, current_time(s)); push!(s_w, s.state.s_w))
  current_time(s) < 100.0
end
```
"""
function every_time(period::Real)
  isfinite(period) && period > 0 ||
    throw(ArgumentError("`every_time` needs a positive, finite period in simulated time, got $period"))
  return EveryTime(Float64(period), 0.0)
end

# Stateful on purpose (HT's): the clock knows only the current time, so "has the run passed a
# multiple since the last firing?" needs a record the test keeps itself. `next` counts periods: the
# smallest multiple not yet fired on. After firing it is one past the multiple the clock has reached,
# so a step over several multiples fires once.
mutable struct EveryTime
  period::Float64
  next::Float64
end

function (fires::EveryTime)(sim::Simulation)
  t = current_time(sim)
  # A clock standing on a multiple may read a few units in the last place under it: its own
  # rounding, that of `dt` and that of the quotient.
  multiple = floor((t + 4eps(t)) / fires.period)
  multiple >= fires.next || return false
  fires.next = multiple + 1
  return true
end


# The mixing ratios of liquid water and of ice on each model's own state; a run without droplets has
# no glaciation to reach.
_no_droplets() =
  throw(ArgumentError("a run without droplets has no glaciation to reach: `GlaciationCriterion` would hold from the start"))
function _condensed_water(sim::Simulation{<:ParcelGenerator})
  x, p = sim.state, sim.generator.conditions
  x.n_w == 0 && _no_droplets()                                  # an absent phase on the parcel: n = 0
  return liquid_water_mixing_ratio(x.n_w, x.r_w, p), ice_water_mixing_ratio(x.n_i, x.r_i, p)
end
function _condensed_water(sim::Simulation)
  x, p = sim.state, sim.generator.conditions
  x.droplets === nothing && _no_droplets()
  q_w = liquid_water_mixing_ratio(x.droplets.n, x.droplets.r, p)
  return q_w, x.ice === nothing ? zero(q_w) : ice_water_mixing_ratio(x.ice.n, x.ice.r, p)
end


# The DNS's run layer — its initial state, Simulation and advance! — in this
# module, beside the 0-D models', since the Simulation container and the loop are one.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
# The DNS's run layer, included inside `SimulationRun`: the initial state built from the descriptions,
# the `Simulation` method that assembles the run on a `FixedDomain`, `advance!` under the advective CFL
# step.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# ————————————————————————————————————————————————————————————————————————————————————————————————
# The stationary state a forced velocity is set up for: HT's prediction, at the conditions' ν.

# A forcing named before its domain exists is built on it now; a built one is taken as it is.
_materialize_forcing(f::AbstractForcing, ::FixedDomain, design) = f
_materialize_forcing(f::DeferredForcing, domain::FixedDomain, design) = f(domain, design)

# A deferred `StochasticOU` named without a seed takes one from the run's `rng`, so that one stream
# varies or repeats the whole run — the fields, the particles and the forcing together.
_seeded(spec, rng) = spec
_seeded(d::DeferredForcing{StochasticOU}, rng) =
  d.parameters.seed === nothing ? DeferredForcing{StochasticOU}(merge(d.parameters, (; seed = rand(rng, Int)))) : d

function _positive(value, name, meaning)
  (isfinite(value) && value > 0) || throw(ArgumentError("$name must be positive and finite, got $value: $meaning"))
  return Float64(value)
end

"""
    predicted_stationary_state(domain; velocity_forcing, k = nothing, ε = nothing, ν)

The stationary state a forced flow on `domain` is predicted to settle in at the kinematic
viscosity `ν` [m²/s]: the kinetic energy ``k`` [m²/s²], the dissipation rate
``\\varepsilon`` [m²/s³], the energy ``k_{\\mathrm{band}}`` held in the forced band, and the box and
Taylor-microscale Reynolds numbers. It is what a direct numerical simulation sets its velocity up for, given one of
`k` and `ε` (or the forcing's own target): the other is predicted.

The prediction goes through the kinetic energy in box units — lengths in the domain side ``L``, velocities in
``(\\varepsilon L)^{1/3}`` — ``k = \\tilde{k} (\\varepsilon L)^{2/3}``
([`kinetic_energy_in_box_units`](@ref GBGCloudPhysics.Forcing.kinetic_energy_in_box_units)), and
the band's share of it ([`band_energy_fraction`](@ref GBGCloudPhysics.Forcing.band_energy_fraction)),
both at the box Reynolds number ``\\mathrm{Re}_{\\mathrm{box}} = \\varepsilon^{1/3}L^{4/3}/\\nu``;
given ``k``, ``\\varepsilon`` is solved for by bisection in ``\\log\\varepsilon``.

It returns a named tuple `(; kinetic_energy, dissipation, band_kinetic_energy, viscosity,
reynolds_box, reynolds_taylor, kinetic_energy_in_box_units, κ_max_η)` in `Float64`, `κ_max_η` the
resolution ``\\kappa_\\text{max}\\eta``: the largest resolved wavenumber times the Kolmogorov length
``\\eta = (\\nu^3/\\varepsilon)^{1/4}``. It throws an
`ArgumentError` for a forcing it does not cover, a state given twice or not at all, and a ``k`` no
``\\varepsilon`` within a factor ``10^6`` of ``k^{3/2}/L`` gives.

# Arguments
- `domain` — the [`FixedDomain`](@ref GBGCloudPhysics.SimulationDomain.FixedDomain) the flow is
  forced on.
- `velocity_forcing` — the velocity's forcing, built on `domain` or a
  [`DeferredForcing`](@ref GBGCloudPhysics.Forcing.DeferredForcing) still to be built.
- `k` — the kinetic energy [m²/s²] the flow is to hold, or `nothing`.
- `ε` — the dissipation rate [m²/s³] the flow is to hold, or `nothing`.
- `ν` — the kinematic viscosity [m²/s].

!!! warning "A prediction, not a measurement"
    The values rest on a model of ``\\tilde{k}`` and ``k_{\\mathrm{band}}/k`` that does not yet
    depend on the Reynolds number. A forcing that holds ``\\varepsilon`` or ``k`` exactly meets
    that value in the stationary mean; the rest is as good as the model.
"""
predicted_stationary_state(domain::FixedDomain; velocity_forcing, k = nothing, ε = nothing, ν::Real) =
  _predicted_stationary_state(domain, velocity_forcing, k, ε, ν)

# HT's prediction, in HT's words for the quantities; the keywords above are their symbols.
function _predicted_stationary_state(domain::FixedDomain, velocity_forcing, kinetic_energy, dissipation, viscosity::Real)
  reason = _uncovered_reason(velocity_forcing)
  reason === nothing || throw(ArgumentError("predicted_stationary_state: $reason"))
  stated = _stated_state(velocity_forcing)
  count(!isnothing, (kinetic_energy, dissipation, stated)) == 1 ||
    throw(ArgumentError("the stationary state is given $(count(!isnothing, (kinetic_energy, dissipation, stated))) times: give it " *
                        "once — the kinetic energy k, the dissipation rate ε, or the forcing's own target"))
  ε_stated = dissipation !== nothing ? dissipation : stated !== nothing && haskey(stated, :dissipation) ? stated.dissipation : nothing
  k_stated = kinetic_energy !== nothing ? kinetic_energy :
             stated !== nothing && haskey(stated, :kinetic_energy) ? stated.kinetic_energy : nothing
  ε_stated === nothing || (ε_stated = _positive(ε_stated, "the dissipation rate", "it is ε = ν⟨|ω|²⟩, the rate the run holds"))
  ε_stated === nothing && (k_stated = _positive(k_stated, "the kinetic energy", "it is k = ½⟨|u|²⟩, the energy the run holds"))
  L = Float64(domain.grid.domain_size[1])
  κ_max = Float64(max_resolved_wavenumber(domain))
  k̃_at(re) = kinetic_energy_in_box_units(velocity_forcing; reynolds_box = re)
  ν = _positive(viscosity, "the viscosity", "it is the kinematic viscosity ν")
  if ε_stated !== nothing
    ε = ε_stated
  else
    # k = k̃(Re_box(ε)) (εL)^{2/3}, solved for ε by bisection in log ε: the right side increases with ε
    # whenever d ln k̃/d ln Re_box > −2. The bracket is six decades either side of k^{3/2}/L, and a root
    # outside it is refused rather than returned as the bracket's edge.
    energy(log_ε) = k̃_at(reynolds_box(L, exp(log_ε), ν)) * (exp(log_ε) * L)^(2 / 3)
    estimate = log(k_stated^(3 / 2) / L)
    low, high = estimate - 6 * log(10), estimate + 6 * log(10)
    energy(low) <= k_stated <= energy(high) ||
      throw(ArgumentError("no dissipation rate within six decades of k^{3/2}/L gives the stationary kinetic energy " *
                          "k = $k_stated at ν = $ν; state `ε` instead"))
    for _ in 1:300
      middle = (low + high) / 2
      energy(middle) < k_stated ? (low = middle) : (high = middle)
      high - low < 1e-13 && break
    end
    ε = exp((low + high) / 2)
  end
  re = reynolds_box(L, ε, ν)
  k̃ = k̃_at(re)
  k = ε_stated !== nothing ? k̃ * (ε * L)^(2 / 3) : k_stated
  resolution = κ_max * (ν^3 / ε)^(1 / 4)
  band = band_energy_fraction(velocity_forcing; reynolds_box = re) * k
  return (; kinetic_energy = k, dissipation = ε, band_kinetic_energy = band, viscosity = ν, reynolds_box = re,
          reynolds_taylor = reynolds_taylor(k, ε, ν), kinetic_energy_in_box_units = k̃, κ_max_η = resolution)
end

# The stationary state the model's velocity forcing holds, at the conditions' ν: predicted where the
# model covers the forcing; where it does not, the level stated (a forcing outside the model with no
# level is refused by the model value) and no ε. Still air holds none. The box time (L²/ε)^{1/3} and
# the turnover time 2k/(3ε) convert a forcing's times stated in the flow's units.
function _design(model::DNS, velocity_forcing, ν)
  _unforced(velocity_forcing) && return (; kinetic_energy = nothing, dissipation = nothing, band_kinetic_energy = nothing,
                                         variance = nothing, box_time = nothing, turnover_time = nothing)
  L = Float64(model.domain.grid.domain_size[1])
  if _uncovered_reason(velocity_forcing) === nothing
    prediction = predicted_stationary_state(model.domain; velocity_forcing, k = model.k, ε = model.ε, ν)
    k, ε, band = prediction.kinetic_energy, prediction.dissipation, prediction.band_kinetic_energy
  else
    stated = _stated_state(velocity_forcing)
    k = model.k !== nothing ? model.k : stated !== nothing && haskey(stated, :kinetic_energy) ? Float64(stated.kinetic_energy) : nothing
    ε = model.ε !== nothing ? model.ε : stated !== nothing && haskey(stated, :dissipation) ? Float64(stated.dissipation) : nothing
    k === nothing &&
      throw(ArgumentError("the velocity forcing is one the stationary-state model does not cover, so the energy the velocity " *
                          "is seeded at cannot be predicted from ε: state `k`"))
    band = nothing
  end
  # A whole-field target left out of the velocity forcing is the energy k (HT's `variance`).
  return (; kinetic_energy = k, dissipation = ε, band_kinetic_energy = band, variance = k,
          box_time = ε === nothing ? nothing : cbrt(L^2 / ε),
          turnover_time = (ε === nothing || k === nothing) ? nothing : 2 * k / (3 * ε))
end

_unforced(f) = f isa NoForcing || f isa DeferredForcing{NoForcing}

# The variance the supersaturation's fluctuation is seeded at: the model's `var_s_w`, or the
# whole-field target its forcing states; `nothing` when neither is stated.
function _variance_level(model::DNS, forcing)
  model.var_s_w === nothing || return model.var_s_w
  stated = _stated_variance(forcing)
  return stated === nothing ? nothing : Float64(stated)
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The run.

# An adopted spectrum must be that of a real field, or every spectral diagnostic disagrees with the
# physical field and the first step projects the difference away.
function _check_reality(field, name)
  residual = reality_residual(field)
  scale = maximum(abs, field_data(field))
  residual <= sqrt(eps(field_scalar_type(field))) * scale ||
    throw(ArgumentError("the given state's $name coefficients are not the spectrum of a real field: the conjugate-symmetry " *
                        "residual is $residual against a field scale of $scale. Repair them with `reality_projection!`, " *
                        "the projector onto the nearest real field's spectrum, or fix the conversion that produced them"))
  return nothing
end

# A forcing's evolving state: started afresh, or the adopted one kept when it fits the forcing, and
# refused by name when it does not — a process silently restarted or misapplied is a different run.
function _forcing_state(forcing, carried, field, domain, name)
  started = initial_forcing_state(forcing, field, domain)
  carried === nothing && return started
  typeof(started) === typeof(carried) && (!(carried isa StochasticOUState) ||
                                         size(field_data(started.process)) == size(field_data(carried.process))) &&
    return carried
  _on_another_backend(started, carried) &&
    throw(ArgumentError("the given state's $name forcing state lives on a different storage backend than the model's " *
                        "domain: move it, or build the domain on the matching backend"))
  throw(ArgumentError("the given state carries a $(nameof(typeof(carried))) for the $name, which does not fit the " *
                      "$(nameof(typeof(forcing))) of the model: give the state without it to start the forcing afresh"))
end

# Alike in grid, tensor order and precision while unlike in type leaves only the array the process is
# stored in, so a misplaced state is told apart from one that belongs to another forcing (HT's).
_on_another_backend(started, carried) = false
_on_another_backend(started::StochasticOUState, carried::StochasticOUState) =
  typeof(started) !== typeof(carried) &&
  field_grid(started.process) == field_grid(carried.process) &&
  field_tensor_order(started.process) == field_tensor_order(carried.process) &&
  field_scalar_type(started.process) == field_scalar_type(carried.process)

# The supersaturation's fluctuation, from the air's description: the field given, its mean zero,
# truncated to the retained band;
# else seeded at the level the forcing holds, under a forcing; else uniform air, a zero field.
function _supersaturation_field(model::DNS, air::GasPhase, forcing, domain, rng)
  T = _real_type(domain)
  fluct_s_w_spectral = new_scalar_field_spectral(domain)
  if air.fluct_s_w !== nothing
    air.fluct_s_w isa ScalarFieldPhysical && air.fluct_s_w.grid == domain.grid ||
      throw(ArgumentError("on a direct numerical simulation the air's `fluct_s_w` is a `ScalarFieldPhysical` on the model's grid"))
    to_spectral!(fluct_s_w_spectral, air.fluct_s_w, domain.transform_plans)
    mean_mode = field_data(fluct_s_w_spectral)[1:1, 1:1, 1:1]
    scale = maximum(abs, field_data(fluct_s_w_spectral))
    abs(Array(mean_mode)[1]) ≤ 64 * eps(T) * scale ||
      throw(ArgumentError("the air's `fluct_s_w` has a mean, $(real(Array(mean_mode)[1])): the mean is the air's `s_w`, and " *
                          "`fluct_s_w` the fluctuation about it; give the field less its mean"))
    view(field_data(fluct_s_w_spectral), 1:1, 1:1, 1:1) .= zero(eltype(field_data(fluct_s_w_spectral)))
    truncate_to_band!(fluct_s_w_spectral, domain)                                  # the modes the run resolves, as every field it seeds
  elseif !_unforced(forcing)
    level = _variance_level(model, model.supersaturation_forcing)
    level === nothing &&
      throw(ArgumentError("the supersaturation's forcing states no variance to seed the field at: give the model's `var_s_w`, " *
                          "or the field itself as the air's `fluct_s_w`"))
    random_scalar_spectral!(fluct_s_w_spectral, domain, level; rng)
  end
  return fluct_s_w_spectral
end

# The mixing ratio of liquid water and of ice the particles of one set hold, in the run's type; none
# for an absent set.
_liquid(::Nothing, p, ::Type{T}) where {T} = zero(T)
_liquid(particles::PhaseParticles, p, ::Type{T}) where {T} = T(liquid_water_mixing_ratio(particles.n, particles.r, p))
_ice(::Nothing, p, ::Type{T}) where {T} = zero(T)
_ice(particles::PhaseParticles, p, ::Type{T}) where {T} = T(ice_water_mixing_ratio(particles.n, particles.r, p))

_particles(domain, ::Nothing, given, unwrapped, rng) = given
_particles(domain, phase, given, unwrapped, rng) = PhaseParticles(domain, phase; unwrapped, rng)

function Simulation(model::DNS; conditions::Conditions, state = nothing, air = nothing, droplets = nothing, ice = nothing,
                    tracers = nothing, rng = nothing)
  rng = _run_rng(rng)
  domain = model.domain
  T = _real_type(domain)
  air === nothing || air.var_s_w === nothing && air.number_of_tracers === nothing ||
    throw(ArgumentError("a direct numerical simulation resolves the supersaturation's fluctuation: give the air without " *
                        "`var_s_w`, its level being the model's, and without `number_of_tracers`, the tracers being `Tracers`"))
  droplets === nothing || droplets isa CondensedPhase || throw(ArgumentError("`droplets` must be a `CondensedPhase`"))
  ice === nothing || ice isa CondensedPhase || throw(ArgumentError("`ice` must be a `CondensedPhase`"))
  tracers === nothing || tracers isa Tracers || throw(ArgumentError("`tracers` must be a `Tracers`"))
  if state !== nothing
    state isa DNSState || throw(ArgumentError("a direct numerical simulation continues a `DNSState`, got a $(typeof(state))"))
    state.velocity_spectral.grid == domain.grid ||
      throw(ArgumentError("the given state lives on a different grid than the model's domain: grid size, box size and element " *
                          "type must all agree for it to be continued"))
    field_data(state.velocity_spectral) isa domain.array_family ||
      throw(ArgumentError("the given state lives on a different storage backend than the model's domain"))
    _check_reality(state.velocity_spectral, "velocity")
    _presence(state)
    (state.fluct_s_w_spectral === nothing) == (state.mean_s_w === nothing) ||
      throw(ArgumentError("the given state holds " * (state.mean_s_w === nothing ? "a supersaturation fluctuation without its mean" :
                                                      "a mean supersaturation without its fluctuation") *
                          ": the field, its mean, the height and the updraft are present together or absent together"))
  end
  carries = air !== nothing || (state !== nothing && state.fluct_s_w_spectral !== nothing)
  phases = (droplets, ice, state === nothing ? nothing : state.droplets, state === nothing ? nothing : state.ice)
  carries || all(isnothing, phases) ||
    throw(ArgumentError("droplets and ice grow from the supersaturation: give the `air`, or a state that carries it"))

  # The forcings, built on the model's domain against the stationary state the velocity forcing holds.
  velocity_spec = _seeded(model.velocity_forcing, rng)
  design = _design(model, velocity_spec, conditions.ν)
  velocity_forcing = _materialize_forcing(velocity_spec, domain, design)
  supersaturation_forcing = carries ?
    _materialize_forcing(_seeded(model.supersaturation_forcing, rng), domain,
                         (; variance = model.var_s_w, design.turnover_time, design.box_time)) : NoForcing()

  # The fields: the state's, or seeded — the velocity at the level its forcing holds (still air
  # unforced), the supersaturation from the air's description.
  if state !== nothing
    û = state.velocity_spectral
  else
    û = new_vector_field_spectral(domain)
    _unforced(velocity_forcing) || random_solenoidal_velocity_spectral!(û, domain, design.kinetic_energy; rng)
  end
  if air !== nothing
    fluct_s_w_spectral = _supersaturation_field(model, air, supersaturation_forcing, domain, rng)
    mean_s_w, h, u_vert = T(air.s_w), T(air.h), T(air.u_vert)
  elseif carries
    fluct_s_w_spectral = state.fluct_s_w_spectral
    _check_reality(fluct_s_w_spectral, "supersaturation")
    mean_mode = Array(field_data(fluct_s_w_spectral)[1:1, 1:1, 1:1])[1]
    abs(mean_mode) ≤ 64 * eps(T) * maximum(abs, field_data(fluct_s_w_spectral)) ||
      throw(ArgumentError("the given state's supersaturation field has a mean, $(real(mean_mode)): the field is the fluctuation, " *
                          "its mean the state's `mean_s_w`"))
    mean_s_w, h, u_vert = state.mean_s_w, state.h, state.u_vert
  else
    fluct_s_w_spectral, mean_s_w, h, u_vert = nothing, nothing, nothing, nothing
  end
  # The particles: each set from its description, drawn in this order from the run's stream, or the state's.
  given(name) = state === nothing ? nothing : getproperty(state, name)
  w = _particles(domain, droplets, given(:droplets), model.unwrapped, rng)
  i = _particles(domain, ice, given(:ice), model.unwrapped, rng)
  tr = _particles(domain, tracers, given(:tracers), model.unwrapped, rng)
  velocity_forcing_state = _forcing_state(velocity_forcing, state === nothing ? nothing : state.velocity_forcing_state, û, domain,
                                          "velocity forcing")
  supersaturation_forcing_state = fluct_s_w_spectral === nothing ? nothing :
    _forcing_state(supersaturation_forcing, (state === nothing || air !== nothing) ? nothing : state.supersaturation_forcing_state, fluct_s_w_spectral,
                   domain, "supersaturation forcing")
  state = DNSState(û, fluct_s_w_spectral, velocity_forcing_state, supersaturation_forcing_state, w, i, tr, mean_s_w, h, u_vert)

  s_w_inv = carries ? supersaturation_invariant(mean_s_w, _liquid(w, conditions, T), _ice(i, conditions, T), h, conditions) : nothing
  return _assemble(_built(model, velocity_forcing, carries ? supersaturation_forcing : model.supersaturation_forcing),
                   conditions, state, s_w_inv, rng, Clock())
end

# The model value as the run holds it: its forcings built on the domain, a seed drawn where none was
# named, so that the run's equations are read off it alone. A level the built forcing now states as its
# own target is dropped beside it; one it does not state stays. On a run without the supersaturation
# its forcing stays as named, unused, for a later run that adds the supersaturation.
_built(model::DNS, velocity_forcing, supersaturation_forcing) =
  DNS(model.domain, velocity_forcing, supersaturation_forcing,
      _stated_state(velocity_forcing) === nothing ? model.k : nothing,
      _stated_state(velocity_forcing) === nothing ? model.ε : nothing,
      _stated_variance(supersaturation_forcing) === nothing ? model.var_s_w : nothing,
      model.field_integration_scheme, model.cfl, model.max_dt, model.particle_integration_scheme,
      model.shortened_first_steps, model.interpolation_scheme, model.traversal_mode, model.unwrapped)

# The DNS run of the built `model` on `state`; `restore!`, given, puts the cache's stored trail samples
# back before the deposit that closes the assembly takes the newest at the clock's time.
function _assemble(model::DNS, conditions::Conditions, state::DNSState, s_w_inv, rng::Xoshiro, clock::Clock;
                   restore! = nothing)
  domain = model.domain
  carries = state.fluct_s_w_spectral !== nothing
  w, i, tr = state.droplets, state.ice, state.tracers
  generator = DNSGenerator(conditions, model, domain, w, i, s_w_inv)
  carries && (state.mean_s_w = mean_water_supersaturation(generator, state))   # the closed form, to the last bit
  cache = DNSCache(domain; fluct_s_w = carries, droplets = w, ice = i, tracers = tr,
                           particle_integration_scheme = all(isnothing, (w, i, tr)) ? nothing : model.particle_integration_scheme)
  traversal(::Nothing) = nothing
  traversal(particles::PhaseParticles) = model.traversal_mode === :none ? nothing :
    ParticleTraversal(domain, particles; automatic = model.traversal_mode === :automatic)
  buffers = allocate_buffers(model.field_integration_scheme, state, domain)
  traversals = (droplets = traversal(w), ice = traversal(i), tracers = traversal(tr))
  restore! === nothing || restore!(cache)
  deposit!(cache, state, generator, buffers, clock.time; droplet_traversal = traversals.droplets,
           ice_traversal = traversals.ice, tracer_traversal = traversals.tracers)      # the seeding deposit
  return Simulation(generator, state, cache, buffers, clock, CFLStep(model.cfl, model.max_dt), rng, domain, traversals)
end

# The advective-CFL step Δt = C·Δ/max|u|, bounded by the longest mode's diffusive-decay time and the
# model's ceiling (HT's rule), and by one term more: Δt times the phase relaxation rate of the mean
# supersaturation at most z_k, the length of AB(k)'s stability interval on the negative real axis
# (the mean relaxes on the samples the particles' trails extrapolate). Global numbers, never a single
# particle's: in still air this term sets the step, with a flow it is seldom the smallest. It is
# necessary, not sufficient: randomly placed particles deplete faster than the mean through the field,
# so a dense cloud in still air goes unstable short of it, and there `max_dt` is the user's (decision
# 71, owner's ruling). The shortened first steps, when the model asks for them, come last.
function cfl_timestep(sim::Simulation{<:DNSGenerator})
  domain, policy = sim.domain, sim.step_policy
  Δ = Float64(domain.grid.grid_spacing[1])
  speed = max_speed(sim.cache)
  isfinite(speed) || error("non-finite velocity at step $(sim.clock.step): the run appears to have blown up")
  advective = speed > 0 ? policy.cfl * Δ / speed : Inf
  conditions = sim.generator.conditions
  κ_min = 2π / Float64(domain.grid.domain_size[1])
  diffusivity = sim.state.fluct_s_w_spectral === nothing ? Float64(conditions.ν) : max(Float64(conditions.ν), Float64(conditions.ϰ))
  resolution = 1 / (diffusivity * κ_min^2)
  phase = sim.state.fluct_s_w_spectral === nothing ? Inf :
    _real_axis_interval(sim.generator.model.particle_integration_scheme) * phase_relaxation_time(sim.state, conditions)
  Δt = min(advective, resolution, phase, policy.max_dt)
  return min(Δt, _startup_bound(sim, Δt))
end

# START-UP — HT's fourth bound (HT `src/SimulationRun.jl` at 1d7dc35d, `_startup_bound`), active under
# the model's `shortened_first_steps` for a particle scheme over more than one sample. AB(k) starts with
# AB(1), AB(2), …; the first, forward Euler, makes a local error (h/τ)², τ the time over which the
# coupled quantities change along a trajectory. For that to stay below the run's global error
# (Δt/τ)^q at the step Δt the other bounds give, the first step is τ (Δt/τ)^(q/2). [dev] against HT,
# each forced by the scheme: the exponent q/2 (HT's p/3 assumes a corrected first step, of local error
# h³); q = min(k, p, m + 2), the order of the particles' motion, with p the field scheme's order and m the interpolant's
# smoothness; τ the smaller of the Kolmogorov time √(ν/ε) and the phase relaxation time of the mean
# supersaturation, which still sets a time scale in air at rest (the choice of τ is mine, 2026-12-14,
# unmeasured). From there the step grows by HT's factor per iteration, read off the trail's own times,
# so nothing is stored and a run continued mid-start-up continues it.
_startup_growth(order::Int) = order <= 5 ? 2.0 : order <= 7 ? 1.5 : 1.25

function _startup_bound(sim::Simulation{<:DNSGenerator}, Δt::Float64)
  model = sim.generator.model
  scheme = model.particle_integration_scheme
  (model.shortened_first_steps && _steps(scheme) > 1) || return Inf
  trail = _a_trail(sim)
  trail === nothing && return Inf                                     # no particles: nothing to start
  length(trail) > 1 && return _startup_growth(_order_of_accuracy(scheme)) * (trail[0].time - trail[-1].time)
  q = min(_steps(scheme), order(model.field_integration_scheme), _smoothness(model.interpolation_scheme) + 2)
  ν = Float64(sim.generator.conditions.ν)
  ε = Float64(dissipation(sim.state.velocity_spectral, sim.domain, ν))
  τ = min(ε > 0 ? sqrt(ν / ε) : Inf, phase_relaxation_time(sim.state, sim.generator.conditions))
  # Air at rest with no particles growing has no time scale: nothing for a shorter step to resolve.
  return (isfinite(τ) && τ > 0) ? τ * (Δt / τ)^(q / 2) : Inf
end

# The newest trail of the run, whichever set is present: the three share their times.
function _a_trail(sim)
  x = sim.state
  x.droplets === nothing || return velocity_at_droplets_trail(sim.cache)
  x.ice === nothing || return velocity_at_ice_trail(sim.cache)
  x.tracers === nothing || return velocity_at_tracers_trail(sim.cache)
  return nothing
end

# The interpolant's smoothness m, a C^m spline: the trajectories it gives are that smooth, which caps
# the order of the motion at m + 2 (Nordam & Duran 2020; the derivation's §4).
_smoothness(scheme::LalescuSpline) = scheme.smoothness
_smoothness(::LagrangeSpline) = 0
_smoothness(scheme) = throw(ArgumentError("the particles are interpolated with a `LalescuSpline` or a `LagrangeSpline`, got $(typeof(scheme))"))

# The phase relaxation time of the mean supersaturation: 1/(∂[λ_2_w A_2_w ⟨C_w⟩ + λ_2_i A_2_i ⟨C_i⟩]/∂s_w)
# at fixed radii, for the uncorrected laws 1/((4π/ρ_0)(λ_2_w A_2_w λ_3_w A_3_w ρ_w n_w ⟨r_w⟩
# + A_4 λ_2_i A_2_i λ_3_i A_3_i ρ_i n_i ⟨r_i⟩)), s_i = A_4 (s_w + 1) − 1. A composed law's rate grows no
# faster with s than the uncorrected one (the accommodation factor is at most one, the Köhler term
# does not depend on s), so its time is no shorter. Infinite with nothing condensed.
function phase_relaxation_time(x::DNSState, p::Conditions)
  rate = _relaxation_rate(x.droplets, p.λ_2_w * p.A_2_w * p.λ_3_w * p.A_3_w * p.ρ_w, p) +
         _relaxation_rate(x.ice, p.A_4 * p.λ_2_i * p.A_2_i * p.λ_3_i * p.A_3_i * p.ρ_i, p)
  return rate > 0 ? 1 / rate : Inf
end
_relaxation_rate(::Nothing, coefficient, p) = 0.0
_relaxation_rate(phase::PhaseParticles, coefficient, p) =
  Float64(4π * coefficient / p.ρ_0 * phase.n * sum(phase.r) / length(phase.r))

# The length of AB(k)'s interval of absolute stability on the negative real axis, at uniform steps:
# 2, 1, 6/11, 3/10 for k = 1–4 (the classical values), and for k = 5–8 the values computed from the
# companion matrix of the scheme's characteristic polynomial, rounded down (`test/dns.jl` recomputes
# every entry).
const _AB_REAL_AXIS_INTERVAL = (2.0, 1.0, 6 / 11, 3 / 10, 90 / 551, 5 / 57, 0.0465, 0.0244)
_real_axis_interval(::AB{k}) where {k} = _AB_REAL_AXIS_INTERVAL[k]

# AB(k) from k = 2 on, and the extrapolation of s_w with it, divides differences of the samples on a
# trail by the time between them. A sample carries roundoff of relative size ϵ, and a step shorter than
# the last by a factor r has the NEXT step magnify it to ϵ/r, without an error: in Float32 a step of
# 1e-8 of the last scattered the particles over the box. At r = √ϵ half of the digits are left (HT's
# bound, its decision 136; decision 85 here). The first step has none before it to compare with.
function _check_step_ratio(sim::Simulation{<:DNSGenerator}, Δt::Float64)
  _steps(sim.generator.model.particle_integration_scheme) > 1 || return nothing
  trail = _a_trail(sim)
  (trail === nothing || length(trail) < 2) && return nothing
  previous = trail[0].time - trail[-1].time
  smallest = sqrt(Float64(eps(eltype(trail[0].value)))) * previous
  Δt >= smallest ||
    throw(ArgumentError("the timestep $Δt is too short after the last one, $previous: the particle scheme divides " *
                        "differences of the sampled velocity by the time between the samples, and below $smallest " *
                        "their roundoff would spoil the trajectories. To end a run at a time, stop at the first " *
                        "step at or past it"))
  return nothing
end

function advance!(sim::Simulation{<:DNSGenerator}; dt = nothing)
  # While the particles' trails fill, the shortened first steps choose the step; afterwards a step by
  # hand is taken as given ([dev] against HT, which refuses it for the whole run under the setting).
  if dt !== nothing && sim.generator.model.shortened_first_steps
    scheme = sim.generator.model.particle_integration_scheme
    trail = _a_trail(sim)
    trail === nothing || length(trail) >= _steps(scheme) ||
      throw(ArgumentError("this run's particles are starting their trails, $(length(trail)) of the $(_steps(scheme)) " *
                          "samples `$(scheme)` integrates over, and the model's `shortened_first_steps` chooses the step " *
                          "until they are full: drop `dt` for the first $(_steps(scheme) - length(trail)) steps, or build " *
                          "the model with `shortened_first_steps = false`"))
  end
  Δt = dt === nothing ? cfl_timestep(sim) : Float64(dt)
  isfinite(Δt) && Δt > 0 || throw(ArgumentError("the timestep must be positive and finite, got $Δt" *
                                                (dt === nothing ? " (the adaptive step degenerated)" : "")))
  state, domain, model = sim.state, sim.domain, sim.generator.model
  _current_samples(sim.cache, state)                                # the checked reads: the newest samples are current
  _check_step_ratio(sim, Δt)                                        # before anything moves
  traversals = sim.traversals
  step!(model.field_integration_scheme, state, sim.generator, sim.buffers, sim.cache, Δt;
        droplet_traversal = traversals.droplets, ice_traversal = traversals.ice)
  deposit!(sim.cache, state, domain, sim.buffers.field)             # the fields' closing deposit
  traversal_keywords = (droplet_traversal = traversals.droplets, ice_traversal = traversals.ice,
                        tracer_traversal = traversals.tracers)
  if _carries_particles(state)
    advect!(model.particle_integration_scheme, state, domain, sim.cache, Δt)
    # The orders follow the particles to their new positions, so the deposit there and the next
    # step share one order, a function of the state alone: a run continued from this state visits
    # the particles in the same order.
    _rebuild!(traversals.droplets, domain, state.droplets)
    _rebuild!(traversals.ice, domain, state.ice)
    _rebuild!(traversals.tracers, domain, state.tracers)
    deposit!(sim.cache, state, sim.generator, first(_time_after(sim.clock, Δt)); traversal_keywords...)
  end
  check_field_deposits(sim.cache)
  isfinite(max_speed(sim.cache)) || error("non-finite velocity at step $(sim.clock.step + 1): the run appears to have blown up")
  state.fluct_s_w_spectral === nothing || (isfinite(state.mean_s_w) && isfinite(scalar_variance(state.fluct_s_w_spectral))) ||
    error("non-finite supersaturation at step $(sim.clock.step + 1): the run appears to have blown up")
  (_finite_radii(state.droplets) && _finite_radii(state.ice)) || error("non-finite radius at step $(sim.clock.step + 1)")
  _advance_clock!(sim.clock, Δt)
  return sim
end

# A traversal is rebuilt from the positions it orders once they have moved, unless its caller rebuilds it.
_rebuild!(::Nothing, domain, particles) = nothing
_rebuild!(traversal::ParticleTraversal, domain, particles) =
  traversal.automatic && rebuild_traversal!(traversal, domain, particles)

# The checked reads of the trails a run carries: each throws unless its newest sample is current.
function _current_samples(cache, state)
  state.droplets === nothing || velocity_at_droplets_trail(cache)
  state.ice === nothing || velocity_at_ice_trail(cache)
  state.tracers === nothing || velocity_at_tracers_trail(cache)
  return nothing
end

_finite_radii(::Nothing) = true
_finite_radii(particles::PhaseParticles) = all(isfinite, particles.r)


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The checkpoint: generics here, methods in the package's HDF5 extension (HT's arrangement; HT's own
# pair, written for its run, is not taken).

"""
    write_simulation(parent, name, sim)

Write everything needed to continue `sim` (a [`Simulation`](@ref)) exactly under `parent` (an open
HDF5 file or group) as one HDF5 group named `name`, and return that group.

The group holds the model with its schemes and settings (a direct numerical simulation's domain and
built forcings included), the conditions as they were given, the state, the conserved
supersaturation combination ``s_{\\text{w},\\text{inv}}`` (the mean with the water's depletion
added back, the lift removed), the clock, the step controller's
memory on the parcel model, the run's random stream, and on a direct numerical simulation the
earlier samples of the velocity and of the supersaturation at the particles, which the next steps
extrapolate along. Nothing the reader can compute again is written. It is available once the `HDF5`
package is loaded; opening and closing the file is the caller's.

Continue the run with [`read_simulation`](@ref).

# Arguments
- `parent` — the open HDF5 file or group to write under;
- `name` — the name of the group written;
- `sim` — the run.
"""
function write_simulation end

"""
    read_simulation(parent, name; array_family = Array) -> Simulation

Restore the run that [`write_simulation`](@ref) wrote under `parent` as the group `name`: the
model, the conditions, the state, ``s_{\\text{w},\\text{inv}}``, the clock, the step controller and the
random stream as they were, so that the next [`advance!`](@ref) takes the step the written run
would have taken. On the CPU the continuation reproduces the uninterrupted run to the last bit,
within one Julia version, and for a direct numerical simulation on one thread with the transforms
planned by FFTW's `ESTIMATE` heuristic (the domain's default, which a restored domain plans with). The order in which a direct numerical
simulation visits its particles is rebuilt from their positions, as the model's
`traversal_mode` states.

A group that `write_simulation` did not write, or that a
newer version of the package wrote, is refused with an `ArgumentError`. It is available once the `HDF5`
package is loaded.

A restored run continues the run it was written from. To start a new run from its state, with the
clock at zero and the conserved combination taken afresh from the state, give the state to
`Simulation(model; conditions, state)` instead.

# Arguments
- `parent` — the open HDF5 file or group read from.
- `name` — the name of the group.
- `array_family` — the storage backend a direct numerical simulation is restored on, named by the
  reader so that a file written on one backend loads on another; the parcel and the Langevin
  models run on the CPU and take `Array` alone.
"""
function read_simulation end

end # module SimulationRun
