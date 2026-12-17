"""
    SimulationRun

Setting a run up and driving it in time. A [`Simulation`](@ref) holds everything the next step
needs — the right-hand sides with the model they belong to, the state, the observables at the
current state, the scheme's workspace, the step policy, the random stream, and the clock — and
[`advance!`](@ref) takes one step of it.

[`run!`](@ref) drives the loop: it calls the callback you give it once at the initial instant and
again after every step, and continues for as long as that callback returns `true`, so when a run
stops is decided from what it shows rather than by a preset option. [`GlaciationCriterion`](@ref) is
the test of glaciation such a callback reads, on every model.

The records [`ParcelRecord`](@ref), [`LangevinRecord`](@ref) and [`DNSRecord`](@ref) are callbacks
that write the run's time series as it proceeds and afterwards **are** the result — readable as
series, and callable at a time for the interpolated state. [`simulate`](@ref) is the shorthand that
assembles a run, records it and returns the record.

- [`Simulation`](@ref) — assemble a run from a model, the conditions and the descriptions of the cloud.
- [`advance!`](@ref), [`run!`](@ref) — one step; and the loop that observes and advances until the callback stops it.
- [`GlaciationCriterion`](@ref) — the test of glaciation, for a callback that stops a run there.
- [`ParcelRecord`](@ref), [`LangevinRecord`](@ref), [`DNSRecord`](@ref) — record a run; [`simulate`](@ref) — the shorthand.
- [`current_time`](@ref), [`current_step`](@ref) — the clock.
"""
module SimulationRun

using Random: AbstractRNG, Xoshiro, default_rng, randn
using Statistics: mean

using ..State: ParcelState, PhaseSample, LangevinState, GasPhase, CondensedPhase, Tracers
using ..Observables: mean_s_w, mean_s_i, mean_cubed_radius, mean_ice_supersaturation, liquid_water_mixing_ratio,
                     ice_water_mixing_ratio, water_content, ice_fraction, mean_water_supersaturation, supersaturation_invariant
using ..Generator: Conditions, ParcelModel, StationaryLangevin, NonstationaryLangevin, LangevinModel,
                   ParcelGenerator, LangevinGenerator, empty_closure, _liquid_water, _ice_water
using ..Cache: ParcelCache, LangevinCache, check_deposits, advance_epoch!, growth_rates
import ..Generator: deposit!
using ..Propagator: allocate_buffers, step!, crosses, land_on_crossing, StepController, FixedStep, CFLStep,
                    error_norm, initial_step, step_factor!, accept_step!, reject_step!, order

# The direct numerical simulation's run
using GBGPeriodicFields: field_data, point_values, point_positions, npoints, PointSet, ScalarPointValues,
                         ScalarFieldPhysical, interpolate!, to_spectral!, reality_residual, field_scalar_type,
                         LalescuSpline, LagrangeSpline
using Statistics: var
using ..SimulationDomain: FixedDomain, _real_type, new_scalar_field_physical, new_vector_field_spectral,
                          new_scalar_field_spectral, max_resolved_wavenumber
using ..State: random_solenoidal_velocity_spectral!, random_scalar_spectral!,
               PhaseParticles, ParticleTraversal, rebuild_traversal!, DNSState
using ..Cache: ObservablesCache, velocity_physical, scalar_physical, check_deposits as check_field_deposits,
               velocity_at_droplets_trail, velocity_at_ice_trail, velocity_at_tracers_trail
using ..Forcing: AbstractForcing, NoForcing, DeferredForcing, StochasticOU, StochasticOUState, initial_forcing_state,
                 kinetic_energy_in_box_units, band_energy_fraction, _uncovered_reason, _stated_state, _takes_design
using ..Generator: FlowConditions, ResolvedGenerator, DNS, DNSGenerator
using ..Propagator: advect!, DNSBuffers, _traversal_order, _carries_particles, _steps, _order_of_accuracy, AB
using ..Observables: max_speed, kinetic_energy, dissipation, scalar_variance, reynolds_box, reynolds_taylor

export Simulation, advance!, run!, GlaciationCriterion, every_steps, every_time, current_time, current_step,
       ParcelRecord, LangevinRecord, DNSRecord, simulate, predicted_stationary_state


mutable struct Clock
  time :: Float64
  step :: Int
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
from descriptions of the cloud, or continued from the state of an earlier run. The observables at
the initial state are computed as the run is built, so a callback called before the first step
already finds them; the clock starts at zero. Advance the result with [`advance!`](@ref) or
[`run!`](@ref).

The arguments are:
- `model` — the level of description, with its numerical settings.
- `conditions` — the reference state, the coefficients evaluated there, and the growth laws.
- `air`, `droplets`, `ice` — a [`GasPhase`](@ref GBGCloudPhysics.State.GasPhase) and two
  [`CondensedPhase`](@ref GBGCloudPhysics.State.CondensedPhase)s: the cloud at the start; an
  absent phase is `nothing`. `air` is required unless `state` is given, except on a direct
  numerical simulation, where a run without it carries the velocity alone.
- `tracers` — on a direct numerical simulation, the empty tracers, a
  [`Tracers`](@ref GBGCloudPhysics.State.Tracers), or `nothing`.
- `state` — the state of an earlier run, to continue it. The parcel and the Langevin models take it
  with no description beside it; a direct numerical simulation takes the descriptions beside it,
  each replacing that part of the state or adding it.
- `rng` — the run's own random stream, a `Random.Xoshiro`, which the initial particles and fields
  and the Langevin noise are drawn from and which the run advances; by default a fresh one seeded
  from one draw of `Random.default_rng()`, so `Random.seed!` before the run reproduces it. The
  parcel model draws nothing and takes none.

A model refuses what it cannot hold rather than drop it: the parcel model a phase given by its
radii, positions, fluctuations or the air's `var_s_w`; the Langevin models positions; a direct
numerical simulation fluctuations at the particles and the air's `var_s_w`, its level being the
model's. Read the state through `sim.state` and the observables through `sim.cache`, each with
its accessor, and the clock through [`current_time`](@ref) / [`current_step`](@ref).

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
"""
struct Simulation{G, S, C, B, P, R, D}
  generator   :: G
  state       :: S
  cache       :: C
  buffers     :: B
  clock       :: Clock
  step_policy :: P
  rng         :: R
  domain      :: D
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
    throw(ArgumentError("give the cloud's start, `air` (with `droplets` and `ice`), or the `state` of an earlier run to continue"))
  state === nothing || (air === nothing && droplets === nothing && ice === nothing) ||
    throw(ArgumentError("a continued run takes the `state` as it is: give the state alone, or the descriptions alone"))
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
  generator = ParcelGenerator(conditions, model, s_w_inv)
  state.s_w = mean_water_supersaturation(generator, state)
  cache = deposit!(ParcelCache(state), state, generator)          # the seeding deposit
  scheme = model.integration_scheme
  controller = StepController(model.reltol, model.abstol)
  controller.dt = initial_step(generator, state, cache; model.abstol, model.reltol, order = order(scheme))
  return Simulation(generator, state, cache, allocate_buffers(scheme, state), Clock(0.0, 0), controller, nothing, nothing)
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

_langevin_cache(::StationaryLangevin, state, generator) = LangevinCache(state)
_langevin_cache(::NonstationaryLangevin, state, generator) = LangevinCache(state; closure = empty_closure(generator, state))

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
  end
  s_w_inv = _langevin_invariant(state, conditions)
  generator = LangevinGenerator(conditions, model, s_w_inv)
  state.mean_s_w = mean_water_supersaturation(generator, state)
  cache = deposit!(_langevin_cache(model, state, generator), state, generator)   # the seeding deposit
  return Simulation(generator, state, cache, allocate_buffers(model.integration_scheme, state), Clock(0.0, 0),
                    FixedStep(model.dt), rng, nothing)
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
    advance!(sim; dt = nothing, t_stop = Inf)

Advance `sim` by one step in place and return it. On a Langevin run the step is a single step of
`dt` (the run's fixed step unless one is given), after which the observables are recomputed at the
new state. On the parcel it is the next accepted step of the step-size control: the proposed step
is tried, then rejected and shortened until its embedded error estimate meets the tolerances; the
instant at which a phase evaporates completely is located and stepped to; the observables are
recomputed; and the next step size is proposed. One call may therefore cost several attempts (ten
thousand rejections in a row is an error: the tolerances are unreasonable).

The arguments are:
- `sim` — the [`Simulation`](@ref).
- `dt` — a step [s] to take as given; `nothing` uses the run's own (the proposed step on the parcel, the fixed step on a Langevin run, the step the Courant number allows on a direct numerical simulation).
- `t_stop` — a time [s] the step is clipped not to pass.

A `dt` given here is taken as it stands — no error estimate, and the step-size control's history
untouched, as a convergence study wants. `t_stop` clips the step so the run never advances past
that time, which is how a run lands exactly on a time budget. A step that leaves a non-finite state
is an error, raised after the observables are recomputed, so that they stand at the last finite
instant.

The observables are readable when this returns; the callback of [`run!`](@ref) reads them there.
"""
function advance! end

function advance!(sim::Simulation{<:ParcelGenerator}; dt = nothing, t_stop = Inf)
  x, generator, cache, controller = sim.state, sim.generator, sim.cache, sim.step_policy
  scheme = generator.model.integration_scheme
  t = sim.clock.time
  Δt = dt === nothing ? controller.dt : Float64(dt)
  Δt = min(Δt, Float64(t_stop) - t)
  Δt > 0 || throw(ArgumentError("the timestep must be positive, got $Δt" *
                                (dt === nothing ? " (the run stands at t_stop = $t_stop?)" : "")))
  if dt !== nothing                                                # a hand-fixed step: taken as given, no control touched
    _, squared_radii = step!(scheme, x, generator, sim.buffers, cache, Δt)
    return _commit!(sim, squared_radii, t, Δt)
  end
  attempts = 0
  while true
    estimate, squared_radii = step!(scheme, x, generator, sim.buffers, cache, Δt)
    err = error_norm(estimate, sim.buffers.start, x, controller.abstol, controller.reltol)
    q = step_factor!(controller, err, order(scheme))
    if err ≤ 1
      _commit!(sim, squared_radii, t, Δt)
      controller.dt = accept_step!(controller, err, Δt, q)          # the controller judges the full step
      return sim
    end
    copyto!(x, sim.buffers.start)                                  # the rejected step undone
    Δt = reject_step!(controller, Δt)
    (attempts += 1) < 10^4 || error("no step accepted in 10^4 attempts at t = $t; the tolerances are unreasonable")
  end
end

# Commit an accepted parcel step: land on a crossing if there is one, advance the state and the
# clock, close the iteration with the deposit, and refuse to report a step that produced a
# non-finite state — after the deposit, so the cache is current at the last finite instant.
function _commit!(sim, squared_radii, t, Δt)
  x, generator, cache = sim.state, sim.generator, sim.cache
  taken = Δt
  if crosses(sim.buffers.start, squared_radii)
    taken = land_on_crossing(generator.model.integration_scheme, x, generator, sim.buffers, cache, Δt, squared_radii)
  end
  sim.clock.time = t + taken
  sim.clock.step += 1
  advance_epoch!(cache)
  deposit!(cache, x, generator)                                    # the closing deposit
  check_deposits(cache)
  isfinite(x.r_w) && isfinite(x.r_i) && isfinite(x.s_w) ||
    error("the parcel state is not finite after the step to t = $(sim.clock.time) (r_w = $(x.r_w), r_i = $(x.r_i), s_w = $(x.s_w))")
  return sim
end

function advance!(sim::Simulation{<:LangevinGenerator}; dt = nothing, t_stop = Inf)
  fixed = sim.step_policy.dt
  Δt = dt === nothing ? fixed : Float64(dt)
  Δt = min(Δt, Float64(t_stop) - sim.clock.time)
  isfinite(Δt) && Δt > 0 || throw(ArgumentError("the timestep must be positive and finite, got $Δt"))
  step!(sim.generator.model.integration_scheme, sim.state, sim.generator, sim.buffers, sim.cache, sim.clock.time, Δt; rng = sim.rng)
  sim.clock.step += 1
  # A fixed-step run's clock is `step · dt` — one rounding — rather than an accumulation of `dt`s,
  # so a stored instant reads as the multiple it is; a clipped or hand-given step accumulates.
  sim.clock.time = (dt === nothing && Δt == fixed) ? sim.clock.step * fixed : sim.clock.time + Δt
  deposit!(sim.cache, sim.state, sim.generator)                      # the closing deposit
  check_deposits(sim.cache)
  x = sim.state
  _finite(x.droplets) && _finite(x.ice) && _finite(x.tracers) ||
    error("the ensemble is not finite after the step to t = $(sim.clock.time)")
  return sim
end


"""
    run!(callback, sim; dt = nothing, t_stop = Inf)
    run!(sim; kwargs...) do sim … end

Advance `sim` until the callback stops it. Once at the initial instant, before any step is taken,
and again after every step, the run is handed to the `callback` as `callback(sim)`: it reads the
state and the observables, records whatever it wants, and returns `true` for the run to continue or
`false` for it to stop (any other return throws an `ArgumentError`). Only then is the next
[`advance!`](@ref) taken, with the keywords forwarded. A run of ``n`` steps therefore makes
``n + 1`` calls, the last of them after the final step.

The two signatures are one call. A `do` block written after `run!` **is** the `callback`, handed
over as the first argument: the name after `do` is its own argument, and the value the run reads is
the one its last line returns. Writing that `return` out costs nothing and says which function it
belongs to: it leaves the block and hands the value to `run!`, never the function the block was
written inside.

The arguments are:
- `callback` — called as `callback(sim)` once at the initial instant and after every step, returning `true` to continue.
- `sim` — the [`Simulation`](@ref).
- `dt`, `t_stop` — forwarded to every [`advance!`](@ref); the run lands exactly on `t_stop` and stops there.

A run stops when the callback says so, not on a preset schedule: a time budget compares
[`current_time`](@ref) against a target — or is passed as `t_stop`, in which case the run lands on
that time exactly and stops there whatever the callback would say next, so a budget combines with
any other criterion; a step budget compares [`current_step`](@ref); glaciation is tested by
[`GlaciationCriterion`](@ref).

# Examples
With `conditions` and `cloud` as in [`simulate`](@ref):
```julia
sim = Simulation(ParcelModel(); conditions, cloud...)
glaciated = GlaciationCriterion(; ice_fraction = 1)
run!(sim) do sim; !glaciated(sim) end             # to glaciation

model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
sim = Simulation(model; conditions, cloud...)
radii = Float64[]

run!(sim) do sim
  push!(radii, mean_cubed_radius(sim.cache, :droplets)^(1/3))
  return current_step(sim) < 1000                 # its value: a 1000-step budget
end
```

The second run records ``\\langle r_\\text{w}^3 \\rangle^{1/3}`` [m], the cube root of the droplets'
mean cubed radius, at every instant, and stops itself after 1000 steps — 50 s at `dt = 0.05`.

Returns `sim`.
"""
function run!(callback, sim::Simulation; kwargs...)
  while true
    keep = callback(sim)
    keep isa Bool ||
      throw(ArgumentError("the callback passed to `run!` must return a Bool — true to continue the run, " *
                          "false to stop it; it returned a $(typeof(keep))"))
    keep || break
    current_time(sim) < get(kwargs, :t_stop, Inf) || break        # landed on the budget: the run is over
    advance!(sim; kwargs...)
  end
  return sim
end


"""
    GlaciationCriterion(; ice_fraction)

The test of **glaciation**: `glaciated = GlaciationCriterion(; ice_fraction = 1)` builds it, and
`glaciated(sim)` returns `true` once the cloud of the run `sim` is glaciated — when no liquid water
is left, or when the ice holds at least the fraction `ice_fraction` of the condensed water,

```math
\\frac{\\mathrm{IWC}}{\\mathrm{LWC} + \\mathrm{IWC}} \\ge \\texttt{ice\\_fraction},
```

with ``\\mathrm{LWC}``, ``\\mathrm{IWC}`` [kg/m³] the liquid and ice water contents. A run to
glaciation is `run!(sim) do sim; !glaciated(sim) end`. The liquid water running out with ice
present is glaciation; with the ice gone first, or no ice at all, it is the complete evaporation of
the cloud, at which the test returns `true` as well, so a run under it always ends.

On the parcel model `ice_fraction = 1` stops the run at the instant the mean droplet evaporates
completely, which the step locates. On the stochastic models and the DNS the last of the sampled
droplets is an extreme of the sample, and the instant it evaporates moves with the sample size,
while the ice fraction converges; there a threshold below 1, such as `0.99`, is the one that
converges.

The test is refused on a run without droplets, where it would hold from the start.

# Examples
With `conditions` and `cloud` as in [`simulate`](@ref):
```julia
sim = Simulation(ParcelModel(); conditions, cloud...)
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
under `traversal_mode = :manual`. The argument `n` is the period in steps, a positive integer; the
returned function `fires(sim)` is `true` when [`current_step(sim)`](@ref current_step) is a
multiple of `n`, including at step `0`, the starting state. For a cadence in simulated time use
[`every_time`](@ref).

# Examples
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
starting state first, so the instants it fires at lie within one step past the multiples, never
before them. A step that passes two multiples fires once, and the next firing is at the next
multiple ahead. The test keeps its own record of the next multiple, so it serves one run: make a
fresh one per run. For a cadence in steps use [`every_steps`](@ref).

# Examples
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
# multiple since the last firing?" needs a record the test keeps itself. `next` is the smallest
# multiple not yet fired on; after firing it jumps past the current time, so a step over several
# multiples fires once.
mutable struct EveryTime
  period::Float64
  next::Float64
end

function (fires::EveryTime)(sim::Simulation)
  t = current_time(sim)
  t >= fires.next || return false
  fires.next = (floor(t / fires.period) + 1) * fires.period
  return true
end


# The mixing ratios of liquid water and of ice on each model's own state; a run without droplets has
# no glaciation to reach.
function _condensed_water(sim::Simulation{<:ParcelGenerator})
  x, p = sim.state, sim.generator.conditions
  return liquid_water_mixing_ratio(x.n_w, x.r_w, p), ice_water_mixing_ratio(x.n_i, x.r_i, p)
end
function _condensed_water(sim::Simulation)
  x, p = sim.state, sim.generator.conditions
  x.droplets === nothing &&
    throw(ArgumentError("a run without droplets has no glaciation to reach: `GlaciationCriterion` would hold from the start"))
  q_w = liquid_water_mixing_ratio(x.droplets.n, x.droplets.r, p)
  return q_w, x.ice === nothing ? zero(q_w) : ice_water_mixing_ratio(x.ice.n, x.ice.r, p)
end


#####################################################
#     The records, and `simulate` as sugar          #
#####################################################

# The bracket [t_k, t_{k+1}] of a recorded time series containing `t`, and the interpolation weight.
function _bracket(ts, t)
  ts[1] ≤ t ≤ ts[end] ||
    throw(ArgumentError("t = $t lies outside the recorded interval [$(ts[1]), $(ts[end])]"))
  k = min(searchsortedlast(ts, t), length(ts) - 1)
  return k, (t - ts[k]) / (ts[k + 1] - ts[k])
end

"""
    ParcelRecord(sim)

Records a parcel run, and is its result afterwards. As the callback of [`run!`](@ref) it stores
every accepted instant — the time `t` [s], the mean supersaturations over water and over ice
`mean_s_w`, `mean_s_i`, the mean radii `r_w`, `r_i` [m] of the droplets and the ice, the water the
cloud holds in each phase as the liquid and ice water contents `LWC`, `IWC` [kg/m³] with the
`ice_fraction` they give, and the growth rates `dr²_w`, `dr²_i` [m²/s] of the squared radii — and
never stops the run itself (it always returns `true`; combine it with a stopping criterion, as
`simulate` does).

Afterwards read the series, or call the record at a time, `record(t)`, for
`(; mean_s_w, mean_s_i, r_w, r_i, LWC, IWC, ice_fraction)` there: the **squared** radii are interpolated by the cubic
Hermite polynomial through the two bracketing instants and the growth rates recorded at them, and
the supersaturations and water contents are reconstructed from the result. The interpolation is in ``r^2``, the
variable the scheme itself steps in, so for the uncorrected growth law at constant supersaturation —
where ``r^2`` is linear in ``t`` — it is exact rather than merely fourth-order accurate.

The arguments are:
- `sim` — the parcel [`Simulation`](@ref) to record; the record keeps its generator, from which
  it reconstructs the supersaturations.

# Fields
- `t` — the recorded instants [s] (`Float64`, the clock); every other series is in the model's element type.
- `mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `h`, `LWC`, `IWC`, `ice_fraction`, `dr²_w`, `dr²_i` — the
  series, one entry per recorded instant; `h` [m] is the height the parcel has risen.
- `generator` — the run's [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator).
- `n_w`, `n_i` — the number concentrations [m⁻³] of the droplets and of the ice, the run's.

# Examples
With `conditions` and `cloud` as in [`simulate`](@ref):
```julia
sim = Simulation(ParcelModel(); conditions, cloud...)
record = ParcelRecord(sim)

glaciated = GlaciationCriterion(; ice_fraction = 1)

run!(sim) do sim
  record(sim)
  return !glaciated(sim)
end

record.t[end]                                     # the glaciation time [s]
record(record.t[end] / 2).r_w                     # the mean droplet radius halfway [m]
```
"""
struct ParcelRecord{T, G}
  generator    :: G
  n_w          :: T
  n_i          :: T
  t            :: Vector{Float64}
  mean_s_w     :: Vector{T}
  mean_s_i     :: Vector{T}
  r_w          :: Vector{T}
  r_i          :: Vector{T}
  h            :: Vector{T}
  LWC          :: Vector{T}
  IWC          :: Vector{T}
  ice_fraction :: Vector{T}
  dr²_w        :: Vector{T}
  dr²_i        :: Vector{T}
end

function ParcelRecord(sim::Simulation{<:ParcelGenerator})
  T = typeof(sim.state.r_w)
  return ParcelRecord(sim.generator, sim.state.n_w, sim.state.n_i, Float64[], T[], T[], T[], T[], T[], T[], T[], T[], T[], T[])
end

# The water a state holds, from the mixing ratios of its two condensed phases: the liquid and ice
# water contents [kg/m³] and the share of the condensate that is ice.
_water(q_w, q_i, p) = (LWC = water_content(q_w, p.ρ_0), IWC = water_content(q_i, p.ρ_0), ice_fraction = ice_fraction(q_w, q_i))

# A plain callable, not a closure over loop locals — the loop is `run!`'s, and a boxed capture
# once cost the parcel 12× (decision 18).
function (record::ParcelRecord)(sim::Simulation{<:ParcelGenerator})
  rates = growth_rates(sim.cache)
  p, x = sim.generator.conditions, sim.state
  water = _water(liquid_water_mixing_ratio(x.n_w, x.r_w, p), ice_water_mixing_ratio(x.n_i, x.r_i, p), p)
  push!(record.t, current_time(sim))
  push!(record.mean_s_w, mean_s_w(sim.cache)); push!(record.mean_s_i, mean_s_i(sim.cache))
  push!(record.r_w, x.r_w); push!(record.r_i, x.r_i); push!(record.h, x.h)
  push!(record.LWC, water.LWC); push!(record.IWC, water.IWC); push!(record.ice_fraction, water.ice_fraction)
  push!(record.dr²_w, rates.droplets); push!(record.dr²_i, rates.ice)
  return true
end

function (record::ParcelRecord{T})(t::Real) where {T}
  k, θ = _bracket(record.t, t)
  ts = record.t
  h = T(ts[k + 1] - ts[k])                                       # the interpolant in the run's element type
  θ = T(θ)
  h00 = (1 + 2θ) * (1 - θ)^2; h10 = θ * (1 - θ)^2; h01 = θ^2 * (3 - 2θ); h11 = θ^2 * (θ - 1)
  # Hermite in r², the variable the scheme steps in: nodes r², derivatives the recorded d(r²)/dt.
  hermite(r, d) = h00 * r[k]^2 + h10 * h * d[k] + h01 * r[k + 1]^2 + h11 * h * d[k + 1]
  root(y) = y > 0 ? sqrt(y) : zero(y)
  # The height is linear in time (dh/dt = u_vert), so its interpolant is exact.
  height = (1 - θ) * record.h[k] + θ * record.h[k + 1]
  state = ParcelState(zero(T), root(hermite(record.r_w, record.dr²_w)), root(hermite(record.r_i, record.dr²_i)), height,
                      record.n_w, record.n_i, zero(T))
  p = record.generator.conditions
  s_w = mean_water_supersaturation(record.generator, state)
  # From the interpolated radii, as the supersaturation is, rather than from the stored series: the
  # water contents follow the cubes of radii the interpolant carries in their squares.
  water = _water(liquid_water_mixing_ratio(state.n_w, state.r_w, p), ice_water_mixing_ratio(state.n_i, state.r_i, p), p)
  return (mean_s_w = s_w, mean_s_i = mean_ice_supersaturation(s_w, p.A_4), h = height, r_w = state.r_w, r_i = state.r_i,
          LWC = water.LWC, IWC = water.IWC, ice_fraction = water.ice_fraction)
end

# One line at the REPL, not the whole series: what was recorded, how much, and over which times.
function Base.show(io::IO, record::ParcelRecord)
  n = length(record.t)
  n == 0 && return print(io, "ParcelRecord: nothing recorded yet")
  print(io, "ParcelRecord: ", n, " instants from t = ", first(record.t), " to ", last(record.t), " s")
end


# The storage cadence of a Langevin recording: `dt_save` a multiple of `dt`, `t_stop` of `dt_save`.
function _cadence(t_stop, dt, dt_save)
  save_every = round(Int, dt_save / dt)
  save_every ≥ 1 && isapprox(save_every * dt, dt_save; rtol = 1e-8) ||
    throw(ArgumentError("`dt_save` must be a positive multiple of `dt`, got dt_save = $dt_save, dt = $dt"))
  n_saves = round(Int, t_stop / dt_save)
  n_saves ≥ 1 && isapprox(n_saves * dt_save, t_stop; rtol = 1e-8) ||
    throw(ArgumentError("`t_stop` must be a positive multiple of `dt_save`, got t_stop = $t_stop, dt_save = $dt_save"))
  return save_every, n_saves
end

"""
    LangevinRecord(sim; t_stop, dt_save = dt)

Records a Langevin run, and is its result afterwards. As the callback of [`run!`](@ref) it stores a
snapshot of the run every `dt_save` [s] — which must be a multiple of the model's `dt`, by
default equal to it, as `t_stop`
[s] must be of `dt_save` — the initial instant included, and stops the run at `t_stop`. A snapshot
holds the time `t` [s], the mean supersaturations `mean_s_w`, `mean_s_i`, the liquid and ice water
contents `LWC`, `IWC` [kg/m³] of the sampled populations with the `ice_fraction` they give, and one
column each of the radii `r_w`, `r_i` [m] and of the supersaturation fluctuations carried by the
droplets and the ice, `fluct_s_w_w`, `fluct_s_w_i`, and by the tracers, `fluct_s_w` (`nothing` for
the stationary model, which has no tracers). It stops the run itself: having taken the snapshot at `t_stop` it
returns `false`, and returns `true` at every earlier instant. Compose it with a criterion of your
own by returning the conjunction of the two, since [`run!`](@ref) requires a `Bool`.

Afterwards read the series, or call the record at a time, `record(t)`, for the state **linearly
interpolated** between the two snapshots bracketing `t` (the run keeps nothing between them), as
`(; mean_s_w, mean_s_i, r_w, r_i, LWC, IWC, ice_fraction, fluct_s_w_w, fluct_s_w_i, fluct_s_w)`,
the mean supersaturations and the water contents reconstructed from the interpolated radii.

The arguments are:
- `sim` — the Langevin [`Simulation`](@ref) to record; the record is sized to the sampled ensemble and
  keeps its generator, from which it reconstructs the supersaturations.
- `t_stop`, `dt_save` — the recording's length and cadence [s].

# Fields
- `t` — the snapshots' instants [s] (`Float64`, the clock); everything else is in the model's element type.
- `mean_s_w`, `mean_s_i`, `h`, `LWC`, `IWC`, `ice_fraction` — one entry per snapshot; `h` [m] is
  the height the parcel has risen.
- `r_w`, `r_i`, `fluct_s_w_w`, `fluct_s_w_i`, `fluct_s_w` — the ensemble, one column per snapshot:
  `r_w` and `fluct_s_w_w` are ``N_\\text{w} \\times N_t`` matrices, `r_i` and `fluct_s_w_i` are
  ``N_\\text{i} \\times N_t``, and `fluct_s_w` is ``N \\times N_t``, with ``N_t`` the number of
  snapshots, `t_stop / dt_save + 1`. A phase the run does not have has no rows.
- `generator` — the run's [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator).
- `n_w`, `n_i` — the number concentrations [m⁻³] of the droplets and of the ice, the run's; zero
  for a phase the run does not have.

# Examples
With `conditions` and `cloud` as in [`simulate`](@ref):
```julia
model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
sim = Simulation(model; conditions, cloud...)
record = LangevinRecord(sim; t_stop = 100.0, dt_save = 10.0)
run!(record, sim)

record.r_w[:, end]                                # every droplet's radius at 100 s
record(45.0).mean_s_w                             # the mean supersaturation there
```
"""
struct LangevinRecord{T, G, S}
  generator    :: G
  n_w          :: T
  n_i          :: T
  save_every   :: Int
  n_steps      :: Int
  t            :: Vector{Float64}
  mean_s_w     :: Vector{T}
  mean_s_i     :: Vector{T}
  h            :: Vector{T}
  LWC          :: Vector{T}
  IWC          :: Vector{T}
  ice_fraction :: Vector{T}
  r_w          :: Matrix{T}
  r_i          :: Matrix{T}
  fluct_s_w_w  :: Matrix{T}
  fluct_s_w_i  :: Matrix{T}
  fluct_s_w    :: S              # the tracers' columns, or `nothing` on the stationary rung
end

function LangevinRecord(sim::Simulation{<:LangevinGenerator}; t_stop, dt_save = sim.step_policy.dt)
  save_every, n_saves = _cadence(t_stop, sim.step_policy.dt, dt_save)
  x = sim.state
  T = typeof(x.mean_s_w)
  N_t = n_saves + 1
  # An absent phase is recorded as no particles at a concentration of zero.
  columns(v) = Matrix{T}(undef, length(v), N_t)
  columns(::Nothing) = Matrix{T}(undef, 0, N_t)
  radii(phase) = phase === nothing ? nothing : phase.r
  fluctuations(phase) = phase === nothing ? nothing : phase.fluct_s_w
  concentration(phase) = phase === nothing ? zero(T) : phase.n
  tracers = x.tracers === nothing ? nothing : columns(x.tracers.fluct_s_w)
  return LangevinRecord(sim.generator, concentration(x.droplets), concentration(x.ice), save_every, save_every * n_saves,
                        zeros(N_t), zeros(T, N_t), zeros(T, N_t), zeros(T, N_t), zeros(T, N_t), zeros(T, N_t), zeros(T, N_t),
                        columns(radii(x.droplets)), columns(radii(x.ice)), columns(fluctuations(x.droplets)),
                        columns(fluctuations(x.ice)), tracers)
end

# A snapshot at every `save_every`-th iteration into column k ÷ save_every + 1 (the initial
# instant included), stopping after n_saves · save_every.
function (record::LangevinRecord)(sim::Simulation{<:LangevinGenerator})
  k = current_step(sim)
  if k % record.save_every == 0
    j = k ÷ record.save_every + 1
    x = sim.state
    record.t[j] = current_time(sim)                                 # the clock, not a nominal j·dt_save
    record.mean_s_w[j] = mean_s_w(sim.cache); record.mean_s_i[j] = mean_s_i(sim.cache)
    record.h[j] = x.h
    p = sim.generator.conditions
    none = zero(x.mean_s_w)
    water = _water(_liquid_water(x.droplets, p, none), _ice_water(x.ice, p, none), p)
    record.LWC[j] = water.LWC; record.IWC[j] = water.IWC; record.ice_fraction[j] = water.ice_fraction
    x.droplets === nothing || (record.r_w[:, j] .= x.droplets.r; record.fluct_s_w_w[:, j] .= x.droplets.fluct_s_w)
    x.ice === nothing      || (record.r_i[:, j] .= x.ice.r;      record.fluct_s_w_i[:, j] .= x.ice.fluct_s_w)
    record.fluct_s_w === nothing || (record.fluct_s_w[:, j] .= x.tracers.fluct_s_w)
  end
  return k < record.n_steps
end

function (record::LangevinRecord{T})(t::Real) where {T}
  k, θ = _bracket(record.t, t)
  θ = T(θ)                                                       # the interpolant in the run's element type
  lerp(A) = @views (1 - θ) .* A[:, k] .+ θ .* A[:, k + 1]
  r_w, r_i = lerp(record.r_w), lerp(record.r_i)
  fluct_s_w_w, fluct_s_w_i = lerp(record.fluct_s_w_w), lerp(record.fluct_s_w_i)
  fluct_s_w = record.fluct_s_w === nothing ? nothing : lerp(record.fluct_s_w)
  tracers = fluct_s_w === nothing ? nothing : PhaseSample(nothing, fluct_s_w, nothing)
  height = (1 - θ) * record.h[k] + θ * record.h[k + 1]          # linear in time: exact in a steady updraft
  # A phase recorded with no particles is absent.
  phase(r, fluct, n) = isempty(r) ? nothing : PhaseSample(r, fluct, n)
  state = LangevinState(phase(r_w, fluct_s_w_w, record.n_w), phase(r_i, fluct_s_w_i, record.n_i), tracers,
                               zero(T), height, zero(T))
  p = record.generator.conditions
  s_w = mean_water_supersaturation(record.generator, state)
  water = _water(_liquid_water(state.droplets, p, zero(T)), _ice_water(state.ice, p, zero(T)), p)
  return (mean_s_w = s_w, mean_s_i = mean_ice_supersaturation(s_w, p.A_4), h = height, r_w = r_w, r_i = r_i,
          LWC = water.LWC, IWC = water.IWC, ice_fraction = water.ice_fraction,
          fluct_s_w_w = fluct_s_w_w, fluct_s_w_i = fluct_s_w_i, fluct_s_w = fluct_s_w)
end

function Base.show(io::IO, record::LangevinRecord)
  print(io, "LangevinRecord: ", size(record.r_w, 1), " droplets, ", size(record.r_i, 1), " ice particles",
        record.fluct_s_w === nothing ? "" : ", $(size(record.fluct_s_w, 1)) tracers",
        "; ", size(record.r_w, 2), " snapshots to t = ", last(record.t), " s")
end


"""
    simulate(model; conditions, kwargs...)

Simulate the cloud the descriptions give, under `conditions`, at the level of description given by
`model`, and return the run's recorded solution. Every model adds its own method; each is a
shorthand for building a [`Simulation`](@ref) for that model and driving it with [`run!`](@ref),
recording as it goes. The keyword arguments are the run's: the descriptions and the random stream,
which go to [`Simulation`](@ref), and how long and how densely to record.
"""
function simulate end

"""
    simulate(model::ParcelModel; conditions,
             stop = GlaciationCriterion(; ice_fraction = 1), t_stop = Inf, kwargs...)
    simulate(model::StationaryLangevin; conditions, t_stop, dt_save = model.dt,
             kwargs...)
    simulate(model::NonstationaryLangevin; conditions, t_stop,
             dt_save = model.dt, kwargs...)

Simulate the cloud with the given model and return what was recorded: the shorthand for assembling
a [`Simulation`](@ref), driving it with [`run!`](@ref), and handing back the record. For the
parcel model that is a [`ParcelRecord`](@ref), holding every accepted step; the run stops at the
criterion `stop` (any function of the run returning `true` to stop it; `nothing` for none) and lands on `t_stop` [s] if it
gets there. For a Langevin model it is a [`LangevinRecord`](@ref), holding a snapshot every
`dt_save` [s], and the run ends at `t_stop`. The result is exactly what a loop you write yourself
produces.

The arguments are:
- `model`, `conditions` — the model, with its numerical settings, and the conditions.
- `stop`, `t_stop` — the parcel's stopping criterion and time budget.
- `t_stop`, `dt_save` — a Langevin run's length and storage cadence [s]. The cadence must divide
  the run exactly: `dt_save` must be a whole multiple of the model's `dt`, and `t_stop` a whole
  multiple of `dt_save`, or the call throws an `ArgumentError`.
- `kwargs` — forwarded to [`Simulation`](@ref): the descriptions `air`, `droplets`, `ice`, or a
  `state`; and `rng` on a Langevin model.

# Examples
A mixed-phase cloud at 700 hPa and −15 °C, saturated over water:
```julia
conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

cloud = (air      = GasPhase(s_w = 0.0),                  # initial value; no updraft
         droplets = CondensedPhase(n = 20e6,  r = 5e-6,   # 20 cm⁻³ of 5 μm
                                   number_of_particles = 1000),
         ice      = CondensedPhase(n = 0.1e6, r = 1e-6,   # 0.1 cm⁻³ of 1 μm
                                   number_of_particles = 1000))

parcel_record = simulate(ParcelModel(); conditions, cloud...)
parcel_record.t[end]                              # the glaciation time [s]

model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
langevin_record = simulate(model; conditions, cloud...,
                           t_stop = 100.0, dt_save = 10.0)
langevin_record(45.0).mean_s_w                    # the mean supersaturation there
```

The parcel model reads one radius and the concentration of each phase; `number_of_particles` is
a Langevin model's sample size, which the parcel model, holding no sample, does not read.
"""
function simulate(model::ParcelModel; conditions::Conditions, stop = GlaciationCriterion(; ice_fraction = 1), t_stop = Inf,
                  kwargs...)
  sim = Simulation(model; conditions, kwargs...)
  return _record!(ParcelRecord(sim), stop === nothing ? Returns(false) : stop, sim, t_stop)
end

function simulate(model::LangevinModel; conditions::Conditions, t_stop, dt_save = model.dt, kwargs...)
  sim = Simulation(model; conditions, kwargs...)
  record = LangevinRecord(sim; t_stop, dt_save)
  run!(record, sim)
  return record
end

# A function barrier: the criterion's type is settled here, so the loop's callback is concrete.
function _record!(record, criterion, sim, t_stop)
  run!(sim; t_stop) do s
    record(s)
    !criterion(s)
  end
  return record
end

# The DNS's run layer — its initial state, Simulation, advance!, record and simulate — in this
# module, beside the 0-D models', since the Simulation container and the loop are one.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
# The DNS's run layer, included inside `SimulationRun`: the initial state built from the descriptions,
# the `Simulation` method that assembles the run on a `FixedDomain`, `advance!` under the advective CFL
# step, the record, `simulate`, and the bridge back to the Langevin models — the fluctuation
# statistics measured from a record.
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
    predicted_stationary_state(domain; velocity_forcing, viscosity,
                               kinetic_energy = nothing, dissipation = nothing)

The stationary state a forced flow on `domain` is predicted to settle in at the kinematic
viscosity `viscosity` [m²/s]: the kinetic energy ``k`` [m²/s²], the dissipation rate
``\\varepsilon`` [m²/s³], the energy ``k_{\\mathrm{band}}`` held in the forced band, and the two
Reynolds numbers. It is what a direct numerical simulation sets its velocity up for, given one of
``k`` and ``\\varepsilon`` (or the forcing's own target): the other is predicted. The prediction
goes through the kinetic energy in box units — lengths in the box side ``L``, velocities in
``(\\varepsilon L)^{1/3}`` — ``k = \\tilde{k} (\\varepsilon L)^{2/3}``
([`kinetic_energy_in_box_units`](@ref GBGCloudPhysics.Forcing.kinetic_energy_in_box_units)), and
the band's share of it ([`band_energy_fraction`](@ref GBGCloudPhysics.Forcing.band_energy_fraction)),
both at the box Reynolds number ``\\mathrm{Re}_{\\mathrm{box}} = \\varepsilon^{1/3}L^{4/3}/\\nu``;
given ``k``, ``\\varepsilon`` is solved for by bisection in ``\\log\\varepsilon``.

Returns a named tuple `(; kinetic_energy, dissipation, band_kinetic_energy, viscosity,
reynolds_box, reynolds_taylor, kinetic_energy_in_box_units, κ_max_η)` in `Float64`. It throws an
`ArgumentError` for a forcing it does not cover, a state given twice or not at all, and a ``k`` no
``\\varepsilon`` within a factor ``10^6`` of ``k^{3/2}/L`` gives.

!!! warning "A prediction, not a measurement"
    The values rest on a model of ``\\tilde{k}`` and ``k_{\\mathrm{band}}/k`` that does not yet
    depend on the Reynolds number. A forcing that holds ``\\varepsilon`` or ``k`` exactly meets
    that member in the stationary mean; the rest is as good as the model.
"""
function predicted_stationary_state(domain::FixedDomain; velocity_forcing, viscosity::Real, kinetic_energy = nothing,
                                    dissipation = nothing)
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
    prediction = predicted_stationary_state(model.domain; velocity_forcing, viscosity = ν, kinetic_energy = model.k,
                                            dissipation = model.ε)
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
  stated = _stated_state(forcing)
  return stated === nothing ? nothing : Float64(stated.kinetic_energy)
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
  throw(ArgumentError("the given state carries a $(nameof(typeof(carried))) for the $name, which does not fit the " *
                      "$(nameof(typeof(forcing))) of the model: give the state without it to start the forcing afresh"))
end

# The supersaturation's fluctuation, from the air's description: the field given, its mean zero;
# else seeded at the level the forcing holds, under a forcing; else uniform air, a zero field.
function _supersaturation_field(model::DNS, air::GasPhase, forcing, domain, rng)
  T = _real_type(domain)
  φ̂ = new_scalar_field_spectral(domain)
  if air.fluct_s_w !== nothing
    air.fluct_s_w isa ScalarFieldPhysical && air.fluct_s_w.grid == domain.grid ||
      throw(ArgumentError("on a direct numerical simulation the air's `fluct_s_w` is a `ScalarFieldPhysical` on the model's grid"))
    to_spectral!(φ̂, air.fluct_s_w, domain.transform_plans)
    mean_mode = field_data(φ̂)[1:1, 1:1, 1:1]
    scale = maximum(abs, field_data(φ̂))
    abs(Array(mean_mode)[1]) ≤ 64 * eps(T) * scale ||
      throw(ArgumentError("the air's `fluct_s_w` has a mean, $(real(Array(mean_mode)[1])): the mean is the air's `s_w`, and " *
                          "`fluct_s_w` the fluctuation about it; give the field less its mean"))
    view(field_data(φ̂), 1:1, 1:1, 1:1) .= zero(eltype(field_data(φ̂)))
  elseif !_unforced(forcing)
    level = _variance_level(model, model.supersaturation_forcing)
    level === nothing &&
      throw(ArgumentError("the supersaturation's forcing states no variance to seed the field at: give the model's `var_s_w`, " *
                          "or the field itself as the air's `fluct_s_w`"))
    random_scalar_spectral!(φ̂, domain, level; rng)
  end
  return φ̂
end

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
  end
  carries = air !== nothing || (state !== nothing && state.scalar_spectral !== nothing)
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
    φ̂ = _supersaturation_field(model, air, supersaturation_forcing, domain, rng)
    mean_s_w, h, u_vert = T(air.s_w), T(air.h), T(air.u_vert)
  elseif carries
    φ̂ = state.scalar_spectral
    _check_reality(φ̂, "supersaturation")
    mean_mode = Array(field_data(φ̂)[1:1, 1:1, 1:1])[1]
    abs(mean_mode) ≤ 64 * eps(T) * maximum(abs, field_data(φ̂)) ||
      throw(ArgumentError("the given state's supersaturation field has a mean, $(real(mean_mode)): the field is the fluctuation, " *
                          "its mean the state's `mean_s_w`"))
    mean_s_w, h, u_vert = state.mean_s_w, state.h, state.u_vert
  else
    φ̂, mean_s_w, h, u_vert = nothing, nothing, nothing, nothing
  end
  # The particles: each set from its description, drawn in this order from the run's stream, or the state's.
  given(name) = state === nothing ? nothing : getproperty(state, name)
  w = _particles(domain, droplets, given(:droplets), model.unwrapped, rng)
  i = _particles(domain, ice, given(:ice), model.unwrapped, rng)
  tr = _particles(domain, tracers, given(:tracers), model.unwrapped, rng)
  velocity_forcing_state = _forcing_state(velocity_forcing, state === nothing ? nothing : state.velocity_forcing_state, û, domain,
                                          "velocity forcing")
  supersaturation_forcing_state = φ̂ === nothing ? nothing :
    _forcing_state(supersaturation_forcing, (state === nothing || air !== nothing) ? nothing : state.scalar_forcing_state, φ̂,
                   domain, "supersaturation forcing")
  state = DNSState(û, φ̂, velocity_forcing_state, supersaturation_forcing_state, w, i, tr, mean_s_w, h, u_vert)

  s_w_inv = carries ? supersaturation_invariant(mean_s_w, _liquid(w, conditions, T), _ice(i, conditions, T), h, conditions) : nothing
  flow = FlowConditions(; viscosity = conditions.ν, diffusivity = conditions.ϰ, velocity_forcing,
                        scalar_forcing = supersaturation_forcing)
  resolved = ResolvedGenerator(domain, flow; scalar = carries)
  generator = DNSGenerator(domain, resolved, conditions, model, s_w_inv, w, i)
  carries && (state.mean_s_w = mean_water_supersaturation(generator, state))   # the closed form, to the last bit
  cache = ObservablesCache(domain; scalar = carries, droplets = w, ice = i, tracers = tr,
                           particle_integration_scheme = all(isnothing, (w, i, tr)) ? nothing : model.particle_integration_scheme)
  traversal(::Nothing) = nothing
  traversal(particles::PhaseParticles) = model.traversal_mode === :none ? nothing :
    ParticleTraversal(domain, particles; automatic = model.traversal_mode === :automatic)
  buffers = allocate_buffers(model.field_integration_scheme, state, cache, domain; droplet_traversal = traversal(w),
                             ice_traversal = traversal(i), tracer_traversal = traversal(tr))
  deposit!(cache, state, generator, buffers, 0.0)                      # the seeding deposit
  return Simulation(generator, state, cache, buffers, Clock(0.0, 0), CFLStep(model.cfl, model.max_dt), rng, domain)
end

# The advective-CFL step Δt = C·Δ/max|u|, bounded by the longest mode's diffusive-decay time and the
# model's ceiling (HT's rule), and by one term more: Δt times the phase relaxation rate of the mean
# supersaturation at most z_k, the length of AB(k)'s stability interval on the negative real axis
# (the mean relaxes on the samples the particles' trails extrapolate). Global numbers, never a single
# particle's: in still air this term sets the step, with a flow it is never the smallest. The
# shortened first steps, when the model asks for them, come last.
function cfl_timestep(sim::Simulation{<:DNSGenerator})
  domain, policy = sim.domain, sim.step_policy
  Δ = Float64(domain.grid.grid_spacing[1])
  speed = max_speed(sim.cache)
  isfinite(speed) || error("non-finite velocity at step $(sim.clock.step): the run appears to have blown up")
  advective = speed > 0 ? policy.cfl * Δ / speed : Inf
  conditions = sim.generator.conditions
  κ_min = 2π / Float64(domain.grid.domain_size[1])
  diffusivity = sim.state.scalar_spectral === nothing ? Float64(conditions.ν) : max(Float64(conditions.ν), Float64(conditions.ϰ))
  resolution = 1 / (diffusivity * κ_min^2)
  phase = sim.state.scalar_spectral === nothing ? Inf :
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
# h³); q = min(k, p, m + 2), the coupled order, with p the field scheme's order and m the interpolant's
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
# the coupled order at m + 2 (Nordam & Duran 2020; the derivation's §4).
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

function advance!(sim::Simulation{<:DNSGenerator}; dt = nothing, t_stop = Inf)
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
  Δt = min(Δt, Float64(t_stop) - sim.clock.time)
  isfinite(Δt) && Δt > 0 || throw(ArgumentError("the timestep must be positive and finite, got $Δt" *
                                                (dt === nothing ? " (the run stands at t_stop = $t_stop, or the adaptive step degenerated)" : "")))
  state, domain, model = sim.state, sim.domain, sim.generator.model
  _current_samples(sim.cache, state)                                # the checked reads: the newest samples are current
  step!(model.field_integration_scheme, state, sim.generator, sim.buffers, sim.cache, Δt)
  deposit!(sim.cache, state, domain, sim.buffers.field)             # the fields' closing deposit
  traversals = sim.buffers.traversals
  traversal_keywords = (droplet_traversal = traversals.droplets, ice_traversal = traversals.ice,
                        tracer_traversal = traversals.tracers)
  if _carries_particles(state)
    advect!(model.particle_integration_scheme, state, sim.generator, domain, sim.cache, Δt; traversal_keywords...)
    # The orders follow the particles to their new positions, so the deposit there and the next
    # step share one order, a function of the state alone: a run continued from this state visits
    # the particles in the same order.
    _rebuild!(traversals.droplets, domain, state.droplets)
    _rebuild!(traversals.ice, domain, state.ice)
    _rebuild!(traversals.tracers, domain, state.tracers)
    deposit!(sim.cache, state, sim.generator, sim.clock.time + Δt; traversal_keywords...)
  end
  check_field_deposits(sim.cache)
  isfinite(max_speed(sim.cache)) || error("non-finite velocity at step $(sim.clock.step + 1): the run appears to have blown up")
  state.scalar_spectral === nothing || (isfinite(state.mean_s_w) && isfinite(scalar_variance(state.scalar_spectral))) ||
    error("non-finite supersaturation at step $(sim.clock.step + 1): the run appears to have blown up")
  (_finite_radii(state.droplets) && _finite_radii(state.ice)) || error("non-finite radius at step $(sim.clock.step + 1)")
  sim.clock.time += Δt
  sim.clock.step += 1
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
# The record.

"""
    DNSRecord(sim; t_stop, dt_save, particles = false)

Records a DNS run, and is its result afterwards. As the callback of [`run!`](@ref) it stores a
snapshot at the first instant at or past every multiple of `dt_save` [s] — the step is adaptive,
so the instants are not exact multiples; the run lands exactly on `t_stop`, where the record
stops it. A snapshot holds the time `t`, the mean supersaturations over water and ice `mean_s_w`,
`mean_s_i` (the box's means), the height `h` [m] the box has risen, the mean cubed radii `mean_r_w_cubed`, `mean_r_i_cubed` [m³] of
the droplets and of the ice with the liquid and ice water contents `LWC`, `IWC` [kg/m³] and the
`ice_fraction` they give, the turbulent kinetic energy `kinetic_energy` [m²/s²] and dissipation
rate `dissipation` [m²/s³], the variance `s_w_variance` of the supersaturation field, and one
column of `s_w_tracers`, the supersaturation each empty tracer sees; with `particles = true` also
a column each of the radii `r_w`, `r_i` [m] and of the supersaturations `s_w_w`, `s_w_i` at the
droplets and the ice.

Afterwards read the series, or call the record at a time, `record(t)`, for the series linearly
interpolated between the two snapshots bracketing `t`.

The arguments are:
- `sim` — the DNS [`Simulation`](@ref) to record.
- `t_stop`, `dt_save` — the recording's length and cadence [s].
- `particles` — whether to store every droplet's and ice particle's radius and supersaturation at each snapshot.

# Fields
- `t` — the snapshots' instants [s]; every other series is in the model's element type.
- `mean_s_w`, `mean_s_i`, `h`, `mean_r_w_cubed`, `mean_r_i_cubed`, `LWC`, `IWC`, `ice_fraction`,
  `kinetic_energy`, `dissipation`, `s_w_variance` — one entry per snapshot.
- `s_w_tracers`, `r_w`, `r_i`, `s_w_w`, `s_w_i` — one vector per snapshot (the last four empty unless `particles = true`).
- `generator` — the run's [`DNSGenerator`](@ref GBGCloudPhysics.Generator.DNSGenerator).
"""
mutable struct DNSRecord{T, G}
  const generator      :: G
  const dt_save        :: Float64
  const t_stop         :: Float64
  const particles      :: Bool
  next                 :: Float64
  const t              :: Vector{Float64}
  const mean_s_w       :: Vector{T}
  const mean_s_i       :: Vector{T}
  const h              :: Vector{T}
  const mean_r_w_cubed :: Vector{T}
  const mean_r_i_cubed :: Vector{T}
  const LWC            :: Vector{T}
  const IWC            :: Vector{T}
  const ice_fraction   :: Vector{T}
  const kinetic_energy :: Vector{T}
  const dissipation    :: Vector{T}
  const s_w_variance   :: Vector{T}
  const s_w_tracers    :: Vector{Vector{T}}
  const r_w            :: Vector{Vector{T}}
  const r_i            :: Vector{Vector{T}}
  const s_w_w          :: Vector{Vector{T}}
  const s_w_i          :: Vector{Vector{T}}
end

function DNSRecord(sim::Simulation{<:DNSGenerator}; t_stop, dt_save, particles::Bool = false)
  sim.state.scalar_spectral === nothing &&
    throw(ArgumentError("the record is the cloud's, and this run carries the velocity alone: drive it with `run!` and a " *
                        "callback of your own"))
  isfinite(t_stop) && t_stop > 0 || throw(ArgumentError("`t_stop` must be a positive, finite time [s], got $t_stop"))
  isfinite(dt_save) && dt_save > 0 || throw(ArgumentError("`dt_save` must be a positive, finite time [s], got $dt_save"))
  T = _real_type(sim.domain)
  return DNSRecord(sim.generator, Float64(dt_save), Float64(t_stop), particles, 0.0, Float64[],
                   T[], T[], T[], T[], T[], T[], T[], T[], T[], T[], T[],
                   Vector{T}[], Vector{T}[], Vector{T}[], Vector{T}[], Vector{T}[])
end

# The supersaturation the particles of one set see at the recorded instant, gathered from the
# deposited field at their current positions (the generator's own values are those of the last
# stage, at the positions before the push); an empty vector for a set the run does not carry.
_gather_supersaturation(sim, ::Nothing, traversal, ::Type{T}) where {T} = T[]
function _gather_supersaturation(sim::Simulation{<:DNSGenerator}, particles::PhaseParticles, traversal, ::Type{T}) where {T}
  s = ScalarPointValues(similar(point_positions(particles.positions), T, npoints(particles.positions)))
  interpolate!(s, scalar_physical(sim.cache), particles.positions, sim.generator.interpolation_scheme;
               traversal = _traversal_order(traversal))
  return Vector{T}(point_values(s)) .+ sim.state.mean_s_w           # the mean plus the fluctuation there
end

_radii(::Nothing, ::Type{T}) where {T} = T[]
_radii(particles::PhaseParticles, ::Type{T}) where {T} = Vector{T}(particles.r)
_cubed_radius(::Nothing, ::Type{T}) where {T} = zero(T)
_cubed_radius(particles::PhaseParticles, ::Type{T}) where {T} = T(mean_cubed_radius(particles))
_liquid(::Nothing, p, ::Type{T}) where {T} = zero(T)
_liquid(particles::PhaseParticles, p, ::Type{T}) where {T} = T(liquid_water_mixing_ratio(particles.n, particles.r, p))
_ice(::Nothing, p, ::Type{T}) where {T} = zero(T)
_ice(particles::PhaseParticles, p, ::Type{T}) where {T} = T(ice_water_mixing_ratio(particles.n, particles.r, p))

function (record::DNSRecord{T})(sim::Simulation{<:DNSGenerator}) where {T}
  t = current_time(sim)
  if t ≥ record.next
    record.next = (floor(t / record.dt_save) + 1) * record.dt_save
    p = sim.generator.conditions
    state, traversals = sim.state, sim.buffers.traversals
    s_w = state.mean_s_w
    push!(record.t, t)
    push!(record.mean_s_w, s_w); push!(record.mean_s_i, mean_ice_supersaturation(s_w, p.A_4)); push!(record.h, state.h)
    push!(record.mean_r_w_cubed, _cubed_radius(state.droplets, T)); push!(record.mean_r_i_cubed, _cubed_radius(state.ice, T))
    water = _water(_liquid(state.droplets, p, T), _ice(state.ice, p, T), p)
    push!(record.LWC, water.LWC); push!(record.IWC, water.IWC); push!(record.ice_fraction, water.ice_fraction)
    push!(record.kinetic_energy, T(kinetic_energy(state.velocity_spectral)))
    push!(record.dissipation, T(dissipation(state.velocity_spectral, sim.generator.domain, p.ν)))
    push!(record.s_w_variance, T(scalar_variance(state.scalar_spectral)))   # the field is the fluctuation
    push!(record.s_w_tracers, _gather_supersaturation(sim, state.tracers, traversals.tracers, T))
    if record.particles
      push!(record.r_w, _radii(state.droplets, T)); push!(record.r_i, _radii(state.ice, T))
      push!(record.s_w_w, _gather_supersaturation(sim, state.droplets, traversals.droplets, T))
      push!(record.s_w_i, _gather_supersaturation(sim, state.ice, traversals.ice, T))
    end
  end
  return t < record.t_stop
end

function (record::DNSRecord{T})(t::Real) where {T}
  k, θ = _bracket(record.t, t)
  θ = T(θ)
  lerp(v) = (1 - θ) * v[k] + θ * v[k + 1]
  # The water contents are linear in the cubed radii, so interpolating them is interpolating those;
  # the ice fraction follows from the two.
  LWC, IWC = lerp(record.LWC), lerp(record.IWC)
  return (mean_s_w = lerp(record.mean_s_w), mean_s_i = lerp(record.mean_s_i), h = lerp(record.h),
          mean_r_w_cubed = lerp(record.mean_r_w_cubed), mean_r_i_cubed = lerp(record.mean_r_i_cubed),
          LWC = LWC, IWC = IWC, ice_fraction = ice_fraction(LWC, IWC),
          kinetic_energy = lerp(record.kinetic_energy), dissipation = lerp(record.dissipation),
          s_w_variance = lerp(record.s_w_variance))
end

function Base.show(io::IO, record::DNSRecord)
  n = length(record.t)
  n == 0 && return print(io, "DNSRecord: nothing recorded yet")
  print(io, "DNSRecord: ", n, " snapshots from t = ", first(record.t), " to ", last(record.t), " s")
end


"""
    simulate(model::DNS; conditions, t_stop, dt_save, particles = false, kwargs...)

The direct numerical simulation's form of [`simulate`](@ref): assemble the run, drive it to
`t_stop` [s] under a [`DNSRecord`](@ref) storing a snapshot every `dt_save` [s], and return the
record. Every other keyword is forwarded to [`Simulation`](@ref): the descriptions `air`,
`droplets`, `ice`, `tracers`, or a `state`, and `rng`.
"""
function simulate(model::DNS; conditions::Conditions, t_stop, dt_save, particles::Bool = false, kwargs...)
  sim = Simulation(model; conditions, kwargs...)
  record = DNSRecord(sim; t_stop, dt_save, particles)
  run!(record, sim; t_stop)
  return record
end

end # module SimulationRun
