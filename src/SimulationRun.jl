"""
    SimulationRun

Setting a run up and driving it in time. A [`Simulation`](@ref) holds everything the next step
needs — the model, its state, the right-hand sides, the observables at the current state, the
scheme with its workspace, the step-size control or the fixed step, the random stream, and the
clock — and [`advance!`](@ref) takes one step of it.

[`run!`](@ref) drives the loop: it calls the callback you give it once at the initial instant and
again after every step, and continues for as long as that callback returns `true`, so when a run
stops is decided from what it shows rather than by a preset option. [`GlaciationCriterion`](@ref) is
a ready-made callback that stops a run when the liquid is gone, and works with every model.

The records [`ParcelRecord`](@ref) and [`StochasticModelRecord`](@ref) are callbacks that write the
run's time series as it proceeds and afterwards **are** the result — readable as series, and
callable at a time for the interpolated state. [`simulate`](@ref) is the shorthand that assembles a
run, records it and returns the record.

- [`Simulation`](@ref) — assemble a run from a model and a `CloudSystem`, with defaults.
- [`advance!`](@ref), [`run!`](@ref) — one step; and the loop that observes and advances until the callback stops it.
- [`GlaciationCriterion`](@ref) — a ready-made callback that stops a run at glaciation.
- [`ParcelRecord`](@ref), [`StochasticModelRecord`](@ref) — record a run; [`simulate`](@ref) — the shorthand.
- [`current_time`](@ref), [`current_step`](@ref) — the clock.
"""
module SimulationRun

using Random: AbstractRNG, default_rng, randn
using Statistics: mean

using ..Systems: CloudSystem, initial_radii, supersaturation_fluctuations
using ..State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState
using ..Observables: mean_s_w, mean_s_i, mean_cubed_radius, liquid_water_content, ice_water_content, ice_fraction
using ..Generator: ParcelGenerator, LangevinGenerator, StationaryFluctuations, empty_closure, parcel_radius
using ..Cache: ParcelCache, StochasticModelCache, check_deposits, advance_epoch!, growth_rates
import ..Cache: state_modified!
import ..Generator: deposit!
using ..Propagator: AbstractIntegrator, ExponentialHeun, RosenbrockW34, allocate_buffers, step!, propose, crosses, land_on_crossing,
                    StepController, error_norm, initial_step, step_factor!, accept_step!, reject_step!, order, restart!
using ..ParcelModels: ParcelModel
using ..StochasticModels: StationaryLangevin, NonstationaryLangevin
import ..Systems: simulate

export Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, deposit!, state_modified!, initial_state,
       ParcelRecord, StochasticModelRecord, DNSRecord, simulate

const LangevinModel = Union{StationaryLangevin, NonstationaryLangevin}


mutable struct Clock
  time :: Float64
  step :: Int
end


"""
    Simulation(model, system; kwargs...)

A run of `model` on `system` (a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)), ready
to be advanced: it holds the state, the right-hand sides computed once from the scenario, the
observables at the current state, the scheme with its workspace, the step-size control or the fixed
step, the random stream, and the clock. The observables at the initial state are computed as the
simulation is built, so a callback called before the first step already finds them. `model` is a
`ParcelModel`, a `StationaryLangevin` or a `NonstationaryLangevin`; advance the result with
[`advance!`](@ref) or [`run!`](@ref).

The keyword `precision = Float64` is every model's: the floating-point type the run is carried out
in — every state, coefficient, observable and recorded series is in it (`Float32` for a single
precision run); only the clock stays `Float64`. The others follow the model:

- **Parcel** — `scheme = RosenbrockW34()`, `reltol = 1e-6`, `abstol = 1e-12` [m]: the integration
  scheme, and the relative and absolute tolerances its embedded error estimate is judged against.
  The initial state is the parcel means at the populations' initial radii.
- **Langevin** — `dt` (required, the fixed timestep [s]); `N_w`, `N_i`, the numbers of droplets
  and ice particles to sample when a population gives one radius for every particle (omitted when
  it gives the radii themselves, which fix the number); on the nonstationary model `N_tracers`
  (required, at least 2), the number of empty tracers sampling the air; `scheme = ExponentialHeun()`;
  `rng = Random.default_rng()` (the random stream both the initial ensemble and the noise are drawn
  from, so seeding it reproduces a run). The initial state is the ensemble sampled from the
  populations, with the supersaturation fluctuations drawn Gaussian with the
  ``\\sigma_{s_\\text{w}}`` of the air's turbulence; an air that states no turbulence is
  refused. The nonstationary model brings its own closure.

Read the state through `sim.state` and the observables through `sim.cache`, each with its accessor
— `mean_s_w(sim.cache)`, `growth_rates(sim.cache)`, `sim.state.droplets.r`, … — and the clock
through [`current_time`](@ref) / [`current_step`](@ref).

# Fields
- `model` — the model being run.
- `state` — the [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) (replaced by every
  accepted step, the struct being immutable) or the
  [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState) (advanced in place).
- `generator`, `cache`, `buffers`, `scheme` — the run's right-hand sides, the observables at the
  current state, the scheme's workspace arrays, and the scheme itself.
- `controller` — the [`StepController`](@ref GBGCloudPhysics.Propagator.StepController) of a parcel
  run, `nothing` on a Langevin run.
- `rng` — the random stream of a Langevin run, `nothing` on the parcel.
- `dt` — the next step [s]: the proposed step on the parcel, the fixed step on a Langevin run.
- `clock` — the elapsed time and the step count.
"""
mutable struct Simulation{M, S, G, C, B, I, K, R}
  const model      :: M
  state            :: S
  const generator  :: G
  const cache      :: C
  const buffers    :: B
  const scheme     :: I
  const controller :: K
  const rng        :: R
  dt               :: Float64
  const clock      :: Clock
end

"""
    initial_state(model, system; precision = Float64, N_w = nothing, N_i = nothing,
                  N_tracers = nothing, rng = Random.default_rng())

The state a run of `model` starts from, built from the initial data `system` gives: the populations'
radii, stated either as one radius for every particle or as the radii themselves, and the initial
supersaturation. The parcel model reduces each population to one radius — the radius given, or the
radius of the same water content, ``\\langle r^3 \\rangle^{1/3}``, when the radii are given one by
one. A Langevin model takes the radii as given, or samples `N_w` and `N_i` copies of the single
radius, and draws each particle's supersaturation fluctuation from `rng` with the
``\\sigma_{s_\\text{w}}`` of the air's turbulence
([`SupersaturationFluctuations`](@ref GBGCloudPhysics.Systems.SupersaturationFluctuations)); the
nonstationary model draws its `N_tracers` tracers' fluctuations as well, centred on zero.
[`Simulation`](@ref) calls this; call it yourself for the starting state alone.

The arguments are:
- `model` — the model whose variables the state is written in.
- `system` — the [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem) giving the initial data.
- `precision` — the floating-point type the state is written in, the run's.
- `N_w`, `N_i` — how many droplets and ice particles a Langevin model samples from a population
  that gives one radius for every particle; omitted, or equal to their number, when it gives the
  radii themselves. Ignored by the parcel model.
- `N_tracers` — how many empty tracers the nonstationary model samples the air with; at least 2,
  since a variance needs two. Ignored by the other models.
- `rng` — the random stream the fluctuations are drawn from (ignored by the parcel model).
"""
function initial_state(model::ParcelModel, system::CloudSystem; precision::Type{T} = Float64,
                       N_w = nothing, N_i = nothing, N_tracers = nothing, rng = nothing) where {T <: AbstractFloat}
  return ParcelState(parcel_radius(system.phases.droplets, T), parcel_radius(system.phases.ice, T))
end

function initial_state(model::StationaryLangevin, system::CloudSystem; precision::Type{T} = Float64,
                       N_w = nothing, N_i = nothing, N_tracers = nothing, rng::AbstractRNG = default_rng()) where {T <: AbstractFloat}
  σ = T(supersaturation_fluctuations(system).σ_s_w)
  r_w = initial_radii(system.phases.droplets, T; count = _sample_count(N_w, "N_w"))
  r_i = initial_radii(system.phases.ice,      T; count = _sample_count(N_i, "N_i"))
  return StochasticModelState(PhaseSamples(r_w, σ * randn(rng, T, length(r_w))),
                              PhaseSamples(r_i, σ * randn(rng, T, length(r_i))), nothing)
end

function initial_state(model::NonstationaryLangevin, system::CloudSystem; precision::Type{T} = Float64,
                       N_w = nothing, N_i = nothing, N_tracers = nothing, rng::AbstractRNG = default_rng()) where {T <: AbstractFloat}
  σ = T(supersaturation_fluctuations(system).σ_s_w)
  N_tracers isa Integer && N_tracers ≥ 2 ||
    throw(ArgumentError("the nonstationary model samples the air with empty tracers: give `N_tracers`, at least 2 (a variance needs two), got $N_tracers"))
  r_w = initial_radii(system.phases.droplets, T; count = _sample_count(N_w, "N_w"))
  r_i = initial_radii(system.phases.ice,      T; count = _sample_count(N_i, "N_i"))
  fluct_s_w_w = σ * randn(rng, T, length(r_w))
  fluct_s_w_i = σ * randn(rng, T, length(r_i))
  fluct_s_w   = σ * randn(rng, T, N_tracers)
  fluct_s_w   = fluct_s_w .- mean(fluct_s_w)
  return StochasticModelState(PhaseSamples(r_w, fluct_s_w_w), PhaseSamples(r_i, fluct_s_w_i),
                              TracerSamples(fluct_s_w))
end

# A sample count is a positive integer, or `nothing` — then the phase must give the radii themselves.
_sample_count(N, name) = (N === nothing || (N isa Integer && N ≥ 1)) ? N :
  throw(ArgumentError("`$name` must be a whole number of at least 1, or omitted when the phase gives the radii one per particle, got $N"))

function Simulation(model::ParcelModel, system::CloudSystem; precision::Type = Float64,
                    scheme::AbstractIntegrator = RosenbrockW34(), reltol = 1e-6, abstol = 1e-12)
  isfinite(reltol) && reltol > 0 || throw(ArgumentError("`reltol` must be a positive, finite tolerance, got $reltol"))
  isfinite(abstol) && abstol > 0 || throw(ArgumentError("`abstol` must be a positive, finite tolerance [m], got $abstol"))
  generator = ParcelGenerator(system; precision)
  state = initial_state(model, system; precision)
  cache = deposit!(ParcelCache(state), state, generator, 0.0)     # the seeding deposit
  controller = StepController(; reltol, abstol, order = order(scheme))   # the scheme declares its order
  dt = initial_step(generator, state, cache, 0.0; abstol, reltol, order = order(scheme))
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, controller,
                    nothing, Float64(dt), Clock(0.0, 0))
end

function Simulation(model::StationaryLangevin, system::CloudSystem; dt, precision::Type = Float64, N_w = nothing, N_i = nothing,
                    scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  isfinite(dt) && dt > 0 || throw(ArgumentError("`dt` must be a positive, finite timestep [s], got $dt"))
  state = initial_state(model, system; precision, N_w, N_i, rng)
  generator = LangevinGenerator(system, StationaryFluctuations(), state.droplets.r, state.ice.r)
  cache = deposit!(StochasticModelCache(state), state, generator, 0.0)   # the seeding deposit
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, nothing,
                    rng, Float64(dt), Clock(0.0, 0))
end

function Simulation(model::NonstationaryLangevin, system::CloudSystem; dt, precision::Type = Float64,
                    N_w = nothing, N_i = nothing, N_tracers = nothing,
                    scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  isfinite(dt) && dt > 0 || throw(ArgumentError("`dt` must be a positive, finite timestep [s], got $dt"))
  state = initial_state(model, system; precision, N_w, N_i, N_tracers, rng)
  closure = model.closure
  generator = LangevinGenerator(system, closure, state.droplets.r, state.ice.r)
  cache = deposit!(StochasticModelCache(state; closure = empty_closure(generator, state)), state, generator, 0.0)   # the seeding deposit
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, nothing,
                    rng, Float64(dt), Clock(0.0, 0))
end


"""
    deposit!(sim)

Compute the observables of `sim`'s current state, store them in its cache at the current time, and
check that every one of them was stored — the run-level form of
`deposit!(cache, state, generator, t)`, for a loop you write yourself that has stepped the state on
its own. Returns `sim`.
"""
function deposit!(sim::Simulation)
  deposit!(sim.cache, sim.state, sim.generator, current_time(sim))
  check_deposits(sim.cache)
  return sim
end

"""
    state_modified!(sim)

Announce that `sim`'s state was changed from outside the time loop — a re-seeded ensemble, a radius
written by hand — so that the run continues from the new state rather than from stale numbers
computed at the old one. The stored observables are marked as belonging to the previous step and
recomputed at the current time, and on the parcel the step-size control forgets its history and
proposes a fresh first step from the new state. The run-level form of `state_modified!(cache)`,
which on its own would leave the parcel's step-size control and its next step size stale. Returns
`sim`.
"""
function state_modified!(sim::Simulation)
  state_modified!(sim.cache)
  deposit!(sim)
  if sim.controller !== nothing
    restart!(sim.controller)
    sim.dt = Float64(initial_step(sim.generator, sim.state, sim.cache, current_time(sim);
                                  abstol = sim.controller.abstol, reltol = sim.controller.reltol, order = order(sim.scheme)))
  end
  return sim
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
- `dt` — a step [s] to take as given; `nothing` uses the run's own (the proposed step on the parcel, the fixed step on a Langevin run).
- `t_stop` — a time [s] the step is clipped not to pass.

A `dt` given here is taken as it stands — no error estimate, and the step-size control's history
untouched, as a convergence study wants. `t_stop` clips the step so the run never advances past
that time, which is how a run lands exactly on a time budget. A step that leaves a non-finite state
is an error, raised after the observables are recomputed, so that they stand at the last finite
instant.

The observables are readable when this returns; the callback of [`run!`](@ref) reads them there.
"""
function advance! end

function advance!(sim::Simulation{<:ParcelModel}; dt = nothing, t_stop = Inf)
  x, generator, cache, controller = sim.state, sim.generator, sim.cache, sim.controller
  p = generator.conditions
  t = sim.clock.time
  Δt = dt === nothing ? sim.dt : Float64(dt)
  Δt = min(Δt, Float64(t_stop) - t)
  Δt > 0 || throw(ArgumentError("the timestep must be positive, got $Δt" *
                                (dt === nothing ? " (the run stands at t_stop = $t_stop?)" : "")))
  if dt !== nothing                                                # a hand-fixed step: taken as given, no control touched
    proposal, _, squared_radii = propose(sim.scheme, x, generator, sim.buffers, cache, t, Δt)
    return _commit!(sim, x, proposal, squared_radii, t, Δt)
  end
  attempts = 0
  while true
    proposal, error, squared_radii = propose(sim.scheme, x, generator, sim.buffers, cache, t, Δt)
    err = error_norm(error, x, proposal, controller.abstol, controller.reltol)
    q = step_factor!(controller, err)
    if err ≤ 1
      _commit!(sim, x, proposal, squared_radii, t, Δt)
      sim.dt = accept_step!(controller, err, Δt, q)                 # the controller judges the full step
      return sim
    end
    Δt = reject_step!(controller, Δt)
    (attempts += 1) < 10^4 || error("no step accepted in 10^4 attempts at t = $t; the tolerances are unreasonable")
  end
end

# Commit an accepted parcel step: land on a crossing if there is one, advance the state and the
# clock, close the iteration with the deposit, and refuse to report a step that produced a
# non-finite state — after the deposit, so the cache is current at the last finite instant.
function _commit!(sim, x, proposal, squared_radii, t, Δt)
  generator, cache = sim.generator, sim.cache
  taken = Δt
  if crosses(x, squared_radii)
    taken, proposal = land_on_crossing(sim.scheme, x, generator, sim.buffers, cache, t, Δt, proposal, squared_radii)
  end
  sim.state = proposal
  sim.clock.time = t + taken
  sim.clock.step += 1
  advance_epoch!(cache)
  deposit!(cache, proposal, generator, sim.clock.time)              # the closing deposit
  check_deposits(cache)
  isfinite(proposal.r_w) && isfinite(proposal.r_i) ||
    error("the parcel state is not finite after the step to t = $(sim.clock.time) (r_w = $(proposal.r_w), r_i = $(proposal.r_i))")
  return sim
end

function advance!(sim::Simulation{<:LangevinModel}; dt = nothing, t_stop = Inf)
  Δt = dt === nothing ? sim.dt : Float64(dt)
  Δt = min(Δt, Float64(t_stop) - sim.clock.time)
  isfinite(Δt) && Δt > 0 || throw(ArgumentError("the timestep must be positive and finite, got $Δt"))
  step!(sim.scheme, sim.state, sim.generator, sim.buffers, sim.cache, sim.clock.time, Δt; rng = sim.rng)
  sim.clock.step += 1
  # A fixed-step run's clock is `step · dt` — one rounding — rather than an accumulation of `dt`s,
  # so a stored instant reads as the multiple it is; a clipped or hand-given step accumulates.
  sim.clock.time = (dt === nothing && Δt == sim.dt) ? sim.clock.step * sim.dt : sim.clock.time + Δt
  deposit!(sim.cache, sim.state, sim.generator, sim.clock.time)       # the closing deposit
  check_deposits(sim.cache)
  x = sim.state
  all(isfinite, x.droplets.r) && all(isfinite, x.ice.r) && all(isfinite, x.droplets.fluct_s_w) && all(isfinite, x.ice.fluct_s_w) &&
    (x.tracers === nothing || all(isfinite, x.tracers.fluct_s_w)) ||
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
any other criterion; a step budget compares [`current_step`](@ref); glaciation is the ready-made
[`GlaciationCriterion`](@ref), passed as the first argument with no `do` block at all.

# Examples
```julia
sim = Simulation(ParcelModel(), system)
run!(GlaciationCriterion(), sim)                  # to glaciation

model = StationaryLangevin()
sim = Simulation(model, system; N_w = 1000, N_i = 1000, dt = 0.05)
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
    GlaciationCriterion(; t_max = 1e6)

A ready-made callback for [`run!`](@ref) that stops a run at **glaciation** — the instant the
liquid water is gone: on the parcel, when the mean droplet radius has reached zero; on a Langevin
model, when every sampled droplet has evaporated completely. It is the same physical criterion in
either case, read from that model's own state. Should the run reach `t_max` [s] with droplets still
present, the criterion gives up: it warns and stops the run there. Pass it as the callback:
`run!(GlaciationCriterion(), sim)`.

# Fields
- `t_max` — the time [s] at which the criterion gives up, warns and stops the run. Stored as a
  `Float64`, the type of the clock.
"""
struct GlaciationCriterion
  t_max :: Float64
end
GlaciationCriterion(; t_max = 1e6) = GlaciationCriterion(Float64(t_max))

function (criterion::GlaciationCriterion)(sim::Simulation)
  glaciated(sim) && return false
  if current_time(sim) ≥ criterion.t_max
    @warn "GlaciationCriterion gave up at t_max = $(criterion.t_max) s without glaciation (t = $(current_time(sim)) s); the run's droplets are still present"
    return false
  end
  return true
end

# Glaciation on each rung's own state: the mean droplet, or every sampled droplet, evaporated
# completely — at radius zero.
glaciated(sim::Simulation{<:ParcelModel}) = sim.state.r_w ≤ 0
glaciated(sim::Simulation{<:LangevinModel}) = all(≤(0), sim.state.droplets.r)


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
- `t` — the recorded instants [s] (`Float64`, the clock); every other series is in the run's precision.
- `mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `LWC`, `IWC`, `ice_fraction`, `dr²_w`, `dr²_i` — the series,
  one entry per recorded instant.
- `generator` — the run's [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator).

# Examples
```julia
sim = Simulation(ParcelModel(), system)
record = ParcelRecord(sim)

run!(sim) do sim
  record(sim)
  return GlaciationCriterion()(sim)
end

record.t[end]                                     # the glaciation time [s]
record(record.t[end] / 2).r_w                     # the mean droplet radius halfway [m]
```
"""
struct ParcelRecord{T, G}
  generator    :: G
  t            :: Vector{Float64}
  mean_s_w     :: Vector{T}
  mean_s_i     :: Vector{T}
  r_w          :: Vector{T}
  r_i          :: Vector{T}
  LWC          :: Vector{T}
  IWC          :: Vector{T}
  ice_fraction :: Vector{T}
  dr²_w        :: Vector{T}
  dr²_i        :: Vector{T}
end

function ParcelRecord(sim::Simulation{<:ParcelModel})
  T = typeof(sim.state.r_w)
  return ParcelRecord(sim.generator, Float64[], T[], T[], T[], T[], T[], T[], T[], T[], T[])
end

# A plain callable, not a closure over loop locals — the loop is `run!`'s, and a boxed capture
# once cost the parcel 12× (decision 18).
function (record::ParcelRecord)(sim::Simulation{<:ParcelModel})
  rates = growth_rates(sim.cache)
  p = sim.generator.conditions
  # The parcel is monodisperse, so its one radius per phase is already the mean: ⟨r³⟩ = r³.
  r_w_cubed, r_i_cubed = mean_cubed_radius(sim.state.r_w), mean_cubed_radius(sim.state.r_i)
  push!(record.t, current_time(sim))
  push!(record.mean_s_w, mean_s_w(sim.cache)); push!(record.mean_s_i, mean_s_i(sim.cache))
  push!(record.r_w, sim.state.r_w); push!(record.r_i, sim.state.r_i)
  push!(record.LWC, liquid_water_content(r_w_cubed, p)); push!(record.IWC, ice_water_content(r_i_cubed, p))
  push!(record.ice_fraction, ice_fraction(r_w_cubed, r_i_cubed, p))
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
  state = ParcelState(root(hermite(record.r_w, record.dr²_w)), root(hermite(record.r_i, record.dr²_i)))
  p = record.generator.conditions
  s_w = mean_s_w(state, t, p, record.generator.s_w_inv)
  # From the interpolated radii, as the supersaturation is, rather than from the stored series: the
  # water contents follow the cubes of radii the interpolant carries in their squares.
  r_w_cubed, r_i_cubed = mean_cubed_radius(state.r_w), mean_cubed_radius(state.r_i)
  return (mean_s_w = s_w, mean_s_i = mean_s_i(s_w, p), r_w = state.r_w, r_i = state.r_i,
          LWC = liquid_water_content(r_w_cubed, p), IWC = ice_water_content(r_i_cubed, p),
          ice_fraction = ice_fraction(r_w_cubed, r_i_cubed, p))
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
    StochasticModelRecord(sim; t_stop, dt_save = sim.dt)

Records a Langevin run, and is its result afterwards. As the callback of [`run!`](@ref) it stores a
snapshot of the run every `dt_save` [s] — which must be a multiple of the run's `dt`, as `t_stop`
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
- `t` — the snapshots' instants [s] (`Float64`, the clock); everything else is in the run's precision.
- `mean_s_w`, `mean_s_i`, `LWC`, `IWC`, `ice_fraction` — one entry per snapshot.
- `r_w`, `r_i`, `fluct_s_w_w`, `fluct_s_w_i`, `fluct_s_w` — the ensemble, one column per snapshot:
  `r_w` and `fluct_s_w_w` are ``N_\\text{w} \\times N_t`` matrices, `r_i` and `fluct_s_w_i` are
  ``N_\\text{i} \\times N_t``, and `fluct_s_w` is ``N \\times N_t``, with ``N_t`` the number of
  snapshots, `t_stop / dt_save + 1`.
- `generator` — the run's [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator).

# Examples
```julia
model = StationaryLangevin()
sim = Simulation(model, system; N_w = 1000, N_i = 1000, dt = 0.05)
record = StochasticModelRecord(sim; t_stop = 100.0, dt_save = 10.0)
run!(record, sim)

record.r_w[:, end]                                # every droplet's radius at 100 s
record(45.0).mean_s_w                             # the mean supersaturation there
```
"""
struct StochasticModelRecord{T, G, S}
  generator    :: G
  save_every   :: Int
  n_steps      :: Int
  t            :: Vector{Float64}
  mean_s_w     :: Vector{T}
  mean_s_i     :: Vector{T}
  LWC          :: Vector{T}
  IWC          :: Vector{T}
  ice_fraction :: Vector{T}
  r_w          :: Matrix{T}
  r_i          :: Matrix{T}
  fluct_s_w_w  :: Matrix{T}
  fluct_s_w_i  :: Matrix{T}
  fluct_s_w    :: S              # the tracers' columns, or `nothing` on the stationary rung
end

function StochasticModelRecord(sim::Simulation{<:LangevinModel}; t_stop, dt_save = sim.dt)
  save_every, n_saves = _cadence(t_stop, sim.dt, dt_save)
  x = sim.state
  T = eltype(x.droplets.r)
  N_t = n_saves + 1
  columns(v) = Matrix{T}(undef, length(v), N_t)
  tracers = x.tracers === nothing ? nothing : columns(x.tracers.fluct_s_w)
  return StochasticModelRecord(sim.generator, save_every, save_every * n_saves, zeros(N_t), zeros(T, N_t), zeros(T, N_t),
                          zeros(T, N_t), zeros(T, N_t), zeros(T, N_t),
                          columns(x.droplets.r), columns(x.ice.r), columns(x.droplets.fluct_s_w), columns(x.ice.fluct_s_w), tracers)
end

# A snapshot at every `save_every`-th iteration into column k ÷ save_every + 1 (the initial
# instant included), stopping after n_saves · save_every.
function (record::StochasticModelRecord)(sim::Simulation{<:LangevinModel})
  k = current_step(sim)
  if k % record.save_every == 0
    j = k ÷ record.save_every + 1
    x = sim.state
    record.t[j] = current_time(sim)                                 # the clock, not a nominal j·dt_save
    record.mean_s_w[j] = mean_s_w(sim.cache); record.mean_s_i[j] = mean_s_i(sim.cache)
    # The mean cubed radii are the ones the iteration already deposited — no second pass over the ensemble.
    p = sim.generator.conditions
    r_w_cubed, r_i_cubed = mean_cubed_radius(sim.cache, :droplets), mean_cubed_radius(sim.cache, :ice)
    record.LWC[j] = liquid_water_content(r_w_cubed, p); record.IWC[j] = ice_water_content(r_i_cubed, p)
    record.ice_fraction[j] = ice_fraction(r_w_cubed, r_i_cubed, p)
    record.r_w[:, j] .= x.droplets.r; record.r_i[:, j] .= x.ice.r
    record.fluct_s_w_w[:, j] .= x.droplets.fluct_s_w; record.fluct_s_w_i[:, j] .= x.ice.fluct_s_w
    record.fluct_s_w === nothing || (record.fluct_s_w[:, j] .= x.tracers.fluct_s_w)
  end
  return k < record.n_steps
end

function (record::StochasticModelRecord{T})(t::Real) where {T}
  k, θ = _bracket(record.t, t)
  θ = T(θ)                                                       # the interpolant in the run's element type
  lerp(A) = @views (1 - θ) .* A[:, k] .+ θ .* A[:, k + 1]
  r_w, r_i = lerp(record.r_w), lerp(record.r_i)
  fluct_s_w_w, fluct_s_w_i = lerp(record.fluct_s_w_w), lerp(record.fluct_s_w_i)
  fluct_s_w = record.fluct_s_w === nothing ? nothing : lerp(record.fluct_s_w)
  tracers = fluct_s_w === nothing ? nothing : TracerSamples(fluct_s_w)
  state = StochasticModelState(PhaseSamples(r_w, fluct_s_w_w), PhaseSamples(r_i, fluct_s_w_i), tracers)
  p = record.generator.conditions
  s_w = mean_s_w(state, t, p, record.generator.s_w_inv)
  r_w_cubed, r_i_cubed = mean_cubed_radius(r_w), mean_cubed_radius(r_i)
  return (mean_s_w = s_w, mean_s_i = mean_s_i(s_w, p), r_w = r_w, r_i = r_i,
          LWC = liquid_water_content(r_w_cubed, p), IWC = ice_water_content(r_i_cubed, p),
          ice_fraction = ice_fraction(r_w_cubed, r_i_cubed, p),
          fluct_s_w_w = fluct_s_w_w, fluct_s_w_i = fluct_s_w_i, fluct_s_w = fluct_s_w)
end

function Base.show(io::IO, record::StochasticModelRecord)
  print(io, "StochasticModelRecord: ", size(record.r_w, 1), " droplets, ", size(record.r_i, 1), " ice particles",
        record.fluct_s_w === nothing ? "" : ", $(size(record.fluct_s_w, 1)) tracers",
        "; ", size(record.r_w, 2), " snapshots to t = ", last(record.t), " s")
end


"""
    simulate(::ParcelModel, system; stop = GlaciationCriterion(),
             t_stop = Inf, kwargs...)
    simulate(::StationaryLangevin, system; t_stop, dt, dt_save = dt, kwargs...)
    simulate(::NonstationaryLangevin, system; t_stop, dt, dt_save = dt, kwargs...)

Simulate `system` (a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)) with the given
model and return what was recorded: the shorthand for assembling a [`Simulation`](@ref), driving it
with [`run!`](@ref), and handing back the record. For the parcel model that
is a [`ParcelRecord`](@ref), holding every accepted step; the run stops at the criterion `stop`
(any callback on the run; `nothing` for none) and lands on `t_stop` [s] if it gets there. For a
Langevin model it is an [`StochasticModelRecord`](@ref), holding a snapshot every `dt_save` [s], and the
run ends at `t_stop`. The result is exactly what a loop you write yourself produces.

The arguments are:
- `model`, `system` — the model and the scenario.
- `stop`, `t_stop` — the parcel's stopping criterion and time budget.
- `t_stop`, `dt`, `dt_save` — a Langevin run's length, fixed step and storage cadence [s]. The
  cadence must divide the run exactly: `dt_save` must be a whole multiple of `dt`, and `t_stop` a
  whole multiple of `dt_save`, or the call throws an `ArgumentError`. With `t_stop = 350` and
  `dt = 0.03`, for instance, no `dt_save` will do; `dt = 0.05` and `dt_save = 1.0` will.
- `kwargs` — forwarded to [`Simulation`](@ref): `precision` on every model; `scheme`, `reltol`,
  `abstol` on the parcel; `N_w`, `N_i` (and `N_tracers` on the nonstationary model), `scheme`,
  `rng` on a Langevin model.

# Examples
```julia
parcel_record = simulate(ParcelModel(), system)          # to glaciation
parcel_record.t[end]                                     # the glaciation time [s]

model = StationaryLangevin()
langevin_record = simulate(model, system; N_w = 1000, N_i = 1000,
                           t_stop = 100.0, dt = 0.05, dt_save = 10.0)
langevin_record(45.0).mean_s_w  # the mean supersaturation there
```
"""
function simulate(model::ParcelModel, system::CloudSystem; stop = GlaciationCriterion(), t_stop = Inf, kwargs...)
  sim = Simulation(model, system; kwargs...)
  return _record!(ParcelRecord(sim), stop === nothing ? Returns(true) : stop, sim, t_stop)
end

function simulate(model::LangevinModel, system::CloudSystem; t_stop, dt, dt_save = dt, kwargs...)
  sim = Simulation(model, system; dt, kwargs...)
  record = StochasticModelRecord(sim; t_stop, dt_save)
  run!(record, sim)
  return record
end

# A function barrier: the criterion's type is settled here, so the loop's callback is concrete.
function _record!(record, criterion, sim, t_stop)
  run!(sim; t_stop) do s
    record(s)
    criterion(s)
  end
  return record
end

# The DNS's run layer — its initial state, Simulation, advance!, record and simulate — in this
# module, beside the 0-D models', since the Simulation container and the loop are one.
include("dns/DNSRun.jl")

end # module SimulationRun
