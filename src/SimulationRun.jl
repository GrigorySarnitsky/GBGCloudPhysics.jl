"""
The run layer: a [`Simulation`](@ref) bundles everything the next iteration needs — the rung's
model, its state, generator, cache, the scheme with its registers, the step control or the fixed
step, the random stream, and the clock — and [`advance!`](@ref) / [`run!`](@ref) own the time
loop. The loop is **observation-first**: after every iteration, and once at the initial instant,
the caller's callback reads the run (the state through `sim.state`, the deposited observables
through `sim.cache`) and its return decides whether the run continues — stopping is the caller's
decision on observables, never a run option; [`GlaciationCriterion`](@ref) is the packaged one,
valid on every rung.

The `simulate` methods of the rungs are sugar over this layer: a recording
callback over the cache. The layer holds no physics; the numerics it does hold are the parcel's
step-acceptance policy and the orchestration of its event location, both over `Propagator`'s verbs.

- [`Simulation`](@ref) — assemble a run from a model and a `CloudSystem`, with defaults.
- [`advance!`](@ref), [`run!`](@ref) — one iteration; observe and advance until the callback stops.
- [`GlaciationCriterion`](@ref) — the packaged observation that stops a run at glaciation.
- [`current_time`](@ref), [`current_step`](@ref) — the clock.
"""
module SimulationRun

using Random: AbstractRNG, default_rng, randn
using Statistics: mean

using ..Systems: CloudSystem, element_type
using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState
using ..Observables: mean_s_w, mean_s_i
using ..Generator: ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
                   closure_slot
using ..Cache: ParcelCache, EnsembleCache, check_deposits, advance_epoch!, growth_rates
import ..Cache: state_modified!
import ..Generator: deposit!
using ..Propagator: AbstractIntegrator, ExponentialHeun, RosenbrockW34, allocate_buffers, step!, propose, crosses, land_on_crossing,
                    StepController, error_norm, initial_step, step_factor!, accept_step!, reject_step!, order, restart!
using ..ParcelModels: ParcelModel, ParcelSolution
using ..StatisticalModels: StationaryLangevin, NonstationaryLangevin,
                           StationaryLangevinSolution, NonstationaryLangevinSolution
import ..Systems: simulate

export Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, deposit!, state_modified!

const LangevinModel = Union{StationaryLangevin, NonstationaryLangevin}


mutable struct Clock
  time :: Float64
  step :: Int
end


"""
    Simulation(model, system; kwargs...)

Everything the next iteration needs, in one value: the rung's `model` (a `ParcelModel`, a
`StationaryLangevin` or a `NonstationaryLangevin`), the state it advances, the generator compiled
from `system` (a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)), the observables cache
holding what the last iteration deposited, the scheme with its registers, the step control or the
fixed step, the random stream, and the clock — built with defaults and seeded so that the first
observation finds the initial instant's observables. Advance it with [`advance!`](@ref) or
[`run!`](@ref).

The keywords follow the rung:

- **Parcel** — `scheme = RosenbrockW34()`, `reltol = 1e-6`, `abstol = 1e-12`: the scheme and the
  tolerances of its embedded-error step control. The state is the parcel means at the phases'
  initial radii.
- **Langevin** — `dt` (required, the fixed timestep [s]), `scheme = ExponentialHeun()`,
  `rng = Random.default_rng()` (the stream the ensemble is sampled from and the noise is drawn
  from), and for the nonstationary rung `fast_condensation_model = false` (the linear closure
  instead of the kernel-density one). The state is the ensemble sampled from the monodisperse
  populations, the fluctuations drawn Gaussian with the model's ``\\sigma_{s_\\text{w}}``.

A `Simulation` is a **container, not a reading surface**: read the state through `sim.state` and
the deposited observables through `sim.cache`, each with the accessor that owns it —
`mean_s_w(sim.cache)`, `growth_rates(sim.cache)`, `sim.state.droplets.r`, … — and the clock
through [`current_time`](@ref) / [`current_step`](@ref).

# Fields
- `model` — the rung.
- `state` — the [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) (replaced by every
  accepted step, the record being immutable) or the
  [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState) (advanced in place).
- `generator`, `cache`, `buffers`, `scheme` — the run's generator, observables cache, the scheme's
  registers, and the scheme.
- `controller` — the [`StepController`](@ref GBGCloudPhysics.Propagator.StepController) of a parcel
  run, `nothing` on a Langevin run.
- `rng` — the random stream of a Langevin run, `nothing` on the parcel.
- `dt` — the next step: the controller's proposal on the parcel, the fixed step on a Langevin run.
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

function Simulation(model::ParcelModel, system::CloudSystem;
                    scheme::AbstractIntegrator = RosenbrockW34(), reltol = 1e-6, abstol = 1e-12)
  isfinite(reltol) && reltol > 0 || throw(ArgumentError("`reltol` must be a positive, finite tolerance, got $reltol"))
  isfinite(abstol) && abstol > 0 || throw(ArgumentError("`abstol` must be a positive, finite tolerance [m], got $abstol"))
  generator = ParcelGenerator(system)
  state = ParcelState(generator.r_w_initial, generator.r_i_initial)
  cache = deposit!(ParcelCache(state), state, generator, 0.0)     # the seeding deposit
  controller = StepController(; reltol, abstol, order = order(scheme))   # the scheme declares its order
  dt = initial_step(generator, state, cache, 0.0; abstol, reltol, order = order(scheme))
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, controller,
                    nothing, Float64(dt), Clock(0.0, 0))
end

function Simulation(model::StationaryLangevin, system::CloudSystem;
                    dt, scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  isfinite(dt) && dt > 0 || throw(ArgumentError("`dt` must be a positive, finite timestep [s], got $dt"))
  T = element_type(system)
  r_w = fill(T(system.phases.droplets.r), model.N_w)
  r_i = fill(T(system.phases.ice.r),      model.N_i)
  state = EnsembleState(PhaseSamples(r_w, T(model.σ_s_w) * randn(rng, T, model.N_w)),
                        PhaseSamples(r_i, T(model.σ_s_w) * randn(rng, T, model.N_i)), nothing)
  generator = LangevinGenerator(system, StationaryFluctuations(), r_w, r_i;
                                σ_s_w = model.σ_s_w, τ_s_w = model.τ_s_w)
  cache = deposit!(EnsembleCache(state), state, generator, 0.0)   # the seeding deposit
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, nothing,
                    rng, Float64(dt), Clock(0.0, 0))
end

function Simulation(model::NonstationaryLangevin, system::CloudSystem;
                    dt, fast_condensation_model::Bool = false,
                    scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  isfinite(dt) && dt > 0 || throw(ArgumentError("`dt` must be a positive, finite timestep [s], got $dt"))
  T = element_type(system)
  r_w = fill(T(system.phases.droplets.r), model.N_w)
  r_i = fill(T(system.phases.ice.r),      model.N_i)
  fluct_s_w_w = T(model.σ_s_w) * randn(rng, T, model.N_w)
  fluct_s_w_i = T(model.σ_s_w) * randn(rng, T, model.N_i)
  fluct_s_w   = T(model.σ_s_w) * randn(rng, T, model.N)
  fluct_s_w   = fluct_s_w .- mean(fluct_s_w)
  state = EnsembleState(PhaseSamples(r_w, fluct_s_w_w), PhaseSamples(r_i, fluct_s_w_i),
                        TracerSamples(fluct_s_w))
  closure = fast_condensation_model ? ConditionalRatesLinear() : ConditionalRatesKDE()
  generator = LangevinGenerator(system, closure, r_w, r_i;
                                σ_s_w = model.σ_s_w, τ_s_w = model.τ_s_w, τ_ε_s_w = model.τ_ε_s_w)
  cache = deposit!(EnsembleCache(state; closure = closure_slot(generator, state)), state, generator, 0.0)   # the seeding deposit
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, nothing,
                    rng, Float64(dt), Clock(0.0, 0))
end


"""
    deposit!(sim)

Make the closing deposit of `sim`'s current state into its cache at the current time and check it
— the run-level form of `deposit!(cache, state, generator, t)`, for a hand-run loop that stepped the
state itself. Returns `sim`.
"""
function deposit!(sim::Simulation)
  deposit!(sim.cache, sim.state, sim.generator, current_time(sim))
  check_deposits(sim.cache)
  return sim
end

"""
    state_modified!(sim)

Announce that `sim`'s state was changed outside the iteration — a re-seeded ensemble, a radius
written by hand — and bring the run back to a consistent footing: the cache's epoch advances and is
re-deposited at the current time, and on the parcel the step control forgets its memory and proposes
a fresh first step from the new state. The run-level form of `state_modified!(cache)`, which alone
would leave the parcel's controller and its next step stale. Returns `sim`.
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

The number of iterations `sim` has taken. Distinct from the cache's epoch, which counts changes to
the state (a completed step, and any announced out-of-band mutation).
"""
current_step(sim::Simulation) = sim.clock.step


"""
    advance!(sim; dt = nothing, t_stop = Inf)

Advance `sim` by one iteration in place and return it. On a Langevin run the iteration is one
step of `dt` (the run's fixed step unless given), the closing deposit, and its completeness check.
On the parcel it is the step control's next accepted step: the controller's proposal is tried,
rejected and shortened until its embedded error passes the tolerances, a phase's evaporation is
located and landed on, the closing deposit is made, and the next proposal recorded —
so one iteration may cost several attempts (ten thousand rejections in a row is an error: the
tolerances are unreasonable).

The arguments are:
- `sim` — the [`Simulation`](@ref).
- `dt` — a hand-fixed step [s]; `nothing` takes the run's own (the controller's proposal, or the fixed step).
- `t_stop` — a time [s] the step is clipped not to pass.

Pass `dt` to take that step as given — no error estimate, no
controller memory touched (a convergence study) — and `t_stop` to clip the step so the run never
advances past that time — the way a caller lands exactly on a time budget. A step that leaves a
non-finite state is an error, raised after the closing deposit so the cache stands at the last
finite instant.

The cache is readable when this returns; the callback of [`run!`](@ref) reads it there.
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

Observe and advance `sim` until the observation stops it. After every iteration — and once at the
initial instant, before any advance — the `callback` **observes** the run as `callback(sim)`: it
reads the state and the cached observables, records what it wants, and returns `true` to continue
or `false` to stop (any other return throws an `ArgumentError`). Only then does the next
[`advance!`](@ref) run, with the keywords forwarded. A run of ``n`` iterations therefore observes
``n + 1`` instants, the last after the final iteration.

The arguments are:
- `callback` — the observation: called as `callback(sim)` after every iteration and once at the start, returning `true` to continue.
- `sim` — the [`Simulation`](@ref).
- `dt`, `t_stop` — forwarded to every [`advance!`](@ref); the run lands on `t_stop` and stops there.

Stopping is the observation's decision on observables, never a run option: a time budget compares
[`current_time`](@ref) against a target (pass the target as `t_stop`, and the run lands on it and
stops there, whatever the callback would say next — a budget composes with any criterion; it lands on it
exactly); a step budget compares [`current_step`](@ref); glaciation is the packaged
[`GlaciationCriterion`](@ref).

# Examples
```julia
sim = Simulation(ParcelModel(), system)
run!(GlaciationCriterion(), sim)                     # to glaciation

radii = Float64[]
sim = Simulation(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0), system; dt = 0.05)
run!(sim; t_stop = 50.0) do s
  push!(radii, mean_cubed_radius(s.cache, :droplets)^(1/3))        # ⟨r_w³⟩^{1/3} at every instant
  current_time(s) < 50.0
end
```

Returns `sim`.
"""
function run!(callback, sim::Simulation; kwargs...)
  while true
    keep = callback(sim)
    keep isa Bool ||
      throw(ArgumentError("the observation callback must return a Bool — true to continue the run, " *
                          "false to stop it; it returned a $(typeof(keep))"))
    keep || break
    current_time(sim) < get(kwargs, :t_stop, Inf) || break        # landed on the budget: the run is over
    advance!(sim; kwargs...)
  end
  return sim
end


"""
    GlaciationCriterion(; t_max = 1e6)

The packaged observation that stops a run at **glaciation** — when the liquid is gone: on the
parcel, when the mean droplet radius has reached zero; on a
Langevin rung, when every sampled droplet has. It is the same criterion on every rung, read off
each rung's own state, and it gives up at `t_max` [s]. Pass it as the callback of [`run!`](@ref):
`run!(GlaciationCriterion(), sim)`.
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
#        `simulate`: the rungs' front doors         #
#####################################################

# The parcel's recording observation: every instant, the state and the deposited growth rates
# (the solution's interpolation derivatives). A plain function of the run, not a closure over
# loop locals — the loop is `run!`'s, and a boxed capture once cost the parcel 12× (decision 18).
struct ParcelRecorder{T}
  t     :: Vector{Float64}
  r_w   :: Vector{T}
  r_i   :: Vector{T}
  dr²_w :: Vector{T}
  dr²_i :: Vector{T}
end
ParcelRecorder(::Type{T}) where {T} = ParcelRecorder(Float64[], T[], T[], T[], T[])

function (record::ParcelRecorder)(sim::Simulation{<:ParcelModel})
  rates = growth_rates(sim.cache)
  push!(record.t, current_time(sim)); push!(record.r_w, sim.state.r_w); push!(record.r_i, sim.state.r_i)
  push!(record.dr²_w, rates.droplets); push!(record.dr²_i, rates.ice)
  return record
end

"""
    simulate(::ParcelModel, system; stop_condition = :glaciation, t_max = 1e6,
             scheme = RosenbrockW34(), reltol = 1e-6, abstol = 1e-12)

Solve the parcel model for `system` — [`Simulation`](@ref) assembled with these keywords and run by
[`run!`](@ref) under a recording observation. `stop_condition` is `:glaciation` (the default:
[`GlaciationCriterion`](@ref)`(; t_max)`, the run landing on the droplets' complete evaporation exactly)
or `:t_max` (run to `t_max` [s], landing on it exactly, any evaporation on the way located
and that phase left at zero). Every accepted step is recorded. Returns a
[`ParcelSolution`](@ref GBGCloudPhysics.ParcelModels.ParcelSolution).


The arguments are:
- `system` — the [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem).
- `stop_condition` — `:glaciation` (stop when the droplets vanish) or `:t_max` (run to `t_max`).
- `t_max` — the time budget [s].
- `scheme`, `reltol`, `abstol` — the parcel's scheme and tolerances, as for [`Simulation`](@ref)."""
function simulate(model::ParcelModel, system::CloudSystem; stop_condition = :glaciation, t_max = 1e6,
                  scheme::AbstractIntegrator = RosenbrockW34(), reltol = 1e-6, abstol = 1e-12)
  stop_condition in (:glaciation, :t_max) ||
    throw(ArgumentError("`stop_condition` must be `:glaciation` or `:t_max`, got `$stop_condition`"))
  t_max > 0 || throw(ArgumentError("`t_max` must be positive, got $t_max"))
  sim = Simulation(model, system; scheme, reltol, abstol)
  record = ParcelRecorder(element_type(system))
  stop = stop_condition === :glaciation ? GlaciationCriterion(; t_max) : (s -> current_time(s) < t_max)
  run!(sim; t_stop = t_max) do s
    record(s)
    stop(s)
  end
  p = sim.generator.conditions
  s_w = [mean_s_w(ParcelState(record.r_w[k], record.r_i[k]), record.t[k], p, sim.generator.s_w_inv) for k in eachindex(record.t)]
  s_i = mean_s_i.(s_w, Ref(p))
  return ParcelSolution(record.t, s_w, s_i, record.r_w, record.r_i, p, sim.generator.s_w_inv, record.dr²_w, record.dr²_i)
end


# The storage cadence of a Langevin run: `dt_save` a multiple of `dt`, `t_max` of `dt_save`.
function _cadence(t_max, dt, dt_save)
  isfinite(dt) && dt > 0 || throw(ArgumentError("`dt` must be a positive, finite timestep [s], got $dt"))
  save_every = round(Int, dt_save / dt)
  save_every ≥ 1 && isapprox(save_every * dt, dt_save; rtol = 1e-8) ||
    throw(ArgumentError("`dt_save` must be a positive multiple of `dt`, got dt_save = $dt_save, dt = $dt"))
  n_saves = round(Int, t_max / dt_save)
  n_saves ≥ 1 && isapprox(n_saves * dt_save, t_max; rtol = 1e-8) ||
    throw(ArgumentError("`t_max` must be a positive multiple of `dt_save`, got t_max = $t_max, dt_save = $dt_save"))
  return save_every, n_saves
end

# The Langevin recording observation: a snapshot at every `save_every`-th iteration into column
# k ÷ save_every + 1 (the initial instant included), stopping after n_saves · save_every.
struct EnsembleRecorder{T, S}
  save_every :: Int
  n_steps    :: Int
  dt_save    :: Float64
  t          :: Vector{Float64}
  s_w        :: Vector{T}
  s_i        :: Vector{T}
  series     :: S                # (r_w, r_i, fluct_w, fluct_i[, tracers]) matrices, one column per snapshot
end

function (record::EnsembleRecorder)(sim::Simulation{<:LangevinModel})
  k = current_step(sim)
  if k % record.save_every == 0
    j = k ÷ record.save_every + 1
    x = sim.state
    record.t[j] = current_time(sim)                                 # the clock, not a nominal j·dt_save
    record.s_w[j] = mean_s_w(sim.cache); record.s_i[j] = mean_s_i(sim.cache)
    record.series.r_w[:, j] .= x.droplets.r; record.series.r_i[:, j] .= x.ice.r
    record.series.fluct_w[:, j] .= x.droplets.fluct_s_w; record.series.fluct_i[:, j] .= x.ice.fluct_s_w
    x.tracers === nothing || (record.series.tracers[:, j] .= x.tracers.fluct_s_w)
  end
  return k < record.n_steps
end

"""
    simulate(model::StationaryLangevin, system::CloudSystem;
             t_max, dt, dt_save, scheme = ExponentialHeun(), rng = Random.default_rng())

Solve the Stationary Langevin Model for `system` — [`Simulation`](@ref) assembled with `dt`,
`scheme` and `rng`, run by [`run!`](@ref) under a recording observation for `t_max` [s] (a multiple
of `dt_save`, itself a multiple of `dt`), a snapshot stored every `dt_save` [s], the initial
instant included. Returns a
[`StationaryLangevinSolution`](@ref GBGCloudPhysics.StatisticalModels.StationaryLangevinSolution).


The arguments are:
- `model` — the [`StationaryLangevin`](@ref GBGCloudPhysics.StatisticalModels.StationaryLangevin) rung: ensemble sizes and turbulence parameters.
- `system` — the [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem).
- `t_max`, `dt`, `dt_save` — the run's length, its fixed step, and the storage cadence [s].
- `scheme`, `rng` — the Langevin scheme and the random stream."""
function simulate(model::StationaryLangevin, system::CloudSystem;
                  t_max, dt, dt_save, scheme::AbstractIntegrator = ExponentialHeun(),
                  rng::AbstractRNG = default_rng())
  save_every, n_saves = _cadence(t_max, dt, dt_save)
  sim = Simulation(model, system; dt, scheme, rng)
  N_t = n_saves + 1
  T = element_type(system)
  series = (r_w = Matrix{T}(undef, model.N_w, N_t), r_i = Matrix{T}(undef, model.N_i, N_t),
            fluct_w = Matrix{T}(undef, model.N_w, N_t), fluct_i = Matrix{T}(undef, model.N_i, N_t))
  record = EnsembleRecorder(save_every, save_every * n_saves, Float64(dt_save), zeros(N_t), zeros(T, N_t), zeros(T, N_t), series)
  run!(record, sim)
  return StationaryLangevinSolution(record.t, record.s_w, record.s_i, series.r_w, series.r_i, series.fluct_w, series.fluct_i,
                                    sim.generator.conditions, sim.generator.s_w_inv)
end

"""
    simulate(model::NonstationaryLangevin, system::CloudSystem;
             t_max, dt, dt_save, fast_condensation_model = false,
             scheme = ExponentialHeun(), rng = Random.default_rng())

Solve the Nonstationary Langevin Model for `system` — as the stationary form, with
`fast_condensation_model` selecting the linear closure over the kernel-density one. Returns a
[`NonstationaryLangevinSolution`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevinSolution).


The arguments are:
- `model` — the [`NonstationaryLangevin`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevin) rung.
- `system` — the [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem).
- `t_max`, `dt`, `dt_save` — the run's length, its fixed step, and the storage cadence [s].
- `fast_condensation_model` — the linear closure in place of the kernel-density one.
- `scheme`, `rng` — the Langevin scheme and the random stream."""
function simulate(model::NonstationaryLangevin, system::CloudSystem;
                  t_max, dt, dt_save, fast_condensation_model = false,
                  scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  save_every, n_saves = _cadence(t_max, dt, dt_save)
  sim = Simulation(model, system; dt, fast_condensation_model, scheme, rng)
  N_t = n_saves + 1
  T = element_type(system)
  series = (r_w = Matrix{T}(undef, model.N_w, N_t), r_i = Matrix{T}(undef, model.N_i, N_t),
            fluct_w = Matrix{T}(undef, model.N_w, N_t), fluct_i = Matrix{T}(undef, model.N_i, N_t),
            tracers = Matrix{T}(undef, model.N, N_t))
  record = EnsembleRecorder(save_every, save_every * n_saves, Float64(dt_save), zeros(N_t), zeros(T, N_t), zeros(T, N_t), series)
  run!(record, sim)
  return NonstationaryLangevinSolution(record.t, record.s_w, record.s_i, series.r_w, series.r_i, series.fluct_w, series.fluct_i,
                                       series.tracers, sim.generator.conditions, sim.generator.s_w_inv)
end

end # module SimulationRun
