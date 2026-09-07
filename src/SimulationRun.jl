"""
The run layer: a [`Simulation`](@ref) bundles everything the next iteration needs — the rung's
model, its state, generator, cache, the scheme with its registers, the step control or the fixed
step, the random stream, and the clock — and [`advance!`](@ref) / [`run!`](@ref) own the time
loop. The loop is **observation-first**: after every iteration, and once at the initial instant,
the caller's callback reads the run (the state through `sim.state`, the deposited observables
through `sim.cache`) and its return decides whether the run continues — stopping is the caller's
decision on observables, never a run option; [`GlaciationCriterion`](@ref) is the packaged one,
valid on every rung.

The recorders — [`ParcelRecorder`](@ref), [`EnsembleRecorder`](@ref) — are the packaged recording
observations: callbacks that write the run's series from the cache and the state, and afterwards
**are** the result, readable as series and callable at a time for the interpolated state;
`simulate(model, system; …)` is one line of sugar that assembles a run, records it and hands the
recorder back. The layer holds no physics; the numerics it does hold are the parcel's
step-acceptance policy and the orchestration of its event location, both over `Propagator`'s verbs.

- [`Simulation`](@ref) — assemble a run from a model and a `CloudSystem`, with defaults.
- [`advance!`](@ref), [`run!`](@ref) — one iteration; observe and advance until the callback stops.
- [`GlaciationCriterion`](@ref) — the packaged observation that stops a run at glaciation.
- [`ParcelRecorder`](@ref), [`EnsembleRecorder`](@ref) — the packaged recording observations; [`simulate`](@ref) — the sugar.
- [`current_time`](@ref), [`current_step`](@ref) — the clock.
"""
module SimulationRun

using Random: AbstractRNG, default_rng, randn
using Statistics: mean

using ..Systems: CloudSystem, element_type
using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState
using ..Observables: mean_s_w, mean_s_i
using ..Generator: ParcelGenerator, LangevinGenerator, StationaryFluctuations, closure_slot
using ..Cache: ParcelCache, EnsembleCache, check_deposits, advance_epoch!, growth_rates
import ..Cache: state_modified!
import ..Generator: deposit!
using ..Propagator: AbstractIntegrator, ExponentialHeun, RosenbrockW34, allocate_buffers, step!, propose, crosses, land_on_crossing,
                    StepController, error_norm, initial_step, step_factor!, accept_step!, reject_step!, order, restart!
using ..ParcelModels: ParcelModel
using ..StatisticalModels: StationaryLangevin, NonstationaryLangevin
import ..Systems: simulate

export Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, deposit!, state_modified!,
       ParcelRecorder, EnsembleRecorder, simulate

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
  from). The state is the ensemble sampled from the monodisperse populations, the fluctuations
  drawn Gaussian with the model's ``\\sigma_{s_\\text{w}}``; the nonstationary rung's closure is the
  model's.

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
                    dt, scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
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
  closure = model.closure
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
#     The recorders, and `simulate` as sugar        #
#####################################################

# The bracket [t_k, t_{k+1}] of a recorded time series containing `t`, and the interpolation weight.
function _bracket(ts, t)
  ts[1] ≤ t ≤ ts[end] ||
    throw(ArgumentError("t = $t lies outside the recorded interval [$(ts[1]), $(ts[end])]"))
  k = min(searchsortedlast(ts, t), length(ts) - 1)
  return k, (t - ts[k]) / (ts[k + 1] - ts[k])
end

"""
    ParcelRecorder(sim)

The parcel's recording observation, and afterwards its result. As the callback of [`run!`](@ref)
it records every accepted instant — the clock `t`, the deposited means `mean_s_w`, `mean_s_i`,
the state `r_w`, `r_i` [m] and the deposited growth rates `dr²_w`, `dr²_i` [m²/s] — and never
stops the run (it returns `true`; compose it with a criterion, as `simulate` does). Afterwards
read the series, or call it at a time, `record(t)`, for `(; mean_s_w, mean_s_i, r_w, r_i)` there:
the **squared** radii interpolated by the cubic Hermite polynomial through the two bracketing
instants and the rates recorded at them, the supersaturations reconstructed from the result. The
interpolant is in the variable the scheme steps in, so for the bare law at frozen supersaturation —
``r^2`` linear in ``t`` — it is exact rather than merely fourth-order accurate.

The arguments are:
- `sim` — the parcel [`Simulation`](@ref) to record; the recorder keeps its generator, for the
  reconstruction.

# Fields
- `t` — the recorded instants [s] (`Float64`, the clock); the rest are in the run's element type.
- `mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `dr²_w`, `dr²_i` — the series, one entry per instant.
- `generator` — the run's [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator).

# Examples
```julia
sim = Simulation(ParcelModel(), system)
record = ParcelRecorder(sim)
run!(sim) do s
  record(s)
  GlaciationCriterion()(s)
end
record.t[end]                        # the glaciation time
record(record.t[end] / 2).r_w        # the mean droplet radius halfway
```
"""
struct ParcelRecorder{T, G}
  generator :: G
  t         :: Vector{Float64}
  mean_s_w  :: Vector{T}
  mean_s_i  :: Vector{T}
  r_w       :: Vector{T}
  r_i       :: Vector{T}
  dr²_w     :: Vector{T}
  dr²_i     :: Vector{T}
end

function ParcelRecorder(sim::Simulation{<:ParcelModel})
  T = typeof(sim.state.r_w)
  return ParcelRecorder(sim.generator, Float64[], T[], T[], T[], T[], T[], T[])
end

# A plain callable, not a closure over loop locals — the loop is `run!`'s, and a boxed capture
# once cost the parcel 12× (decision 18).
function (record::ParcelRecorder)(sim::Simulation{<:ParcelModel})
  rates = growth_rates(sim.cache)
  push!(record.t, current_time(sim))
  push!(record.mean_s_w, mean_s_w(sim.cache)); push!(record.mean_s_i, mean_s_i(sim.cache))
  push!(record.r_w, sim.state.r_w); push!(record.r_i, sim.state.r_i)
  push!(record.dr²_w, rates.droplets); push!(record.dr²_i, rates.ice)
  return true
end

function (record::ParcelRecorder{T})(t::Real) where {T}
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
  return (mean_s_w = s_w, mean_s_i = mean_s_i(s_w, p), r_w = state.r_w, r_i = state.r_i)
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
    EnsembleRecorder(sim; t_stop, dt_save = sim.dt)

A Langevin rung's recording observation, and afterwards its result. As the callback of
[`run!`](@ref) it stores a snapshot of the run every `dt_save` [s] — a multiple of the run's `dt`,
as `t_stop` [s] is of `dt_save` — the initial instant included, and stops the run at `t_stop`:
the clock `t`, the deposited means `mean_s_w`, `mean_s_i`, and one column per snapshot of the
radii `r_w`, `r_i` [m] and the fluctuations `fluct_s_w_w`, `fluct_s_w_i` at the droplets and the
ice, and `fluct_s_w` at the tracers (`nothing` on the stationary rung, which has none — the
contents follow the configuration). Afterwards read the series, or call it at a time, `record(t)`,
for the state **linearly interpolated** between the two snapshots bracketing `t` (the run has no
state between them), as `(; mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w)`,
the means reconstructed from the interpolated radii.

The arguments are:
- `sim` — the Langevin [`Simulation`](@ref) to record; the recorder is sized to its ensemble and
  keeps its generator, for the reconstruction.
- `t_stop`, `dt_save` — the recording's length and cadence [s].

# Fields
- `t` — the snapshots' instants [s] (`Float64`, the clock); the rest are in the run's element type.
- `mean_s_w`, `mean_s_i` — the means, one entry per snapshot.
- `r_w`, `r_i`, `fluct_s_w_w`, `fluct_s_w_i`, `fluct_s_w` — the ensemble, one column per snapshot.
- `generator` — the run's [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator).

# Examples
```julia
sim = Simulation(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0), system; dt = 0.05)
record = EnsembleRecorder(sim; t_stop = 100.0, dt_save = 10.0)
run!(record, sim)
record.r_w[:, end]                   # every droplet's radius at t = 100 s
record(45.0).mean_s_w                # the mean supersaturation, interpolated
```
"""
struct EnsembleRecorder{T, G, S}
  generator   :: G
  save_every  :: Int
  n_steps     :: Int
  t           :: Vector{Float64}
  mean_s_w    :: Vector{T}
  mean_s_i    :: Vector{T}
  r_w         :: Matrix{T}
  r_i         :: Matrix{T}
  fluct_s_w_w :: Matrix{T}
  fluct_s_w_i :: Matrix{T}
  fluct_s_w   :: S               # the tracers' columns, or `nothing` on the stationary rung
end

function EnsembleRecorder(sim::Simulation{<:LangevinModel}; t_stop, dt_save = sim.dt)
  save_every, n_saves = _cadence(t_stop, sim.dt, dt_save)
  x = sim.state
  T = eltype(x.droplets.r)
  N_t = n_saves + 1
  columns(v) = Matrix{T}(undef, length(v), N_t)
  tracers = x.tracers === nothing ? nothing : columns(x.tracers.fluct_s_w)
  return EnsembleRecorder(sim.generator, save_every, save_every * n_saves, zeros(N_t), zeros(T, N_t), zeros(T, N_t),
                          columns(x.droplets.r), columns(x.ice.r), columns(x.droplets.fluct_s_w), columns(x.ice.fluct_s_w), tracers)
end

# A snapshot at every `save_every`-th iteration into column k ÷ save_every + 1 (the initial
# instant included), stopping after n_saves · save_every.
function (record::EnsembleRecorder)(sim::Simulation{<:LangevinModel})
  k = current_step(sim)
  if k % record.save_every == 0
    j = k ÷ record.save_every + 1
    x = sim.state
    record.t[j] = current_time(sim)                                 # the clock, not a nominal j·dt_save
    record.mean_s_w[j] = mean_s_w(sim.cache); record.mean_s_i[j] = mean_s_i(sim.cache)
    record.r_w[:, j] .= x.droplets.r; record.r_i[:, j] .= x.ice.r
    record.fluct_s_w_w[:, j] .= x.droplets.fluct_s_w; record.fluct_s_w_i[:, j] .= x.ice.fluct_s_w
    record.fluct_s_w === nothing || (record.fluct_s_w[:, j] .= x.tracers.fluct_s_w)
  end
  return k < record.n_steps
end

function (record::EnsembleRecorder{T})(t::Real) where {T}
  k, θ = _bracket(record.t, t)
  θ = T(θ)                                                       # the interpolant in the run's element type
  lerp(A) = @views (1 - θ) .* A[:, k] .+ θ .* A[:, k + 1]
  r_w, r_i = lerp(record.r_w), lerp(record.r_i)
  fluct_s_w_w, fluct_s_w_i = lerp(record.fluct_s_w_w), lerp(record.fluct_s_w_i)
  fluct_s_w = record.fluct_s_w === nothing ? nothing : lerp(record.fluct_s_w)
  tracers = fluct_s_w === nothing ? nothing : TracerSamples(fluct_s_w)
  state = EnsembleState(PhaseSamples(r_w, fluct_s_w_w), PhaseSamples(r_i, fluct_s_w_i), tracers)
  p = record.generator.conditions
  s_w = mean_s_w(state, t, p, record.generator.s_w_inv)
  return (mean_s_w = s_w, mean_s_i = mean_s_i(s_w, p), r_w = r_w, r_i = r_i,
          fluct_s_w_w = fluct_s_w_w, fluct_s_w_i = fluct_s_w_i, fluct_s_w = fluct_s_w)
end


"""
    simulate(::ParcelModel, system; stop = GlaciationCriterion(), t_stop = Inf, kwargs...)
    simulate(::StationaryLangevin, system; t_stop, dt, dt_save = dt, kwargs...)
    simulate(::NonstationaryLangevin, system; t_stop, dt, dt_save = dt, kwargs...)

Realize `system` (a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)) at the rung of the
model and hand back the recording — one line of sugar over the run layer: a [`Simulation`](@ref)
assembled with `kwargs` (the rung's, as for `Simulation`), recorded by [`run!`](@ref) under the
rung's recorder, which is returned. The parcel runs under the criterion `stop` (a callback on the
run, `nothing` for none) and lands on `t_stop` [s] if it gets there, every accepted step recorded
into a [`ParcelRecorder`](@ref); a Langevin rung runs to `t_stop` with a snapshot every `dt_save`
[s] into an [`EnsembleRecorder`](@ref). The recording reproduces the hand-run loop bitwise.

The arguments are:
- `model`, `system` — the rung and the scenario.
- `stop`, `t_stop` — the parcel's criterion and time budget.
- `t_stop`, `dt`, `dt_save` — a Langevin run's length, fixed step and storage cadence [s].
- `kwargs` — forwarded to [`Simulation`](@ref): `scheme`, `reltol`, `abstol` on the parcel;
  `scheme`, `rng` on a Langevin rung.

# Examples
```julia
parcel = simulate(ParcelModel(), system)                            # to glaciation
parcel.t[end]
ensemble = simulate(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0),
                    system; t_stop = 100.0, dt = 0.05, dt_save = 10.0)
ensemble(45.0).mean_s_w
```
"""
function simulate(model::ParcelModel, system::CloudSystem; stop = GlaciationCriterion(), t_stop = Inf, kwargs...)
  sim = Simulation(model, system; kwargs...)
  return _record!(ParcelRecorder(sim), stop === nothing ? Returns(true) : stop, sim, t_stop)
end

function simulate(model::LangevinModel, system::CloudSystem; t_stop, dt, dt_save = dt, kwargs...)
  sim = Simulation(model, system; dt, kwargs...)
  record = EnsembleRecorder(sim; t_stop, dt_save)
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

end # module SimulationRun
