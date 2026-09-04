"""
The run layer: a [`Simulation`](@ref) bundles everything the next iteration needs — the rung's
model, its state, generator, cache, the scheme with its registers, the step control or the fixed
step, the random stream, and the clock — and [`advance!`](@ref) / [`run!`](@ref) own the time
loop. The loop is **observation-first**: after every iteration, and once at the initial instant,
the caller's callback reads the run (the state through `sim.state`, the deposited observables
through `sim.cache`) and its return decides whether the run continues — stopping is the caller's
decision on observables, never a run option; [`GlaciationCriterion`](@ref) is the packaged one,
valid on every rung. The `simulate` methods of the rungs are sugar over this layer: a recording
callback over the cache. The layer holds no physics or numerics of its own. See
`docs/ARCHITECTURE.md` §9 and decision 19.

- [`Simulation`](@ref) — assemble a run from a model and a `CloudSystem`, with defaults.
- [`advance!`](@ref), [`run!`](@ref) — one iteration; observe and advance until the callback stops.
- [`GlaciationCriterion`](@ref) — the packaged observation that stops a run at glaciation.
- [`current_time`](@ref), [`current_step`](@ref) — the clock.
"""
module SimulationRun

using Random: AbstractRNG, default_rng, randn
using Statistics: mean

using ..Systems: CloudSystem
using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState
using ..Observables: mean_s_w, mean_s_i
using ..Generator: ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear
using ..Cache: ParcelCache, EnsembleCache, deposit!, check_deposits, advance_epoch!, growth_rates
using ..Propagator: AbstractIntegrator, ExponentialHeun, RosenbrockW34, allocate_buffers, step!, step,
                    StepController, error_norm, initial_step, step_factor!, accept_step!, reject_step!
using ..ParcelModels: ParcelModel, ParcelSolution, _crosses, _land_on_cutoff
using ..StatisticalModels: StationaryLangevin, NonstationaryLangevin,
                           StationaryLangevinSolution, NonstationaryLangevinSolution
import ..Systems: simulate

export Simulation, advance!, run!, GlaciationCriterion, current_time, current_step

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

- **Parcel** — `scheme = RosenbrockW34()`, `reltol = 1e-8`, `abstol = 1e-6`: the scheme and the
  tolerances of its embedded-error step control. The state is the parcel means at the phases'
  initial radii.
- **Langevin** — `dt` (required, the fixed timestep [s]), `scheme = ExponentialHeun()`,
  `rng = Random.default_rng()` (the stream the ensemble is sampled from and the noise is drawn
  from), and for the nonstationary rung `fast_condensation_model = false` (the linear closure
  instead of the kernel-density one). The state is the ensemble sampled from the monodisperse
  populations, the fluctuations drawn Gaussian with the model's ``\\sigma_{s_\\text{w}}``.

A `Simulation` is a **container, not a reading surface**: read the state through `sim.state` and
the deposited observables through `sim.cache`, each with the accessor that owns it —
`mean_s_w(sim.cache)`, `growth_rates(sim.cache)`, `sim.state.droplets.ln_r`, … — and the clock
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
                    scheme::AbstractIntegrator = RosenbrockW34(), reltol = 1e-8, abstol = 1e-6)
  generator = ParcelGenerator(system)
  p = generator.conditions
  state = ParcelState(log(p.r_w_initial), log(p.r_i_initial))
  cache = ParcelCache(state, generator, 0.0)                      # the seeding deposit
  controller = StepController(; reltol, abstol, order = 3)
  dt = initial_step(generator, state, cache, 0.0; abstol, reltol, order = 3)
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, controller,
                    nothing, Float64(dt), Clock(0.0, 0))
end

function Simulation(model::StationaryLangevin, system::CloudSystem;
                    dt, scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  dt > 0 || throw(ArgumentError("`dt` must be positive, got $dt"))
  r_w = fill(system.phases.droplets.r, model.N_w)
  r_i = fill(system.phases.ice.r,      model.N_i)
  state = EnsembleState(PhaseSamples(log.(r_w), model.σ_s_w * randn(rng, model.N_w)),
                        PhaseSamples(log.(r_i), model.σ_s_w * randn(rng, model.N_i)), nothing)
  generator = LangevinGenerator(system, StationaryFluctuations(), r_w, r_i;
                                σ_s_w = model.σ_s_w, τ_s_w = model.τ_s_w)
  cache = EnsembleCache(state, generator, 0.0)                    # the seeding deposit
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, nothing,
                    rng, Float64(dt), Clock(0.0, 0))
end

function Simulation(model::NonstationaryLangevin, system::CloudSystem;
                    dt, fast_condensation_model::Bool = false,
                    scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  dt > 0 || throw(ArgumentError("`dt` must be positive, got $dt"))
  r_w = fill(system.phases.droplets.r, model.N_w)
  r_i = fill(system.phases.ice.r,      model.N_i)
  fluct_s_w_w = model.σ_s_w * randn(rng, model.N_w)
  fluct_s_w_i = model.σ_s_w * randn(rng, model.N_i)
  fluct_s_w   = model.σ_s_w * randn(rng, model.N)
  fluct_s_w   = fluct_s_w .- mean(fluct_s_w)
  state = EnsembleState(PhaseSamples(log.(r_w), fluct_s_w_w), PhaseSamples(log.(r_i), fluct_s_w_i),
                        TracerSamples(fluct_s_w))
  closure = fast_condensation_model ? ConditionalRatesLinear() : ConditionalRatesKDE()
  generator = LangevinGenerator(system, closure, r_w, r_i;
                                σ_s_w = model.σ_s_w, τ_s_w = model.τ_s_w, τ_ε_s_w = model.τ_ε_s_w)
  cache = EnsembleCache(state, generator, 0.0)                    # the seeding deposit
  return Simulation(model, state, generator, cache, allocate_buffers(scheme, state), scheme, nothing,
                    rng, Float64(dt), Clock(0.0, 0))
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
rejected and shortened until its embedded error passes the tolerances, a cutoff crossing is
located by bisection and landed on, the closing deposit is made, and the next proposal recorded —
so one iteration may cost several attempts. Pass `dt` to take that step regardless of the error
estimate (a convergence study; no control then), and `t_stop` to clip the step so the run never
advances past that time — the way a caller lands exactly on a time budget.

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
  attempts = 0
  while true
    proposal, error = step(sim.scheme, x, generator, sim.buffers, cache, t, Δt)
    err = error_norm(error, x, proposal, controller.abstol, controller.reltol)
    q = step_factor!(controller, err)
    if err ≤ 1 || dt !== nothing
      crossing = _crosses(x, proposal, p.ln_r_min)
      taken = Δt
      if crossing
        taken, proposal = _land_on_cutoff(sim.scheme, x, generator, sim.buffers, cache, t, Δt, p.ln_r_min)
      end
      sim.state = proposal
      sim.clock.time = t + taken
      sim.clock.step += 1
      advance_epoch!(cache)
      deposit!(cache, proposal, generator, sim.clock.time)          # the closing deposit
      check_deposits(cache)
      dt === nothing && (sim.dt = accept_step!(controller, err, Δt, q))   # the controller judges the full step
      return sim
    end
    Δt = reject_step!(controller, Δt)
    (attempts += 1) < 10^4 || error("no step accepted in 10^4 attempts at t = $t; the tolerances are unreasonable")
  end
end

function advance!(sim::Simulation{<:LangevinModel}; dt = nothing, t_stop = Inf)
  Δt = dt === nothing ? sim.dt : Float64(dt)
  Δt = min(Δt, Float64(t_stop) - sim.clock.time)
  Δt > 0 || throw(ArgumentError("the timestep must be positive, got $Δt"))
  step!(sim.scheme, sim.state, sim.generator, sim.buffers, sim.cache, sim.clock.time, Δt; rng = sim.rng)
  sim.clock.time += Δt
  sim.clock.step += 1
  deposit!(sim.cache, sim.state, sim.generator, sim.clock.time)       # the closing deposit
  check_deposits(sim.cache)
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

Stopping is the observation's decision on observables, never a run option: a time budget compares
[`current_time`](@ref) against a target (pass the same target as `t_stop`, and the run lands on it
exactly); a step budget compares [`current_step`](@ref); glaciation is the packaged
[`GlaciationCriterion`](@ref).

# Examples
```julia
sim = Simulation(ParcelModel(), system)
run!(GlaciationCriterion(), sim)                     # to glaciation

radii = Float64[]
sim = Simulation(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0), system; dt = 0.05)
run!(sim; t_stop = 50.0) do s
  push!(radii, exp(mean_cubed_radius(s.cache, :droplets))^(1/3))   # ⟨r_w³⟩^{1/3} at every instant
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
    advance!(sim; kwargs...)
  end
  return sim
end


"""
    GlaciationCriterion(; t_max = 1e6)

The packaged observation that stops a run at **glaciation** — when the liquid is gone: on the
parcel, when the mean droplet radius has reached the evaporation cutoff ``r_\\text{min}``; on a
Langevin rung, when every sampled droplet has. It is the same criterion on every rung, read off
each rung's own state, and it gives up at `t_max` [s]. Pass it as the callback of [`run!`](@ref):
`run!(GlaciationCriterion(), sim)`.
"""
struct GlaciationCriterion
  t_max :: Float64
end
GlaciationCriterion(; t_max = 1e6) = GlaciationCriterion(Float64(t_max))

(criterion::GlaciationCriterion)(sim::Simulation) =
  !(glaciated(sim) || current_time(sim) ≥ criterion.t_max)

# Glaciation on each rung's own state: the mean droplet, or every sampled droplet, at the cutoff.
glaciated(sim::Simulation{<:ParcelModel}) = sim.state.ln_r_w ≤ sim.generator.conditions.ln_r_min
glaciated(sim::Simulation{<:LangevinModel}) = all(≤(sim.generator.conditions.ln_r_min), sim.state.droplets.ln_r)


#####################################################
#        `simulate`: the rungs' front doors         #
#####################################################

# The parcel's recording observation: every instant, the state and the deposited growth rates
# (the solution's interpolation derivatives). A plain function of the run, not a closure over
# loop locals — the loop is `run!`'s, and a boxed capture once cost the parcel 12× (decision 18).
struct ParcelRecorder
  t       :: Vector{Float64}
  ln_r_w  :: Vector{Float64}
  ln_r_i  :: Vector{Float64}
  dln_r_w :: Vector{Float64}
  dln_r_i :: Vector{Float64}
end
ParcelRecorder() = ParcelRecorder(Float64[], Float64[], Float64[], Float64[], Float64[])

function (record::ParcelRecorder)(sim::Simulation{<:ParcelModel})
  rates = growth_rates(sim.cache)
  push!(record.t, current_time(sim)); push!(record.ln_r_w, sim.state.ln_r_w); push!(record.ln_r_i, sim.state.ln_r_i)
  push!(record.dln_r_w, rates.droplets); push!(record.dln_r_i, rates.ice)
  return record
end

"""
    simulate(::ParcelModel, system; stop_condition = :glaciation, t_max = 1e6,
             scheme = RosenbrockW34(), reltol = 1e-8, abstol = 1e-6)

Solve the parcel model for `system` — [`Simulation`](@ref) assembled with these keywords and run by
[`run!`](@ref) under a recording observation. `stop_condition` is `:glaciation` (the default:
[`GlaciationCriterion`](@ref)`(; t_max)`, the run landing on the droplets' cutoff crossing exactly)
or `:t_max` (run to `t_max` [s], landing on it exactly, any cutoff crossing on the way located
and the phase frozen there). Every accepted step is recorded. Returns a
[`ParcelSolution`](@ref GBGCloudPhysics.ParcelModels.ParcelSolution).
"""
function simulate(model::ParcelModel, system::CloudSystem; stop_condition = :glaciation, t_max = 1e6,
                  scheme::AbstractIntegrator = RosenbrockW34(), reltol = 1e-8, abstol = 1e-6)
  stop_condition in (:glaciation, :t_max) ||
    throw(ArgumentError("`stop_condition` must be `:glaciation` or `:t_max`, got `$stop_condition`"))
  t_max > 0 || throw(ArgumentError("`t_max` must be positive, got $t_max"))
  sim = Simulation(model, system; scheme, reltol, abstol)
  record = ParcelRecorder()
  stop = stop_condition === :glaciation ? GlaciationCriterion(; t_max) : (s -> current_time(s) < t_max)
  run!(sim; t_stop = t_max) do s
    record(s)
    stop(s)
  end
  p = sim.generator.conditions
  s_w = [mean_s_w(ParcelState(record.ln_r_w[k], record.ln_r_i[k]), record.t[k], p) for k in eachindex(record.t)]
  s_i = mean_s_i.(s_w, Ref(p))
  return ParcelSolution(record.t, s_w, s_i, exp.(record.ln_r_w), exp.(record.ln_r_i), p,
                        record.ln_r_w, record.ln_r_i, record.dln_r_w, record.dln_r_i)
end


# The storage cadence of a Langevin run: `dt_save` a multiple of `dt`, `t_max` of `dt_save`.
function _cadence(t_max, dt, dt_save)
  dt > 0 || throw(ArgumentError("`dt` must be positive, got $dt"))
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
struct EnsembleRecorder{T}
  save_every :: Int
  n_steps    :: Int
  dt_save    :: Float64
  t          :: Vector{Float64}
  s_w        :: Vector{Float64}
  s_i        :: Vector{Float64}
  series     :: T                # (r_w, r_i, fluct_w, fluct_i[, tracers]) matrices, one column per snapshot
end

function (record::EnsembleRecorder)(sim::Simulation{<:LangevinModel})
  k = current_step(sim)
  if k % record.save_every == 0
    j = k ÷ record.save_every + 1
    x = sim.state
    record.t[j] = j == 1 ? 0.0 : (j - 1) * record.dt_save
    record.s_w[j] = mean_s_w(sim.cache); record.s_i[j] = mean_s_i(sim.cache)
    record.series.r_w[:, j] .= exp.(x.droplets.ln_r); record.series.r_i[:, j] .= exp.(x.ice.ln_r)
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
"""
function simulate(model::StationaryLangevin, system::CloudSystem;
                  t_max, dt, dt_save, scheme::AbstractIntegrator = ExponentialHeun(),
                  rng::AbstractRNG = default_rng())
  save_every, n_saves = _cadence(t_max, dt, dt_save)
  sim = Simulation(model, system; dt, scheme, rng)
  N_t = n_saves + 1
  series = (r_w = Matrix{Float64}(undef, model.N_w, N_t), r_i = Matrix{Float64}(undef, model.N_i, N_t),
            fluct_w = Matrix{Float64}(undef, model.N_w, N_t), fluct_i = Matrix{Float64}(undef, model.N_i, N_t))
  record = EnsembleRecorder(save_every, save_every * n_saves, Float64(dt_save), zeros(N_t), zeros(N_t), zeros(N_t), series)
  run!(record, sim)
  return StationaryLangevinSolution(record.t, record.s_w, record.s_i, series.r_w, series.r_i, series.fluct_w, series.fluct_i,
                                    sim.generator.conditions)
end

"""
    simulate(model::NonstationaryLangevin, system::CloudSystem;
             t_max, dt, dt_save, fast_condensation_model = false,
             scheme = ExponentialHeun(), rng = Random.default_rng())

Solve the Nonstationary Langevin Model for `system` — as the stationary form, with
`fast_condensation_model` selecting the linear closure over the kernel-density one. Returns a
[`NonstationaryLangevinSolution`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevinSolution).
"""
function simulate(model::NonstationaryLangevin, system::CloudSystem;
                  t_max, dt, dt_save, fast_condensation_model = false,
                  scheme::AbstractIntegrator = ExponentialHeun(), rng::AbstractRNG = default_rng())
  save_every, n_saves = _cadence(t_max, dt, dt_save)
  sim = Simulation(model, system; dt, fast_condensation_model, scheme, rng)
  N_t = n_saves + 1
  series = (r_w = Matrix{Float64}(undef, model.N_w, N_t), r_i = Matrix{Float64}(undef, model.N_i, N_t),
            fluct_w = Matrix{Float64}(undef, model.N_w, N_t), fluct_i = Matrix{Float64}(undef, model.N_i, N_t),
            tracers = Matrix{Float64}(undef, model.N, N_t))
  record = EnsembleRecorder(save_every, save_every * n_saves, Float64(dt_save), zeros(N_t), zeros(N_t), zeros(N_t), series)
  run!(record, sim)
  return NonstationaryLangevinSolution(record.t, record.s_w, record.s_i, series.r_w, series.r_i, series.fluct_w, series.fluct_i,
                                       series.tracers, sim.generator.conditions)
end

end # module SimulationRun
