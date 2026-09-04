"""
The interchangeable time-stepping schemes of the Langevin rungs, concrete `AbstractIntegrator`
subtypes dispatched by [`step!`](@ref). Both are of the **exponential** family: the linear
relaxation of the supersaturation fluctuations — an Ornstein–Uhlenbeck process — is advanced
*exactly*, through its flow map ``\\mathrm{e}^{\\lambda \\Delta t}`` and the matching exact Gaussian
increment, with no stability restriction; only the growth of the radii and the conditional-rate
sink are advanced explicitly, by a Runge–Kutta stage combination.

- [`AbstractIntegrator`](@ref) — the scheme supertype a run's `scheme` is chosen from.
- [`ExponentialHeun`](@ref), [`ExponentialEuler`](@ref) — the schemes: the two-stage Heun (the
  default, second order in the explicit part) and the one-stage Euler (first order, one evaluation
  per step; the comparison scheme).
- [`IntegratorBuffers`](@ref), [`allocate_buffers`](@ref) — the preallocated per-step registers.
- [`step!`](@ref) — advance the ensemble one timestep.
- [`deposit!`](@ref GBGCloudPhysics.Cache.deposit!) — close the iteration (in `Cache`).
"""
module Propagator

using Random: randn!, AbstractRNG, default_rng

using ..State: PhaseSamples, TracerSamples, EnsembleState
using ..Observables: mean_s_w, mean_s_i
using ..Generator: LangevinGenerator, StationaryFluctuations,
                   growth_rhs!, fluctuation_sink!, estimate_closure, relaxation_rate, noise_amplitude
using ..Cache: EnsembleCache, growth_rates, fluctuation_drift, conditional_rates, tracer_variance,
               take_closure!, take_drift!, advance_epoch!

export AbstractIntegrator, ExponentialHeun, ExponentialEuler, IntegratorBuffers, allocate_buffers, step!


"""
    AbstractIntegrator

Supertype of the time-stepping schemes. A scheme implements
[`step!`](@ref)`(scheme, state, generator, buffers, cache, t, dt; rng)`, advancing the ensemble
`state` by one timestep in place, and [`allocate_buffers`](@ref)`(scheme, state)`, building exactly
the registers it writes.
"""
abstract type AbstractIntegrator end

"""
    ExponentialHeun()

The two-stage exponential Heun scheme — the default. With ``\\lambda < 0`` the fluctuations'
relaxation rate ([`relaxation_rate`](@ref GBGCloudPhysics.Generator.relaxation_rate)),
``\\alpha = \\mathrm{e}^{\\lambda \\Delta t}`` its exact flow map over the step, ``b`` the noise
amplitude ([`noise_amplitude`](@ref GBGCloudPhysics.Generator.noise_amplitude)), ``F`` the growth
rate of a particle's log-radius and ``G`` the conditional-rate sink on its fluctuation (zero on the
stationary rung), one step of a particle's ``(\\ln r, s_\\text{w}')`` is

```math
\\begin{aligned}
\\ln r^{*} &= \\ln r_n + \\Delta t F_n, &
s^{*} &= \\alpha \\bigl(s_n + \\Delta t G_n\\bigr) + \\eta, \\\\
\\ln r_{n+1} &= \\ln r_n + \\tfrac{\\Delta t}{2}\\bigl(F_n + F^{*}\\bigr), &
s_{n+1} &= s^{*} + \\tfrac{\\Delta t}{2}\\bigl(G^{*} - \\alpha G_n\\bigr),
\\end{aligned}
```

with ``F_n``, ``G_n`` evaluated at the start of the step (read from the cache), ``F^{*}``, ``G^{*}``
at the predictor, and one Gaussian increment ``\\eta = b \\sqrt{(\\alpha^2 - 1)/(2\\lambda)}\\, \\xi``,
``\\xi \\sim \\mathcal{N}(0, 1)``, shared by the predictor and the corrector. The increment is the
exact Ornstein–Uhlenbeck transition over ``\\Delta t``: on the stationary rung, where ``G \\equiv 0``,
the fluctuation update is exact in distribution for *any* step, and only the radii carry
truncation error. Each stage reconstructs the parcel-mean supersaturations at its own state.

Two evaluations of the growth law (and of the closure) per step; one predictor register per state
array.
"""
struct ExponentialHeun <: AbstractIntegrator end

"""
    ExponentialEuler()

The one-stage exponential Euler scheme: the predictor of [`ExponentialHeun`](@ref) taken as the
update, ``\\ln r_{n+1} = \\ln r_n + \\Delta t F_n`` and ``s_{n+1} = \\alpha (s_n + \\Delta t G_n) + \\eta``
— first order in the explicit part, exact in the fluctuations' relaxation and noise. One
evaluation of the growth law per step and no predictor register (only the noise registers); the
scheme to compare the default against, and adequate when the growth is slow on the scale of the
step.
"""
struct ExponentialEuler <: AbstractIntegrator end


"""
    IntegratorBuffers

The preallocated per-step registers a scheme writes into, built per scheme by
[`allocate_buffers`](@ref)`(scheme, state)` so that a step allocates nothing at the ensemble's
scale — exactly that scheme's working set, an array another scheme would use left `nothing`.

Each array is a **register**: storage the scheme computes one stage into and overwrites at the
next, holding nothing a caller should read between steps. The first-stage growth rates and the
sink are not here — they are the cache's slots, which the scheme reads at its first stage and the
closing deposit refills.

# Fields
- `predictor` — the predictor state ``(\\ln r^{*}, s^{*})``, an
  [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState) of registers shaped like the state;
  [`ExponentialHeun`](@ref) only, else `nothing`.
- `noise` — the named tuple `(; droplets, ice, tracers)` of registers the Gaussian increments are
  drawn into (`tracers` is `nothing` on the stationary rung); [`ExponentialEuler`](@ref) only, else
  `nothing` (Heun draws its increment straight into the predictor).
"""
struct IntegratorBuffers{P, N}
  predictor :: P
  noise     :: N
end

"""
    allocate_buffers(scheme, state) -> IntegratorBuffers

Allocate the per-step registers `scheme` (an [`AbstractIntegrator`](@ref)) needs for the ensemble
`state`, dispatching on the concrete scheme so it allocates **exactly** its working set. A scheme
with no method here is a hard error; there is no over-allocating fallback.
"""
function allocate_buffers end

_similar_samples(x::PhaseSamples) = PhaseSamples(similar(x.ln_r), similar(x.fluct_s_w))
_similar_tracers(::Nothing) = nothing
_similar_tracers(x::TracerSamples) = TracerSamples(similar(x.fluct_s_w))

allocate_buffers(::ExponentialHeun, state::EnsembleState) =
  IntegratorBuffers(EnsembleState(_similar_samples(state.droplets), _similar_samples(state.ice),
                                  _similar_tracers(state.tracers)), nothing)

allocate_buffers(::ExponentialEuler, state::EnsembleState) =
  IntegratorBuffers(nothing, (droplets = similar(state.droplets.fluct_s_w), ice = similar(state.ice.fluct_s_w),
                              tracers = state.tracers === nothing ? nothing : similar(state.tracers.fluct_s_w)))


# The exact Ornstein–Uhlenbeck transition over dt: the flow map α = exp(λ dt) of the relaxation and
# the standard deviation of the matching Gaussian increment, √(b² (α² − 1)/(2λ)), for λ < 0.
function _relaxation(generator::LangevinGenerator, b, dt)
  λ = relaxation_rate(generator)
  α = exp(λ * dt)
  return α, b * sqrt((α^2 - 1) / (2λ))
end

# The noise amplitude of this step: the stationary rung's constant, or scalar arithmetic on the
# deposited tracer variance.
_noise_amplitude(generator::LangevinGenerator{<:Any, StationaryFluctuations}, cache) = noise_amplitude(generator, nothing)
_noise_amplitude(generator::LangevinGenerator, cache) = noise_amplitude(generator, tracer_variance(cache))


"""
    step!(scheme, state, generator, buffers, cache, t, dt; rng = Random.default_rng())

Advance the ensemble `state` (an [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)) from
time `t` by one timestep `dt` [s] in place, under the concrete `scheme` (see
[`ExponentialHeun`](@ref), [`ExponentialEuler`](@ref)).

The arguments are:
- `scheme` — the stateless dispatch tag naming the scheme.
- `state` — the ensemble this call mutates.
- `generator` — the [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator): the
  equations of motion, their conditions, and the closure.
- `buffers` — the scheme's [`IntegratorBuffers`](@ref).
- `cache` — the run's [`EnsembleCache`](@ref GBGCloudPhysics.Cache.EnsembleCache).
- `t`, `dt` — the current time and the timestep.
- `rng` — the random stream the Gaussian increments are drawn from.

A scheme does only stage arithmetic: its first stage reads the deposited observables — the mean
supersaturations, the growth rates, the sink, the tracer variance — from `cache` (deposited by the
previous iteration's closing deposit; nothing is recomputed), evaluates any later stage through the
generator protocol, and advances the cache's epoch when it completes. A step alone leaves the cache
mid-iteration: the caller closes the iteration with
[`deposit!`](@ref GBGCloudPhysics.Cache.deposit!) — a hand-run loop is `step!` then `deposit!`.

Returns `state`.
"""
function step! end

function step!(::ExponentialHeun, state::EnsembleState, generator::LangevinGenerator,
               buffers::IntegratorBuffers, cache::EnsembleCache, t, dt; rng::AbstractRNG = default_rng())
  x, x★ = state, buffers.predictor
  T = eltype(x.droplets.ln_r)
  Δt = T(dt); half = Δt / 2
  α, c = _relaxation(generator, _noise_amplitude(generator, cache), Δt)
  F = growth_rates(cache)                                         # F_n, the deposited first stage
  nonstationary = x.tracers !== nothing
  G = nonstationary ? fluctuation_drift(cache) : nothing          # G_n, the deposited sink

  # ---- stage 1: the predictor. ξ is drawn straight into the predictor's fluctuation registers.
  x★.droplets.ln_r .= x.droplets.ln_r .+ Δt .* F.droplets
  x★.ice.ln_r      .= x.ice.ln_r      .+ Δt .* F.ice
  randn!(rng, x★.droplets.fluct_s_w); randn!(rng, x★.ice.fluct_s_w)
  if nonstationary
    randn!(rng, x★.tracers.fluct_s_w)
    x★.droplets.fluct_s_w .= α .* (x.droplets.fluct_s_w .+ Δt .* G.droplets) .+ c .* x★.droplets.fluct_s_w
    x★.ice.fluct_s_w      .= α .* (x.ice.fluct_s_w      .+ Δt .* G.ice)      .+ c .* x★.ice.fluct_s_w
    x★.tracers.fluct_s_w  .= α .* (x.tracers.fluct_s_w  .+ Δt .* G.tracers)  .+ c .* x★.tracers.fluct_s_w
  else
    x★.droplets.fluct_s_w .= α .* x.droplets.fluct_s_w .+ c .* x★.droplets.fluct_s_w
    x★.ice.fluct_s_w      .= α .* x.ice.fluct_s_w      .+ c .* x★.ice.fluct_s_w
  end

  # ---- stage 2: the corrector at the predictor state (means and closure reconstructed there).
  s_w★ = mean_s_w(x★, t + Δt, generator.conditions)
  s_i★ = mean_s_i(s_w★, generator.conditions)
  closure★ = nonstationary ? (take_closure!(cache); estimate_closure(generator, x★, s_w★, s_i★)) : nothing
  # The radii: bank the first stage, then form F* over the predictor's own log-radius registers
  # (elementwise, so the read and the write of each entry do not interfere) and add it.
  x.droplets.ln_r .+= half .* F.droplets
  x.ice.ln_r      .+= half .* F.ice
  growth_rhs!(x★, generator, x★, s_w★, s_i★)                          # x★.ln_r now holds F*
  x.droplets.ln_r .+= half .* x★.droplets.ln_r
  x.ice.ln_r      .+= half .* x★.ice.ln_r
  # The fluctuations: s_{n+1} = s* + (Δt/2)(G* − α G_n). G_n is consumed first, freeing its slots
  # for G*, which the sink verb forms over them (taken as scratch until the closing deposit).
  if nonstationary
    x.droplets.fluct_s_w .= x★.droplets.fluct_s_w .- (half * α) .* G.droplets
    x.ice.fluct_s_w      .= x★.ice.fluct_s_w      .- (half * α) .* G.ice
    x.tracers.fluct_s_w  .= x★.tracers.fluct_s_w  .- (half * α) .* G.tracers
    G★ = take_drift!(cache)
    fluctuation_sink!(EnsembleState(PhaseSamples(nothing, G★.droplets), PhaseSamples(nothing, G★.ice),
                                    TracerSamples(G★.tracers)), generator, x★, closure★)
    x.droplets.fluct_s_w .+= half .* G★.droplets
    x.ice.fluct_s_w      .+= half .* G★.ice
    x.tracers.fluct_s_w  .+= half .* G★.tracers
  else
    x.droplets.fluct_s_w .= x★.droplets.fluct_s_w
    x.ice.fluct_s_w      .= x★.ice.fluct_s_w
  end

  advance_epoch!(cache)                       # the step advanced the state — the cache goes stale
  return state
end

function step!(::ExponentialEuler, state::EnsembleState, generator::LangevinGenerator,
               buffers::IntegratorBuffers, cache::EnsembleCache, t, dt; rng::AbstractRNG = default_rng())
  x, ξ = state, buffers.noise
  T = eltype(x.droplets.ln_r)
  Δt = T(dt)
  α, c = _relaxation(generator, _noise_amplitude(generator, cache), Δt)
  F = growth_rates(cache)
  x.droplets.ln_r .+= Δt .* F.droplets
  x.ice.ln_r      .+= Δt .* F.ice
  randn!(rng, ξ.droplets); randn!(rng, ξ.ice)
  if x.tracers !== nothing
    G = fluctuation_drift(cache)
    randn!(rng, ξ.tracers)
    x.droplets.fluct_s_w .= α .* (x.droplets.fluct_s_w .+ Δt .* G.droplets) .+ c .* ξ.droplets
    x.ice.fluct_s_w      .= α .* (x.ice.fluct_s_w      .+ Δt .* G.ice)      .+ c .* ξ.ice
    x.tracers.fluct_s_w  .= α .* (x.tracers.fluct_s_w  .+ Δt .* G.tracers)  .+ c .* ξ.tracers
  else
    x.droplets.fluct_s_w .= α .* x.droplets.fluct_s_w .+ c .* ξ.droplets
    x.ice.fluct_s_w      .= α .* x.ice.fluct_s_w      .+ c .* ξ.ice
  end
  advance_epoch!(cache)
  return state
end

end # module Propagator
