"""
    Propagator

The interchangeable time-stepping schemes. Every scheme advances its state in place through
[`step!`](@ref): a Langevin scheme a particle ensemble, the parcel scheme the parcel state, keeping
the start so that a step its error estimate rejects can be undone.

Every scheme advances the growth in ``r^2``, the variable diffusional growth is linear in: the
uncorrected law's rate ``2 A_3 s`` does not depend on the radius at all, and complete evaporation is
a transversal crossing of zero rather than an approach at unbounded speed. The state itself is the
radius; a scheme squares it on entry and takes the root on exit.

The Langevin schemes are of the **exponential** family: the linear relaxation of the
supersaturation fluctuations — an Ornstein–Uhlenbeck process — is advanced *exactly*, through its
flow map ``\\mathrm{e}^{\\lambda \\Delta t}`` and the matching exact Gaussian increment, with no
stability restriction; the growth of the squared radii and the conditional-rate sink are advanced
explicitly, by a Runge–Kutta stage combination. The parcel scheme is **linearly implicit**, each
stage solving a ``2\\times2`` system with the Jacobian of the growth — which in ``r^2`` is the phase
relaxation alone for the uncorrected law, and carries the genuine stiffness of the Kelvin term near
activation once a curvature correction is composed in.

- [`AbstractIntegrator`](@ref) — the supertype of the schemes.
- [`IFHeun`](@ref), [`IFEuler`](@ref) — the Langevin schemes: the two-stage Heun
  (the default, second order in the explicit part) and the one-stage Euler (first order, one
  evaluation per step; the comparison scheme).
- [`RosenbrockW34`](@ref) — the parcel scheme: the Rosenbrock-W method ROS34PW1a of Rang &
  Angermann, order 3 with an embedded order-2 error estimate.
- [`LangevinBuffers`](@ref), [`ParcelBuffers`](@ref), [`allocate_buffers`](@ref) — the
  preallocated workspace a step writes into.
- [`step!`](@ref) — advance the state one timestep; [`order`](@ref) — the order a
  scheme declares for its step control.
- [`crosses`](@ref), [`land_on_crossing`](@ref) — did a parcel step carry a phase through complete
  evaporation, and the step length that lands exactly on it.
- [`StepController`](@ref), [`FixedStep`](@ref), [`CFLStep`](@ref) — the step policies of the
  parcel, the Langevin models and the DNS.
- [`error_norm`](@ref), [`initial_step`](@ref) — the embedded-error step
  control of the parcel: the tolerance-weighted error norm, the PI controller, and the first step.
- [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) — store the observables at the new state,
  which a step leaves for you to do.

A direct numerical simulation advances its fields with an integrating-factor scheme — the
diffusive part exactly, the nonlinear term by a Runge–Kutta stage combination — and its particles
with an Adams scheme on the velocity sampled along their paths:
- [`IFLowStorageRK3`](@ref), [`IFLowStorageRK4`](@ref) — the
  field schemes (the low-storage third-order workhorse; its fourth-order sibling in the same two
  stage arrays; the Shu–Osher SSPRK3 as arranged in the DNS code TurTLE, for code-to-code
  comparison; a two-stage Heun, imaginary-axis unstable); [`recommended_cfl`](@ref) — a scheme's
  advective-CFL ceiling.
- [`FieldIntegratorBuffers`](@ref), [`DNSBuffers`](@ref), [`PhaseBuffers`](@ref) — the per-step
  working storage of the fields, of a cloud's fields and radii, and of one phase's particles.
- [`AbstractParticleIntegrator`](@ref) — the particle scheme, [`AB`](@ref); [`advect!`](@ref)
  advances the trajectories one step.
"""
module Propagator

using Random: randn!, AbstractRNG, default_rng
using Statistics: mean
using GBGPeriodicFields

using ..SimulationDomain: FixedDomain, _retained_nyquist_fraction, DealiasingStrategy,
                          new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical
using ..Observables: max_speed, vorticity_physical!, mean_water_supersaturation
using ..State: ParcelState, PhaseSample, LangevinState,
               ResolvedFields, PhaseParticles, ParticleTrail, ParticleTraversal, _order, DNSState
import ..State: trail_capacity
using ..Generator: ParcelGenerator, LangevinGenerator, stage_growth_rates, rhs!, fluctuation_transition, noise_correction,
                   ResolvedGenerator, prepare!, finalize!, velocity_rhs!, scalar_rhs!,
                   velocity_integrating_factor, scalar_integrating_factor,
                   DNSGenerator, particle_growth_rates!, add_supersaturation_depletion!, add_depletion_linear_term!
# One generic closes an advance on every model and on both sides of a DNS run — the field step's and
# the particle step's — because it is one concept: deposit what the advance has just made measurable.
import ..Generator: deposit!
# The model values' keyword constructors are defined here, where their default schemes are.
import ..Generator: ParcelModel, StationaryLangevin, NonstationaryLangevin, DNS
using ..SimulationDomain: TwoThirds
using ..Cache: LangevinCache, ParcelCache, growth_rates, growth_jacobian, fluctuation_drift, conditional_rates,
               tracer_variance, take_closure!, take_drift!, advance_epoch!,
               ObservablesCache, velocity_physical, vorticity_physical, scalar_physical, advance_fields_epoch!,
               take_velocity!, take_vorticity!, take_scalar!,
               deposit_velocity!, deposit_vorticity!, deposit_scalar!, deposit_max_speed!,
               trails_for_particle_step, deposit_velocity_at_particles!,
               advance_particles_epoch!, _any_trail,
               velocity_at_droplets_trail, velocity_at_ice_trail,
               water_supersaturation_at_droplets_trail, water_supersaturation_at_ice_trail

export AbstractIntegrator, IFHeun, IFEuler, RosenbrockW34,
       LangevinBuffers, ParcelBuffers, allocate_buffers, step!, order, crosses, land_on_crossing,
       StepController, FixedStep, CFLStep, error_norm, initial_step,
       IFLowStorageRK3, IFLowStorageRK4, FieldIntegratorBuffers, recommended_cfl, deposit!,
       AbstractParticleIntegrator, AB, advect!,
       DNSBuffers, PhaseBuffers


"""
    AbstractIntegrator

Supertype of the time-stepping schemes. A Langevin scheme implements
[`step!`](@ref)`(scheme, state, generator, buffers, cache, t, dt; rng)`, advancing the ensemble
`state` by one timestep in place; a parcel scheme implements
[`step!`](@ref)`(scheme, state, generator, buffers, cache, dt)`, advancing the parcel state in
place and returning its error estimate. Every scheme implements [`allocate_buffers`](@ref)`(scheme, state)`,
building exactly the workspace arrays it writes into.
"""
abstract type AbstractIntegrator end

"""
    IFHeun()

The two-stage integrating-factor (exponential) Heun scheme — the default. With ``\\lambda < 0`` the fluctuations'
relaxation rate ([`relaxation_rate`](@ref GBGCloudPhysics.Generator.relaxation_rate)),
``\\alpha = \\mathrm{e}^{\\lambda \\Delta t}`` its exact flow map over the step, ``b`` the noise
amplitude ([`noise_amplitude`](@ref GBGCloudPhysics.Generator.noise_amplitude)), ``F`` the growth
rate ``\\mathrm{d}r^2/\\mathrm{d}t`` of a particle's squared radius and ``G`` the conditional-rate
sink on its fluctuation (zero in the stationary model), one step of a particle's
``(r^2, s_\\text{w}')`` is

```math
\\begin{aligned}
(r^{*})^2 &= r_n^2 + \\Delta t F_n, &
s^{*} &= \\alpha \\bigl(s_n + \\Delta t G_n\\bigr) + \\eta, \\\\
r_{n+1}^2 &= r_n^2 + \\tfrac{\\Delta t}{2}\\bigl(F_n + F^{*}\\bigr), &
s_{n+1} &= s^{*} + \\tfrac{\\Delta t}{2}\\bigl(G^{*} - \\alpha G_n\\bigr) + (\\gamma_n - 1)\\, \\eta,
\\end{aligned}
```

with ``F_n``, ``G_n`` evaluated at the start of the step (already computed and stored in the cache by
the previous step), ``F^{*}``, ``G^{*}`` the whole right-hand side at the predictor, evaluated afresh
at the predictor's radii and its height ``h + u_\\text{vert} \\Delta t``, and one Gaussian increment ``\\eta = c\\, \\xi``,
``\\xi \\sim \\mathcal{N}(0, 1)``, shared by the predictor and the corrector, which scales it by
``\\gamma_n`` ([`noise_correction`](@ref GBGCloudPhysics.Generator.noise_correction) at the step's
start: 1 on the stationary model; on the nonstationary model the factor that keeps the variance
second order while the sink drains it within the step). On the tracers of the
nonstationary model the increments are drawn with their sample mean over the tracers removed, as
the sink is, so that the tracers' mean fluctuation stays exactly zero.

Both ``\\alpha`` and the increment's scale ``c`` come from
[`fluctuation_transition`](@ref GBGCloudPhysics.Generator.fluctuation_transition): in the stationary
model ``c = b \\sqrt{(\\alpha^2 - 1)/(2\\lambda)}``, the exact Ornstein–Uhlenbeck increment at the
fluctuations' stationary variance; under a nonstationary closure, whose variance decays over the
step, it is instead the scale that carries that decaying variance exactly across the step — holding
``b`` fixed over the step would be only first order there. A squared radius that would fall below
zero lands on zero, where the particle has evaporated and its rate is zero: a particle whose
predictor reaches zero ends the step at zero, and one whose corrected ``r^2`` would pass zero lands
there. At a constant rate a particle so lands at the end of the step in which it crosses, half a
step late on average.

Both channels are then exact in their own exactly-integrable part. The increment is the exact
Ornstein–Uhlenbeck transition over ``\\Delta t``: in the stationary model, where ``G \\equiv 0``, the
fluctuation update is exact in distribution for *any* step. The growth is exact for the uncorrected
law at constant supersaturation, where ``F`` is constant and ``r^2`` is linear in ``t``, for any step
as well; what remains is the truncation error of the coupling — the variation of the supersaturation
a particle sees within the step — which is what the corrector is second order in. The mean
supersaturation of the predictor and of the new state is the closed form at their radii and height,
which the step writes into each; it is never stepped.

Two evaluations of the growth law (and of the closure) per step; the workspace is one predictor
array per state array, one array of increments per fluctuation array and one growth-rate array per
condensed phase.
"""
struct IFHeun <: AbstractIntegrator end

"""
    IFEuler()

The one-stage integrating-factor (exponential) Euler scheme: the predictor of [`IFHeun`](@ref) taken as the
update, ``r_{n+1}^2 = r_n^2 + \\Delta t F_n`` and ``s_{n+1} = \\alpha (s_n + \\Delta t G_n) + \\eta``
— first order in the explicit part, exact in the fluctuations' relaxation and noise. One
evaluation of the growth law per step, and no predictor array in the workspace (only the arrays the
Gaussian increments are drawn into); the scheme to compare the default against, and adequate when
the growth is slow on the scale of the step.
"""
struct IFEuler <: AbstractIntegrator end


"""
    LangevinBuffers

The preallocated workspace a scheme writes into, built per scheme by
[`allocate_buffers`](@ref)`(scheme, state)` so that a step allocates nothing at the ensemble's
scale: exactly the arrays that scheme needs, with an array only another scheme would use left
`nothing`.

These are the arrays the scheme computes into: one stage is written into an array and the next stage
overwrites it, so the workspace holds nothing you should read between steps.

# Fields
- `predictor` — the predictor state ``(r^{*}, s^{*})``, an
  [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState) of arrays shaped like the state;
  [`IFHeun`](@ref) only, else `nothing`.
- `noise` — the named tuple `(; droplets, ice, tracers)` of arrays the Gaussian increments are
  drawn into (`tracers` is `nothing` in the stationary model); [`IFHeun`](@ref) keeps them for its
  corrector.
- `rhs` — the named tuple `(; droplets, ice)` of arrays the corrector's growth rates are written
  into (the sink part of the corrector's right-hand side is written into the cache's drift entries,
  which the scheme overwrites part-way through the step); [`IFHeun`](@ref) only, else
  `nothing`.
"""
struct LangevinBuffers{P, N, R}
  predictor :: P
  noise     :: N
  rhs       :: R
end

"""
    allocate_buffers(scheme, state) -> LangevinBuffers

Allocate the workspace `scheme` (an [`AbstractIntegrator`](@ref)) needs for `state`. Each scheme
builds **exactly** the arrays it writes into, and the two Langevin schemes need different ones:
handing the workspace of [`IFHeun`](@ref) to [`IFEuler`](@ref), or the other way
round, makes [`step!`](@ref) throw an `ArgumentError`. The parcel scheme [`RosenbrockW34`](@ref)
writes into no arrays at all: its workspace is the [`ParcelBuffers`](@ref), three parcel states. Asking
for the workspace of a scheme that has no method here is an error.
"""
function allocate_buffers end

_similar_samples(::Nothing) = nothing
_similar_samples(x::PhaseSample) = PhaseSample(x.r === nothing ? nothing : similar(x.r), similar(x.fluct_s_w), x.n)

_similar_radii(::Nothing) = nothing
_similar_radii(x::PhaseSample) = similar(x.r)
_similar_fluctuations(::Nothing) = nothing
_similar_fluctuations(x::PhaseSample) = similar(x.fluct_s_w)

_noise_arrays(state) = (droplets = _similar_fluctuations(state.droplets), ice = _similar_fluctuations(state.ice),
                        tracers = _similar_fluctuations(state.tracers))

allocate_buffers(::IFHeun, state::LangevinState) =
  LangevinBuffers(LangevinState(_similar_samples(state.droplets), _similar_samples(state.ice),
                                         _similar_samples(state.tracers), state.mean_s_w, state.h, state.u_vert),
                    _noise_arrays(state), (droplets = _similar_radii(state.droplets), ice = _similar_radii(state.ice)))

allocate_buffers(::IFEuler, state::LangevinState) = LangevinBuffers(nothing, _noise_arrays(state), nothing)


# One step of the growth channel. The schemes advance r² — the variable diffusional growth is
# linear in — and return the radius: r_{n+1} = √(r_n² + Δy), landing exactly on zero when the
# increment would take it below. A particle reaching r = 0 has evaporated, and the arithmetic says
# so in one comparison; there is no overshoot to absorb, because r² has no stiffness to overshoot
# (decision 22), and no cutoff radius to land on (decision 23). A vanished particle has Δy = 0 and
# stays.
_advance_radius(r, Δy) = (y = muladd(r, r, Δy); y > 0 ? sqrt(y) : zero(y))

# The per-phase operations of the Langevin schemes, each a no-op on an absent phase (`nothing`), so
# that the schemes read as one line per phase. Each writes the expression the scheme would write.
# The radii advanced over Δt at the growth rate F, or at the mean of the rates F and R.
_advance_radii!(::Nothing, x, Δt, F) = nothing
_advance_radii!(dest::PhaseSample, x::PhaseSample, Δt, F) = (dest.r .= _advance_radius.(x.r, Δt .* F); nothing)
# The corrector: a particle whose predictor landed on zero ends the step there; it is not revived
# by the trapezoid, whose second rate, the law's at r = 0, is zero (decision 49).
_advance_radii!(::Nothing, x, x★, half, F, R) = nothing
_advance_radii!(dest::PhaseSample, x::PhaseSample, x★::PhaseSample, half, F, R) =
  (dest.r .= _corrected_radius.(x.r, x★.r, half .* (F .+ R)); nothing)
_corrected_radius(r, r★, Δy) = r★ > 0 ? _advance_radius(r, Δy) : zero(r)
# The Gaussian increments drawn into a phase's fluctuation array; the tracers' are centred, their
# sample mean removed, so that the noise moves no mean: the tracers' ⟨s'⟩ stays zero. Centring
# leaves the sample variance (N − 1 in the denominator) an unbiased estimate of the increment's.
_draw!(rng, ::Nothing) = nothing
_draw!(rng, ξ::AbstractArray) = (randn!(rng, ξ); nothing)
_draw_centred!(rng, ::Nothing) = nothing
_draw_centred!(rng, ξ::AbstractArray) = (randn!(rng, ξ); ξ .-= mean(ξ); nothing)
# The exact transition of the fluctuations: decay α of the start `s` (with its sink G over Δt on the
# nonstationary model) plus the increment `c ξ`, ξ already in `dest`'s array or given.
_transition!(::Nothing, s, α, c, Δt, G, ξ) = nothing
_transition!(dest::AbstractArray, s::AbstractArray, α, c, Δt, ::Nothing, ξ) = (dest .= α .* s .+ c .* ξ; nothing)
_transition!(dest::AbstractArray, s::AbstractArray, α, c, Δt, G::AbstractArray, ξ) = (dest .= α .* (s .+ Δt .* G) .+ c .* ξ; nothing)
# The fluctuation's start for the corrector: the predictor's less the first half of its sink, with
# the increment rescaled by the noise correction c (the term (c − 1) noise ξ; none when c = 1).
_corrector_start!(::Nothing, x★, halfα, G, δ, ξ) = nothing
_corrector_start!(dest::AbstractArray, x★::AbstractArray, halfα, ::Nothing, δ, ξ) = (dest .= x★; nothing)
_corrector_start!(dest::AbstractArray, x★::AbstractArray, halfα, G::AbstractArray, δ, ξ) =
  (iszero(δ) ? (dest .= x★ .- halfα .* G) : (dest .= x★ .- halfα .* G .+ δ .* ξ); nothing)
# The second half of the sink, at the predictor.
_add_half_sink!(::Nothing, half, G★) = nothing
_add_half_sink!(dest::AbstractArray, half, G★::AbstractArray) = (dest .+= half .* G★; nothing)
_fluctuations(::Nothing) = nothing
_fluctuations(x::PhaseSample) = x.fluct_s_w
_field(::Nothing, name) = nothing
@inline _field(G::NamedTuple, name) = getfield(G, name)

# The height and the mean supersaturation of a Langevin state the radii have just been advanced in:
# the height lifted by the updraft over the step, the mean the closed form there.
function _complete!(x::LangevinState, generator, h, Δt)
  x.h = h + x.u_vert * Δt
  x.mean_s_w = mean_water_supersaturation(generator, x)
  return x
end


"""
    step!(scheme, state, generator, buffers, cache, t, dt; rng)

Advance the ensemble `state` (an [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState)) from
time `t` by one timestep `dt` [s] in place, under the concrete `scheme` (see
[`IFHeun`](@ref), [`IFEuler`](@ref)).

The arguments are:
- `scheme` — the scheme to step with, `IFHeun()` or `IFEuler()`.
- `state` — the ensemble this call mutates.
- `generator` — the [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator): the
  equations of motion, their conditions, and the closure.
- `buffers` — the scheme's [`LangevinBuffers`](@ref).
- `cache` — the run's [`LangevinCache`](@ref GBGCloudPhysics.Cache.LangevinCache).
- `t`, `dt` — the current time and the timestep.
- `rng` — the random stream the Gaussian increments are drawn from, required: the run's own.

The first stage reads the growth rates and the sink `cache` holds at the start of the step and
recomputes neither; the fluctuations' transition over the step is
[`fluctuation_transition`](@ref GBGCloudPhysics.Generator.fluctuation_transition) at the step's
start, and later stages are evaluated afresh from `generator`. The step lifts the height by
``u_\\text{vert} \\Delta t`` and completes the mean supersaturation of the predictor and of the
new state by the closed form at their radii and height. Once the step completes, the values in `cache`
describe the state at `t`, not the one just produced, and reading them throws until you recompute
them with [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!): a loop you write yourself is
`step!` then `deposit!`.

Returns `state`.
"""
function step! end

function step!(::IFHeun, state::LangevinState, generator::LangevinGenerator,
               buffers::LangevinBuffers, cache::LangevinCache, t, dt; rng::AbstractRNG)
  buffers.predictor === nothing && throw(ArgumentError("these `LangevinBuffers` carry no predictor: they were not built for `IFHeun` (use `allocate_buffers(IFHeun(), state)`)"))
  x, x★ = state, buffers.predictor
  T = typeof(x.mean_s_w)
  Δt = T(dt); half = Δt / 2
  nonstationary = x.tracers !== nothing
  α, c = fluctuation_transition(generator, x, t, Δt)
  F = growth_rates(cache)                                         # d(r²)/dt at t_n, the deposited first stage
  G = nonstationary ? fluctuation_drift(cache) : nothing          # G_n, the deposited sink

  # ---- stage 1: the predictor. ξ is drawn, in the order droplets, ice, tracers, into the arrays
  # the corrector reads it from again.
  ξ = buffers.noise
  _advance_radii!(x★.droplets, x.droplets, Δt, F.droplets)
  _advance_radii!(x★.ice,      x.ice,      Δt, F.ice)
  _draw!(rng, ξ.droplets); _draw!(rng, ξ.ice); _draw_centred!(rng, ξ.tracers)
  s★_w, s★_i, s★_t = _fluctuations(x★.droplets), _fluctuations(x★.ice), _fluctuations(x★.tracers)
  _transition!(s★_w, _fluctuations(x.droplets), α, c, Δt, _field(G, :droplets), ξ.droplets)
  _transition!(s★_i, _fluctuations(x.ice),      α, c, Δt, _field(G, :ice),      ξ.ice)
  _transition!(s★_t, _fluctuations(x.tracers),  α, c, Δt, _field(G, :tracers),  ξ.tracers)
  # The corrector's increment is c_n ξ in place of ξ: the noise correction at the step's start.
  δ = c * (noise_correction(generator, x, G, t, Δt) - 1)
  x★.u_vert = x.u_vert
  _complete!(x★, generator, x.h, Δt)

  # ---- stage 2: the whole right-hand side at the predictor, from the generator, at t + Δt. Its
  # growth part lands in the scheme's rhs arrays, its sink part in the cache's drift arrays taken
  # as working storage (G_n is consumed into the state first, freeing them); the closure is taken
  # too, the generator re-estimating the closure at the predictor inside `rhs!`.
  _corrector_start!(_fluctuations(x.droplets), s★_w, half * α, _field(G, :droplets), δ, ξ.droplets)
  _corrector_start!(_fluctuations(x.ice),      s★_i, half * α, _field(G, :ice),      δ, ξ.ice)
  _corrector_start!(_fluctuations(x.tracers),  s★_t, half * α, _field(G, :tracers),  δ, ξ.tracers)
  if nonstationary
    take_closure!(cache)
    G★ = take_drift!(cache)
  else
    G★ = nothing
  end
  R = buffers.rhs
  # A rate carries no concentration: the concentrations are constant.
  d★ = (droplets = _rates(R.droplets, _field(G★, :droplets)),
        ice      = _rates(R.ice,      _field(G★, :ice)),
        tracers  = nonstationary ? PhaseSample(nothing, G★.tracers, nothing) : nothing)
  rhs!(d★, generator, x★)
  # The trapezoid: r² by the mean of the two growth rates, s by the mean of the two sinks.
  _advance_radii!(x.droplets, x.droplets, x★.droplets, half, F.droplets, R.droplets)
  _advance_radii!(x.ice,      x.ice,      x★.ice,      half, F.ice,      R.ice)
  if nonstationary
    _add_half_sink!(_fluctuations(x.droplets), half, G★.droplets)
    _add_half_sink!(_fluctuations(x.ice),      half, G★.ice)
    _add_half_sink!(_fluctuations(x.tracers),  half, G★.tracers)
  end
  _complete!(x, generator, x.h, Δt)

  advance_epoch!(cache)                       # the step advanced the state — the cache goes stale
  return state
end

# The derivative a phase's rates are written into; an absent phase has none.
_rates(::Nothing, drift) = nothing
_rates(growth::AbstractVector, drift) = PhaseSample(growth, drift, nothing)

function step!(::IFEuler, state::LangevinState, generator::LangevinGenerator,
               buffers::LangevinBuffers, cache::LangevinCache, t, dt; rng::AbstractRNG)
  (buffers.noise === nothing || buffers.predictor !== nothing) && throw(ArgumentError("these `LangevinBuffers` were not built for `IFEuler` (use `allocate_buffers(IFEuler(), state)`)"))
  x, ξ = state, buffers.noise
  T = typeof(x.mean_s_w)
  Δt = T(dt)
  α, c = fluctuation_transition(generator, x, t, Δt)
  F = growth_rates(cache)
  _advance_radii!(x.droplets, x.droplets, Δt, F.droplets)
  _advance_radii!(x.ice,      x.ice,      Δt, F.ice)
  _draw!(rng, ξ.droplets); _draw!(rng, ξ.ice)
  G = x.tracers === nothing ? nothing : fluctuation_drift(cache)
  _draw_centred!(rng, ξ.tracers)
  s_w, s_i, s_t = _fluctuations(x.droplets), _fluctuations(x.ice), _fluctuations(x.tracers)
  _transition!(s_w, s_w, α, c, Δt, _field(G, :droplets), ξ.droplets)
  _transition!(s_i, s_i, α, c, Δt, _field(G, :ice),      ξ.ice)
  _transition!(s_t, s_t, α, c, Δt, _field(G, :tracers),  ξ.tracers)
  _complete!(x, generator, x.h, Δt)
  advance_epoch!(cache)
  return state
end



#####################################################
#     The parcel scheme: Rosenbrock-W ROS34PW1a      #
#####################################################

"""
    RosenbrockW34()

The Rosenbrock-W method ROS34PW1a of Rang & Angermann (2005,
[*New Rosenbrock W-methods of order 3 for partial differential algebraic equations of index 1*](https://doi.org/10.1007/s10543-005-0035-y),
*BIT Numer. Math.* **45**, 761–787) — four stages, order 3, with an embedded order-2 estimate for
step control — the scheme of the parcel model. It is linearly implicit: with ``\\boldsymbol{f}`` the
growth ([`growth_rates`](@ref GBGCloudPhysics.Cache.growth_rates)), ``\\boldsymbol{J}`` its
Jacobian at the start of the step and ``\\partial_t \\boldsymbol{f} = u_\\text{vert}\\, \\partial_h \\boldsymbol{f}``
its explicit time derivative, through the height ``h`` the updraft lifts the parcel by (both from
[`growth_jacobian`](@ref GBGCloudPhysics.Cache.growth_jacobian), stored in the cache there), each
stage ``i = 1, \\dots, 4`` solves the ``2\\times2`` system

```math
\\Bigl(\\frac{\\boldsymbol{I}}{\\gamma\\Delta t} - \\boldsymbol{J}\\Bigr) \\boldsymbol{k}_i
  = \\boldsymbol{f}\\Bigl(h_n + c_i u_\\text{vert} \\Delta t,\\; \\boldsymbol{u}_n + \\sum_{j<i} a_{ij} \\boldsymbol{k}_j\\Bigr)
  + d_i \\Delta t\\, \\partial_t \\boldsymbol{f}
  + \\sum_{j<i} \\frac{c_{ij}}{\\Delta t} \\boldsymbol{k}_j ,
```

with ``\\boldsymbol{u} = (r_\\text{w}^2, r_\\text{i}^2)`` the scheme's working variable, and the step is
``\\boldsymbol{u}_{n+1} = \\boldsymbol{u}_n + \\sum_i b_i \\boldsymbol{k}_i`` with the error estimate
``\\sum_i \\tilde b_i \\boldsymbol{k}_i``, carried back to the state's radii as
``e_r = e_{r^2}/(2r)``. Being a W-method it keeps its order with an inexact Jacobian, which is what
licenses the finite-difference ``r``-derivative of a corrected growth law.

In ``r^2`` the uncorrected law contributes nothing to ``\\boldsymbol{J}``, which is then the phase
relaxation alone (``\\sim 10^{-2}\\,\\text{s}^{-1}``): the implicit treatment costs a ``2\\times2``
solve it does not presently need, and is kept for the stiffness the Kelvin term brings near
activation, which is physical and survives any change of variable. The coefficients are those of
OrdinaryDiffEq.jl's `ROS34PW1a`.

Two evaluations of the growth law per step beyond the one already stored at the start of the step
(stage 3 re-uses it, its abscissa being zero); no workspace arrays.
"""
struct RosenbrockW34 <: AbstractIntegrator end

"""
    order(scheme)

The order of accuracy a scheme declares. A parcel scheme's tunes its embedded-error step control
([`StepController`](@ref), [`initial_step`](@ref)); a field scheme's of the direct numerical
simulation, `3` for [`IFLowStorageRK3`](@ref) and `4` for [`IFLowStorageRK4`](@ref), bounds the
order its coupled particles can reach, and with it the length of the first steps. Every scheme
states its own: one that does not cannot be run where its order is needed, rather than being run
with another scheme's.
"""
function order end
order(::RosenbrockW34) = 3

"""
    ParcelBuffers

The workspace of the parcel scheme [`RosenbrockW34`](@ref), built by
[`allocate_buffers`](@ref)`(scheme, state)`: three parcel states of the run's concentrations, so
that a step builds no state of its own.

# Fields
- `start` — the state the latest step began at, which [`step!`](@ref) keeps: a rejected step is
  undone by `copyto!(state, buffers.start)`.
- `stage` — the state of the step's intermediate stages.
- `landed` — the trial a search for complete evaporation ([`land_on_crossing`](@ref)) commits.
"""
struct ParcelBuffers{S <: ParcelState}
  start  :: S
  stage  :: S
  landed :: S
end

_copy(x::ParcelState) = ParcelState(x.s_w, x.r_w, x.r_i, x.h, x.n_w, x.n_i, x.u_vert)
allocate_buffers(::RosenbrockW34, x::ParcelState) = ParcelBuffers(_copy(x), _copy(x), _copy(x))

# The ROS34PW1a tableau in the Rodas form OrdinaryDiffEq.jl uses (A, C, γ, c, d, b, b̃).
const _ROS34PW1a_γ = 0.435866521508459
const _ROS34PW1a_A = ((0.0, 0.0, 0.0), (5.0905205106702045, 0.0, 0.0), (0.0, 0.0, 0.0),
                      (4.005173696367865, 0.19316470237944158, 1.147140180139521))
const _ROS34PW1a_C = ((0.0, 0.0, 0.0), (-11.679081231228288, 0.0, 0.0), (-0.7100952636543062, -0.04165460771675499, 0.0),
                      (-11.979557762226603, -0.48054400523894975, 1.4350493021655284))
const _ROS34PW1a_c = (0.0, 2.218787467653286, 0.0, 1.7837037931914073)
const _ROS34PW1a_d = (0.435866521508459, -1.7829209461448272, 0.33333333333333337, -1.258070496147625)
const _ROS34PW1a_b = (6.1538321465310215, -0.8364233759732359, -0.8614792120957679, 2.294280360279042)
const _ROS34PW1a_b̃ = (-5.429679341539398, -1.3273810331413745, 0.0, 0.0)

# The tableau in the step's element type — the identity for `Float64`, a conversion of the
# constants otherwise — so a `Float32` parcel never promotes through its own scheme.
_tableau(::Type{T}) where {T} = (γ = T(_ROS34PW1a_γ), A = map(r -> map(T, r), _ROS34PW1a_A),
                                 C = map(r -> map(T, r), _ROS34PW1a_C), c = map(T, _ROS34PW1a_c),
                                 d = map(T, _ROS34PW1a_d), b = map(T, _ROS34PW1a_b), b̃ = map(T, _ROS34PW1a_b̃))

# The 2×2 solve of (I/(γΔt) − J) k = b with the inverse's entries formed once per step.
_solve2(m11, m12, m21, m22, det, b_w, b_i) = ((m22 * b_w - m12 * b_i) / det, (m11 * b_i - m21 * b_w) / det)

# The growth d(r²)/dt at a stage state given as squared radii (y_w, y_i) at height h, for the step
# that started at x, in the stage register. A stage may propose a negative y — a droplet the stage
# would evaporate past nothing — which is read as a radius of zero for the closed form, while the
# growth keeps the law through it (`stage_growth_rates`): the linear continuation of r²(t) that
# lets the crossing be located as an event with no kink in the step. A controller that saw a kink
# here would reject and shorten its way to zero geometrically instead of landing on it — measured
# as 42 steps below 10 nm.
function _stage_growth(generator::ParcelGenerator, stage::ParcelState, y_w, y_i, h, x::ParcelState)
  stage.r_w = y_w > 0 ? sqrt(y_w) : zero(y_w)
  stage.r_i = y_i > 0 ? sqrt(y_i) : zero(y_i)
  stage.h = h
  stage.s_w = mean_water_supersaturation(generator, stage)
  return stage_growth_rates(generator, stage, x)
end

# The stages are written out (no loop over a stage register): the step is two scalars per stage,
# and a loop that rebinds a tuple of stages inside generator expressions would box it and cost
# an allocation per stage — measured as a 12× slowdown of the parcel run before this was unrolled.
"""
    step!(scheme, state, generator, buffers, cache, dt) -> (error, squared_radii)

Advance the parcel `state` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) in place by
one timestep `dt` [s] under the concrete `scheme` (see [`RosenbrockW34`](@ref)), and return
`(error, squared_radii)`: the scheme's embedded error estimate — a tuple of the two components, in
the state's own units of metres, for [`error_norm`](@ref) to weigh — and the named tuple
`(; droplets, ice)` of the scheme's working variable ``r^2`` at the end of the step **before**
landing, negative where the step carried a phase past complete evaporation — the sign
[`crosses`](@ref) and [`land_on_crossing`](@ref) locate the event by.

The arguments are:
- `scheme` — the scheme to step with, [`RosenbrockW34`](@ref).
- `state` — the [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState), advanced in place.
- `generator` — the [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator): the
  equations of motion and their conditions.
- `buffers` — the scheme's [`ParcelBuffers`](@ref).
- `cache` — the run's [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache), current at the state.
- `dt` — the trial step [s].

The first stage reads the growth rates and the Jacobian `cache` holds at the state; the later
stages evaluate the growth law at their own radii and height ``h_n + c_i u_\\text{vert} \\Delta t``,
each with the mean supersaturation in closed form there. The new state's height is
``h_n + u_\\text{vert} \\Delta t`` and its mean supersaturation the closed form at its radii and
height. The start is kept in `buffers.start`: a rejected step is undone by
`copyto!(state, buffers.start)`. On acceptance, store the observables at the new state with
[`deposit!`](@ref GBGCloudPhysics.Generator.deposit!); a rejected step leaves `cache` current at the
start, which is where the next trial needs it.
"""
function step!(::RosenbrockW34, x::ParcelState{T}, generator::ParcelGenerator, buffers::ParcelBuffers,
               cache::ParcelCache, dt) where {T}
  start = copyto!(buffers.start, x)
  stage = buffers.stage
  Δt = T(dt)
  # The scheme's working variable is r², in which the growth law is linear and non-stiff; the state
  # is the radius, so the step squares on entry and takes the root on exit. The deposited rate is
  # d(r²)/dt, the law itself.
  y_w, y_i = x.r_w * x.r_w, x.r_i * x.r_i
  h, u = x.h, x.u_vert
  f1 = growth_rates(cache)
  J = growth_jacobian(cache)
  tableau = _tableau(T)
  invγΔt = inv(tableau.γ * Δt)
  m11, m12, m21, m22 = invγΔt - J.ww, -J.wi, -J.iw, invγΔt - J.ii
  det = m11 * m22 - m12 * m21
  A, C, c, d = tableau.A, tableau.C, tableau.c, tableau.d
  dT_w, dT_i = Δt * (u * J.h_w), Δt * (u * J.h_i)      # the explicit time derivative: u_vert times the h column
  # stage 1 — at the deposited start-of-step growth
  k1_w, k1_i = _solve2(m11, m12, m21, m22, det, f1.droplets + d[1] * dT_w, f1.ice + d[1] * dT_i)
  # stage 2
  f2 = _stage_growth(generator, stage, y_w + A[2][1] * k1_w, y_i + A[2][1] * k1_i, h + c[2] * u * Δt, start)
  k2_w, k2_i = _solve2(m11, m12, m21, m22, det,
                       f2.droplets + d[2] * dT_w + C[2][1] / Δt * k1_w,
                       f2.ice      + d[2] * dT_i + C[2][1] / Δt * k1_i)
  # stage 3 — sits at the step's start (c₃ = 0, a₃ⱼ = 0): the deposited growth again
  k3_w, k3_i = _solve2(m11, m12, m21, m22, det,
                       f1.droplets + d[3] * dT_w + (C[3][1] * k1_w + C[3][2] * k2_w) / Δt,
                       f1.ice      + d[3] * dT_i + (C[3][1] * k1_i + C[3][2] * k2_i) / Δt)
  # stage 4
  f4 = _stage_growth(generator, stage, y_w + A[4][1] * k1_w + A[4][2] * k2_w + A[4][3] * k3_w,
                                       y_i + A[4][1] * k1_i + A[4][2] * k2_i + A[4][3] * k3_i, h + c[4] * u * Δt, start)
  k4_w, k4_i = _solve2(m11, m12, m21, m22, det,
                       f4.droplets + d[4] * dT_w + (C[4][1] * k1_w + C[4][2] * k2_w + C[4][3] * k3_w) / Δt,
                       f4.ice      + d[4] * dT_i + (C[4][1] * k1_i + C[4][2] * k2_i + C[4][3] * k3_i) / Δt)
  b, b̃ = tableau.b, tableau.b̃
  u_w = y_w + b[1] * k1_w + b[2] * k2_w + b[3] * k3_w + b[4] * k4_w
  u_i = y_i + b[1] * k1_i + b[2] * k2_i + b[3] * k3_i + b[4] * k4_i
  e_w = b̃[1] * k1_w + b̃[2] * k2_w                            # b̃₃ = b̃₄ = 0
  e_i = b̃[1] * k1_i + b̃[2] * k2_i
  # Out of the working variable: the state's radii, landing on zero rather than past it, its
  # height, exact for dh/dt = u_vert, and its mean supersaturation in closed form; the embedded
  # error carried back at the start-of-step radius, e_r = e_{r²} / (2 r), so the controller weighs
  # it in the units the tolerances are stated in. A phase already at zero has no error to carry:
  # its rate is identically zero.
  x.r_w = u_w > 0 ? sqrt(u_w) : zero(u_w)
  x.r_i = u_i > 0 ? sqrt(u_i) : zero(u_i)
  x.h = h + u * Δt
  x.s_w = mean_water_supersaturation(generator, x)
  return ((start.r_w > 0 ? e_w / (2 * start.r_w) : zero(e_w), start.r_i > 0 ? e_i / (2 * start.r_i) : zero(e_i)),
          (droplets = u_w, ice = u_i))
end


#####################################################
#        Event location: complete evaporation       #
#####################################################

"""
    crosses(start, squared_radii)

Did a parcel step from `start` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) carry a
phase through complete evaporation? `squared_radii` is the working-variable tuple
[`step!`](@ref) returns; a phase crosses when it was present at the start (``r > 0``) and its ``r^2`` came out at or
below zero. A phase already at zero never re-crosses.
"""
crosses(start::ParcelState, squared_radii) =
  (start.r_w > 0 && squared_radii.droplets ≤ 0) || (start.r_i > 0 && squared_radii.ice ≤ 0)

"""
    land_on_crossing(scheme, state, generator, buffers, cache, dt, squared_radii)

Locate the complete evaporation a step of length `dt` crossed, `state` being what [`step!`](@ref)
left from `buffers.start` and `squared_radii` what it returned, and return the step length
at which the first phase to vanish reaches ``r^2 = 0``. `state` is left at the state of that step
— the phase exactly at zero, the run then continuing with it there. Every trial is one
[`step!`](@ref) of the scheme from the same start, so the values `cache` holds there stay valid
throughout.

The arguments are:
- `scheme`, `generator`, `buffers`, `cache` — as for [`step!`](@ref).
- `state` — the state the step that crossed left, set to the landed state on return.
- `dt` — the step [s] that crossed.
- `squared_radii` — the raw ``r^2`` that step returned.

The root of ``r^2(\\tau)`` in the step length ``\\tau`` is found by the Illinois iteration — a
bracketed secant, the bracket being ``(0, r_n^2)`` and ``(\\Delta t, r^2(\\Delta t) \\le 0)`` — to a
bracket width of ``10^{-12}\\,\\Delta t``, or until its two ends are adjacent numbers of the
state's element type (in `Float32` the narrower width is not resolved), or a trial lands on
``r^2 = 0`` exactly. An iteration that has not converged in 64 trials throws an `ErrorException`
naming its bracket. Its first chord is the closed-form crossing of the
uncorrected law at constant supersaturation,

```math
\\tau^{*} = -\\frac{r_n^2}{(\\mathrm{d}r^2/\\mathrm{d}t)_n},
```

exact there because ``r^2`` is linear in ``t`` and the scheme integrates a constant right-hand side
exactly; with the supersaturation varying over the step the iteration adds one or two evaluations.
"""
function land_on_crossing(scheme, x::ParcelState, generator, buffers::ParcelBuffers, cache, dt, squared_radii)
  start, landed = buffers.start, buffers.landed
  copyto!(landed, x)                                   # the full step, the first trial past zero
  y0 = (droplets = start.r_w * start.r_w, ice = start.r_i * start.r_i)
  chord(a, b) = dt * a / (a - b)                       # where the line from (0, a) to (dt, b) reaches zero
  τ_w = start.r_w > 0 && squared_radii.droplets ≤ 0 ? chord(y0.droplets, squared_radii.droplets) : typeof(dt)(Inf)
  τ_i = start.r_i > 0 && squared_radii.ice      ≤ 0 ? chord(y0.ice,      squared_radii.ice)      : typeof(dt)(Inf)
  droplets = τ_w ≤ τ_i                                 # the phase that vanishes first
  pick(y) = droplets ? y.droplets : y.ice
  lo, f_lo = zero(dt), pick(y0)                        # r² > 0 at τ = 0
  hi, f_hi = dt, pick(squared_radii)                   # r² ≤ 0 at τ = dt
  T = typeof(x.r_w)
  # The bracket is closed when it is narrower than 1e-12 dt, or when its ends are adjacent in the
  # state's type: the step converts its length to that type, so no trial between them is new.
  closed(lo, hi) = hi - lo ≤ 1e-12 * dt || nextfloat(T(lo)) ≥ T(hi)
  side = 0
  converged = false
  for _ in 1:64
    closed(lo, hi) && (converged = true; break)
    τ = (f_hi * lo - f_lo * hi) / (f_hi - f_lo)         # the chord's zero (regula falsi)
    copyto!(x, start)
    _, y = step!(scheme, x, generator, buffers, cache, τ)
    f = pick(y)
    if f ≤ 0
      hi, f_hi = τ, f
      copyto!(landed, x)
      side == -1 && (f_lo /= 2); side = -1               # Illinois: the same side twice halves the other
      f == 0 && (converged = true; break)
    else
      lo, f_lo = τ, f
      side == 1 && (f_hi /= 2); side = 1
    end
  end
  converged || closed(lo, hi) ||
    error("the complete evaporation was not located in 64 trials: the crossing lies in the step lengths [$lo, $hi] s")
  copyto!(x, landed)
  return hi
end


#####################################################
#           Embedded-error step control              #
#####################################################

# Weighting `reltol` by the radius, rather than by |ln r| as the retired log-radius state did, is
# what makes the criterion unit-independent: |ln r| is the logarithm of a dimensional quantity —
# measured in metres that scale is ≈ 12 and in microns ≈ 1.6, so the same physical run was accepted
# on different criteria, and against abstol = 1e-6 the relative term never governed at all.
"""
    error_norm(error, state, state_new, abstol, reltol)

The tolerance-weighted norm of a scheme's embedded `error` estimate (the tuple [`step!`](@ref)
returns) between the parcel states `state` and `state_new`,

```math
\\mathrm{err} = \\sqrt{\\frac{1}{2} \\sum_{\\phi} \\Bigl(\\frac{e_\\phi}{\\texttt{abstol} + \\max(\\lvert u_\\phi\\rvert, \\lvert u_\\phi^{\\mathrm{new}}\\rvert)\\, \\texttt{reltol}}\\Bigr)^2},
```

the Hairer–Nørsett–Wanner norm over the two radii [m]: a step is accepted when it is at most 1.

The arguments are:
- `error` — the embedded error estimate [`step!`](@ref) returned, in metres.
- `state`, `state_new` — the states at the step's start and end, whose radii scale the relative tolerance.
- `abstol`, `reltol` — the tolerances: absolute [m] and relative.

With the defaults (`reltol = 1e-6`, `abstol = 1e-12` m) the relative tolerance governs a droplet of
a few microns — one part in ``10^6`` of its radius — while the absolute floor takes over below
``10^{-6}`` m, so a droplet on its way to evaporating is not resolved to a precision
nothing downstream can use. The scale multiplying `reltol` is the radius itself, which is what makes
the criterion independent of the unit the radius is measured in.
"""
function error_norm(error, x::ParcelState, y::ParcelState, abstol, reltol)
  w = error[1] / (abstol + max(abs(x.r_w), abs(y.r_w)) * reltol)
  i = error[2] / (abstol + max(abs(x.r_i), abs(y.r_i)) * reltol)
  return sqrt((w^2 + i^2) / 2)
end

"""
    StepController(reltol, abstol)

The proportional–integral step controller of the parcel run, its step policy: from a step's error
estimate ``\\mathrm{err}`` ([`error_norm`](@ref)) it proposes the next step by
``\\Delta t_{n+1} = \\Delta t_n / q``, ``q = \\max\\bigl(1/q_{\\max}, \\min(1/q_{\\min}, \\mathrm{err}^{\\beta_1} \\mathrm{err}_{\\text{old}}^{-\\beta_2} / \\gamma)\\bigr)``
with ``\\beta_1 = 7/(10\\,p)``, ``\\beta_2 = 2/(5\\,p)`` for a scheme of order ``p`` ([`order`](@ref)), the safety factor
``\\gamma = 0.9``, and the growth bounds ``q_{\\min} = 0.2``, ``q_{\\max} = 10``; a proposed factor
within ``[1, 1.2]`` keeps the step. A rejected step is shortened by ``\\min(1/q_{\\min}, \\mathrm{err}^{\\beta_1}/\\gamma)``.
These are the conventions of OrdinaryDiffEq.jl, so a run under the defaults reproduces its step
sequence to within the differences of the two implementations.

The arguments are the tolerances [`error_norm`](@ref) weighs by, the relative `reltol` and the
absolute `abstol` [m].

The controller carries the previous accepted error (its integral memory, seeded at ``10^{-4}``)
and the step it proposes next, so a run builds a fresh one; a
[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) builds it from its model's
tolerances.

# Fields
- `reltol`, `abstol` — the tolerances.
- `gamma`, `qmin`, `qmax`, `qsteady_min`, `qsteady_max`, `qoldinit` — the constants above.
- `qold`, `q11`, `dt` — the memory: the previous accepted error, the last proportional factor and
  the proposed next step [s].
"""
mutable struct StepController{T}
  const reltol :: T
  const abstol :: T
  const gamma  :: T
  const qmin   :: T
  const qmax   :: T
  const qsteady_min :: T
  const qsteady_max :: T
  const qoldinit    :: T
  qold :: T
  q11  :: T
  dt   :: Float64
end

function StepController(reltol::Real, abstol::Real)
  T = float(promote_type(typeof(reltol), typeof(abstol)))
  qoldinit = T(1 // 10^4)
  return StepController(T(reltol), T(abstol), T(9 // 10), T(1 // 5), T(10),
                        T(1), T(6 // 5), qoldinit, qoldinit, one(T), NaN)
end

# The proposed factor q for a step with error `err` (the step is accepted when err ≤ 1), for a
# scheme of order p: the exponents are the order's.
@inline function step_factor!(c::StepController{T}, err, p::Integer) where {T}
  iszero(err) && return inv(c.qmax)
  c.q11 = err^T(7 // (10p))
  q = c.q11 / c.qold^T(2 // (5p))
  return max(inv(c.qmax), min(inv(c.qmin), q / c.gamma))
end

# Accept: record the error in the memory and return the next step.
function accept_step!(c::StepController, err, dt, q)
  c.qsteady_min ≤ q ≤ c.qsteady_max && (q = one(q))
  c.qold = max(err, c.qoldinit)
  return dt / q
end

# Reject: shorten the step from the last proportional factor.
reject_step!(c::StepController, dt) = dt / min(inv(c.qmin), c.q11 / c.gamma)

"""
    FixedStep(dt)

The step policy of the Langevin models: every step is `dt` [s], the model's.
"""
struct FixedStep
  dt :: Float64
end

"""
    CFLStep(cfl, max_dt)

The step policy of a direct numerical simulation: the advective step ``C \\Delta x / \\max\\lvert\\boldsymbol{u}\\rvert``
at the Courant number `cfl`, bounded by the longest mode's diffusive time, by the growth of the
particles, and by the ceiling `max_dt` [s].
"""
struct CFLStep
  cfl    :: Float64
  max_dt :: Float64
end

"""
    initial_step(generator, state, cache; abstol, reltol, order = 3, dt_max = Inf)

The first step of a parcel run, by the estimate of Hairer, Nørsett & Wanner (1993, *Solving Ordinary
Differential Equations I*, §II.4): a trial step ``\\Delta t_0 = 0.01\\, d_0 / d_1`` from the
tolerance-weighted norms ``d_0`` of the state and ``d_1`` of its growth rate, an explicit Euler probe
to estimate the second derivative ``d_2``, and ``\\Delta t = \\min\\bigl(100\\,\\Delta t_0,\\ (0.01/\\max(d_1, d_2))^{1/(p+1)},\\ \\texttt{dt\\_max}\\bigr)``
for a scheme of order ``p``. The growth rate at `state` is taken from `cache` (a
[`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache)), which holds it already; the probe
evaluates the growth law once more.

The arguments are:
- `generator`, `state`, `cache` — the parcel's generator, its state, and the cache current there.
- `abstol`, `reltol` — the tolerances of the step control.
- `order` — the scheme's order, [`order`](@ref).
- `dt_max` — a cap on the estimate [s]."""
function initial_step(generator::ParcelGenerator, x::ParcelState{T}, cache::ParcelCache;
                      abstol, reltol, order::Integer = 3, dt_max = Inf) where {T}
  # The deposited rate is d(r²)/dt; the estimate is formed on the state's own derivative dr/dt =
  # (d(r²)/dt)/(2r), zero for a phase that has vanished, and the Euler probe is taken in r².
  radial(f, r) = r > 0 ? f / (2 * r) : zero(f)
  g0 = growth_rates(cache)
  f0 = (droplets = radial(g0.droplets, x.r_w), ice = radial(g0.ice, x.r_i))
  sk_w = abstol + abs(x.r_w) * reltol
  sk_i = abstol + abs(x.r_i) * reltol
  rms(a, b) = sqrt((a^2 + b^2) / 2)
  d0 = rms(x.r_w / sk_w, x.r_i / sk_i)
  d1 = rms(f0.droplets / sk_w, f0.ice / sk_i)
  small = T(1 // 10^6)
  dt0 = (d0 < 1e-5 || d1 < 1e-5) ? small : T(d0 / d1 / 100)
  dt0 = min(dt0, T(dt_max))
  root(y) = y > 0 ? sqrt(y) : zero(y)
  u1 = ParcelState(zero(T), root(x.r_w^2 + dt0 * g0.droplets), root(x.r_i^2 + dt0 * g0.ice), x.h + dt0 * x.u_vert,
                   x.n_w, x.n_i, x.u_vert)
  u1.s_w = mean_water_supersaturation(generator, u1)
  g1 = growth_rates(generator, u1)
  f1 = (droplets = radial(g1.droplets, u1.r_w), ice = radial(g1.ice, u1.r_i))
  d2 = rms((f1.droplets - f0.droplets) / sk_w, (f1.ice - f0.ice) / sk_i) / dt0
  dt1 = max(d1, d2) ≤ 1e-15 ? max(small, dt0 * T(1 // 10^3)) : T((1 // 100 / max(d1, d2))^(1 / (order + 1)))
  return min(100 * dt0, dt1, T(dt_max))
end

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Propagator — the interchangeable time-marching schemes, as concrete `AbstractIntegrator` subtypes
# dispatched by `step!`. All schemes are of the integrating-factor family: the stiff diffusive part
# is advanced exactly through exp(-diffusivity·|κ|²Δt), and the nonlinear term is advanced explicitly
# by a Runge–Kutta stage combination. A scheme consumes the physics only through the ResolvedGenerator
# protocol (prepare!/velocity_rhs!/scalar_rhs!/velocity_integrating_factor/scalar_integrating_factor/finalize!) — it does
# stage arithmetic and stage-state recoveries, never assembling the right-hand side itself.
#
# `step!` advances the velocity û and the passive scalar φ̂ *together* through the same RK stages: the
# scalar is passive, so the only time-accurate coupling is to evaluate both nonlinear terms at each
# stage's state — the velocity rotated by its viscous integrating factor E_ν, the scalar by its
# diffusive one E_ϰ (ϰ the scalar diffusivity), both reaching the same lab time each substep. Advancing velocity
# fully and then the scalar would drop the substage velocities and degrade the coupling to first order.
#
# IFLowStorageRK3 (Williamson 2N) is the general-purpose workhorse; IFLowStorageRK4 is its
# fourth-order sibling in the same two stage arrays. Each `step!` reads the deposited velocity
# and vorticity from the `ObservablesCache` (deposited by the previous iteration's closing `deposit!`,
# nothing recomputed), takes the same slots as its stage recovery registers from stage 2 on, and
# advances the cache's fields epoch on completion; the caller closes the iteration with `deposit!`.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# The passive-scalar step buffers — held by `FieldIntegratorBuffers` only when a scalar is evolved,
# `nothing` otherwise (so a velocity-only run allocates none of them).
struct ScalarBuffers{SS, NL}
  stage1::SS
  nonlinear::NL
end


"""
    FieldIntegratorBuffers

The preallocated per-step working storage the scheme writes into, sized so a step allocates no field-sized
memory. Built per scheme by [`allocate_buffers(scheme, domain; scalar)`](@ref GBGCloudPhysics.Propagator.allocate_buffers), which allocates
exactly that scheme's working set: an array another scheme would use is left `nothing`, never
allocated.

Each such array is a *stage array*: storage a scheme computes one stage into and overwrites at the
next, holding nothing a caller should read between steps.

There are deliberately no physical-representation stage arrays here. The step recovers each stage's
velocity, vorticity and scalar in physical representation into the cached values of the run's
[`ObservablesCache`](@ref GBGCloudPhysics.Cache.ObservablesCache), its storage of one
observable each, taken as working storage mid-iteration and refilled at the iteration's end by
[`deposit!`](@ref); a cached field is therefore meaningful only between iterations.
Likewise there is no integrating-factor stage array: the exact linear subflow is applied by the
backend's fused exponential convolution
(`exponential_convolve!`),
evaluated per mode from the factor's parameters, so no
kernel field is ever built or stored. The right-hand-side assembly working storage (the quadratic
products, the phase-shift buffers, any steady forcing rate) lives with the generator, on the
[`ResolvedGenerator`](@ref GBGCloudPhysics.Generator.ResolvedGenerator) — the buffers here
are
only the scheme's own spectral stage arrays.

# Fields
- `stage1` — the Runge–Kutta accumulator of [`IFLowStorageRK3`](@ref) and [`IFLowStorageRK4`](@ref).
- `nonlinear` — the assembled right-hand side.
- `scalar` — a `ScalarBuffers` (an internal record; this entry is its full description) for the
  passive scalar ``\\varphi`` when `scalar = true`, else `nothing`;
  when `nothing`, the run evolves no scalar and none of its field-sized buffers are allocated. Its
  fields mirror the two above, sized to the scalar: `stage1` and `nonlinear`.

"""
struct FieldIntegratorBuffers{VS, NL, SB}
  stage1::VS
  nonlinear::NL
  scalar::SB                     # ScalarBuffers, or nothing when no passive scalar is evolved
end


# The two shapes the fused exponential serves in a stage: the update fuses a weighted combination
# with the factor — dest ← E ⊙ (α a + β b) — and the rotation applies the factor alone. Both evaluate
# E = exp(coefficient·|κ|² [+ offset_scale·A(κ)]) per mode from the wavenumber arrays, the bracket only
# when a linear forcing rate A(κ) is present (the factor's `offset`, else `nothing`); no kernel field
# exists.
function _exponential_update!(dest, α, a, β, b, domain::FixedDomain, ℰ)
  exponential_convolve!(dest, α, a, β, b, domain.multipliers;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return dest
end

function _exponential_rotate!(field, domain::FixedDomain, ℰ)
  exponential_convolve!(field, field, domain.multipliers;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return field
end

# `allocate_buffers(scheme, domain; scalar = false) -> FieldIntegratorBuffers` — the field form of the
# package's generic (its docstring is the home, in `Propagator`): IFLowStorageRK3 and IFLowStorageRK4
# allocate `stage1` and `nonlinear`. The DNS form, `allocate_buffers(scheme, state, cache, domain; …)`, is
# below. A scheme with no method here is a hard error; there is no over-allocating fallback.

# `step!(scheme, state, generator, domain, buffers, cache, dt)` — the field form of the package's
# generic `step!`, whose docstring is the home:
#
# Advance the velocity û and scalar φ̂ held in `state` by one timestep `dt` in place. Dispatches on
# the concrete `scheme` type.

# The arguments: `scheme` (the dispatch tag), `state` (the `ResolvedFields`, mutated), `generator`
# (the `ResolvedGenerator`), `domain`, `buffers` (the scheme's `FieldIntegratorBuffers`), `cache` (the
# run's `ObservablesCache`), `dt`. A scheme does only stage arithmetic: it opens the step with the
# generator's `prepare!`, evaluates the right-hand sides and exact linear factors through the
# generator protocol at each stage, and closes with `finalize!`. The first stage reads the deposited
# velocity, vorticity and scalar in physical representation from the cache; the later stages compute
# their recoveries into those same slots. The cache's fields epoch is advanced when the step
# completes; the caller closes the iteration with `deposit!`. Returns `state`.


"""
    IFLowStorageRK3()

Integrating-factor third-order low-storage Runge–Kutta of the Williamson (1980) 2N-array family. It
is the general-purpose workhorse, third-order and stable on the imaginary axis (limit ``\\sqrt{3}``).

The diffusive integrating factor ``\\mathcal{E}_D(\\delta t)`` over a substep interval ``\\delta t``
(``D = \\nu`` for the velocity, the scalar diffusivity ``\\varkappa`` for the scalar) takes its
parameters from the generator's
[`velocity_integrating_factor`](@ref GBGCloudPhysics.Generator.velocity_integrating_factor) /
[`scalar_integrating_factor`](@ref GBGCloudPhysics.Generator.scalar_integrating_factor) and
is applied per mode by [`GBGPeriodicFields`](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/)' fused exponential convolution, never built as a field. With
``\\widehat{\\boldsymbol{N}}`` each field's right-hand side, the step carries a state ``\\hat q``
and a single accumulator ``\\boldsymbol{h}`` through three stages ``i = 1,2,3``,

```math
\\begin{aligned}
\\boldsymbol{h} &\\leftarrow A_i \\boldsymbol{h} + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q), \\\\
\\hat q &\\leftarrow \\hat q + B_i \\boldsymbol{h}, \\\\
\\hat q &\\leftarrow \\mathcal{E}_D(d_i\\Delta t) \\hat q, \\\\
\\boldsymbol{h} &\\leftarrow \\mathcal{E}_D(d_i\\Delta t) \\boldsymbol{h},
\\end{aligned}
```

(the accumulator's transport by the integrating factor is skipped at the last stage, where nothing
reads it again),

with stage coefficients ``A_i = (0, -5/9, -153/128)``, ``B = (1/3, 15/16, 8/15)``, and node
increments ``d = (1/3, 5/12, 1/4)`` (abscissae ``c = (0, 1/3, 3/4)``). The velocity and scalar are
advanced in lockstep (the same ``A,B,d``), each with its own diffusivity, and any forcing's post-step
projection ([`project_forcing!`](@ref GBGCloudPhysics.Forcing.project_forcing!)) is applied after the third stage.

The cost is three nonlinear evaluations per step and — in Williamson's 2N-storage count, whose
label is unrelated to the grid's ``N`` — two [stage arrays](@ref FieldIntegratorBuffers) per field: the state's own array plus one accumulator
(`stage1`). The [`FieldIntegratorBuffers`](@ref) a run allocates also holds `nonlinear`, the stage array the
right-hand-side assembly and its dealiasing pass write through: the 2N count measures the scheme,
not the solver it is embedded in.

# References
- Williamson, J. H. (1980). [*Low-storage Runge–Kutta schemes*](https://doi.org/10.1016/0021-9991%2880%2990033-9). *J. Comput. Phys.* 35, 48–56.
"""
struct IFLowStorageRK3 <: AbstractIntegrator end
order(::IFLowStorageRK3) = 3


function step!(::IFLowStorageRK3, state::ResolvedFields, generator::ResolvedGenerator,
               domain::FixedDomain, buffers::FieldIntegratorBuffers, cache::ObservablesCache, dt::Real)
  T = field_scalar_type(state.velocity_spectral)
  a = (zero(T), T(-5 // 9), T(-153 // 128))
  b = (T(1 // 3), T(15 // 16), T(8 // 15))
  d = (T(1 // 3), T(5 // 12), T(1 // 4))
  return _low_storage_2n_step!(a, b, d, state, generator, domain, buffers, cache, dt)
end


"""
    IFLowStorageRK4()

Integrating-factor fourth-order low-storage Runge–Kutta of Carpenter & Kennedy (1994,
*Fourth-order 2N-storage Runge–Kutta schemes*, NASA TM-109112): five stages in the same
Williamson 2N form — and therefore the same two arrays per field — as
[`IFLowStorageRK3`](@ref), advancing the same shared stage loop with Carpenter & Kennedy's
coefficients (stated in the technical memorandum as exact rationals; abscissae
``c \\approx (0, 0.1497, 0.3704, 0.6223, 0.9583)``).

Use it when the run is stability-limited and the transforms dominate: its stability function is
``R(z) = \\sum_{k \\le 4} z^{k}/k! + z^{5}/200``, whose imaginary-axis stability limit is

```math
y_{\\mathrm{s}} = \\sqrt{\\tfrac{5(\\sqrt{2041} - 5)}{18}} \\approx 3.3407,
```

a factor ``1.93`` above the ``\\sqrt{3}`` of `IFLowStorageRK3`. A step of five stages costs
``5/3`` as much as one of three, so a stability-limited run advances
``1.93/(5/3) \\approx 1.16`` times the physical time per unit compute.

# References
- Carpenter, M. H. & Kennedy, C. A. (1994). [*Fourth-order 2N-storage Runge–Kutta schemes.*](https://ntrs.nasa.gov/citations/19940028444) NASA TM-109112. *(No DOI.)*
"""
struct IFLowStorageRK4 <: AbstractIntegrator end
order(::IFLowStorageRK4) = 4


function step!(::IFLowStorageRK4, state::ResolvedFields, generator::ResolvedGenerator,
               domain::FixedDomain, buffers::FieldIntegratorBuffers, cache::ObservablesCache, dt::Real)
  T = field_scalar_type(state.velocity_spectral)
  # Carpenter & Kennedy's exact rationals; the node increments d are differences of the abscissae
  # c = (0, B₁, …), rounded to T only after the exact subtraction is set up.
  a = (zero(T), T(-567301805773 // 1357537059087), T(-2404267990393 // 2016746695238),
       T(-3550918686646 // 2091501179385), T(-1275806237668 // 842570457699))
  b = (T(1432997174477 // 9575080441755), T(5161836677717 // 13612068292357),
       T(1720146321549 // 2090206949498), T(3134564353537 // 4481467310338),
       T(2277821191437 // 14882151754819))
  c₂ = T(1432997174477 // 9575080441755)
  c₃ = T(2526269341429 // 6820363962896)
  c₄ = T(2006345519317 // 3224310063776)
  c₅ = T(2802321613138 // 2924317926251)
  d = (c₂, c₃ - c₂, c₄ - c₃, c₅ - c₄, one(T) - c₅)
  return _low_storage_2n_step!(a, b, d, state, generator, domain, buffers, cache, dt)
end


# The tableaux of the two low-storage schemes, in the element type T, for a step written outside this
# module (the cloud DNS rides its radii on the same stages): the same coefficients the `step!`
# methods above spell.
function _tableau(::IFLowStorageRK3, ::Type{T}) where {T}
  a = (zero(T), T(-5 // 9), T(-153 // 128))
  b = (T(1 // 3), T(15 // 16), T(8 // 15))
  d = (T(1 // 3), T(5 // 12), T(1 // 4))
  return a, b, d
end
function _tableau(::IFLowStorageRK4, ::Type{T}) where {T}
  a = (zero(T), T(-567301805773 // 1357537059087), T(-2404267990393 // 2016746695238),
       T(-3550918686646 // 2091501179385), T(-1275806237668 // 842570457699))
  b = (T(1432997174477 // 9575080441755), T(5161836677717 // 13612068292357),
       T(1720146321549 // 2090206949498), T(3134564353537 // 4481467310338),
       T(2277821191437 // 14882151754819))
  c₂ = T(1432997174477 // 9575080441755)
  c₃ = T(2526269341429 // 6820363962896)
  c₄ = T(2006345519317 // 3224310063776)
  c₅ = T(2802321613138 // 2924317926251)
  d = (c₂, c₃ - c₂, c₄ - c₃, c₅ - c₄, one(T) - c₅)
  return a, b, d
end

# The shared 2N (Williamson-form) loop both low-storage schemes instantiate: S stages over one
# accumulator, the per-stage integrating-factor rotation skipped at the last stage. The op
# sequence for S = 3 is bit-identical to the pre-refactor IFLowStorageRK3 body.
function _low_storage_2n_step!(a::Tuple, b::Tuple, d::Tuple,
                               state::ResolvedFields, generator::ResolvedGenerator,
                               domain::FixedDomain, buffers::FieldIntegratorBuffers,
                               cache::ObservablesCache, dt::Real)
  # The stage count and the element type read off the tableau (an `NTuple{S, T}` signature leaves
  # both unbound on an empty tuple, which the package's Aqua gate refuses).
  S, T = length(a), eltype(a)
  û, φ̂ = state.velocity_spectral, state.scalar_spectral
  dt_T = T(dt)
  hu = buffers.stage1                                                             # velocity accumulator
  sb = buffers.scalar                                                             # ScalarBuffers, or nothing
  has_scalar = φ̂ !== nothing

  prepare!(generator, state, domain, dt)          # per-step forcing state advance

  for i in 1:S
    if i == 1
      u = velocity_physical(cache)                     # the deposited observables, deposited by the
      ω = vorticity_physical(cache)                    # previous iteration's closing deposit (never recomputed)
      take_vorticity!(cache)                           # the assembly forms u×ω, the negated Lamb vector, in ω's stage array
      has_scalar && take_velocity!(cache)              # …and, with a scalar, the flux in u's stage array
    else
      # From stage 2 on the cache slots ARE the recovery registers: take them (their epochs go to
      # scratch, so a mid-iteration read throws) and recover the stage state into them. The spectral
      # scratch is `nonlinear` — dead here, consumed into the accumulator at the previous stage.
      u, ω = take_velocity!(cache), take_vorticity!(cache)
      to_physical!(u, û, domain.transform_plans, buffers.nonlinear)
      vorticity_physical!(ω, û, domain, buffers.nonlinear)
    end

    # BOTH right-hand sides are evaluated at the stage state before either field is updated: the
    # PhaseShift displaced evaluations read û (and φ̂), so an assembly after the velocity update
    # would pair u at the next stage with φ at this one — breaking the alias cancellation and
    # degrading the scalar's coupling to first order (caught by the convergence-matrix test).
    velocity_rhs!(buffers.nonlinear, generator, û, u, ω, domain)                  # N̂_u
    if has_scalar
      if i == 1
        φ = scalar_physical(cache)                                             # the deposited scalar
      else
        φ = take_scalar!(cache)
        to_physical!(φ, φ̂, domain.transform_plans, sb.nonlinear)                          # φ at the stage state
      end
      scalar_rhs!(sb.nonlinear, generator, û, φ̂, u, φ, domain;                   # N̂_φ (N̂_u already banked)
                  displaced_velocity_current = true)
    end

    if i == 1
      multiply!(hu, dt_T, buffers.nonlinear)                                      # A₁ = 0
    else
      combine!(hu, a[i], hu, dt_T, buffers.nonlinear)                             # hu ← Aᵢ hu + Δt N̂_u
    end
    # The stage update and its integrating-factor rotation fuse into ONE pass: the fused exponential
    # evaluates E(dᵢΔt) per mode from the factor's parameters — nothing built, stored, or swept.
    ℰ = velocity_integrating_factor(generator, d[i] * dt)
    _exponential_update!(û, one(T), û, b[i], hu, domain, ℰ)                       # ûᵢ ← E_ν (ûᵢ + Bᵢ hu)
    i < S && _exponential_rotate!(hu, domain, ℰ)

    # The passive scalar rides the same stages (skipped, with its buffers unallocated, when absent).
    if has_scalar
      hφ = sb.stage1                                                              # scalar accumulator
      if i == 1
        multiply!(hφ, dt_T, sb.nonlinear)
      else
        combine!(hφ, a[i], hφ, dt_T, sb.nonlinear)
      end
      ℰφ = scalar_integrating_factor(generator, d[i] * dt)
      _exponential_update!(φ̂, one(T), φ̂, b[i], hφ, domain, ℰφ)                    # φ̂ᵢ ← E_ϰ (φ̂ᵢ + Bᵢ hφ)
      i < S && _exponential_rotate!(hφ, domain, ℰφ)
    end
  end

  finalize!(generator, state, domain)             # post-step forcing projections (e.g. VarianceRescaling)
  # Re-project the advanced STATE. Every stage's tendency is projected, but the state's own
  # divergence — injected at roundoff by the stage combinations — is damped only by exp(−νκ²Δt),
  # nearly nothing at the largest scales, and it compounds: measured in Float32 at 32³, |∇·u| grew
  # ×120 per 1500 steps, reaching 800×eps by step 2000. One in-place pointwise pass (the backend's
  # projection may alias destination and source) pins it at roundoff every step. Placed AFTER
  # finalize! so whatever a post-step forcing did to the state is covered too.
  helmholtz_projection!(û, û, domain.multipliers)
  # …and onto real-field spectra (decision 88, the twin of decision 61 for the second linear
  # constraint the discretisation does not hold by construction). The rfft layout stores both
  # members of a conjugate pair on the folded axis's zero plane. Their anti-Hermitian part is
  # invisible to the inverse real transform (so the nonlinear term neither sees nor feeds it), is
  # damped only by νκ² at κ ≈ 1, and is AMPLIFIED by every forcing proportional to the field with
  # the same coefficient as the physical modes. From the transform's round-off floor it grew at
  # ≈ 0.26 per time unit and held all of k by t ≈ 70 while the physical field died (six Float32 seeds
  # at 96³). One O(N²) pass on one or two planes per field pins it at exactly zero every step; the
  # nonlinear term is decoupled from it, so once per step suffices and a stage-wise pass buys nothing.
  reality_projection!(û)
  has_scalar && reality_projection!(φ̂)
  advance_fields_epoch!(cache)                # the step advanced the fields — the cache goes stale
  return state                                # the in-place convention: the advanced state itself
end


# Per-scheme scratch — each scheme allocates exactly its working set; there is no `::AbstractIntegrator`
# fallback, so a scheme with no method here is a hard error (never a silent over-allocation). The two
# low-storage schemes share the same two arrays, the accumulator and the right-hand side.
ScalarBuffers(::Union{IFLowStorageRK3, IFLowStorageRK4}, domain::FixedDomain) =
  ScalarBuffers(new_scalar_field_spectral(domain), new_scalar_field_spectral(domain))   # stage1, nonlinear

allocate_buffers(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, domain::FixedDomain; scalar::Bool = false) =
  FieldIntegratorBuffers(new_vector_field_spectral(domain), new_vector_field_spectral(domain),   # stage1, nonlinear
                         scalar ? ScalarBuffers(scheme, domain) : nothing)


# The closing deposit's spectral working space is a stage array that is dead once the step closes
# (and, before the first step, merely zeroed): the right-hand side, consumed into its update before
# `step!` returns.
_recovery_scratch(buffers::FieldIntegratorBuffers) = buffers.nonlinear
_recovery_scratch(sb::ScalarBuffers) = sb.nonlinear


# `deposit!(cache, state, domain, buffers)` — the field form of the package's generic `deposit!`
# (its docstring is the home, in `Generator`): close the step by depositing the field-derived
# observables — the velocity, vorticity and (when carried) scalar recoveries in physical
# representation, then the maximum-speed reduction — into `cache`, each cached value recorded at the current
# fields epoch. Every recovery is work the next iteration's first stage would have done anyway. The
# particle form, `deposit!(cache, state, generator, t; …traversal)`, is below. A DNS state is
# deposited by this same method: its fields are read by the names a `ResolvedFields` has. Returns `cache`.
function deposit!(cache::ObservablesCache, state::Union{ResolvedFields, DNSState}, domain::FixedDomain,
                  buffers::FieldIntegratorBuffers)
  # A scalar-carrying state paired with a scalar-less cache used to deposit the velocity and the
  # vorticity and simply SKIP the scalar — leaving no slot to read, no error, and a run whose scalar
  # is never observed. The pairing is a construction mistake, so it is named here rather than
  # discovered later as a missing-slot throw from an accessor.
  # Only this direction is checked. The reverse — a cache slot no state fills — is already caught
  # when the iteration closes, as an undeposited slot; this one is the silent one, because a skipped
  # deposit leaves nothing behind to notice.
  state.scalar_spectral === nothing || cache.scalar_physical !== nothing ||
    throw(ArgumentError("this state carries a passive scalar but the cache has no scalar slot to " *
                        "receive it, so the scalar would be evolved and never observed. Build the " *
                        "cache with `scalar = true`."))
  # …and the same mispairing on the buffers leg: `allocate_buffers` defaults to `scalar = false`,
  # so the hand-assembled route reaches the scalar recovery with no scalar scratch and used to die
  # as a MethodError inside a private helper, naming nothing the caller typed.
  state.scalar_spectral === nothing || cache.scalar_physical === nothing || buffers.scalar !== nothing ||
    throw(ArgumentError("this state and cache carry a passive scalar but the `FieldIntegratorBuffers` " *
                        "were built without one, so the scalar cannot be recovered for the " *
                        "deposit. Build the buffers with `allocate_buffers(scheme, domain; " *
                        "scalar = true)`."))
  u = take_velocity!(cache)
  to_physical!(u, state.velocity_spectral, domain.transform_plans, _recovery_scratch(buffers))
  deposit_velocity!(cache)
  ω = take_vorticity!(cache)
  vorticity_physical!(ω, state.velocity_spectral, domain, _recovery_scratch(buffers))
  deposit_vorticity!(cache)
  if state.scalar_spectral !== nothing && cache.scalar_physical !== nothing
    φ = take_scalar!(cache)
    to_physical!(φ, state.scalar_spectral, domain.transform_plans, _recovery_scratch(buffers.scalar))
    deposit_scalar!(cache)
  end
  deposit_max_speed!(cache, max_speed(u))
  return cache
end


"""
    recommended_cfl(scheme, domain)

A conservative advective-CFL (Courant–Friedrichs–Lewy) ceiling ``C_{\\mathrm{CFL}}`` for the scheme
`scheme` on the [`FixedDomain`](@ref) `domain`, for a timestep
``\\Delta t = C_{\\mathrm{CFL}} \\Delta x / \\max_{\\boldsymbol{x}}\\lvert\\boldsymbol{u}\\rvert``,
with ``\\Delta x = L/N`` the grid spacing, ``L`` the box side and ``N`` the grid points per
axis.

The advective eigenvalues of the dealiased system are imaginary, of magnitude up to
``\\kappa_{\\max}^{\\mathrm{ret}}\\sup\\lvert\\boldsymbol{u}\\rvert``, with ``\\kappa_{\\max}^{\\mathrm{ret}}`` the highest
wavenumber the dealiasing keeps — a rate. Stability needs that rate times the
step, which once ``\\Delta t`` is substituted is ``C_{\\mathrm{CFL}} \\kappa_{\\max}^{\\mathrm{ret}}\\Delta x``, to
stay inside the scheme's imaginary-axis stability limit ``y_{\\mathrm{s}}``, a pure number.

Two loosenesses sit in that estimate and they pull in opposite directions. The speed in the
denominator is [`max_speed`](@ref GBGCloudPhysics.Observables.max_speed), a maximum over grid
points, so the continuum supremum between them can be larger — making the computed step too long.
Against it, the eigenvalue bound over-estimates the true spectral radius, since not every mode
carries the peak speed — making the ceiling too small. They are independent, so the second is not
guaranteed to cover the first, which is why the base ceiling carries a margin.

That base is calibrated for the ``2/3`` rule, where ``\\kappa_{\\max}^{\\mathrm{ret}}\\Delta x = 2\\pi/3 \\approx 2.09``.
For [`IFLowStorageRK3`](@ref) the limit ``y_{\\mathrm{s}} = \\sqrt{3}`` gives
``C_{\\mathrm{CFL}} \\lesssim 0.83``, taken conservatively as ``0.5``; [`IFLowStorageRK4`](@ref)
scales it by the ratio of imaginary-axis extents, ``y_{\\mathrm{s}} \\approx 3.34`` against
``\\sqrt{3}``, rounded down to ``0.96``.

The base is then scaled by the domain's dealiasing: a strategy that keeps modes to a higher
``\\kappa_{\\max}^{\\mathrm{ret}}`` (e.g. [`HouLi`](@ref GBGCloudPhysics.SimulationDomain.HouLi), out to the
Nyquist wavenumber) takes a proportionally smaller step,
``C_{\\mathrm{CFL}} \\propto 1/\\kappa_{\\max}^{\\mathrm{ret}}``, the geometry of the retained band. This is the value [`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) uses;
override `cfl` for a specific run.
"""
function recommended_cfl end

# The base (2/3-calibrated) advective-CFL ceiling per scheme — internal; the public `recommended_cfl`
# corrects it for the domain's dealiasing band.
#
# NO `::AbstractIntegrator` FALLBACK, matching `allocate_buffers` on the same supertype: a scheme
# that has not declared its stability limit gets a hard error, not a number. A stability limit is a
# property of the scheme, so the scheme states it or the run refuses to guess.
_base_cfl(::IFLowStorageRK3) = 0.5
# Scaled from RK3's 0.5 by the imaginary-axis extents: 0.5 · y_s(CK)/√3 = 0.5 · 3.3407/1.7321,
# rounded DOWN — the ceiling stays conservative the same way the others are.
_base_cfl(::IFLowStorageRK4) = 0.96

# Scale the base ceiling by the active dealiasing: factor = (2/3)/f, f the retained Nyquist fraction
# (2/3 for TwoThirds ⇒ unchanged, 1 for HouLi ⇒ ×2/3, since it keeps modes to Nyquist, and 2√2/3 for
# PhaseShift ⇒ ×1/√2).
recommended_cfl(scheme::AbstractIntegrator, domain::FixedDomain) =
  _base_cfl(scheme) * (2 // 3) / _retained_nyquist_fraction(domain.dealiasing)


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section). A register set
# is its leading register through the field library's `show` (grid, element type, storage), the
# names of the registers it holds, `stage1, nonlinear` — and the
# scalar set riding along, through its own display, or `no scalar` — the closing deposit refuses a
# scalar state whose buffers carry none.

_registers(buffers, names) = join((String(n) for n in names if !isnothing(getfield(buffers, n))), ", ")

Base.show(io::IO, buffers::ScalarBuffers) =
  print(io, "ScalarBuffers(", buffers.stage1, ", registers ",
        _registers(buffers, (:stage1, :nonlinear)), ")")

function Base.show(io::IO, buffers::FieldIntegratorBuffers)
  print(io, "FieldIntegratorBuffers(", buffers.stage1, ", registers ",
        _registers(buffers, (:stage1, :nonlinear)))
  isnothing(buffers.scalar) ? print(io, ", no scalar") : print(io, ", scalar ", buffers.scalar)
  print(io, ")")
end


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# ParticlePropagator — the map that advances the tracer positions in time. The scheme is the
# Adams–Bashforth family: a step integrates the polynomial through the last few samples of the
# velocity at the particles (`AB`). HT's corrected schemes (`Heun`, `ABM`) are not taken: a corrected
# step departs from the extrapolation the field's stages used for the radii (owner, 2026-12-13). The
# samples are the trail the observables cache keeps, so a scheme owns no storage at the particles'
# scale: the positions are advanced in place.
#
# The step needs only the velocity field at the end of the step, which the field solver has just
# deposited, so the tracer advance stays decoupled from the field Runge–Kutta internals.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    AbstractParticleIntegrator

This is the supertype of the particle integration schemes, which advance the tracer positions
one step, the Lagrangian counterpart of the field side's
[`AbstractIntegrator`](@ref GBGCloudPhysics.Propagator.AbstractIntegrator). A scheme is a
value (`AB(3)`), given to a run as the `particle_integration_scheme` of its
[`DNS`](@ref GBGCloudPhysics.Generator.DNS) model and passed to [`advect!`](@ref). The one
family is [`AB`](@ref), which reuses the Lagrangian samples the run already deposits and
interpolates once per step: every set of particles, the empty tracers included, moves by it, so
that no particle position is evaluated inside the field scheme's stages.
"""
abstract type AbstractParticleIntegrator end


"""
    AB(k)

The variable-step Adams–Bashforth scheme of order ``k`` integrates the trajectories, buying accuracy
in time at no extra field evaluation and no extra interpolation per step; the pseudospectral code
TurTLE uses it for its tracers, at ``k = 4`` (Lalescu et al. 2022). The argument `k` is the
number of samples used, from `1` to `8`, the order beyond which the quadrature that computes the
weights is no longer exact. `AB(1)` is forward Euler, too inaccurate for a run.

The scheme reuses the Lagrangian samples the run has already deposited at earlier instants and
interpolates nothing more. One step of [`advect!`](@ref) is

```math
\\boldsymbol{X} \\leftarrow \\boldsymbol{X}
  + \\sum_{j=0}^{k-1} b_j \\boldsymbol{u}(t_{n-j}, \\boldsymbol{X}(t_{n-j})),
```

with the weights ``b_j`` re-solved each step by integrating, over the step, the polynomial through
the samples at their actual times (Hairer, Nørsett & Wanner 1993). The steps are not assumed uniform, since the run's timestep changes
every iteration.

The run's trails of the velocity at the particles
([`velocity_at_droplets_trail`](@ref GBGCloudPhysics.Cache.velocity_at_droplets_trail) and its siblings)
keep ``k`` samples under this scheme. The scheme has no samples to work from at the start, so the
first ``k - 1`` steps are taken with `AB(1)`, …, `AB(k - 1)` on the samples present. The first of
them, forward Euler, makes a local error of second order in its step, which full steps from the
start would leave as a global error of second order; the DNS model's `shortened_first_steps` keeps
those steps short enough that the scheme's own order survives.

The interval of stability shrinks fast with ``k``. A displacement of the trajectory in a direction
the flow compresses at the rate ``\\lambda`` is damped only while ``\\lambda\\Delta t`` stays below
``0.30`` for `AB(4)`, ``0.088`` for `AB(6)` and ``0.024`` for `AB(8)`, and a region of intense
strain can exceed the last two at an ordinary timestep: above ``k = 4`` the scheme is unsafe.
`AB(3)` is the scheme to pair with `IFLowStorageRK3` and the interpolant `CatmullRom`, `AB(4)`
with `IFLowStorageRK4` and `LalescuSpline(6)`.

!!! warning "The interpolant sets a floor no timestep can cross"
    Interpolating the velocity perturbs the field the tracers follow, and that perturbation does not
    shrink with ``\\Delta t``: for a perturbation of size ``\\delta`` and a flow with Lipschitz
    constant ``\\Lambda`` over a span ``t``, Grönwall bounds the trajectory error by
    ``\\delta(\\mathrm{e}^{\\Lambda t} - 1)/\\Lambda`` however the time integration is done. Refining the step, or raising `k`, pays only until the time error reaches that floor.

    The floor is set by the interpolant's polynomial reproduction degree, and falls as that degree
    rises at fixed ``C^1``. A ``C^m`` interpolant also caps the order of convergence
    at a fixed grid at ``m + 2``, and its smoothness governs readouts that *differentiate* it, such
    as acceleration (Lalescu, Teaca & Carati 2010).

# References
- Hairer, E., Nørsett, S. P. & Wanner, G. (1993). [*Solving Ordinary Differential Equations I: Nonstiff Problems.*](https://doi.org/10.1007/978-3-540-78862-1) 2nd ed., Springer.
- Lalescu, C. C., Bramas, B., Rampp, M. & Wilczek, M. (2022). [*An efficient particle tracking algorithm for large-scale parallel pseudo-spectral simulations of turbulence*](https://doi.org/10.1016/j.cpc.2022.108406). *Comput. Phys. Commun.* 278, 108406.
- Lalescu, C. C., Teaca, B. & Carati, D. (2010). [*Implementation of high order spline interpolations for tracking test particles in discretized fields*](https://doi.org/10.1016/j.jcp.2009.10.046). *J. Comput. Phys.* 229(17), 5862–5869.

# Fields
The scheme stores no fields: `k` is carried as a type parameter.
"""
struct AB{k} <: AbstractParticleIntegrator
  function AB{k}() where {k}
    (k isa Int && 1 <= k <= 8) ||
      throw(ArgumentError("`AB(k)` takes a number of steps `k` from 1 to 8, got $k: the " *
                          "four-point Gauss–Legendre rule that integrates the weights is exact " *
                          "only through degree 7, so a higher order would be given silently " *
                          "wrong coefficients"))
    return new{k}()
  end
end

AB(k::Integer) = AB{Int(k)}()


# What the run and the step ask of a scheme: how many samples it integrates over, and its order of
# accuracy. The trail keeps exactly those samples.
_steps(::AB{k}) where {k} = k
_order_of_accuracy(::AB{k}) where {k} = k
trail_capacity(::AB{k}) where {k} = k


# The Adams weights on arbitrary nodes: with values f_j at times `nodes[j]` (relative to the start of
# the step), the integral over the step [0, h] of the polynomial through them is Σ_j w_j f_j, where
# w_j is the integral of the Lagrange basis L_j. Given the sample times alone these are the
# Adams–Bashforth weights; with the step's end `h` among the nodes, the Adams–Moulton ones.
# Four-point Gauss–Legendre integrates a basis of degree at most 7 exactly, hence at most 8 nodes,
# which is the bound the scheme constructors enforce. The whole computation is O(nodes²) host
# arithmetic per step, independent of the tracer count.
const _GAUSS_NODES = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
const _GAUSS_WEIGHTS = (0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538)

function _adams_weights(nodes::NTuple{N, Float64}, h::Float64) where {N}
  return ntuple(Val(N)) do j
    weight = 0.0
    for (ξ, w) in zip(_GAUSS_NODES, _GAUSS_WEIGHTS)
      t = h * (ξ + 1) / 2                      # map [-1, 1] → [0, h]
      basis = 1.0
      for m in 1:N
        m == j && continue
        basis *= (t - nodes[m]) / (nodes[j] - nodes[m])
      end
      weight += w * h / 2 * basis
    end
    weight
  end
end


# One step over `h` from `J` samples of the trail, the positions advanced in place. The unwrapped
# positions take the same terms through the grid-free form, so the two records share every
# displacement by construction.
function _advance_positions!(::Val{J}, particles::PhaseParticles, domain::FixedDomain, trail::ParticleTrail,
                             h::Float64) where {J}
  newest = trail[0]
  T = eltype(newest.value)
  samples = ntuple(i -> trail[1 - i].value, Val(J))
  nodes = ntuple(i -> trail[1 - i].time - newest.time, Val(J))    # 0, then negative
  b = _adams_weights(nodes, h)
  # ONE fused J-term displacement, wrap included (PF decision 73).
  prediction = ntuple(i -> (T(b[i]), samples[i]), Val(J))
  displace!(particles.positions, domain.grid, prediction...)
  particles.unwrapped_positions === nothing || displace!(particles.unwrapped_positions, prediction...)
  return particles
end


"""
    advect!(scheme, state, generator, domain, cache, dt;
            droplet_traversal = nothing, ice_traversal = nothing,
            tracer_traversal = nothing) -> state

Advance the positions of every set of particles of a DNS by one step, in place, under the particle
integration scheme `scheme`, whose docstring gives the update: the droplets, the ice particles and
the empty tracers all move by the same equation,
``\\mathrm{d}\\boldsymbol{X}/\\mathrm{d}t = \\boldsymbol{u}(t, \\boldsymbol{X})``.

The arguments are:
- `scheme` — the particle integration scheme, an [`AbstractParticleIntegrator`](@ref).
- `state` — the [`DNSState`](@ref GBGCloudPhysics.State.DNSState) whose particles move.
- `generator` — the run's [`DNSGenerator`](@ref GBGCloudPhysics.Generator.DNSGenerator), which
  supplies the scheme that interpolates the velocity to the particles.
- `domain` — the [`FixedDomain`](@ref), which supplies the box side the positions are wrapped into.
- `cache` — the run's [`ObservablesCache`](@ref GBGCloudPhysics.Cache.ObservablesCache). The
  step reads two things from it: the velocity field at the end of the step, which the field form of
  [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) has just left there, and the
  trails of the velocity at the particles, whose samples it integrates over.
- `dt` — the step size ``\\Delta t``, positive.
- `droplet_traversal`, `ice_traversal`, `tracer_traversal` — a
  [`ParticleTraversal`](@ref GBGCloudPhysics.State.ParticleTraversal) for each set, to gather the
  velocity in its memory-locality order; `nothing` gathers in particle order, with identical values.

The step refuses to run, with an `ErrorException`, unless the fields have taken exactly one step
past the particle positions and the trails' newest samples were taken at those positions: otherwise
it would move the particles with a velocity from the wrong time. A `dt` that is not positive and
finite, a cache built without particles, and one whose trails do not keep the number of samples
`scheme` works from, are each an `ArgumentError`. The step advances the cache's particles epoch,
the version of the positions, so a read of a trail throws as stale until the particle `deposit!`
closing the iteration adds the samples at the new positions.

While the trails hold fewer samples than the scheme integrates over, the step is taken with
`AB(j)` on the `j` samples present.
"""
function advect!(scheme::AbstractParticleIntegrator, state::DNSState, generator::DNSGenerator, domain::FixedDomain,
                 cache::ObservablesCache, dt::Real;
                 droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = nothing)
  # A non-positive step would put the new sample at a repeated or earlier time, and the weights
  # divide by the differences of the times.
  (isfinite(dt) && dt > 0) ||
    throw(ArgumentError("`dt` must be positive and finite, got $dt: the samples a particle scheme " *
                        "integrates over must lie at increasing times"))
  trails = trails_for_particle_step(cache, trail_capacity(scheme))
  _advect_set!(scheme, state.droplets, trails.droplets, domain, Float64(dt))
  _advect_set!(scheme, state.ice, trails.ice, domain, Float64(dt))
  _advect_set!(scheme, state.tracers, trails.tracers, domain, Float64(dt))
  # The positions changed, so the particles counter moves, once for the three sets, and the trails
  # read stale until the closing particle deposit.
  advance_particles_epoch!(cache)
  return state
end

_advect_set!(scheme, ::Nothing, trail, domain, h) = nothing
function _advect_set!(scheme::AB, particles::PhaseParticles, trail::ParticleTrail, domain::FixedDomain, h::Float64)
  if length(trail) >= _steps(scheme)
    # The full step: its number of samples is the scheme's own, known to the compiler.
    _advance_positions!(Val(_steps(scheme)), particles, domain, trail, h)
  else
    # Short of samples, the same scheme on the samples present: AB(1), …, AB(k − 1).
    _advance_positions!(Val(length(trail)), particles, domain, trail, h)
  end
  return particles
end


# The particle method of `deposit!` — the generic, and the one docstring covering all its forms,
# live in `Generator`. The cache checks that the field and the positions belong to one time, hands
# out each trail's next cached value, and stamps the samples once; this method supplies the
# interpolation, set by set.
function deposit!(cache::ObservablesCache, state::DNSState, generator::DNSGenerator, t::Real;
                  droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = nothing)
  _any_trail(cache)                      # a cache without particles is refused by name, first
  u = velocity_physical(cache)
  scheme = generator.interpolation_scheme
  traversals = (droplets = droplet_traversal, ice = ice_traversal, tracers = tracer_traversal)
  # The supersaturation over water at the droplets and the ice: the fluctuation interpolated there
  # plus the mean (the stencil's weights sum to one), read at the same positions and time.
  fill_s_w! = state.scalar_spectral === nothing ? nothing : function (value, set)
    interpolate!(value, scalar_physical(cache), _pick(state, set).positions, scheme; traversal = _order(_pick(traversals, set)))
    point_values(value) .+= state.mean_s_w
    return value
  end
  deposit_velocity_at_particles!(cache, t; fill_s_w!) do value, set
    interpolate!(value, u, _pick(state, set).positions, scheme; traversal = _order(_pick(traversals, set)))
  end
  return cache
end

_pick(x, ::Val{set}) where {set} = getfield(x, set)

# Whether a DNS state carries a set of particles at all: a run of the fields alone has no trail.
_carries_particles(state::DNSState) = !(state.droplets === nothing && state.ice === nothing && state.tracers === nothing)


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section): a scheme prints
# as the constructor call that rebuilds it.

Base.show(io::IO, ::AB{k}) where {k} = print(io, "AB(", k, ")")


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# The cloud's direct numerical simulation: its per-step storage and its step, the fields and the radii
# advanced together on the field scheme's stages.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    PhaseBuffers(accumulator, squared_radii, previous_squared_radii, s_w, growth_rate,
                 deposit_positions)

The per-step storage of one phase's particles in a DNS step, one value per particle: the
Runge–Kutta accumulator of the squared radius (`accumulator` [m²]), the squared radius at the
current stage of the field scheme and at the stage before (`squared_radii`,
`previous_squared_radii` [m²], never negative), the supersaturation over water extrapolated along
the particle's trail to the stage's time (`s_w`), the growth rate there (`growth_rate`
[m²/s], a `ScalarPointValues`, which also holds what each particle scatters), and the positions
the water taken between two stages is scattered at (`deposit_positions`, a `PointSet`: the
midpoints of the particle's positions extrapolated to the two stages).
"""
struct PhaseBuffers{V, P, X}
  accumulator            :: V
  squared_radii          :: V
  previous_squared_radii :: V
  s_w                    :: V
  growth_rate            :: P
  deposit_positions      :: X
end

function PhaseBuffers(particles::PhaseParticles)
  values() = fill!(similar(particles.r), zero(eltype(particles.r)))
  return PhaseBuffers(values(), values(), values(), values(), ScalarPointValues(values()), deepcopy(particles.positions))
end


"""
    DNSBuffers(field, traversals, droplets, ice, supersaturation_depletion_spectral,
               stage_fluct_s_w_spectral)

The per-step storage of a DNS: the field scheme's
[`FieldIntegratorBuffers`](@ref GBGCloudPhysics.Propagator.FieldIntegratorBuffers) (`field`), the
[`ParticleTraversal`](@ref GBGCloudPhysics.State.ParticleTraversal) the gathers and scatters visit
each set of particles in (`traversals`, a named tuple `(; droplets, ice, tracers)`, each entry
`nothing` for a set without one), the [`PhaseBuffers`](@ref) of the droplets and of the ice
(`droplets`, `ice`, `nothing` for an absent phase), and two fields in spectral representation:
the step's depletion of the supersaturation by the water the particles take
(`supersaturation_depletion_spectral`) and the supersaturation fluctuation at the current stage
(`stage_fluct_s_w_spectral`), each `nothing` when the run carries no cloud.
"""
struct DNSBuffers{FB, TV, BW, BI, DS}
  field                              :: FB
  traversals                         :: TV
  droplets                           :: BW
  ice                                :: BI
  supersaturation_depletion_spectral :: DS
  stage_fluct_s_w_spectral           :: DS
end

_traversal_order(::Nothing) = nothing
_traversal_order(traversal::ParticleTraversal) = traversal.order


"""
    step!(scheme, state, generator, buffers, cache, dt)

The DNS form of the package's `step!`: advance the fields, the particle radii and the height of
`state` (a [`DNSState`](@ref)) by one step `dt` [s] under `scheme` —
[`IFLowStorageRK3`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK3) or
[`IFLowStorageRK4`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK4) — with the right-hand sides
of `generator` (a [`DNSGenerator`](@ref)), the per-step storage `buffers` (a [`DNSBuffers`](@ref))
and the run's cache. Returns `state`.

Through the step every droplet and ice particle is taken along the path its trail extrapolates:
its velocity and the supersaturation over water it sees are the polynomials through the samples
of its trails ([`velocity_at_droplets_trail`](@ref GBGCloudPhysics.Cache.velocity_at_droplets_trail),
[`water_supersaturation_at_droplets_trail`](@ref GBGCloudPhysics.Cache.water_supersaturation_at_droplets_trail)),
and nothing is interpolated inside the step. The squared radii ride the field scheme's own stages,
growing at the extrapolated supersaturation; a particle whose squared radius would pass zero at a
stage lands on zero there and stays. The water the particles take between two stages is scattered
onto the grid at the midpoint of their two extrapolated positions and summed into the step's
depletion ``D`` of the supersaturation; the scheme advances the fluctuation plus the depletion,
``s' + D``, whose equation carries no condensation term, and the fluctuation at a stage, and at the
step's end, is that sum minus ``D``. Over a step the field thus loses exactly the water the
particles gained. At the step's end the height is ``h_n + u_\\text{vert}\\,\\Delta t`` and the mean
supersaturation the closed form at the new radii. The positions do not move here: they follow by
[`advect!`](@ref), along the same extrapolation.
"""
function step!(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, state::DNSState, generator::DNSGenerator,
               buffers::DNSBuffers, cache::ObservablesCache, dt)
  domain, resolved = generator.domain, generator.resolved
  û, φ̂ = state.velocity_spectral, state.scalar_spectral
  T = real(eltype(field_data(û)))
  a, b, d = _tableau(scheme, T)
  S = length(a)
  dt_T = T(dt)
  fb = buffers.field
  # Without the supersaturation (a run of the velocity alone, `φ̂ === nothing`) every supersaturation
  # line below is skipped, and without droplets and ice every coupling line: the step is the flow's.
  carries = φ̂ !== nothing
  couples = carries && !(state.droplets === nothing && state.ice === nothing)
  sb = fb.scalar
  hu = fb.stage1
  hφ = carries ? sb.stage1 : nothing
  D̂, ŝ = buffers.supersaturation_depletion_spectral, buffers.stage_fluct_s_w_spectral
  bw, bi = buffers.droplets, buffers.ice
  if couples
    fill!(field_data(D̂), zero(eltype(field_data(D̂))))
    # The trails the step extrapolates along: the newest samples are at the step's start.
    u_w = state.droplets === nothing ? nothing : velocity_at_droplets_trail(cache)
    u_i = state.ice === nothing ? nothing : velocity_at_ice_trail(cache)
    s_w = state.droplets === nothing ? nothing : water_supersaturation_at_droplets_trail(cache)
    s_i = state.ice === nothing ? nothing : water_supersaturation_at_ice_trail(cache)
    _start_radii!(bw, state.droplets)
    _start_radii!(bi, state.ice)
    k = _steps(generator.model.particle_integration_scheme)
    droplet_order = _traversal_order(buffers.traversals.droplets)
    ice_order = _traversal_order(buffers.traversals.ice)
  end
  c = zero(T)                                     # the stage's fraction of the step: c_{i+1} = c_i + d_i

  prepare!(resolved, state, domain, dt)

  for i in 1:S
    if i == 1
      u = velocity_physical(cache)
      ω = vorticity_physical(cache)
      φ = carries ? scalar_physical(cache) : nothing
      take_vorticity!(cache); take_velocity!(cache); carries && take_scalar!(cache)
      stage_φ̂ = φ̂                                # the depletion is zero at the step's start
    else
      u, ω = take_velocity!(cache), take_vorticity!(cache)
      to_physical!(u, û, domain.transform_plans, fb.nonlinear)
      vorticity_physical!(ω, û, domain, fb.nonlinear)
      if carries
        φ = take_scalar!(cache)
        if couples
          field_data(ŝ) .= field_data(φ̂) .- field_data(D̂)   # the stage's fluctuation: the sum less the depletion
          stage_φ̂ = ŝ
        else
          stage_φ̂ = φ̂
        end
        to_physical!(φ, stage_φ̂, domain.transform_plans, sb.nonlinear)
      end
    end

    velocity_rhs!(fb.nonlinear, resolved, û, u, ω, domain)
    if carries
      scalar_rhs!(sb.nonlinear, resolved, û, stage_φ̂, u, φ, domain; displaced_velocity_current = true)
      couples && i > 1 && add_depletion_linear_term!(sb.nonlinear, generator, D̂)
    end

    if i == 1
      multiply!(hu, dt_T, fb.nonlinear)
      carries && multiply!(hφ, dt_T, sb.nonlinear)
    else
      combine!(hu, a[i], hu, dt_T, fb.nonlinear)
      carries && combine!(hφ, a[i], hφ, dt_T, sb.nonlinear)
    end
    ℰ = velocity_integrating_factor(resolved, d[i] * dt)
    _exponential_update!(û, one(T), û, b[i], hu, domain, ℰ)
    i < S && _exponential_rotate!(hu, domain, ℰ)
    if carries
      ℰφ = scalar_integrating_factor(resolved, d[i] * dt)
      _exponential_update!(φ̂, one(T), φ̂, b[i], hφ, domain, ℰφ)
      i < S && _exponential_rotate!(hφ, domain, ℰφ)
    end

    if couples
      # The radii's stage: the supersaturation extrapolated to the stage's time, the law's rate at
      # the stage's squared radii, the 2N recursion with the field's coefficients, landing on zero.
      _extrapolate_s_w!(bw, s_w, k, Float64(c) * Float64(dt))
      _extrapolate_s_w!(bi, s_i, k, Float64(c) * Float64(dt))
      particle_growth_rates!(_rates(bw), _rates(bi), generator; droplet_s_w = _phase_field(bw, :s_w), ice_s_w = _phase_field(bi, :s_w),
                             droplet_r² = _phase_field(bw, :squared_radii), ice_r² = _phase_field(bi, :squared_radii))
      _advance_stage_radii!(bw, i == 1, a[i], b[i], dt_T)
      _advance_stage_radii!(bi, i == 1, a[i], b[i], dt_T)
      # The water taken between this stage and the next, scattered at the midpoints of the two
      # extrapolated positions, the cache's scalar array (consumed by the right-hand side above) as
      # the working storage of the scatter.
      _midpoints!(bw, state.droplets, u_w, k, Float64(c) * Float64(dt), Float64(c + d[i]) * Float64(dt), domain)
      _midpoints!(bi, state.ice, u_i, k, Float64(c) * Float64(dt), Float64(c + d[i]) * Float64(dt), domain)
      add_supersaturation_depletion!(D̂, generator, domain;
                                     droplet_r²_before = _phase_field(bw, :previous_squared_radii), droplet_r²_after = _phase_field(bw, :squared_radii),
                                     ice_r²_before = _phase_field(bi, :previous_squared_radii), ice_r²_after = _phase_field(bi, :squared_radii),
                                     droplet_positions = _phase_field(bw, :deposit_positions), ice_positions = _phase_field(bi, :deposit_positions),
                                     droplet_weights = _rates(bw), ice_weights = _rates(bi),
                                     droplet_traversal = droplet_order, ice_traversal = ice_order,
                                     physical_working = φ, spectral_working = ŝ)
    end
    c += d[i]
  end
  if couples
    field_data(φ̂) .-= field_data(D̂)              # the fluctuation at the step's end
    _end_radii!(state.droplets, bw)
    _end_radii!(state.ice, bi)
  end
  if carries
    state.h = state.h + state.u_vert * dt_T
    state.mean_s_w = mean_water_supersaturation(generator, state)
  end

  finalize!(resolved, state, domain)
  helmholtz_projection!(û, û, domain.multipliers)
  reality_projection!(û)
  carries && reality_projection!(φ̂)
  advance_fields_epoch!(cache)
  return state
end

# The per-phase pieces of the step, each a no-op for an absent phase.
_phase_field(::Nothing, name) = nothing
_phase_field(buffers::PhaseBuffers, name) = getfield(buffers, name)
_rates(::Nothing) = nothing
_rates(buffers::PhaseBuffers) = buffers.growth_rate

_start_radii!(::Nothing, particles) = nothing
_start_radii!(buffers::PhaseBuffers, particles::PhaseParticles) = (buffers.squared_radii .= particles.r .^ 2; buffers)

_end_radii!(::Nothing, buffers) = nothing
_end_radii!(particles::PhaseParticles, buffers::PhaseBuffers) = (particles.r .= sqrt.(buffers.squared_radii); particles)

# The supersaturation over water at the time τ past the step's start: the polynomial through the
# trail's samples (as many as the scheme integrates over, or the samples present), evaluated there.
_extrapolate_s_w!(::Nothing, trail, k, τ) = nothing
function _extrapolate_s_w!(buffers::PhaseBuffers, trail::ParticleTrail, k::Int, τ::Float64)
  J = min(k, length(trail))
  J == 1 && return (buffers.s_w .= point_values(trail[0].value); buffers)
  J == 2 && return _extrapolate_s_w!(Val(2), buffers, trail, τ)
  J == 3 && return _extrapolate_s_w!(Val(3), buffers, trail, τ)
  J == 4 && return _extrapolate_s_w!(Val(4), buffers, trail, τ)
  return _extrapolate_s_w!(Val(J), buffers, trail, τ)
end
function _extrapolate_s_w!(::Val{J}, buffers::PhaseBuffers, trail::ParticleTrail, τ::Float64) where {J}
  newest = trail[0]
  T = eltype(buffers.s_w)
  nodes = ntuple(j -> trail[1 - j].time - newest.time, Val(J))
  ℓ = _lagrange_weights(nodes, τ)
  samples = ntuple(j -> point_values(trail[1 - j].value), Val(J))
  buffers.s_w .= T(ℓ[1]) .* samples[1]
  for j in 2:J
    buffers.s_w .+= T(ℓ[j]) .* samples[j]
  end
  return buffers
end

# The Lagrange basis on `nodes` evaluated at τ: the polynomial through values f_j at the nodes is
# Σ_j ℓ_j f_j there.
function _lagrange_weights(nodes::NTuple{N, Float64}, τ::Float64) where {N}
  return ntuple(Val(N)) do j
    ℓ = 1.0
    for m in 1:N
      m == j && continue
      ℓ *= (τ - nodes[m]) / (nodes[j] - nodes[m])
    end
    ℓ
  end
end

# One stage of the 2N recursion for the squared radii, the field scheme's coefficients: the
# accumulator takes the stage's rate, the squared radius its share of the accumulator. Where the
# squared radius would pass zero the particle lands on zero, and its accumulator entry is cleared
# with it, so that the earlier rates it remembers cannot lift it again at the next stage.
_advance_stage_radii!(::Nothing, first, a, b, dt) = nothing
function _advance_stage_radii!(buffers::PhaseBuffers, first::Bool, a, b, dt)
  hr, r², before, rate = buffers.accumulator, buffers.squared_radii, buffers.previous_squared_radii, point_values(buffers.growth_rate)
  before .= r²
  first ? (hr .= dt .* rate) : (hr .= a .* hr .+ dt .* rate)
  r² .= before .+ b .* hr
  hr .= ifelse.(r² .> 0, hr, zero(eltype(hr)))
  r² .= ifelse.(r² .> 0, r², zero(eltype(r²)))
  return buffers
end

# The midpoints of a particle's positions extrapolated to the times τ_1 and τ_2 past the step's
# start: the start plus the average of the two Adams weights, as many samples as the scheme
# integrates over or the samples present, wrapped into the box.
_midpoints!(::Nothing, particles, trail, k, τ_1, τ_2, domain) = nothing
function _midpoints!(buffers::PhaseBuffers, particles::PhaseParticles, trail::ParticleTrail, k::Int, τ_1::Float64,
                     τ_2::Float64, domain::FixedDomain)
  J = min(k, length(trail))
  J == 1 && return _midpoints!(Val(1), buffers, particles, trail, τ_1, τ_2, domain)
  J == 2 && return _midpoints!(Val(2), buffers, particles, trail, τ_1, τ_2, domain)
  J == 3 && return _midpoints!(Val(3), buffers, particles, trail, τ_1, τ_2, domain)
  J == 4 && return _midpoints!(Val(4), buffers, particles, trail, τ_1, τ_2, domain)
  return _midpoints!(Val(J), buffers, particles, trail, τ_1, τ_2, domain)
end
function _midpoints!(::Val{J}, buffers::PhaseBuffers, particles::PhaseParticles, trail::ParticleTrail, τ_1::Float64,
                     τ_2::Float64, domain::FixedDomain) where {J}
  newest = trail[0]
  T = eltype(newest.value)
  nodes = ntuple(j -> trail[1 - j].time - newest.time, Val(J))
  b_1, b_2 = _adams_weights(nodes, τ_1), _adams_weights(nodes, τ_2)
  terms = ntuple(j -> (T((b_1[j] + b_2[j]) / 2), trail[1 - j].value), Val(J))
  displace!(buffers.deposit_positions, particles.positions, domain.grid, terms...)
  return buffers
end


"""
    allocate_buffers(scheme, state, cache, domain;
                     droplet_traversal = nothing, ice_traversal = nothing,
                     tracer_traversal = nothing)

The DNS form of the package's `allocate_buffers`: the [`DNSBuffers`](@ref) of a run — the field
scheme's per-step storage (a particle scheme has none of its own), the traversal order of each set
of particles, the [`PhaseBuffers`](@ref) of the droplets and the ice, and the two fields of the
coupling — sized to `state` (a [`DNSState`](@ref)) on `domain`.
"""
function allocate_buffers(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, state::DNSState, cache::ObservablesCache, domain::FixedDomain;
                          droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = nothing)
  field = allocate_buffers(scheme, domain; scalar = state.scalar_spectral !== nothing)
  phase(::Nothing) = nothing
  phase(particles::PhaseParticles) = state.scalar_spectral === nothing ? nothing : PhaseBuffers(particles)
  couples = state.scalar_spectral !== nothing && !(state.droplets === nothing && state.ice === nothing)
  return DNSBuffers(field, (droplets = droplet_traversal, ice = ice_traversal, tracers = tracer_traversal),
                    phase(state.droplets), phase(state.ice),
                    couples ? new_scalar_field_spectral(domain) : nothing, couples ? new_scalar_field_spectral(domain) : nothing)
end


"""
    deposit!(cache, state, generator, buffers, t)

The DNS form of the package's `deposit!`: close a step by recovering the velocity, vorticity and
supersaturation of `state` (a [`DNSState`](@ref)) into `cache` in physical representation, with
the fastest flow speed, and then the velocity at every particle as the newest sample of its set's
trail, labelled with the time `t` — the field deposit of the resolved flow followed by the particle
deposit. Returns `cache`.
"""
function deposit!(cache::ObservablesCache, state::DNSState, generator::DNSGenerator, buffers::DNSBuffers, t::Real)
  deposit!(cache, state, generator.domain, buffers.field)
  _carries_particles(state) &&
    deposit!(cache, state, generator, t; droplet_traversal = buffers.traversals.droplets,
             ice_traversal = buffers.traversals.ice, tracer_traversal = buffers.traversals.tracers)
  return cache
end

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# The model values' keyword forms. The models are `Generator`'s; their keyword constructors live here
# because their defaults are this module's schemes (and the DNS's Courant number its CFL ceiling).
# A scheme the model cannot step with is refused by name.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

ParcelModel(; integration_scheme::AbstractIntegrator = RosenbrockW34(), reltol::Real = 1e-6, abstol::Real = 1e-12,
            element_type::Type = Float64) =
  integration_scheme isa RosenbrockW34 ? ParcelModel(integration_scheme, reltol, abstol, element_type) :
  throw(ArgumentError("the parcel model steps with `RosenbrockW34()`, got $(typeof(integration_scheme))"))

_langevin_scheme(scheme) = scheme isa Union{IFHeun, IFEuler} ? scheme :
  throw(ArgumentError("a Langevin model steps with `IFHeun()` (the default) or `IFEuler()`, got $(typeof(scheme))"))

StationaryLangevin(; var_s_w::Real, τ_s_w::Real, dt::Real, integration_scheme::AbstractIntegrator = IFHeun(),
                   element_type::Type = Float64) =
  StationaryLangevin(var_s_w, τ_s_w, dt, _langevin_scheme(integration_scheme), element_type)

NonstationaryLangevin(; τ_s_w::Real, τ_ε_s_w::Real, closure, dt::Real, integration_scheme::AbstractIntegrator = IFHeun(),
                      element_type::Type = Float64) =
  NonstationaryLangevin(τ_s_w, τ_ε_s_w, closure, dt, _langevin_scheme(integration_scheme), element_type)

function DNS(domain::FixedDomain; velocity_forcing, supersaturation_forcing, k = nothing, ε = nothing, var_s_w = nothing,
             field_integration_scheme::AbstractIntegrator = IFLowStorageRK3(), cfl = nothing, max_dt::Real = Inf,
             particle_integration_scheme::AbstractParticleIntegrator = AB(3), shortened_first_steps::Bool = true,
             interpolation_scheme = CatmullRom, traversal_mode::Symbol = :automatic, unwrapped::Bool = false)
  field_integration_scheme isa Union{IFLowStorageRK3, IFLowStorageRK4} ||
    throw(ArgumentError("a DNS advances its fields with `IFLowStorageRK3()` (the default) or `IFLowStorageRK4()`, " *
                        "got $(typeof(field_integration_scheme))"))
  cfl = cfl === nothing ? recommended_cfl(field_integration_scheme, domain) : cfl
  return DNS(domain, velocity_forcing, supersaturation_forcing, k, ε, var_s_w, field_integration_scheme, cfl, max_dt,
             particle_integration_scheme, shortened_first_steps, interpolation_scheme, traversal_mode, unwrapped)
end

DNS(; grid_points_per_axis, side_length::Real, dealiasing::DealiasingStrategy = TwoThirds(), element_type::Type = Float64,
    array_family = Array, fft_flags = nothing, fft_timelimit::Real = Inf, kwargs...) =
  DNS(FixedDomain(; grid_points_per_axis, side_length, dealiasing, element_type, array_family, fft_flags,
                  fft_timelimit); kwargs...)

end # module Propagator
