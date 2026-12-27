"""
    Propagator

This module holds the interchangeable time-stepping schemes. Every scheme advances its state in place through
`step!`: a Langevin scheme a particle ensemble, the parcel scheme the parcel state, keeping
the start so that a step its error estimate rejects can be undone.

Every scheme advances the growth in ``r^2``, the variable diffusional growth is linear in: the
uncorrected law's rate ``2 A_3 s``, twice the growth coefficient times the supersaturation, does not depend on the radius at all, and complete evaporation is
a transversal crossing of zero rather than an approach at unbounded speed. The state itself is the
radius; a scheme squares it on entry and takes the root on exit.

The Langevin schemes are of the *exponential* family: the linear relaxation of the
supersaturation fluctuations — an Ornstein–Uhlenbeck process — is advanced *exactly*, through its
flow map ``\\mathrm{e}^{\\lambda \\Delta t}`` and the matching exact Gaussian increment, with no
stability restriction; the growth of the squared radii and the conditional-rate sink (the condensation's depletion given
each fluctuation) are advanced explicitly, by a Runge–Kutta stage combination. The parcel scheme is *linearly implicit*, each
stage solving a ``2\\times2`` system with the Jacobian of the growth — which in ``r^2`` is the phase
relaxation alone for the uncorrected law, and carries the genuine stiffness of the Kelvin term near
activation once a curvature correction is composed in.

- [`AbstractIntegrator`](@ref) — the supertype of the schemes.
- [`IFHeun`](@ref), [`IFEuler`](@ref) — the Langevin schemes: the two-stage Heun
  (the default, second order in the explicit part) and the one-stage Euler (first order, one
  evaluation per step; the comparison scheme).
- [`RosenbrockW34`](@ref) — the parcel scheme: the Rosenbrock-W method ROS34PW1a of Rang &
  Angermann (2005), order 3 with an embedded order-2 error estimate.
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
- [`deposit!`](@ref GBGCloudPhysics.Propagator.deposit!) — store the observables (what the next step starts from) at
  the new state, which a step leaves for you to do.

A direct numerical simulation advances its fields with an integrating-factor scheme — the
diffusive part exactly, the nonlinear term by a Runge–Kutta stage combination — and its particles
with an Adams scheme on the velocity sampled along their paths:
- [`IFLowStorageRK3`](@ref), [`IFLowStorageRK4`](@ref) — the
  field schemes (the low-storage third-order workhorse and its fourth-order sibling in the same two
  stage arrays); [`recommended_cfl`](@ref) — a scheme's advective-CFL ceiling.
- [`FieldIntegratorBuffers`](@ref), [`DNSBuffers`](@ref), [`PhaseBuffers`](@ref) — the per-step
  working storage of the fields, of a cloud's fields and radii, and of one phase's particles.
- [`AbstractParticleIntegrator`](@ref) — the particle scheme, [`AB`](@ref); [`advect!`](@ref)
  advances the trajectories one step.
"""
module Propagator

using Random: randn!, AbstractRNG
using Statistics: mean
using GBGPeriodicFields

using ..SimulationDomain: FixedDomain, _retained_nyquist_fraction, DealiasingStrategy,
                          new_vector_field_spectral, new_scalar_field_spectral
using ..Observables: max_speed, vorticity_physical!, mean_water_supersaturation
using ..State: ParcelState, PhaseSample, LangevinState,
               PhaseParticles, ParticleTrail, ParticleTraversal, _order, DNSState
import ..State: trail_capacity
using ..Generator: ParcelGenerator, LangevinGenerator, stage_growth_rates, rhs!, fluctuation_transition, noise_correction,
                   fluctuation_sink!,
                   prepare!, finalize!,
                   velocity_integrating_factor, supersaturation_integrating_factor,
                   DNSGenerator, particle_growth_rates!, advance_supersaturation_depletion!,
                   growth_and_conditional_rates!
# The model values' keyword constructors are defined here, where their default schemes are.
import ..Generator: ParcelModel, StationaryLangevin, NonstationaryLangevin, DNS
using ..SimulationDomain: TwoThirds
using ..Cache: LangevinCache, ParcelCache, growth_rates, growth_jacobian, conditional_condensation_rate_at_droplets,
               conditional_condensation_rate_at_ice, conditional_condensation_rate_at_tracers,
               conditional_deposition_rate_at_droplets, conditional_deposition_rate_at_ice,
               conditional_deposition_rate_at_tracers, advance_epoch!,
               DNSCache, velocity_physical, vorticity_physical, water_supersaturation_fluctuation_physical, advance_fields_epoch!,
               take_growth!, take_rates!, deposit_growth!, deposit_rates!, deposit_jacobian!,
               take_velocity!, take_vorticity!, take_fluct_s_w!,
               deposit_velocity!, deposit_vorticity!, deposit_fluct_s_w!, deposit_max_speed!,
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

This is the supertype of the time-stepping schemes. A Langevin scheme implements
[`step!(scheme, state, generator, buffers, cache, t, dt; rng)`](@ref step!), advancing the ensemble
`state` by one timestep in place; a parcel scheme implements
`step!(scheme, state, generator, buffers, cache, dt)`, advancing the parcel state in
place and returning its error estimate and the raw squared radii. Every scheme implements [`allocate_buffers(scheme, state)`](@ref allocate_buffers),
building exactly the workspace arrays it writes into.
"""
abstract type AbstractIntegrator end

"""
    IFHeun()

This is the two-stage integrating-factor (exponential) Heun scheme, the default. With ``\\lambda < 0`` the fluctuations'
relaxation rate ([`relaxation_rate`](@ref GBGCloudPhysics.Generator.relaxation_rate)),
``\\alpha = \\mathrm{e}^{\\lambda \\Delta t}`` its exact flow map over the step, ``b`` the noise
amplitude ([`noise_amplitude`](@ref GBGCloudPhysics.Generator.noise_amplitude)), ``F`` the growth
rate ``\\mathrm{d}r^2/\\mathrm{d}t`` of a particle's squared radius and ``G`` the conditional-rate
sink on its fluctuation (zero in the stationary model, of fixed variance), one step of a particle's
``(r^2, s_\\text{w}')``, the fluctuation written without its subscript, is

```math
\\begin{aligned}
(r^{*})^2 &= r_n^2 + \\Delta t F_n, &
s^{*} &= \\alpha \\bigl(s_n + \\Delta t G_n\\bigr) + \\eta, \\\\
r_{n+1}^2 &= r_n^2 + \\tfrac{\\Delta t}{2}\\bigl(F_n + F^{*}\\bigr), &
s_{n+1} &= s^{*} + \\tfrac{\\Delta t}{2}\\bigl(G^{*} - \\alpha G_n\\bigr) + (\\gamma_n - 1) \\eta,
\\end{aligned}
```

with ``F_n``, ``G_n`` evaluated at the start of the step (already computed and stored in the cache by
the previous step), ``F^{*}``, ``G^{*}`` the whole right-hand side at the predictor, evaluated afresh
at the predictor's radii and its height ``h + u_\\text{vert} \\Delta t`` (the height plus the updraft's lift), and one Gaussian increment ``\\eta = c \\xi``,
``\\xi \\sim \\mathcal{N}(0, 1)``, shared by the predictor and the corrector, which scales it by
``\\gamma_n`` ([`noise_correction`](@ref GBGCloudPhysics.Generator.noise_correction) at the step's
start: 1 on the stationary model; on the nonstationary model the factor that keeps the variance
second order while the sink drains it within the step). On the tracers (water-free air samples) of the
nonstationary model the increments are drawn with their sample mean over the tracers removed, as
the sink is, so that the tracers' mean fluctuation stays exactly zero.

Both ``\\alpha`` and the increment's scale ``c`` come from
[`fluctuation_transition`](@ref GBGCloudPhysics.Generator.fluctuation_transition): in the stationary
model ``c = b \\sqrt{(\\alpha^2 - 1)/(2\\lambda)}``, the exact Ornstein–Uhlenbeck increment at the
fluctuations' stationary variance; in the nonstationary model, whose variance decays over the
step, it is instead the scale that carries that decaying variance exactly across the step — holding
``b`` fixed over the step would be only first order there. A squared radius that would fall below
zero lands on zero, where the particle has evaporated and its rate is zero: a particle whose
predictor reaches zero ends the step at zero, and one whose corrected ``r^2`` would pass zero lands
there. At a constant rate a particle so lands at the end of the step in which it crosses, half a
step late on average.

Both channels are then exact in their own exactly-integrable part. The increment is the exact
Ornstein–Uhlenbeck transition over ``\\Delta t``: in the stationary model, where ``G \\equiv 0``, the
fluctuation update is exact in distribution for *any* step. The growth is exact for the uncorrected
law (no curvature, solute or accommodation correction) at constant supersaturation, where ``F`` is constant and ``r^2`` is linear in ``t``, for any step
as well; what remains is the truncation error of the coupling — the variation of the supersaturation
a particle sees within the step — which is what the corrector is second order in. The mean
supersaturation of the predictor and of the new state is the closed form at their radii and height;
it is never stepped.

A step evaluates the growth law (and the closure, the estimate of the conditional rates) twice; the workspace is one predictor
array per state array, one array of increments per fluctuation array and one growth-rate array per
condensed phase.
"""
struct IFHeun <: AbstractIntegrator end

"""
    IFEuler()

This is the one-stage integrating-factor (exponential) Euler scheme: it takes the predictor of
[`IFHeun`](@ref) as the update, ``r_{n+1}^2 = r_n^2 + \\Delta t F_n`` and ``s_{n+1} = \\alpha (s_n + \\Delta t G_n) + \\eta``
— first order in the explicit part, exact in the fluctuations' relaxation and noise. A step
evaluates the growth law once and needs no predictor array (only the arrays the Gaussian
increments are drawn into); it is the scheme to compare the default against, and adequate when the
growth is slow on the scale of the step.
"""
struct IFEuler <: AbstractIntegrator end


"""
    LangevinBuffers(predictor, noise, rhs, sink)

This is the preallocated workspace a scheme writes into, built per scheme by
[`allocate_buffers(scheme, state)`](@ref allocate_buffers) so that a step allocates nothing at the ensemble's
scale: exactly the arrays that scheme needs, with an array only another scheme would use left
`nothing`.

These are the arrays the scheme computes into: one stage is written into an array and the next stage
overwrites it, so the workspace holds nothing you should read between steps.

# Arguments
- `predictor` — the predictor state ``(r^{*}, s^{*})``, an
  [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState) of arrays shaped like the state;
  [`IFHeun`](@ref) only, else `nothing`.
- `noise` — the named tuple `(; droplets, ice, tracers)` of arrays the Gaussian increments are
  drawn into (`tracers` is `nothing` in the stationary model); `IFHeun` keeps them for its
  corrector.
- `rhs` — the named tuple `(; droplets, ice)` of arrays the corrector's growth rates are written
  into; `IFHeun` only, else `nothing`.
- `sink` — on the nonstationary model, the named tuple `(; droplets, ice, tracers)` of arrays the
  sink on the fluctuations is written into: at the step's start, from the conditional rates the
  cache holds, and under `IFHeun` again at the predictor; `nothing` on the stationary model.

# Fields
- `predictor`, `noise`, `rhs`, `sink` — the arguments, as given.
"""
struct LangevinBuffers{P, N, R, G}
  predictor :: P
  noise     :: N
  rhs       :: R
  sink      :: G
end

"""
    allocate_buffers(scheme, state)

Allocate and return the workspace `scheme` (an [`AbstractIntegrator`](@ref)) needs for `state`: a
[`LangevinBuffers`](@ref) for the Langevin schemes, a [`ParcelBuffers`](@ref) for the parcel's. Each scheme
builds *exactly* the arrays it writes into, and the two Langevin schemes need different ones:
handing the workspace of [`IFHeun`](@ref) to [`IFEuler`](@ref), or the other way
round, makes [`step!`](@ref) throw an `ArgumentError`. The parcel scheme [`RosenbrockW34`](@ref)
writes into no arrays at all: its workspace is the `ParcelBuffers`, three parcel states. Asking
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
_sink_arrays(state) = state.tracers === nothing ? nothing : _noise_arrays(state)

allocate_buffers(::IFHeun, state::LangevinState) =
  LangevinBuffers(LangevinState(_similar_samples(state.droplets), _similar_samples(state.ice),
                                         _similar_samples(state.tracers), state.mean_s_w, state.h, state.u_vert),
                    _noise_arrays(state), (droplets = _similar_radii(state.droplets), ice = _similar_radii(state.ice)),
                    _sink_arrays(state))

allocate_buffers(::IFEuler, state::LangevinState) = LangevinBuffers(nothing, _noise_arrays(state), nothing, _sink_arrays(state))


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

The first stage reads the growth rates and the conditional rates `cache` holds at the start of the
step, forms the sink from the latter with
[`fluctuation_sink!`](@ref GBGCloudPhysics.Generator.fluctuation_sink!), and recomputes neither; the fluctuations' transition over the step is
[`fluctuation_transition`](@ref GBGCloudPhysics.Generator.fluctuation_transition) at the step's
start, and later stages are evaluated afresh from `generator`. The step lifts the height by
``u_\\text{vert} \\Delta t``, the updraft times the step, and completes the mean supersaturation of the predictor and of the
new state by the closed form at their radii and height. Once the step completes, reading `cache`
throws until [`deposit!`](@ref GBGCloudPhysics.Propagator.deposit!) stores them at the new
state: a loop you write is `step!` then `deposit!`.

It returns `state`. The parcel's `step!(scheme, state, generator, buffers, cache, dt)` returns the
radii's error estimates [m] and the raw squared radii.

# Arguments
- `scheme` — the scheme to step with, `IFHeun()` or `IFEuler()`.
- `state` — the ensemble this call mutates.
- `generator` — the [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator): the
  equations of motion, their conditions, and the closure.
- `buffers` — the scheme's [`LangevinBuffers`](@ref).
- `cache` — the run's [`LangevinCache`](@ref GBGCloudPhysics.Cache.LangevinCache).
- `t`, `dt` — the current time and the timestep.
- `rng` — the random stream the Gaussian increments are drawn from, required: the run's own.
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
  G = _start_sink!(buffers.sink, generator, cache, x)               # G_n, from the deposited rates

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
  # growth part lands in the scheme's rhs arrays, its sink part in the sink arrays (G_n is consumed
  # into the state first, freeing them); the generator re-estimates the closure at the predictor
  # inside `rhs!`.
  _corrector_start!(_fluctuations(x.droplets), s★_w, half * α, _field(G, :droplets), δ, ξ.droplets)
  _corrector_start!(_fluctuations(x.ice),      s★_i, half * α, _field(G, :ice),      δ, ξ.ice)
  _corrector_start!(_fluctuations(x.tracers),  s★_t, half * α, _field(G, :tracers),  δ, ξ.tracers)
  G★ = buffers.sink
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

# G_n: the sink at the step's start, formed by the generator from the conditional rates the cache
# holds at every particle (read through its accessors, so what the step reads is visible here), into
# the scheme's sink arrays; `nothing` on the stationary model.
_start_sink!(::Nothing, generator, cache, x) = nothing
function _start_sink!(sink, generator, cache, x)
  at(read, set) = set === nothing ? nothing : read(cache)
  condensation = (droplets = at(conditional_condensation_rate_at_droplets, x.droplets),
                  ice = at(conditional_condensation_rate_at_ice, x.ice),
                  tracers = conditional_condensation_rate_at_tracers(cache))
  deposition = (droplets = at(conditional_deposition_rate_at_droplets, x.droplets),
                ice = at(conditional_deposition_rate_at_ice, x.ice),
                tracers = conditional_deposition_rate_at_tracers(cache))
  into(::Nothing) = nothing
  into(array) = PhaseSample(nothing, array, nothing)
  fluctuation_sink!((droplets = into(sink.droplets), ice = into(sink.ice), tracers = into(sink.tracers)),
                    generator, condensation, deposition)
  return sink
end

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
  G = _start_sink!(buffers.sink, generator, cache, x)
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

This is the Rosenbrock-W method ROS34PW1a of Rang & Angermann (2005) — four stages, order 3, with an embedded order-2 estimate for
step control — the scheme of the parcel model. It is linearly implicit: with ``\\boldsymbol{f}`` the
growth ([`growth_rates`](@ref GBGCloudPhysics.Cache.growth_rates)), ``\\boldsymbol{J}`` its
Jacobian at the start of the step and ``\\partial_t \\boldsymbol{f} = u_\\text{vert} \\partial_h \\boldsymbol{f}``
its explicit time derivative, through the height ``h`` the updraft lifts the parcel by (both from
[`growth_jacobian`](@ref GBGCloudPhysics.Cache.growth_jacobian), stored in the cache there), each
stage ``i = 1, \\dots, 4`` solves the ``2\\times2`` system

```math
\\Bigl(\\frac{\\boldsymbol{I}}{\\gamma\\Delta t} - \\boldsymbol{J}\\Bigr) \\boldsymbol{k}_i
  = \\boldsymbol{f}\\Bigl(h_n + c_i u_\\text{vert} \\Delta t, \\boldsymbol{u}_n + \\sum_{j<i} a_{ij} \\boldsymbol{k}_j\\Bigr)
  + d_i \\Delta t \\partial_t \\boldsymbol{f}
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
activation, which is physical and survives any change of variable. Every other constant in the
display is the tableau of OrdinaryDiffEq.jl's `ROS34PW1a`.

A step evaluates the growth law twice beyond the one stored at its start (stage 3 re-uses it, its
abscissa being zero) and needs no workspace arrays.

# References
- Rang, J. & Angermann, L. (2005). [*New Rosenbrock W-methods of order 3 for partial differential algebraic equations of index 1*](https://doi.org/10.1007/s10543-005-0035-y). *BIT Numer. Math.* 45, 761–787.
"""
struct RosenbrockW34 <: AbstractIntegrator end

"""
    order(scheme)

This is the order of accuracy a scheme declares. A parcel scheme's tunes its embedded-error step control
([`StepController`](@ref), [`initial_step`](@ref)); a field scheme's of the direct numerical
simulation, `3` for [`IFLowStorageRK3`](@ref) and `4` for [`IFLowStorageRK4`](@ref), bounds the
order its coupled particles can reach, and with it the length of the first steps. Every scheme
states its own: one that does not cannot be run where its order is needed, rather than being run
with another scheme's.
"""
function order end
order(::RosenbrockW34) = 3

"""
    ParcelBuffers(start, stage, landed)

This is the workspace of the parcel scheme [`RosenbrockW34`](@ref), built by
[`allocate_buffers(scheme, state)`](@ref allocate_buffers): three parcel states of the run's concentrations, so
that a step builds no state of its own.

# Arguments
- `start` — the state the latest step began at, which [`step!`](@ref) keeps: a rejected step is
  undone by `copyto!(state, buffers.start)`.
- `stage` — the state of the step's intermediate stages.
- `landed` — the trial a search for complete evaporation ([`land_on_crossing`](@ref)) commits.

# Fields
- `start`, `stage`, `landed` — the arguments, as given.
"""
struct ParcelBuffers{S <: ParcelState}
  start  :: S
  stage  :: S
  landed :: S
end

_copy(x::ParcelState) = ParcelState(x.s_w, x.r_w, x.r_i, x.h, x.n_w, x.n_i, x.u_vert)
allocate_buffers(::RosenbrockW34, state::ParcelState) = ParcelBuffers(_copy(state), _copy(state), _copy(state))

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
`(; droplets, ice)` of the scheme's working variable ``r^2`` at the end of the step *before*
landing, negative where the step carried a phase past complete evaporation — the sign
[`crosses`](@ref) and [`land_on_crossing`](@ref) locate the event by.

The first stage reads the growth rates and the Jacobian `cache` holds at the state; the later
stages evaluate the growth law at their own radii and height ``h_n + c_i u_\\text{vert} \\Delta t``,
each with the mean supersaturation in closed form there. The new state's height is
``h_n + u_\\text{vert} \\Delta t`` and its mean supersaturation the closed form at its radii and
height. The start is kept in `buffers.start`: a rejected step is undone by
`copyto!(state, buffers.start)`. On acceptance, store the observables at the new state with
[`deposit!`](@ref GBGCloudPhysics.Propagator.deposit!); a rejected step leaves `cache` current at the
start, which is where the next trial needs it.

# Arguments
- `scheme` — the scheme to step with, `RosenbrockW34`.
- `state` — the `ParcelState`, advanced in place.
- `generator` — the [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator): the
  equations of motion and their conditions.
- `buffers` — the scheme's [`ParcelBuffers`](@ref).
- `cache` — the run's [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache), current at the state.
- `dt` — the trial step [s].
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

It returns `true` when a parcel step from `start`, a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState),
carried a phase through complete evaporation. The argument `squared_radii` is the tuple of raw squared radii
[`step!`](@ref) returns; a phase crosses when it was present at the start (``r > 0``) and its ``r^2`` came out at or
below zero. A phase already at zero never re-crosses.
"""
crosses(start::ParcelState, squared_radii) =
  (start.r_w > 0 && squared_radii.droplets ≤ 0) || (start.r_i > 0 && squared_radii.ice ≤ 0)

"""
    land_on_crossing(scheme, state, generator, buffers, cache, dt, squared_radii)

Locate the complete evaporation a step of length `dt` crossed, `state` being what [`step!`](@ref)
left from `buffers.start` and `squared_radii` what it returned, and return the step length
at which the first phase to vanish reaches ``r^2 = 0``. The state is left at the state of that step
— the phase exactly at zero, the run then continuing with it there. Every trial is one
`step!` of the scheme from the same start, so the values `cache` holds there stay valid
throughout.

The root of ``r^2(\\tau)`` in the step length ``\\tau`` is found by the Illinois iteration — a
bracketed secant, the bracket being ``(0, r_n^2)`` and ``(\\Delta t, r^2(\\Delta t) \\le 0)`` — to a
bracket width of ``10^{-12} \\Delta t``, or until its two ends are adjacent numbers of the
state's element type (in `Float32` the narrower width is not resolved), or a trial lands on
``r^2 = 0`` exactly. An iteration that has not converged in 64 trials throws an `ErrorException`
naming its bracket. Its first chord is the closed-form crossing of the
uncorrected law at constant supersaturation,

```math
\\tau^{*} = -\\frac{r_n^2}{(\\mathrm{d}r^2/\\mathrm{d}t)_n},
```

exact there because ``r^2`` is linear in ``t`` and the scheme integrates a constant right-hand side
exactly; with the supersaturation varying over the step the iteration adds one or two evaluations.

# Arguments
- `scheme`, `generator`, `buffers`, `cache` — as for `step!`.
- `state` — the state the step that crossed left, set to the landed state on return.
- `dt` — the step [s] that crossed.
- `squared_radii` — the raw ``r^2`` that step returned.
"""
function land_on_crossing(scheme, state::ParcelState, generator, buffers::ParcelBuffers, cache, dt, squared_radii)
  start, landed = buffers.start, buffers.landed
  copyto!(landed, state)                                   # the full step, the first trial past zero
  y0 = (droplets = start.r_w * start.r_w, ice = start.r_i * start.r_i)
  chord(a, b) = dt * a / (a - b)                       # where the line from (0, a) to (dt, b) reaches zero
  τ_w = start.r_w > 0 && squared_radii.droplets ≤ 0 ? chord(y0.droplets, squared_radii.droplets) : typeof(dt)(Inf)
  τ_i = start.r_i > 0 && squared_radii.ice      ≤ 0 ? chord(y0.ice,      squared_radii.ice)      : typeof(dt)(Inf)
  droplets = τ_w ≤ τ_i                                 # the phase that vanishes first
  pick(y) = droplets ? y.droplets : y.ice
  lo, f_lo = zero(dt), pick(y0)                        # r² > 0 at τ = 0
  hi, f_hi = dt, pick(squared_radii)                   # r² ≤ 0 at τ = dt
  T = typeof(state.r_w)
  # The bracket is closed when it is narrower than 1e-12 dt, or when its ends are adjacent in the
  # state's type: the step converts its length to that type, so no trial between them is new.
  closed(lo, hi) = hi - lo ≤ 1e-12 * dt || nextfloat(T(lo)) ≥ T(hi)
  side = 0
  converged = false
  for _ in 1:64
    closed(lo, hi) && (converged = true; break)
    τ = (f_hi * lo - f_lo * hi) / (f_hi - f_lo)         # the chord's zero (regula falsi)
    copyto!(state, start)
    _, y = step!(scheme, state, generator, buffers, cache, τ)
    f = pick(y)
    if f ≤ 0
      hi, f_hi = τ, f
      copyto!(landed, state)
      side == -1 && (f_lo /= 2); side = -1               # Illinois: the same side twice halves the other
      f == 0 && (converged = true; break)
    else
      lo, f_lo = τ, f
      side == 1 && (f_hi /= 2); side = 1
    end
  end
  converged || closed(lo, hi) ||
    error("the complete evaporation was not located in 64 trials: the crossing lies in the step lengths [$lo, $hi] s")
  copyto!(state, landed)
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

It returns the tolerance-weighted norm of a scheme's embedded `error` estimate (the first value the parcel
[`step!`](@ref) returns) between the parcel states `state` and `state_new`,

```math
\\mathrm{err} = \\sqrt{\\frac{1}{2} \\sum_{\\phi} \\Bigl(\\frac{e_\\phi}{\\texttt{abstol} + \\max(\\lvert u_\\phi\\rvert, \\lvert u_\\phi^{\\mathrm{new}}\\rvert) \\texttt{reltol}}\\Bigr)^2},
```

the Hairer–Nørsett–Wanner norm over both phases' radii [m] and errors: a step is accepted when it is at most 1.

With the defaults (`reltol = 1e-6`, `abstol = 1e-12` m) the relative tolerance governs a droplet of
a few microns — one part in ``10^6`` of its radius — while the absolute floor takes over below
``10^{-6}`` m, so a droplet on its way to evaporating is not resolved to a precision
nothing downstream can use. The scale multiplying `reltol` is the radius itself, which is what makes
the criterion independent of the unit the radius is measured in.

# Arguments
- `error` — the embedded error estimate `step!` returned, in metres.
- `state`, `state_new` — the states at the step's start and end, whose radii scale the relative tolerance.
- `abstol`, `reltol` — the tolerances: absolute [m] and relative.
"""
function error_norm(error, state::ParcelState, state_new::ParcelState, abstol, reltol)
  w = error[1] / (abstol + max(abs(state.r_w), abs(state_new.r_w)) * reltol)
  i = error[2] / (abstol + max(abs(state.r_i), abs(state_new.r_i)) * reltol)
  return sqrt((w^2 + i^2) / 2)
end

"""
    StepController(reltol, abstol)

This is the proportional–integral step controller of the parcel run, its step policy: from a step's error
estimate ``\\mathrm{err}`` ([`error_norm`](@ref)) it proposes the next step by
``\\Delta t_{n+1} = \\Delta t_n / q``, ``q = \\max\\bigl(1/q_{\\max}, \\min(1/q_{\\min}, \\mathrm{err}^{\\beta_1} \\mathrm{err}_{\\text{old}}^{-\\beta_2} / \\gamma)\\bigr)``
with ``\\beta_1 = 7/(10 p)``, ``\\beta_2 = 2/(5 p)`` for a scheme of order ``p`` ([`order`](@ref)), the safety factor
``\\gamma = 0.9``, and the growth bounds ``q_{\\min} = 0.2``, ``q_{\\max} = 10``; a proposed factor
within ``[1, 1.2]`` keeps the step. A rejected step is shortened by ``\\min(1/q_{\\min}, \\mathrm{err}^{\\beta_1}/\\gamma)``.
These are the conventions of OrdinaryDiffEq.jl, so a run under the defaults reproduces its step
sequence to within the differences of the two implementations.

The arguments are the tolerances `error_norm` weighs by, the relative `reltol` and the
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

This is the step policy of the Langevin models: every step is `dt` [s], the model's.

# Fields
- `dt` — the step [s], as a `Float64`.
"""
struct FixedStep
  dt :: Float64
end

"""
    CFLStep(cfl, max_dt)

This is the step policy of a direct numerical simulation: the advective step ``C \\Delta x / \\max\\lvert\\boldsymbol{u}\\rvert``
at the Courant number `cfl`, the grid spacing and the flow's fastest speed, bounded by the longest mode's diffusive time, by the growth of the
particles, and by the ceiling `max_dt` [s]. In still air the particles' bound sets the step and is
not enough in a dense cloud, so there `max_dt` is the user's to set (see
[`DNS`](@ref GBGCloudPhysics.Generator.DNS)).

# Fields
- `cfl` — the Courant number.
- `max_dt` — the ceiling on the step [s].
"""
struct CFLStep
  cfl    :: Float64
  max_dt :: Float64
end

"""
    initial_step(generator, state, cache; abstol, reltol, order = 3, dt_max = Inf)

The function returns the first step of a parcel run, by the estimate of Hairer, Nørsett & Wanner (1993, *Solving Ordinary
Differential Equations I*, §II.4): a trial step ``\\Delta t_0 = 0.01 d_0 / d_1`` from the
tolerance-weighted norms ``d_0`` of the state and ``d_1`` of its growth rate, an explicit Euler probe
to estimate the second derivative ``d_2``, and ``\\Delta t = \\min\\bigl(100 \\Delta t_0,\\ (0.01/\\max(d_1, d_2))^{1/(p+1)},\\ \\texttt{dt\\_max}\\bigr)``
for a scheme of order ``p``. The growth rate at `state` is taken from `cache` (a
[`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache)), which holds it already; the probe
evaluates the growth law once more.

# Arguments
- `generator`, `state`, `cache` — the parcel's generator, its state, and the cache current there.
- `abstol`, `reltol` — the tolerances of the step control.
- `order` — the scheme's order, [`order`](@ref).
- `dt_max` — a cap on the estimate [s].
"""
function initial_step(generator::ParcelGenerator, state::ParcelState{T}, cache::ParcelCache;
                      abstol, reltol, order::Integer = 3, dt_max = Inf) where {T}
  # The deposited rate is d(r²)/dt; the estimate is formed on the state's own derivative dr/dt =
  # (d(r²)/dt)/(2r), zero for a phase that has vanished, and the Euler probe is taken in r².
  radial(f, r) = r > 0 ? f / (2 * r) : zero(f)
  g0 = growth_rates(cache)
  f0 = (droplets = radial(g0.droplets, state.r_w), ice = radial(g0.ice, state.r_i))
  sk_w = abstol + abs(state.r_w) * reltol
  sk_i = abstol + abs(state.r_i) * reltol
  rms(a, b) = sqrt((a^2 + b^2) / 2)
  d0 = rms(state.r_w / sk_w, state.r_i / sk_i)
  d1 = rms(f0.droplets / sk_w, f0.ice / sk_i)
  small = T(1 // 10^6)
  dt0 = (d0 < 1e-5 || d1 < 1e-5) ? small : T(d0 / d1 / 100)
  dt0 = min(dt0, T(dt_max))
  root(y) = y > 0 ? sqrt(y) : zero(y)
  u1 = ParcelState(zero(T), root(state.r_w^2 + dt0 * g0.droplets), root(state.r_i^2 + dt0 * g0.ice), state.h + dt0 * state.u_vert,
                   state.n_w, state.n_i, state.u_vert)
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
# by a Runge–Kutta stage combination. A scheme consumes the physics only through the DNSGenerator
# protocol (prepare!/rhs!/velocity_integrating_factor/supersaturation_integrating_factor/finalize!) — it does
# stage arithmetic and stage-state recoveries, never assembling the right-hand side itself.
#
# `step!` advances the velocity û and the supersaturation fluctuation ŝ′ *together* through the same RK stages:
# the supersaturation is passive, so the only time-accurate coupling is to evaluate both nonlinear terms at
# each stage's state — the velocity rotated by its viscous integrating factor E_ν, the supersaturation by its
# diffusive one E_ϰ (ϰ the vapor diffusivity), both reaching the same lab time each substep. Advancing velocity
# fully and then the supersaturation would drop the substage velocities and degrade the coupling to first order.
#
# IFLowStorageRK3 (Williamson 2N) is the general-purpose workhorse; IFLowStorageRK4 is its
# fourth-order sibling in the same two stage arrays. Each `step!` reads the deposited velocity
# and vorticity from the `DNSCache` (deposited by the previous iteration's closing `deposit!`,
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
    FieldIntegratorBuffers(stage1, nonlinear, scalar)

This is the preallocated per-step working storage the scheme writes into, sized so a step allocates no field-sized
memory. It is built by [`allocate_buffers(scheme, domain; scalar)`](@ref GBGCloudPhysics.Propagator.allocate_buffers),
with the same two arrays for either scheme.

Each such array is a *stage array*: storage a scheme computes one stage into and overwrites at the
next, holding nothing a caller should read between steps.

The buffers hold only spectral stage arrays: the stages' fields in physical representation are
computed into the run's [`DNSCache`](@ref GBGCloudPhysics.Cache.DNSCache).

# Arguments
- `stage1`, `nonlinear` — the Runge–Kutta accumulator and the assembled right-hand side, which trade
  places at every stage.
- `scalar` — a `ScalarBuffers`, the pair holding the same two arrays, `stage1` and `nonlinear`, for the
  supersaturation fluctuation ``s_\\text{w}'`` when `scalar = true`; `nothing` otherwise, on a run
  of the velocity alone.

# Fields
- `stage1`, `nonlinear`, `scalar` — the arguments, as given.
"""
struct FieldIntegratorBuffers{VS, NL, SB}
  stage1::VS
  nonlinear::NL
  scalar::SB                     # ScalarBuffers, or nothing when no passive scalar is evolved
end


# The two shapes the fused exponential serves in a stage: the update applies the factor to a weighted
# combination — dest ← E ⊙ (α a + β b) — and the accumulation to one term of it —
# dest ← α E ⊙ field + β dest. Both evaluate
# E = exp(coefficient·|κ|² [+ offset_scale·A(κ)]) per mode from the wavenumber arrays, the bracket only
# when a linear forcing rate A(κ) is present (the factor's `offset`, else `nothing`); no kernel field
# exists.
function _exponential_update!(dest, α, a, β, b, domain::FixedDomain, ℰ)
  exponential_convolve!(dest, α, a, β, b, domain.multipliers;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return dest
end

function _exponential_accumulate!(dest, α, field, β, domain::FixedDomain, ℰ)
  exponential_convolve!(dest, field, domain.multipliers, α, β;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return dest
end

# `allocate_buffers(scheme, domain; scalar = false) -> FieldIntegratorBuffers` — the field form of the
# package's generic (its docstring is the home, in `Propagator`): IFLowStorageRK3 and IFLowStorageRK4
# allocate `stage1` and `nonlinear`. The DNS form, `allocate_buffers(scheme, state, domain)`, is
# below. A scheme with no method here is a hard error; there is no over-allocating fallback.

"""
    IFLowStorageRK3()

This is the integrating-factor third-order low-storage Runge–Kutta of the Williamson (1980) 2N-array family. It
is the general-purpose workhorse, third-order and stable on the imaginary axis (limit ``\\sqrt{3}``).

The diffusive integrating factor ``\\mathcal{E}_D(\\delta t)`` over a substep interval ``\\delta t``
(``D = \\nu`` for the velocity, ``D = \\varkappa``, the vapor diffusivity, for the supersaturation) takes its
parameters from the [generator](@ref GBGCloudPhysics.Generator.DNSGenerator), the assembled equations of motion, through its
[`velocity_integrating_factor`](@ref GBGCloudPhysics.Generator.velocity_integrating_factor) /
[`supersaturation_integrating_factor`](@ref GBGCloudPhysics.Generator.supersaturation_integrating_factor) and
is applied per mode by [`GBGPeriodicFields`](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/)' fused exponential convolution,
`exponential_convolve!`, never built as a field. With
``\\widehat{\\boldsymbol{N}}`` each field's right-hand side, the step carries a state ``\\hat q``
and a single accumulator ``\\boldsymbol{h}`` through three stages ``i = 1,2,3`` of a step of length ``\\Delta t``,

```math
\\begin{aligned}
\\boldsymbol{h} &\\leftarrow a_i \\boldsymbol{h} + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q), \\\\
\\hat q &\\leftarrow \\hat q + b_i \\boldsymbol{h}, \\\\
\\hat q &\\leftarrow \\mathcal{E}_D(d_i\\Delta t) \\hat q, \\\\
\\boldsymbol{h} &\\leftarrow \\mathcal{E}_D(d_i\\Delta t) \\boldsymbol{h},
\\end{aligned}
```

(the accumulator's transport by the integrating factor is skipped at the last stage, where nothing
reads it again), with stage coefficients ``a_i = (0, -5/9, -153/128)``, ``b_i = (1/3, 15/16, 8/15)``, and node
increments ``d = (1/3, 5/12, 1/4)`` (abscissae ``c = (0, 1/3, 3/4)``). The velocity and the supersaturation are
advanced in lockstep (the same ``a_i, b_i, d_i``), each with its own diffusivity, and any forcing's post-step
projection ([`project_forcing!`](@ref GBGCloudPhysics.Forcing.project_forcing!)) is applied after the third stage.

The cost is three nonlinear evaluations per step and two [stage arrays](@ref FieldIntegratorBuffers) per
field (Williamson's 2N storage, ``N`` the number of values in one array): the state's own array
plus one accumulator (`stage1`). The [`FieldIntegratorBuffers`](@ref) a run allocates also hold
`nonlinear`, the dealiased right-hand side.

# References
- Williamson, J. H. (1980). [*Low-storage Runge–Kutta schemes*](https://doi.org/10.1016/0021-9991%2880%2990033-9). *J. Comput. Phys.* 35, 48–56.
"""
struct IFLowStorageRK3 <: AbstractIntegrator end
order(::IFLowStorageRK3) = 3


"""
    IFLowStorageRK4()

This is the integrating-factor fourth-order low-storage Runge–Kutta of Carpenter & Kennedy (1994):
five stages in the same Williamson 2N form, and therefore the same two arrays per field, as
[`IFLowStorageRK3`](@ref), with Carpenter & Kennedy's coefficients (stated in their memorandum as
exact rationals; abscissae
``c \\approx (0, 0.1497, 0.3704, 0.6223, 0.9583)``).

Use it when the run is stability-limited and the transforms dominate: its stability function, with ``z`` an eigenvalue of the right-hand side times the step, is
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


# The tableaux of the two low-storage schemes in the element type T, Williamson's 2N form: the
# accumulator's coefficients a, the state's b and the node increments d (c_{i+1} = c_i + d_i). The DNS
# step advances the fields and the particles' squared radii on them.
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



# Per-scheme scratch — each scheme allocates exactly its working set; there is no `::AbstractIntegrator`
# fallback, so a scheme with no method here is a hard error (never a silent over-allocation). The two
# low-storage schemes share the same two arrays, the accumulator and the right-hand side.
ScalarBuffers(::Union{IFLowStorageRK3, IFLowStorageRK4}, domain::FixedDomain) =
  ScalarBuffers(new_scalar_field_spectral(domain), new_scalar_field_spectral(domain))   # stage1, nonlinear

allocate_buffers(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, domain::FixedDomain; scalar::Bool = false) =
  FieldIntegratorBuffers(new_vector_field_spectral(domain), new_vector_field_spectral(domain),   # stage1, nonlinear
                         scalar ? ScalarBuffers(scheme, domain) : nothing)


#####################################################
#      Closing an iteration: the deposit           #
#####################################################

# One generic closes an advance on every model and on both sides of a DNS run, the field step's and
# the particle step's, because it is one concept: store what the advance has just made measurable.
# It lives with the schemes, as HT's. A deposit evaluates nothing itself: the 0-D forms take the
# generator's whole values at the new state, the DNS forms recover the fields and sample them.

"""
    deposit!(cache, state, generator)

Store in `cache` the observables of the `state` a step has just produced, what the next step's
first stage reads. On a Langevin model: the per-particle growth rates and, on the nonstationary
model, the conditional condensation and deposition rates at every droplet, ice particle and tracer,
from the closure estimated at `state`. On the parcel model: the growth rates and their Jacobian. The values are recorded as belonging to the current iteration, so that they can
afterwards be read through the accessors of the cache.

A [`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) stores the observables of the initial state when it is built and calls this after
every step. In a loop you write yourself, call it after each `step!`.

It returns `cache`.

# Arguments
- `cache` — the [`LangevinCache`](@ref GBGCloudPhysics.Cache.LangevinCache) or [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache) written into.
- `state` — the state just produced.
- `generator` — the generator of the model being advanced.
"""
function deposit! end

function deposit!(cache::LangevinCache, state::LangevinState, generator::LangevinGenerator)
  # A tracer-carrying state deposited into a cache built without the rates would advance its sink
  # and never observe it; the mispairing is a construction mistake, named here.
  nonstationary = state.tracers !== nothing
  nonstationary == (cache.conditional_condensation_rate_at_tracers !== nothing) ||
    throw(ArgumentError("this state and this cache disagree about the tracer particles: the state " *
                        (nonstationary ? "carries them" : "carries none") * " and the cache was built " *
                        (nonstationary ? "without them" : "with them") * "; build both from the same ensemble"))
  growth = take_growth!(cache)
  rates = nonstationary ? take_rates!(cache) : nothing
  growth_and_conditional_rates!(growth, rates, generator, state)
  deposit_growth!(cache)
  nonstationary && deposit_rates!(cache)
  return cache
end

function deposit!(cache::ParcelCache, state::ParcelState, generator::ParcelGenerator)
  deposit_growth!(cache, growth_rates(generator, state))
  deposit_jacobian!(cache, growth_jacobian(generator, state))
  return cache
end


# The closing deposit's spectral working space is a stage array that is dead once the step closes
# (and, before the first step, merely zeroed): the right-hand side, consumed into its update before
# `step!` returns.
_recovery_scratch(buffers::FieldIntegratorBuffers) = buffers.nonlinear
_recovery_scratch(sb::ScalarBuffers) = sb.nonlinear


# `deposit!(cache, state, domain, buffers)` — the field form of the package's generic `deposit!`
# (declared above, with its docstring): close the step by depositing the field-derived
# observables — the velocity, vorticity and (when carried) scalar recoveries in physical
# representation, then the maximum-speed reduction — into `cache`, each cached value recorded at the current
# fields epoch. Every recovery is work the next iteration's first stage would have done anyway. The
# particle form, `deposit!(cache, state, generator, t; …traversal)`, is below. Returns `cache`.
function deposit!(cache::DNSCache, state::DNSState, domain::FixedDomain,
                  buffers::FieldIntegratorBuffers)
  # A scalar-carrying state paired with a scalar-less cache used to deposit the velocity and the
  # vorticity and simply SKIP the scalar — leaving no slot to read, no error, and a run whose scalar
  # is never observed. The pairing is a construction mistake, so it is named here rather than
  # discovered later as a missing-slot throw from an accessor.
  # Only this direction is checked. The reverse — a cache slot no state fills — is already caught
  # when the iteration closes, as an undeposited slot; this one is the silent one, because a skipped
  # deposit leaves nothing behind to notice.
  state.fluct_s_w_spectral === nothing || cache.fluct_s_w_physical !== nothing ||
    throw(ArgumentError("this state carries the supersaturation but the cache has no place for its " *
                        "fluctuation, which would be evolved and never observed. Build the cache " *
                        "with `fluct_s_w = true`."))
  # …and the same mispairing on the buffers leg: `allocate_buffers` defaults to `scalar = false`,
  # so the hand-assembled route reaches the scalar recovery with no scalar scratch and used to die
  # as a MethodError inside a private helper, naming nothing the caller typed.
  state.fluct_s_w_spectral === nothing || cache.fluct_s_w_physical === nothing || buffers.scalar !== nothing ||
    throw(ArgumentError("this state and cache carry the supersaturation but the `FieldIntegratorBuffers` " *
                        "were built without a scalar, so its fluctuation cannot be recovered for the " *
                        "deposit. Build the buffers with `allocate_buffers(scheme, domain; " *
                        "scalar = true)`."))
  u = take_velocity!(cache)
  to_physical!(u, state.velocity_spectral, domain.transform_plans, _recovery_scratch(buffers))
  deposit_velocity!(cache)
  ω = take_vorticity!(cache)
  vorticity_physical!(ω, state.velocity_spectral, domain, _recovery_scratch(buffers))
  deposit_vorticity!(cache)
  if state.fluct_s_w_spectral !== nothing && cache.fluct_s_w_physical !== nothing
    fluct_s_w = take_fluct_s_w!(cache)
    to_physical!(fluct_s_w, state.fluct_s_w_spectral, domain.transform_plans, _recovery_scratch(buffers.scalar))
    deposit_fluct_s_w!(cache)
  end
  deposit_max_speed!(cache, max_speed(u))
  return cache
end


"""
    recommended_cfl(scheme, domain)

The function returns a conservative advective-CFL (Courant–Friedrichs–Lewy) ceiling ``C_{\\mathrm{CFL}}`` for the scheme
`scheme` on the [`FixedDomain`](@ref) `domain`, for a timestep
``\\Delta t = C_{\\mathrm{CFL}} \\Delta x / \\max_{\\boldsymbol{x}}\\lvert\\boldsymbol{u}\\rvert``,
with ``\\Delta x = L/N`` the grid spacing, ``L`` the domain side and ``N`` the grid points per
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
``C_{\\mathrm{CFL}} \\propto 1/\\kappa_{\\max}^{\\mathrm{ret}}``. This is the default of the
[`DNS`](@ref GBGCloudPhysics.Generator.DNS) model's `cfl` keyword; give `cfl` there to override it.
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

This is the supertype of the particle integration schemes, which advance the particle positions
one step, the Lagrangian counterpart of the field side's
[`AbstractIntegrator`](@ref GBGCloudPhysics.Propagator.AbstractIntegrator). A scheme is a
value (`AB(3)`), given to a run as the `particle_integration_scheme` of its
[`DNS`](@ref GBGCloudPhysics.Generator.DNS) model and passed to [`advect!`](@ref). The one
family is [`AB`](@ref), which reuses the Lagrangian samples the run already deposits and
interpolates once per step: every set of particles, the tracers (water-free air samples) included, moves by it.
"""
abstract type AbstractParticleIntegrator end


"""
    AB(k)

The variable-step Adams–Bashforth scheme of order ``k`` (``k`` the argument, the number of samples a step
integrates over) integrates the trajectories, buying accuracy
in time at no extra field evaluation and no extra interpolation per step; the pseudospectral code
TurTLE uses it for its tracers, at ``k = 4`` (Lalescu et al. 2022). The argument `k`
runs from `1` to `8`, the order beyond which the quadrature that computes the
weights is no longer exact. `AB(1)` is forward Euler, too inaccurate for a run.

The scheme reuses the Lagrangian samples the run has already deposited at earlier instants and
interpolates nothing more. With ``\\boldsymbol{X}`` the particle positions, ``\\boldsymbol{u}`` the velocity field and ``t_n`` the newest sample's time,
one step of [`advect!`](@ref) is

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
the flow compresses at the rate ``\\gamma`` is damped only while ``\\gamma\\Delta t``, ``\\Delta t`` the step, stays below
``0.30`` for `AB(4)`, ``0.088`` for `AB(6)` and ``0.024`` for `AB(8)`, and a region of intense
strain can exceed the last two at an ordinary timestep: above ``k = 4`` the scheme is unsafe.
`AB(3)` is the scheme to pair with `IFLowStorageRK3` and the interpolant `LalescuSpline(6)`,
`AB(4)` with `IFLowStorageRK4` and `LalescuSpline(8)`: under [`TwoThirds`](@ref GBGCloudPhysics.SimulationDomain.TwoThirds) dealiasing these are the
narrowest Lalescu splines whose interpolation error falls to the time error at the run's own step.

!!! warning "The interpolant sets a floor no timestep can cross"
    Interpolating the velocity perturbs the field the particles follow, and that perturbation does not
    shrink with ``\\Delta t``: for a perturbation of size ``\\delta`` and a flow with Lipschitz
    constant ``\\Lambda`` over a span ``t``, Grönwall bounds the trajectory error by
    ``\\delta(\\mathrm{e}^{\\Lambda t} - 1)/\\Lambda`` however the time integration is done. Refining the step, or raising `k`, pays only until the time error reaches that floor.

    The floor is set by the interpolant's polynomial reproduction degree, and falls as that degree
    rises at fixed ``C^1``. A ``C^m`` interpolant also caps the order of convergence
    at a fixed grid at ``m + 2``, and its smoothness governs readouts that *differentiate* it, such
    as acceleration (Lalescu, Teaca & Carati 2010).

# References
- Hairer, E., Nørsett, S. P. & Wanner, G. (1993). [*Solving Ordinary Differential Equations I: Nonstiff Problems*](https://doi.org/10.1007/978-3-540-78862-1). 2nd ed., Springer.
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
    advect!(scheme, state, domain, cache, dt) -> state

Advance the positions of every set of particles of a DNS by one step, in place, under the particle
integration scheme `scheme`: the droplets, ice particles and empty tracers all move by the same
equation,
``\\mathrm{d}\\boldsymbol{X}/\\mathrm{d}t = \\boldsymbol{u}(t, \\boldsymbol{X})``.

The step interpolates nothing: the velocity it integrates is the samples the particle
[`deposit!`](@ref GBGCloudPhysics.Propagator.deposit!) of a DNS run left on the trails at each earlier
iteration's end.

The step refuses to run, with an `ErrorException`, unless the fields have taken exactly one step
past the particle positions and the trails' newest samples were taken at those positions: otherwise
the velocity would be from the wrong time. A `dt` that is not positive and
finite, a cache built without particles, and one whose trails do not keep the number of samples
`scheme` works from, are each an `ArgumentError`. The step advances the cache's particles epoch,
the version of the positions, so a read of a trail throws as stale until
`deposit!`, closing the iteration, adds the samples at the new positions.

While the trails hold fewer samples than the scheme integrates over, the step is taken with
`AB(j)` on the `j` samples present.

# Arguments
- `scheme` — the particle integration scheme, an [`AbstractParticleIntegrator`](@ref).
- `state` — the [`DNSState`](@ref GBGCloudPhysics.State.DNSState) whose particles move.
- `domain` — the [`FixedDomain`](@ref), which supplies the domain side the positions are wrapped into.
- `cache` — the run's [`DNSCache`](@ref GBGCloudPhysics.Cache.DNSCache). The
  step reads the trails of the velocity at the particles, whose samples it integrates over.
- `dt` — the step size ``\\Delta t``, positive.
"""
function advect!(scheme::AbstractParticleIntegrator, state::DNSState, domain::FixedDomain, cache::DNSCache, dt::Real)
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


# The particle method of `deposit!`, the generic declared above. The cache checks that the field and the positions belong to one time, hands
# out each trail's next cached value, and stamps the samples once; this method supplies the
# interpolation, set by set.
function deposit!(cache::DNSCache, state::DNSState, generator::DNSGenerator, t::Real;
                  droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = nothing)
  _any_trail(cache)                      # a cache without particles is refused by name, first
  u = velocity_physical(cache)
  scheme = generator.interpolation_scheme
  traversals = (droplets = droplet_traversal, ice = ice_traversal, tracers = tracer_traversal)
  # The supersaturation over water at the droplets and the ice: the fluctuation interpolated there
  # plus the mean (the stencil's weights sum to one), read at the same positions and time.
  fill_s_w! = state.fluct_s_w_spectral === nothing ? nothing : function (value, set)
    interpolate!(value, water_supersaturation_fluctuation_physical(cache), _pick(state, set).positions, scheme; traversal = _order(_pick(traversals, set)))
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

This is the per-step storage of one phase's particles in a DNS, one value per particle.

# Arguments
- `accumulator` — the Runge–Kutta accumulator of the squared radius [m²].
- `squared_radii`, `previous_squared_radii` — the squared radius [m²] at the current stage and the
  one before, never negative.
- `s_w` — the supersaturation over water extrapolated along the particle's trail (its last
  samples) to the stage's time.
- `growth_rate` — the growth rate there [m²/s], a `ScalarPointValues` (one number per particle), which
  also holds the water each particle spreads onto the grid.
- `deposit_positions` — the positions the water taken between two stages is spread at, a
  `PointSet` (points in the box): the midpoints of its positions extrapolated to the two stages.

# Fields
- `accumulator`, `squared_radii`, `previous_squared_radii`, `s_w`, `growth_rate`,
  `deposit_positions` — the arguments, as given.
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
    DNSBuffers(field, droplets, ice, supersaturation_depletion_spectral,
               stage_fluct_s_w_spectral)

This is the per-step storage of a DNS.

# Arguments
- `field` — the field scheme's
  [`FieldIntegratorBuffers`](@ref GBGCloudPhysics.Propagator.FieldIntegratorBuffers).
- `droplets`, `ice` — the [`PhaseBuffers`](@ref) of the droplets and of the ice, `nothing` for an
  absent phase.
- `supersaturation_depletion_spectral` — the step's depletion of the supersaturation by the water
  the particles take, in spectral representation; `nothing` when the run carries no cloud.
- `stage_fluct_s_w_spectral` — the supersaturation fluctuation at the current stage, in spectral
  representation; `nothing` when the run carries no cloud.

# Fields
- `field`, `droplets`, `ice`, `supersaturation_depletion_spectral`, `stage_fluct_s_w_spectral` —
  the arguments, as given.
"""
struct DNSBuffers{FB, BW, BI, DS}
  field                              :: FB
  droplets                           :: BW
  ice                                :: BI
  supersaturation_depletion_spectral :: DS
  stage_fluct_s_w_spectral           :: DS
end

_traversal_order(::Nothing) = nothing
_traversal_order(traversal::ParticleTraversal) = traversal.order


"""
    step!(scheme, state, generator, buffers, cache, dt;
          droplet_traversal = nothing, ice_traversal = nothing)

The DNS form of the package's `step!`: advance the fields, the particle radii and the height of
`state` by one step `dt` [s]. It returns `state`.

Through the step every droplet and ice particle is taken along the path its trail extrapolates:
its velocity and the supersaturation over water it sees are the polynomials through the samples
of its trails ([`velocity_at_droplets_trail`](@ref GBGCloudPhysics.Cache.velocity_at_droplets_trail),
[`water_supersaturation_at_droplets_trail`](@ref GBGCloudPhysics.Cache.water_supersaturation_at_droplets_trail)),
and nothing is interpolated inside the step. The squared radii advance on the field scheme's own stages,
growing at the extrapolated supersaturation; a particle whose squared radius would pass zero at a
stage lands on zero there and stays. The water the particles take enters through the step's
depletion ``D`` of the supersaturation, the fluctuation the condensation removed since the step's
start, diffused and linearly forced as the fluctuation itself is
([`advance_supersaturation_depletion!`](@ref GBGCloudPhysics.Generator.advance_supersaturation_depletion!)):
the water taken between two stages is scattered at the midpoint of the particle's two extrapolated
positions, and the depletion's linear part is integrated exactly over the interval. The scheme
advances the fluctuation plus the depletion, ``s_\\text{w}' + D``, whose equation carries no condensation
term, and the fluctuation at a stage, and at the step's end, is that sum minus ``D``. On a run carrying the
supersaturation the step ends with the height ``h_n + u_\\text{vert} \\Delta t``, ``h_n`` the height
at its start, ``u_\\text{vert}`` the updraft and ``\\Delta t`` the step `dt`, and with the mean
supersaturation over water recomputed in closed form from the new radii and height. The positions do not move here: they follow by
[`advect!`](@ref), along the same extrapolation.

# Arguments
- `scheme` — the field scheme,
  [`IFLowStorageRK3`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK3) or
  [`IFLowStorageRK4`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK4).
- `state` — the [`DNSState`](@ref), advanced in place.
- `generator` — the [`DNSGenerator`](@ref) whose right-hand sides are integrated.
- `buffers` — the per-step storage, a [`DNSBuffers`](@ref).
- `cache` — the run's cache, whose trails the particles' paths are extrapolated from.
- `dt` — the step [s].
- `droplet_traversal`, `ice_traversal` — the orders, each a
  [`ParticleTraversal`](@ref GBGCloudPhysics.State.ParticleTraversal), in which the droplets and
  the ice are scattered; `nothing` for the particles' own order.
"""
function step!(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, state::DNSState, generator::DNSGenerator,
               buffers::DNSBuffers, cache::DNSCache, dt; droplet_traversal = nothing, ice_traversal = nothing)
  domain = generator.model.domain
  û, Σ = state.velocity_spectral, state.fluct_s_w_spectral   # Σ = ŝ′ + D̂, the variable the scheme advances
  T = real(eltype(field_data(û)))
  a, b, d = _tableau(scheme, T)
  S = length(a)
  dt_T = T(dt)
  fb = buffers.field
  # Without the supersaturation (a run of the velocity alone, `Σ === nothing`) every supersaturation
  # line below is skipped, and without droplets and ice every coupling line: the step is the flow's.
  carries = Σ !== nothing
  couples = carries && !(state.droplets === nothing && state.ice === nothing)
  sb = fb.scalar
  # The accumulator h of the stages' right-hand sides, in their units (Δt rides the update), and the
  # array this stage's right-hand side goes to. Carrying h over a stage is left to the next one, where
  # transporting and accumulating are one pass, h ← N̂ + aᵢ E h, written over N̂. So the two arrays trade
  # roles every stage: the old accumulator, read for the last time, is the next stage's working array.
  hu, nu = fb.stage1, fb.nonlinear
  hΣ, nΣ = carries ? (sb.stage1, sb.nonlinear) : (nothing, nothing)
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
    droplet_order = _traversal_order(droplet_traversal)
    ice_order = _traversal_order(ice_traversal)
  end
  c = zero(T)                                     # the stage's fraction of the step: c_{i+1} = c_i + d_i

  prepare!(generator, state, domain, dt)

  for i in 1:S
    if i == 1
      u = velocity_physical(cache)
      ω = vorticity_physical(cache)
      fluct_s_w = carries ? water_supersaturation_fluctuation_physical(cache) : nothing
      take_vorticity!(cache); take_velocity!(cache); carries && take_fluct_s_w!(cache)
      stage_ŝ = Σ                                  # the depletion is zero at the step's start
    else
      u, ω = take_velocity!(cache), take_vorticity!(cache)
      to_physical!(u, û, domain.transform_plans, nu)
      vorticity_physical!(ω, û, domain, nu)
      if carries
        fluct_s_w = take_fluct_s_w!(cache)
        if couples
          field_data(ŝ) .= field_data(Σ) .- field_data(D̂)    # the stage's fluctuation: the sum less the depletion
          stage_ŝ = ŝ
        else
          stage_ŝ = Σ
        end
        to_physical!(fluct_s_w, stage_ŝ, domain.transform_plans, nΣ)
      end
    end

    rhs!(nu, nΣ, generator, û, carries ? stage_ŝ : nothing, u, ω, carries ? fluct_s_w : nothing, domain)

    # At the first stage a₁ = 0: the right-hand side is the accumulator as it stands.
    i > 1 && _exponential_accumulate!(nu, a[i], hu, one(T), domain, velocity_integrating_factor(generator, d[i - 1] * dt))
    _exponential_update!(û, one(T), û, b[i] * dt_T, nu, domain, velocity_integrating_factor(generator, d[i] * dt))
    hu, nu = nu, hu
    if carries
      i > 1 && _exponential_accumulate!(nΣ, a[i], hΣ, one(T), domain, supersaturation_integrating_factor(generator, d[i - 1] * dt))
      _exponential_update!(Σ, one(T), Σ, b[i] * dt_T, nΣ, domain, supersaturation_integrating_factor(generator, d[i] * dt))
      hΣ, nΣ = nΣ, hΣ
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
      # The depletion carried to the next stage, with the water taken between this stage and the
      # next scattered at the midpoints of the two extrapolated positions; the cache's scalar array
      # (consumed by the right-hand side above) as the working storage of the scatter.
      _midpoints!(bw, state.droplets, u_w, k, Float64(c) * Float64(dt), Float64(c + d[i]) * Float64(dt), domain)
      _midpoints!(bi, state.ice, u_i, k, Float64(c) * Float64(dt), Float64(c + d[i]) * Float64(dt), domain)
      advance_supersaturation_depletion!(D̂, generator, domain, d[i] * dt_T;
                                         droplet_r²_before = _phase_field(bw, :previous_squared_radii), droplet_r²_after = _phase_field(bw, :squared_radii),
                                         ice_r²_before = _phase_field(bi, :previous_squared_radii), ice_r²_after = _phase_field(bi, :squared_radii),
                                         droplet_positions = _phase_field(bw, :deposit_positions), ice_positions = _phase_field(bi, :deposit_positions),
                                         droplet_weights = _rates(bw), ice_weights = _rates(bi),
                                         droplet_traversal = droplet_order, ice_traversal = ice_order,
                                         physical_working = fluct_s_w, spectral_working = ŝ)
    end
    c += d[i]
  end
  if couples
    field_data(Σ) .-= field_data(D̂)               # the fluctuation at the step's end: ŝ′ = Σ − D̂
    _end_radii!(state.droplets, bw)
    _end_radii!(state.ice, bi)
  end
  if carries
    state.h = state.h + state.u_vert * dt_T
    state.mean_s_w = mean_water_supersaturation(generator, state)
  end

  finalize!(generator, state, domain)
  helmholtz_projection!(û, û, domain.multipliers)
  reality_projection!(û)
  carries && reality_projection!(state.fluct_s_w_spectral)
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
    allocate_buffers(scheme, state, domain)
    allocate_buffers(scheme, domain; scalar = false)

The first, the DNS form of `allocate_buffers`, returns the [`DNSBuffers`](@ref) of a run: the
per-step storage of the field scheme (a particle scheme has none of its own), the
[`PhaseBuffers`](@ref) of the droplets and the ice, and the two spectral fields of the
condensation. The second returns the field scheme's storage alone, the
[`FieldIntegratorBuffers`](@ref) the first holds.

# Arguments
- `scheme` — the field scheme, [`IFLowStorageRK3`](@ref) or [`IFLowStorageRK4`](@ref).
- `state` — the [`DNSState`](@ref) the storage is sized to; the first form gives the fields'
  storage the supersaturation fluctuation's arrays when the state carries that field.
- `domain` — the [`FixedDomain`](@ref GBGCloudPhysics.SimulationDomain.FixedDomain) the fields
  live on.
- `scalar` — whether the second form adds the arrays of a scalar field, the supersaturation
  fluctuation, to the velocity's.
"""
function allocate_buffers(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, state::DNSState, domain::FixedDomain)
  field = allocate_buffers(scheme, domain; scalar = state.fluct_s_w_spectral !== nothing)
  phase(::Nothing) = nothing
  phase(particles::PhaseParticles) = state.fluct_s_w_spectral === nothing ? nothing : PhaseBuffers(particles)
  couples = state.fluct_s_w_spectral !== nothing && !(state.droplets === nothing && state.ice === nothing)
  return DNSBuffers(field, phase(state.droplets), phase(state.ice),
                    couples ? new_scalar_field_spectral(domain) : nothing, couples ? new_scalar_field_spectral(domain) : nothing)
end


"""
    deposit!(cache, state, generator, buffers, t; droplet_traversal = nothing,
             ice_traversal = nothing, tracer_traversal = nothing)

The DNS form of the package's `deposit!`: close a step by recovering the velocity, vorticity and
supersaturation of `state` (a [`DNSState`](@ref)) into `cache` in physical representation, with
the fastest flow speed, and then, as the newest sample of each trail labelled with the time `t`, the velocity at
every particle and, on a run carrying the supersaturation, the supersaturation over water at every
droplet and ice particle, each set gathered in the order of its traversal, if given. It returns `cache`.

# Arguments
- `cache` — the run's [`DNSCache`](@ref GBGCloudPhysics.Cache.DNSCache), written.
- `state` — the `DNSState` at the step's end.
- `generator` — the [`DNSGenerator`](@ref GBGCloudPhysics.Generator.DNSGenerator): the domain the fields are recovered on and the interpolation
  scheme the gathers use.
- `buffers` — the run's [`DNSBuffers`](@ref), whose field storage the recovery works in.
- `t` — the time [s] the new samples are labelled with.
- `droplet_traversal`, `ice_traversal`, `tracer_traversal` — the order in which each set is
  gathered, a [`ParticleTraversal`](@ref GBGCloudPhysics.State.ParticleTraversal), or `nothing` for the particles' own order.
"""
function deposit!(cache::DNSCache, state::DNSState, generator::DNSGenerator, buffers::DNSBuffers, t::Real;
                  droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = nothing)
  deposit!(cache, state, generator.model.domain, buffers.field)
  _carries_particles(state) && deposit!(cache, state, generator, t; droplet_traversal, ice_traversal, tracer_traversal)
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
             interpolation_scheme = LalescuSpline(6), traversal_mode::Symbol = :automatic, unwrapped::Bool = false)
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
