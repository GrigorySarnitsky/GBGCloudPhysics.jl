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
- [`ExponentialHeun`](@ref), [`ExponentialEuler`](@ref) — the Langevin schemes: the two-stage Heun
  (the default, second order in the explicit part) and the one-stage Euler (first order, one
  evaluation per step; the comparison scheme).
- [`RosenbrockW34`](@ref) — the parcel scheme: the Rosenbrock-W method ROS34PW1a of Rang &
  Angermann, order 3 with an embedded order-2 error estimate.
- [`IntegratorBuffers`](@ref), [`ParcelBuffers`](@ref), [`allocate_buffers`](@ref) — the
  preallocated workspace a step writes into.
- [`step!`](@ref) — advance the state one timestep; [`order`](@ref) — the order a
  scheme declares for its step control.
- [`crosses`](@ref), [`land_on_crossing`](@ref) — did a parcel step carry a phase through complete
  evaporation, and the step length that lands exactly on it.
- [`StepController`](@ref), [`error_norm`](@ref), [`initial_step`](@ref) — the embedded-error step
  control of the parcel: the tolerance-weighted error norm, the PI controller, and the first step.
- [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) — store the observables at the new state,
  which a step leaves for you to do.

A direct numerical simulation advances its fields with an integrating-factor scheme — the
diffusive part exactly, the nonlinear term by a Runge–Kutta stage combination — and its particles
with an Adams scheme on the velocity sampled along their paths:
- [`IFLowStorageRK3`](@ref), [`IFLowStorageRK4`](@ref), [`IFSSPRK3`](@ref), [`IFHeun`](@ref) — the
  field schemes (the low-storage third-order workhorse; its fourth-order sibling in the same two
  stage arrays; the Shu–Osher SSPRK3 as arranged in the DNS code TurTLE, for code-to-code
  comparison; a two-stage Heun, imaginary-axis unstable); [`recommended_cfl`](@ref) — a scheme's
  advective-CFL ceiling.
- [`FieldIntegratorBuffers`](@ref), [`DNSBuffers`](@ref) — the per-step working storage of the
  fields, and of a cloud's fields and radii.
- [`AbstractParticleIntegrator`](@ref) — the particle schemes: [`TrajectoryHeun`](@ref),
  [`ABM`](@ref) and [`AB`](@ref); [`advect!`](@ref) advances the trajectories one step.
"""
module Propagator

using Random: randn!, AbstractRNG, default_rng
using GBGPeriodicFields

using ..SimulationDomain: Domain, _retained_nyquist_fraction,
                          new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical
using ..Observables: max_speed, vorticity_physical!, mean_water_supersaturation
using ..State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState,
               ResolvedFields, PhaseParticles, ParticleTrail, ParticleTraversal, _order, DNSState
import ..State: trail_capacity
using ..Generator: ParcelGenerator, LangevinGenerator, stage_growth_rates, rhs!, fluctuation_transition,
                   ResolvedGenerator, prepare!, finalize!, velocity_rhs!, scalar_rhs!,
                   velocity_integrating_factor, scalar_integrating_factor,
                   DNSGenerator, _growth_and_condensation!, _add_condensation_sink!
# One generic closes an advance on every model and on both sides of a DNS run — the field step's and
# the particle step's — because it is one concept: deposit what the advance has just made measurable.
import ..Generator: deposit!
using ..Cache: StochasticModelCache, ParcelCache, growth_rates, growth_jacobian, fluctuation_drift, conditional_rates,
               tracer_variance, take_closure!, take_drift!, advance_epoch!,
               ObservablesCache, velocity_physical, vorticity_physical, scalar_physical, advance_fields_epoch!,
               take_velocity!, take_vorticity!, take_scalar!,
               deposit_velocity!, deposit_vorticity!, deposit_scalar!, deposit_max_speed!,
               trails_for_particle_step, take_velocity_at_particles!, deposit_velocity_at_particles!,
               advance_particles_epoch!, _any_trail

export AbstractIntegrator, ExponentialHeun, ExponentialEuler, RosenbrockW34,
       IntegratorBuffers, ParcelBuffers, allocate_buffers, step!, order, crosses, land_on_crossing,
       StepController, error_norm, initial_step,
       IFHeun, IFLowStorageRK3, IFLowStorageRK4, IFSSPRK3, FieldIntegratorBuffers, recommended_cfl, deposit!,
       AbstractParticleIntegrator, TrajectoryHeun, ABM, AB, advect!,
       DNSBuffers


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
    ExponentialHeun()

The two-stage exponential Heun scheme — the default. With ``\\lambda < 0`` the fluctuations'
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
s_{n+1} &= s^{*} + \\tfrac{\\Delta t}{2}\\bigl(G^{*} - \\alpha G_n\\bigr),
\\end{aligned}
```

with ``F_n``, ``G_n`` evaluated at the start of the step (already computed and stored in the cache by
the previous step), ``F^{*}``, ``G^{*}`` the whole right-hand side at the predictor, evaluated afresh
at the predictor's radii and its height ``h + u_\\text{vert} \\Delta t``, and one Gaussian increment ``\\eta = c\\, \\xi``,
``\\xi \\sim \\mathcal{N}(0, 1)``, shared by the predictor and the corrector.

Both ``\\alpha`` and the increment's scale ``c`` come from
[`fluctuation_transition`](@ref GBGCloudPhysics.Generator.fluctuation_transition): in the stationary
model ``c = b \\sqrt{(\\alpha^2 - 1)/(2\\lambda)}``, the exact Ornstein–Uhlenbeck increment at the
fluctuations' stationary variance; under a nonstationary closure, whose variance decays over the
step, it is instead the scale that carries that decaying variance exactly across the step — holding
``b`` fixed over the step would be only first order there. A squared radius that would fall below
zero lands on zero, where the particle has evaporated and its rate is zero.

Both channels are then exact in their own exactly-integrable part. The increment is the exact
Ornstein–Uhlenbeck transition over ``\\Delta t``: in the stationary model, where ``G \\equiv 0``, the
fluctuation update is exact in distribution for *any* step. The growth is exact for the uncorrected
law at constant supersaturation, where ``F`` is constant and ``r^2`` is linear in ``t``, for any step
as well; what remains is the truncation error of the coupling — the variation of the supersaturation
a particle sees within the step — which is what the corrector is second order in. The mean
supersaturation of the predictor and of the new state is the closed form at their radii and height,
which the step writes into each; it is never stepped.

Two evaluations of the growth law (and of the closure) per step; the workspace is one predictor
array per state array and one growth-rate array per condensed phase.
"""
struct ExponentialHeun <: AbstractIntegrator end

"""
    ExponentialEuler()

The one-stage exponential Euler scheme: the predictor of [`ExponentialHeun`](@ref) taken as the
update, ``r_{n+1}^2 = r_n^2 + \\Delta t F_n`` and ``s_{n+1} = \\alpha (s_n + \\Delta t G_n) + \\eta``
— first order in the explicit part, exact in the fluctuations' relaxation and noise. One
evaluation of the growth law per step, and no predictor array in the workspace (only the arrays the
Gaussian increments are drawn into); the scheme to compare the default against, and adequate when
the growth is slow on the scale of the step.
"""
struct ExponentialEuler <: AbstractIntegrator end


"""
    IntegratorBuffers

The preallocated workspace a scheme writes into, built per scheme by
[`allocate_buffers`](@ref)`(scheme, state)` so that a step allocates nothing at the ensemble's
scale: exactly the arrays that scheme needs, with an array only another scheme would use left
`nothing`.

These are the arrays the scheme computes into: one stage is written into an array and the next stage
overwrites it, so the workspace holds nothing you should read between steps.

# Fields
- `predictor` — the predictor state ``(r^{*}, s^{*})``, an
  [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState) of arrays shaped like the state;
  [`ExponentialHeun`](@ref) only, else `nothing`.
- `noise` — the named tuple `(; droplets, ice, tracers)` of arrays the Gaussian increments are
  drawn into (`tracers` is `nothing` in the stationary model); [`ExponentialEuler`](@ref) only, else
  `nothing` (Heun draws its increment straight into the predictor).
- `rhs` — the named tuple `(; droplets, ice)` of arrays the corrector's growth rates are written
  into (the sink part of the corrector's right-hand side is written into the cache's drift entries,
  which the scheme overwrites part-way through the step); [`ExponentialHeun`](@ref) only, else
  `nothing`.
"""
struct IntegratorBuffers{P, N, R}
  predictor :: P
  noise     :: N
  rhs       :: R
end

"""
    allocate_buffers(scheme, state) -> IntegratorBuffers

Allocate the workspace `scheme` (an [`AbstractIntegrator`](@ref)) needs for `state`. Each scheme
builds **exactly** the arrays it writes into, and the two Langevin schemes need different ones:
handing the workspace of [`ExponentialHeun`](@ref) to [`ExponentialEuler`](@ref), or the other way
round, makes [`step!`](@ref) throw an `ArgumentError`. The parcel scheme [`RosenbrockW34`](@ref)
writes into no arrays at all: its workspace is the [`ParcelBuffers`](@ref), three parcel states. Asking
for the workspace of a scheme that has no method here is an error.
"""
function allocate_buffers end

_similar_samples(x::PhaseSamples) = PhaseSamples(similar(x.r), similar(x.fluct_s_w), x.n)
_similar_tracers(::Nothing) = nothing
_similar_tracers(x::TracerSamples) = TracerSamples(similar(x.fluct_s_w))

allocate_buffers(::ExponentialHeun, state::StochasticModelState) =
  IntegratorBuffers(StochasticModelState(_similar_samples(state.droplets), _similar_samples(state.ice),
                                         _similar_tracers(state.tracers), state.mean_s_w, state.h, state.u_vert),
                    nothing, (droplets = similar(state.droplets.r), ice = similar(state.ice.r)))

allocate_buffers(::ExponentialEuler, state::StochasticModelState) =
  IntegratorBuffers(nothing, (droplets = similar(state.droplets.fluct_s_w), ice = similar(state.ice.fluct_s_w),
                              tracers = state.tracers === nothing ? nothing : similar(state.tracers.fluct_s_w)), nothing)


# One step of the growth channel. The schemes advance r² — the variable diffusional growth is
# linear in — and return the radius: r_{n+1} = √(r_n² + Δy), landing exactly on zero when the
# increment would take it below. A particle reaching r = 0 has evaporated, and the arithmetic says
# so in one comparison; there is no overshoot to absorb, because r² has no stiffness to overshoot
# (decision 22), and no cutoff radius to land on (decision 23). A vanished particle has Δy = 0 and
# stays.
_advance_radius(r, Δy) = (y = muladd(r, r, Δy); y > 0 ? sqrt(y) : zero(y))

# The height and the mean supersaturation of a Langevin state the radii have just been advanced in:
# the height lifted by the updraft over the step, the mean the closed form there.
function _complete!(x::StochasticModelState, generator, h, Δt)
  x.h = h + x.u_vert * Δt
  x.mean_s_w = mean_water_supersaturation(generator, x)
  return x
end


"""
    step!(scheme, state, generator, buffers, cache, t, dt; rng)

Advance the ensemble `state` (an [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState)) from
time `t` by one timestep `dt` [s] in place, under the concrete `scheme` (see
[`ExponentialHeun`](@ref), [`ExponentialEuler`](@ref)).

The arguments are:
- `scheme` — the scheme to step with, `ExponentialHeun()` or `ExponentialEuler()`.
- `state` — the ensemble this call mutates.
- `generator` — the [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator): the
  equations of motion, their conditions, and the closure.
- `buffers` — the scheme's [`IntegratorBuffers`](@ref).
- `cache` — the run's [`StochasticModelCache`](@ref GBGCloudPhysics.Cache.StochasticModelCache).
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

function step!(::ExponentialHeun, state::StochasticModelState, generator::LangevinGenerator,
               buffers::IntegratorBuffers, cache::StochasticModelCache, t, dt; rng::AbstractRNG)
  buffers.predictor === nothing && throw(ArgumentError("these `IntegratorBuffers` carry no predictor: they were not built for `ExponentialHeun` (use `allocate_buffers(ExponentialHeun(), state)`)"))
  x, x★ = state, buffers.predictor
  T = eltype(x.droplets.r)
  Δt = T(dt); half = Δt / 2
  nonstationary = x.tracers !== nothing
  α, c = fluctuation_transition(generator, x, t, Δt)
  F = growth_rates(cache)                                         # d(r²)/dt at t_n, the deposited first stage
  G = nonstationary ? fluctuation_drift(cache) : nothing          # G_n, the deposited sink

  # ---- stage 1: the predictor. ξ is drawn straight into the predictor's fluctuation registers.
  x★.droplets.r .= _advance_radius.(x.droplets.r, Δt .* F.droplets)
  x★.ice.r      .= _advance_radius.(x.ice.r,      Δt .* F.ice)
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
  x★.u_vert = x.u_vert
  _complete!(x★, generator, x.h, Δt)

  # ---- stage 2: the whole right-hand side at the predictor, from the generator, at t + Δt. Its
  # growth part lands in the scheme's rhs registers, its sink part in the cache's drift slots taken
  # as scratch (G_n is consumed into the state first, freeing them); the closure slot is taken too,
  # the generator re-estimating the closure at the predictor inside `rhs!`.
  if nonstationary
    x.droplets.fluct_s_w .= x★.droplets.fluct_s_w .- (half * α) .* G.droplets
    x.ice.fluct_s_w      .= x★.ice.fluct_s_w      .- (half * α) .* G.ice
    x.tracers.fluct_s_w  .= x★.tracers.fluct_s_w  .- (half * α) .* G.tracers
    take_closure!(cache)
    G★ = take_drift!(cache)
  else
    x.droplets.fluct_s_w .= x★.droplets.fluct_s_w
    x.ice.fluct_s_w      .= x★.ice.fluct_s_w
    G★ = nothing
  end
  R = buffers.rhs
  # A rate carries no concentration: the concentrations are constant.
  d★ = (droplets = PhaseSamples(R.droplets, nonstationary ? G★.droplets : nothing, nothing),
        ice      = PhaseSamples(R.ice,      nonstationary ? G★.ice      : nothing, nothing),
        tracers  = nonstationary ? TracerSamples(G★.tracers) : nothing)
  rhs!(d★, generator, x★)
  # The trapezoid: r² by the mean of the two growth rates, s by the mean of the two sinks.
  x.droplets.r .= _advance_radius.(x.droplets.r, half .* (F.droplets .+ R.droplets))
  x.ice.r      .= _advance_radius.(x.ice.r,      half .* (F.ice      .+ R.ice))
  if nonstationary
    x.droplets.fluct_s_w .+= half .* G★.droplets
    x.ice.fluct_s_w      .+= half .* G★.ice
    x.tracers.fluct_s_w  .+= half .* G★.tracers
  end
  _complete!(x, generator, x.h, Δt)

  advance_epoch!(cache)                       # the step advanced the state — the cache goes stale
  return state
end

function step!(::ExponentialEuler, state::StochasticModelState, generator::LangevinGenerator,
               buffers::IntegratorBuffers, cache::StochasticModelCache, t, dt; rng::AbstractRNG)
  buffers.noise === nothing && throw(ArgumentError("these `IntegratorBuffers` carry no arrays for the Gaussian increments: they were not built for `ExponentialEuler` (use `allocate_buffers(ExponentialEuler(), state)`)"))
  x, ξ = state, buffers.noise
  T = eltype(x.droplets.r)
  Δt = T(dt)
  α, c = fluctuation_transition(generator, x, t, Δt)
  F = growth_rates(cache)
  x.droplets.r .= _advance_radius.(x.droplets.r, Δt .* F.droplets)
  x.ice.r      .= _advance_radius.(x.ice.r,      Δt .* F.ice)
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

The order of accuracy a parcel scheme declares, which its embedded-error step control
([`StepController`](@ref), [`initial_step`](@ref)) is tuned by. Every scheme states its own: one
that does not cannot be run under step control at all, rather than being controlled with another
scheme's exponents.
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
bracket width of ``10^{-12}\\,\\Delta t``. Its first chord is the closed-form crossing of the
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
  side = 0
  for _ in 1:64
    hi - lo ≤ 1e-12 * dt && break
    τ = (f_hi * lo - f_lo * hi) / (f_hi - f_lo)         # the chord's zero (regula falsi)
    copyto!(x, start)
    _, y = step!(scheme, x, generator, buffers, cache, τ)
    f = pick(y)
    if f ≤ 0
      hi, f_hi = τ, f
      copyto!(landed, x)
      side == -1 && (f_lo /= 2); side = -1               # Illinois: the same side twice halves the other
      f == 0 && break
    else
      lo, f_lo = τ, f
      side == 1 && (f_hi /= 2); side = 1
    end
  end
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
    StepController(; reltol = 1e-6, abstol = 1e-12, order = 3)

The proportional–integral step controller of the parcel run: from a step's error estimate
``\\mathrm{err}`` ([`error_norm`](@ref)) it proposes the next step by
``\\Delta t_{n+1} = \\Delta t_n / q``, ``q = \\max\\bigl(1/q_{\\max}, \\min(1/q_{\\min}, \\mathrm{err}^{\\beta_1} \\mathrm{err}_{\\text{old}}^{-\\beta_2} / \\gamma)\\bigr)``
with ``\\beta_1 = 7/(10\\,p)``, ``\\beta_2 = 2/(5\\,p)`` for a scheme of order ``p``, the safety factor
``\\gamma = 0.9``, and the growth bounds ``q_{\\min} = 0.2``, ``q_{\\max} = 10``; a proposed factor
within ``[1, 1.2]`` keeps the step. A rejected step is shortened by ``\\min(1/q_{\\min}, \\mathrm{err}^{\\beta_1}/\\gamma)``.
These are the conventions of OrdinaryDiffEq.jl, so a run under the defaults reproduces its step
sequence to within the differences of the two implementations.

The arguments are:
- `reltol`, `abstol` — the tolerances [`error_norm`](@ref) weighs by.
- `order` — the scheme's order, which sets the controller's exponents.

The controller carries the previous accepted error (its integral memory, seeded at ``10^{-4}``), so
build a fresh one per run. `reltol` and `abstol` are stored here for [`error_norm`](@ref).

# Fields
- `reltol`, `abstol` — the tolerances.
- `beta1`, `beta2`, `gamma`, `qmin`, `qmax`, `qsteady_min`, `qsteady_max`, `qoldinit` — the
  constants above.
- `qold`, `q11` — the memory: the previous accepted error and the last proportional factor.
"""
mutable struct StepController{T}
  const reltol :: T
  const abstol :: T
  const beta1  :: T
  const beta2  :: T
  const gamma  :: T
  const qmin   :: T
  const qmax   :: T
  const qsteady_min :: T
  const qsteady_max :: T
  const qoldinit    :: T
  qold :: T
  q11  :: T
end

function StepController(; reltol = 1e-6, abstol = 1e-12, order::Integer = 3)
  T = float(promote_type(typeof(reltol), typeof(abstol)))
  qoldinit = T(1 // 10^4)
  return StepController(T(reltol), T(abstol), T(7 // (10order)), T(2 // (5order)), T(9 // 10), T(1 // 5), T(10),
                        T(1), T(6 // 5), qoldinit, qoldinit, one(T))
end

# The proposed factor q for a step with error `err` (the step is accepted when err ≤ 1).
function step_factor!(c::StepController, err)
  iszero(err) && return inv(c.qmax)
  c.q11 = err^c.beta1
  q = c.q11 / c.qold^c.beta2
  return max(inv(c.qmax), min(inv(c.qmin), q / c.gamma))
end

# Accept: record the error in the memory and return the next step.
function accept_step!(c::StepController, err, dt, q)
  c.qsteady_min ≤ q ≤ c.qsteady_max && (q = one(q))
  c.qold = max(err, c.qoldinit)
  return dt / q
end

# Forget the memory (an out-of-band change of state makes the last error meaningless): back to the
# seeded state a fresh controller has.
restart!(c::StepController) = (c.qold = c.qoldinit; c.q11 = one(c.q11); c)

# Reject: shorten the step from the last proportional factor.
reject_step!(c::StepController, dt) = dt / min(inv(c.qmin), c.q11 / c.gamma)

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
# fourth-order sibling in the same two stage arrays; IFSSPRK3 is the third-order scheme in TurTLE's
# stage arrangement, for a code-to-code comparison; IFHeun trades a stage array for a transform
# (cheaper in transforms, dearer in memory) and is an option that is imaginary-axis unstable for
# advection (see its docstring). Each `step!` reads the deposited velocity
# and vorticity from the `ObservablesCache` (deposited by the previous iteration's closing `deposit!`,
# nothing recomputed), takes the same slots as its stage recovery registers from stage 2 on, and
# advances the cache's fields epoch on completion; the caller closes the iteration with `deposit!`.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# The passive-scalar step buffers — held by `FieldIntegratorBuffers` only when a scalar is evolved,
# `nothing` otherwise (so a velocity-only run allocates none of them).
struct ScalarBuffers{SS, ST2, SST, NL}
  stage1::SS
  stage2::ST2                    # IFHeun only (nothing for every other scheme)
  predictor_spectral::SST             # IFHeun only
  nonlinear::NL                  # every scheme but IFHeun (nothing there)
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
- `stage1` — the first Runge–Kutta stage array, allocated by every scheme (the accumulator for
  [`IFLowStorageRK3`](@ref) and [`IFLowStorageRK4`](@ref), the stage state for [`IFSSPRK3`](@ref),
  the first stage for [`IFHeun`](@ref)).
- `nonlinear` — the assembled right-hand side; every scheme but `IFHeun`, where it is `nothing`.
- `stage2`, `velocity_predictor_spectral` — the second stage array and the substage velocity predictor
  ``\\hat{\\boldsymbol{u}}^{*}`` in spectral representation; `IFHeun` only, else `nothing`.
- `scalar` — a `ScalarBuffers` (an internal record; this entry is its full description) for the
  passive scalar ``\\varphi`` when `scalar = true`, else `nothing`;
  when `nothing`, the run evolves no scalar and none of its field-sized buffers are allocated. Its
  fields mirror the per-scheme breakdown above, sized to the scalar: `stage1` (every scheme),
  `stage2` and `predictor_spectral` (`IFHeun`'s corrector array and predictor state ``\\hat\\varphi^*``),
  and `nonlinear` (every scheme but `IFHeun`).

"""
struct FieldIntegratorBuffers{VS, ST2, VSS, NL, SB}
  stage1::VS
  stage2::ST2                    # IFHeun only (nothing for every other scheme)
  velocity_predictor_spectral::VSS    # IFHeun only
  nonlinear::NL                  # every scheme but IFHeun (nothing there)
  scalar::SB                     # ScalarBuffers, or nothing when no passive scalar is evolved
end


# The two shapes the fused exponential serves in a stage: the update fuses a weighted combination
# with the factor — dest ← E ⊙ (α a + β b) — and the rotation applies the factor alone. Both evaluate
# E = exp(coefficient·|κ|² [+ offset_scale·A(κ)]) per mode from the wavenumber arrays, the bracket only
# when a linear forcing rate A(κ) is present (the factor's `offset`, else `nothing`); no kernel field
# exists.
function _exponential_update!(dest, α, a, β, b, domain::Domain, ℰ)
  exponential_convolve!(dest, α, a, β, b, domain.multipliers;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return dest
end

function _exponential_rotate!(field, domain::Domain, ℰ)
  exponential_convolve!(field, field, domain.multipliers;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return field
end

# `allocate_buffers(scheme, domain; scalar = false) -> FieldIntegratorBuffers` — the field form of the
# package's generic (its docstring is the home, in `Propagator`): IFLowStorageRK3, IFLowStorageRK4
# and IFSSPRK3 allocate `stage1` and `nonlinear`; IFHeun allocates `stage1`, `stage2` and
# `velocity_predictor_spectral`. The DNS form, `allocate_buffers(scheme, state, cache, domain; …)`, is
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
is the general-purpose workhorse, third-order and stable on the imaginary axis (limit ``\\sqrt{3}``),
unlike [`IFHeun`](@ref).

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


function step!(::IFLowStorageRK3, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::FieldIntegratorBuffers, cache::ObservablesCache, dt::Real)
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


function step!(::IFLowStorageRK4, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::FieldIntegratorBuffers, cache::ObservablesCache, dt::Real)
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
                               domain::Domain, buffers::FieldIntegratorBuffers,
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


"""
    IFHeun()

Integrating-factor Heun — the two-stage, second-order Runge–Kutta. With the velocity and scalar integrating
factors ``\\mathcal{E}_\\nu`` and ``\\mathcal{E}_\\varkappa`` (the generator's
[`velocity_integrating_factor`](@ref GBGCloudPhysics.Generator.velocity_integrating_factor) /
[`scalar_integrating_factor`](@ref GBGCloudPhysics.Generator.scalar_integrating_factor) at ``D = \\nu`` and
``D = \\varkappa`` over the step
``\\Delta t``) and ``\\widehat{\\boldsymbol{N}}`` each field's right-hand side, one step of a
field ``\\hat q`` with
integrating factor ``\\mathcal{E}`` is

```math
\\begin{aligned}
\\hat q^{*} &= \\mathcal{E} (\\hat q_n + \\Delta t \\widehat{\\boldsymbol{N}}_1), \\\\
\\hat q_{n+1} &= \\mathcal{E} \\hat q_n + \\tfrac{\\Delta t}{2}(\\mathcal{E} \\widehat{\\boldsymbol{N}}_1 + \\widehat{\\boldsymbol{N}}_2),
\\end{aligned}
```

with ``\\widehat{\\boldsymbol{N}}_1`` at ``\\hat q_n`` and ``\\widehat{\\boldsymbol{N}}_2`` at the predictor
``\\hat q^{*}``; velocity and scalar use ``\\mathcal{E}_\\nu`` and ``\\mathcal{E}_\\varkappa``
respectively, then the forcings are applied. A step costs two nonlinear evaluations.

!!! note "Unstable on the imaginary axis without viscous damping"
    Every second-order two-stage explicit Runge–Kutta has stability function
    ``R(z) = 1 + z + z^{2}/2``, for which ``\\lvert R(\\mathrm{i}y)\\rvert^{2} = 1 + y^{4}/4 > 1``: the
    scheme is unstable on the imaginary axis, so it is stable only where the viscous damping of the
    integrating factor dominates. It is adequate
    for well-resolved, modest-Reynolds-number runs — prefer
    [`IFLowStorageRK3`](@ref) for high Reynolds number or marginal resolution.
"""
struct IFHeun <: AbstractIntegrator end


function step!(::IFHeun, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::FieldIntegratorBuffers, cache::ObservablesCache, dt::Real)
  û, φ̂ = state.velocity_spectral, state.scalar_spectral
  T = field_scalar_type(û)
  dt_T = T(dt)
  half = dt_T / 2
  sb = buffers.scalar                                                            # ScalarBuffers, or nothing
  has_scalar = φ̂ !== nothing

  prepare!(generator, state, domain, dt)          # per-step forcing state advance

  # stage 1 — right-hand sides at the state between iterations, read from the cache (deposited by the previous
  # iteration's closing deposit; never recomputed). The assemblies consume the cache's cached values as
  # stage arrays — the negated Lamb vector u×ω forms in the vorticity's, and the scalar flux in the
  # velocity's — so those cached values are taken first.
  u = velocity_physical(cache)
  ω = vorticity_physical(cache)
  take_vorticity!(cache)
  has_scalar && take_velocity!(cache)
  velocity_rhs!(buffers.stage1, generator, û, u, ω, domain)                      # N̂_u,1
  if has_scalar
    scalar_rhs!(sb.stage1, generator, û, φ̂, u, scalar_physical(cache), domain;  # N̂_φ,1
                displaced_velocity_current = true)
  end

  # Predictors û*, φ̂*, and the corrector's integrating-factor rotations banked in the same visit.
  # Every use of a field's ℰ over the whole step is at the one substep Δt: the predictor combination
  # fuses with its rotation into one exponential pass, and ûₙ and N̂_u,1 are rotated here rather than
  # after stage 2 (neither is read by the stage-2 assembly, which works off the predictor). The
  # factor is never materialized — the fused exponential evaluates it per mode from its parameters.
  ℰ = velocity_integrating_factor(generator, dt)                                                             # E_ν parameters
  _exponential_update!(buffers.velocity_predictor_spectral, one(T), û, dt_T, buffers.stage1, domain, ℰ)  # û* ← E_ν(ûₙ + Δt N̂_u,1)
  _exponential_rotate!(buffers.stage1, domain, ℰ)                                                # E_ν N̂_u,1
  _exponential_rotate!(û, domain, ℰ)                                                             # E_ν ûₙ
  if has_scalar
    ℰφ = scalar_integrating_factor(generator, dt)                                                            # E_ϰ parameters
    _exponential_update!(sb.predictor_spectral, one(T), φ̂, dt_T, sb.stage1, domain, ℰφ)               # φ̂* ← E_ϰ(φ̂ₙ + Δt N̂_φ,1)
    _exponential_rotate!(sb.stage1, domain, ℰφ)                                                  # E_ϰ N̂_φ,1
    _exponential_rotate!(φ̂, domain, ℰφ)                                                          # E_ϰ φ̂ₙ
  end

  # stage 2 — right-hand sides at the predictor state. The cache slots are taken as the recovery
  # registers (epochs to scratch); `stage2` is the spectral scratch, written by the assembly just after.
  u_star, ω_star = take_velocity!(cache), take_vorticity!(cache)
  to_physical!(u_star, buffers.velocity_predictor_spectral, domain.transform_plans, buffers.stage2)
  vorticity_physical!(ω_star, buffers.velocity_predictor_spectral, domain, buffers.stage2)
  velocity_rhs!(buffers.stage2, generator, buffers.velocity_predictor_spectral, u_star, ω_star, domain)  # N̂_u,2
  if has_scalar
    φ_star = take_scalar!(cache)
    to_physical!(φ_star, sb.predictor_spectral, domain.transform_plans, sb.stage2)
    scalar_rhs!(sb.stage2, generator, buffers.velocity_predictor_spectral, sb.predictor_spectral,   # N̂_φ,2
                u_star, φ_star, domain; displaced_velocity_current = true)
  end

  # velocity update: ûₙ₊₁ = E_ν ûₙ + (Δt/2)(E_ν N̂_u,1 + N̂_u,2) — both rotated halves already banked
  combine!(û, one(T), û, half, buffers.stage1)                                             # ûₙ₊₁ += (Δt/2)(E_ν N̂_u,1 + N̂_u,2)
  combine!(û, one(T), û, half, buffers.stage2)

  # scalar update: φ̂ₙ₊₁ = E_ϰ φ̂ₙ + (Δt/2)(E_ϰ N̂_φ,1 + N̂_φ,2)
  if has_scalar
    combine!(φ̂, one(T), φ̂, half, sb.stage1)                                  # φ̂ₙ₊₁ += (Δt/2)(E_ϰ N̂_φ,1 + N̂_φ,2)
    combine!(φ̂, one(T), φ̂, half, sb.stage2)
  end

  finalize!(generator, state, domain)             # post-step forcing projections (e.g. VarianceRescaling)
  # The two exit projections of the low-storage loop, for the reasons given there: divergence-free
  # (decision 61) and real-field spectra (decision 88).
  helmholtz_projection!(û, û, domain.multipliers)
  reality_projection!(û)
  has_scalar && reality_projection!(φ̂)
  advance_fields_epoch!(cache)                # the step advanced the fields — the cache goes stale
  return state                                # the in-place convention: the advanced state itself
end


"""
    IFSSPRK3()

Integrating-factor strong-stability-preserving third-order Runge–Kutta of Shu & Osher (1988) — the SSPRK3 tableau, in exactly the stage arrangement of
TurTLE, the reference pseudospectral solver, so a code-to-code comparison against it shares the time
discretization. Choose it for that comparison; for everything else it and [`IFLowStorageRK3`](@ref)
are interchangeable — same order, same three right-hand-side evaluations, same two
[stage arrays](@ref FieldIntegratorBuffers) per field, and the same linear stability (every three-stage third-order explicit Runge–Kutta has
stability function ``R(z) = 1 + z + z^2/2 + z^3/6``, imaginary-axis limit ``\\sqrt{3}``), differing
only in the nonlinear error constants.

With ``\\mathcal{E}(\\delta t)`` the diffusive integrating factor over a span ``\\delta t`` (from the generator's
[`velocity_integrating_factor`](@ref GBGCloudPhysics.Generator.velocity_integrating_factor) /
[`scalar_integrating_factor`](@ref GBGCloudPhysics.Generator.scalar_integrating_factor);
applied per mode by the fused exponential convolution, never built as a field) and
``\\widehat{\\boldsymbol{N}}`` each field's right-hand side, one step of a field ``\\hat q`` is the
Shu–Osher convex-combination form, each term transported to its stage's time:

```math
\\begin{aligned}
\\hat q^{(1)} &= \\mathcal{E}(\\Delta t)\\bigl[\\hat q_n + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q_n)\\bigr], \\\\
\\hat q^{(2)} &= \\tfrac{3}{4} \\mathcal{E}(\\tfrac{\\Delta t}{2}) \\hat q_n
  + \\tfrac{1}{4} \\mathcal{E}(-\\tfrac{\\Delta t}{2})\\bigl[\\hat q^{(1)} + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q^{(1)})\\bigr], \\\\
\\hat q_{n+1} &= \\tfrac{1}{3} \\mathcal{E}(\\Delta t) \\hat q_n
  + \\tfrac{2}{3} \\mathcal{E}(\\tfrac{\\Delta t}{2})\\bigl[\\hat q^{(2)} + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q^{(2)})\\bigr],
\\end{aligned}
```

with abscissae ``c = (0, 1, \\tfrac{1}{2})``: the stages step forward to ``t_{n+1}``, back to the
midpoint, forward again. The velocity and scalar are advanced in lockstep, each with its own
diffusivity, and any forcing's post-step projection
([`project_forcing!`](@ref GBGCloudPhysics.Forcing.project_forcing!)) is applied after the third stage.

The cost is three nonlinear evaluations per step and two stage arrays per field — the stage state and
the right-hand-side stage array — the same count as `IFLowStorageRK3` (one pointwise pass fewer, since
no accumulator is transported by the integrating factor).

!!! note "The midpoint stage transports backward"
    At wavenumber magnitude ``\\kappa``, the ``\\mathcal{E}(-\\Delta t/2)`` factor is
    ``\\mathrm{e}^{+\\nu\\kappa^{2}\\Delta t/2}`` — a growing
    exponential, exact but amplifying at large ``\\nu\\kappa^{2}\\Delta t`` before the convex
    combination cancels it. Under an advective CFL step this exponent is small and the loss is
    roundoff-level; a run driven with a hand-fixed ``\\Delta t \\gg`` the advective step would
    amplify high-wavenumber roundoff instead. `IFLowStorageRK3`'s stages only ever transport
    forward and carry no such term.

# References
- Shu, C.-W. & Osher, S. (1988). [*Efficient implementation of essentially non-oscillatory shock-capturing schemes*](https://doi.org/10.1016/0021-9991%2888%2990177-5). *J. Comput. Phys.* 77, 439–471.
"""
struct IFSSPRK3 <: AbstractIntegrator end


function step!(::IFSSPRK3, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::FieldIntegratorBuffers, cache::ObservablesCache, dt::Real)
  û, φ̂ = state.velocity_spectral, state.scalar_spectral
  T = field_scalar_type(û)
  dt_T = T(dt)
  # `stage1` holds the STAGE STATE q⁽¹⁾, then q⁽²⁾, where IFLowStorageRK3 accumulates; û stays at
  # t_n until stage 3 combines it.
  s = buffers.stage1
  nl = buffers.nonlinear
  sb = buffers.scalar
  has_scalar = φ̂ !== nothing

  prepare!(generator, state, domain, dt)          # per-step forcing state advance

  # ---- stage 1: N̂ at the deposited state; q⁽¹⁾ = E(Δt)(û + Δt N̂) ----
  u = velocity_physical(cache)                     # the deposited observables, deposited by the
  ω = vorticity_physical(cache)                    # previous iteration's closing deposit
  take_vorticity!(cache)                           # the assembly forms u×ω, the negated Lamb vector, in ω's stage array
  has_scalar && take_velocity!(cache)              # …and, with a scalar, the flux in u's stage array
  velocity_rhs!(nl, generator, û, u, ω, domain)
  if has_scalar
    φ = scalar_physical(cache)
    scalar_rhs!(sb.nonlinear, generator, û, φ̂, u, φ, domain; displaced_velocity_current = true)
  end
  ℰ_full = velocity_integrating_factor(generator, dt)
  _exponential_update!(s, one(T), û, dt_T, nl, domain, ℰ_full)                    # q⁽¹⁾, û untouched
  if has_scalar
    ℰφ_full = scalar_integrating_factor(generator, dt)
    _exponential_update!(sb.stage1, one(T), φ̂, dt_T, sb.nonlinear, domain, ℰφ_full)
  end

  # ---- stage 2: N̂ at q⁽¹⁾ (t_{n+1}); q⁽²⁾ = ¾ E(Δt/2) û + ¼ E(−Δt/2)(q⁽¹⁾ + Δt N̂) ----
  u, ω = take_velocity!(cache), take_vorticity!(cache)
  to_physical!(u, s, domain.transform_plans, nl)          # nl is spent — the preserving scratch
  vorticity_physical!(ω, s, domain, nl)
  velocity_rhs!(nl, generator, s, u, ω, domain)
  if has_scalar
    φ = take_scalar!(cache)
    to_physical!(φ, sb.stage1, domain.transform_plans, sb.nonlinear)
    scalar_rhs!(sb.nonlinear, generator, s, sb.stage1, u, φ, domain; displaced_velocity_current = true)
  end
  # The two terms carry DIFFERENT factors, so the combination cannot be one fused pass: transport
  # the stage term back a half step in place, form the transported t_n term in the spent nl, add.
  ℰ_back = velocity_integrating_factor(generator, -dt / 2)
  ℰ_half = velocity_integrating_factor(generator, dt / 2)
  _exponential_update!(s, one(T), s, dt_T, nl, domain, ℰ_back)                    # E(−Δt/2)(q⁽¹⁾+Δt N̂)
  _exponential_update!(nl, T(3 // 4), û, zero(T), û, domain, ℰ_half)              # ¾ E(Δt/2) û
  combine!(s, T(1 // 4), s, one(T), nl)                                           # q⁽²⁾
  if has_scalar
    ℰφ_back = scalar_integrating_factor(generator, -dt / 2)
    ℰφ_half = scalar_integrating_factor(generator, dt / 2)
    _exponential_update!(sb.stage1, one(T), sb.stage1, dt_T, sb.nonlinear, domain, ℰφ_back)
    _exponential_update!(sb.nonlinear, T(3 // 4), φ̂, zero(T), φ̂, domain, ℰφ_half)
    combine!(sb.stage1, T(1 // 4), sb.stage1, one(T), sb.nonlinear)
  end

  # ---- stage 3: N̂ at q⁽²⁾ (the midpoint); û ← ⅓ E(Δt) û + ⅔ E(Δt/2)(q⁽²⁾ + Δt N̂) ----
  u, ω = take_velocity!(cache), take_vorticity!(cache)
  to_physical!(u, s, domain.transform_plans, nl)
  vorticity_physical!(ω, s, domain, nl)
  velocity_rhs!(nl, generator, s, u, ω, domain)
  if has_scalar
    φ = take_scalar!(cache)
    to_physical!(φ, sb.stage1, domain.transform_plans, sb.nonlinear)
    scalar_rhs!(sb.nonlinear, generator, s, sb.stage1, u, φ, domain; displaced_velocity_current = true)
  end
  _exponential_update!(s, one(T), s, dt_T, nl, domain, ℰ_half)                    # E(Δt/2)(q⁽²⁾+Δt N̂)
  _exponential_update!(û, T(1 // 3), û, zero(T), û, domain, ℰ_full)               # ⅓ E(Δt) û
  combine!(û, one(T), û, T(2 // 3), s)
  if has_scalar
    ℰφ_full = scalar_integrating_factor(generator, dt)
    ℰφ_half = scalar_integrating_factor(generator, dt / 2)
    _exponential_update!(sb.stage1, one(T), sb.stage1, dt_T, sb.nonlinear, domain, ℰφ_half)
    _exponential_update!(φ̂, T(1 // 3), φ̂, zero(T), φ̂, domain, ℰφ_full)
    combine!(φ̂, one(T), φ̂, T(2 // 3), sb.stage1)
  end

  finalize!(generator, state, domain)             # post-step forcing projections (e.g. VarianceRescaling)
  # The two exit projections of the low-storage loop, for the reasons given there: divergence-free
  # (decision 61) and real-field spectra (decision 88).
  helmholtz_projection!(û, û, domain.multipliers)
  reality_projection!(û)
  has_scalar && reality_projection!(φ̂)
  advance_fields_epoch!(cache)                # the step advanced the fields — the cache goes stale
  return state                                # the in-place convention: the advanced state itself
end


# Per-scheme scratch — each scheme allocates exactly its working set; there is no `::AbstractIntegrator`
# fallback, so a scheme with no method here is a hard error (never a silent over-allocation).
# IFLowStorageRK3, IFLowStorageRK4 and IFSSPRK3 use stage1 + nonlinear; IFHeun uses stage1 + stage2 +
# velocity_predictor_spectral; each leaves the stage arrays it does not use `nothing`.
ScalarBuffers(::IFLowStorageRK3, domain::Domain) = ScalarBuffers(
  new_scalar_field_spectral(domain), nothing, nothing, new_scalar_field_spectral(domain),           # stage1, stage2, predictor_spectral, nonlinear
)
ScalarBuffers(::IFLowStorageRK4, domain::Domain) = ScalarBuffers(IFLowStorageRK3(), domain)
ScalarBuffers(::IFSSPRK3, domain::Domain) = ScalarBuffers(
  new_scalar_field_spectral(domain), nothing, nothing, new_scalar_field_spectral(domain),           # stage1, stage2, predictor_spectral, nonlinear
)
ScalarBuffers(::IFHeun, domain::Domain) = ScalarBuffers(
  new_scalar_field_spectral(domain), new_scalar_field_spectral(domain), new_scalar_field_spectral(domain), nothing,   # stage1, stage2, predictor_spectral, nonlinear
)

allocate_buffers(::IFLowStorageRK3, domain::Domain; scalar::Bool = false) = FieldIntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1
  nothing,                                                # stage2 (IFHeun only)
  nothing,                                                # velocity_predictor_spectral (IFHeun only)
  new_vector_field_spectral(domain),                                # nonlinear
  scalar ? ScalarBuffers(IFLowStorageRK3(), domain) : nothing,
)

allocate_buffers(::IFLowStorageRK4, domain::Domain; scalar::Bool = false) = FieldIntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1 — same 2N registers as RK3
  nothing,
  nothing,
  new_vector_field_spectral(domain),                                # nonlinear
  scalar ? ScalarBuffers(IFLowStorageRK4(), domain) : nothing,
)

allocate_buffers(::IFSSPRK3, domain::Domain; scalar::Bool = false) = FieldIntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1 — the stage state q⁽¹⁾/q⁽²⁾
  nothing,                                                # stage2 (IFHeun only)
  nothing,                                                # velocity_predictor_spectral (IFHeun only)
  new_vector_field_spectral(domain),                                # nonlinear
  scalar ? ScalarBuffers(IFSSPRK3(), domain) : nothing,
)

allocate_buffers(::IFHeun, domain::Domain; scalar::Bool = false) = FieldIntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1
  new_vector_field_spectral(domain),                                # stage2
  new_vector_field_spectral(domain),                                # velocity_predictor_spectral
  nothing,                                                # nonlinear (every other scheme)
  scalar ? ScalarBuffers(IFHeun(), domain) : nothing,
)


# The closing deposit's spectral working space is a stage array that is dead once the step closes
# (and, before the first step, merely zeroed): `stage2` for IFHeun, `nonlinear` for every other scheme —
# each consumed into its update before `step!` returns.
_recovery_scratch(buffers::FieldIntegratorBuffers) =
  buffers.nonlinear === nothing ? buffers.stage2 : buffers.nonlinear
_recovery_scratch(sb::ScalarBuffers) =
  sb.nonlinear === nothing ? sb.stage2 : sb.nonlinear


# `deposit!(cache, state, domain, buffers)` — the field form of the package's generic `deposit!`
# (its docstring is the home, in `Generator`): close the step by depositing the field-derived
# observables — the velocity, vorticity and (when carried) scalar recoveries in physical
# representation, then the maximum-speed reduction — into `cache`, each cached value recorded at the current
# fields epoch. Every recovery is work the next iteration's first stage would have done anyway. The
# particle form, `deposit!(cache, state, generator, t; …traversal)`, is below. A DNS state is
# deposited by this same method: its fields are read by the names a `ResolvedFields` has. Returns `cache`.
function deposit!(cache::ObservablesCache, state::Union{ResolvedFields, DNSState}, domain::Domain,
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
`scheme` on the [`Domain`](@ref) `domain`, for a timestep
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
``C_{\\mathrm{CFL}} \\lesssim 0.83``, taken conservatively as ``0.5``; [`IFSSPRK3`](@ref) shares
that ``0.5`` exactly, every three-stage third-order explicit scheme having the same stability
function; [`IFLowStorageRK4`](@ref) scales it by the ratio of imaginary-axis extents,
``y_{\\mathrm{s}} \\approx 3.34`` against ``\\sqrt{3}``, rounded down to ``0.96``.
[`IFHeun`](@ref) is imaginary-axis unstable (``y_{\\mathrm{s}} = 0``, relying on viscous
damping), which makes the formula degenerate: its ``0.25`` is an empirical margin rather than a
computed limit.

The base is then scaled by the domain's dealiasing: a strategy that keeps modes to a higher
``\\kappa_{\\max}^{\\mathrm{ret}}`` (e.g. [`HouLi`](@ref GBGCloudPhysics.SimulationDomain.HouLi), out to the
Nyquist wavenumber) takes a proportionally smaller step,
``C_{\\mathrm{CFL}} \\propto 1/\\kappa_{\\max}^{\\mathrm{ret}}``. That scaling applies to every scheme's base,
`IFHeun`'s empirical one included: for a computed base it is the geometry of the retained band; for
the empirical base it is an extrapolation in the same proportion, not a derived limit — and the
scaled value is only as trustworthy as its base. This is the value [`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) uses;
override `cfl` for a specific run.

!!! warning "The IFHeun margin does not know the viscosity"
    This function takes no ``\\nu``, by design — a CFL ceiling is a property of the scheme and the
    grid — but `IFHeun`'s margin is the one value that depends on a quantity it cannot see.
    The same `0.25` is returned at every Reynolds number while the viscous damping it rests on
    weakens as ``\\nu`` falls. No code-level guard exists — adding one would give a grid-and-scheme
    property a physics argument. The practical course at high Reynolds number is to prefer
    `IFLowStorageRK3`, whose ceiling has no such dependence, or to pass an explicit `cfl` and
    verify stability directly: the run's energy must stay bounded over a trial stretch.
"""
function recommended_cfl end

# The base (2/3-calibrated) advective-CFL ceiling per scheme — internal; the public `recommended_cfl`
# corrects it for the domain's dealiasing band.
#
# NO `::AbstractIntegrator` FALLBACK, matching `allocate_buffers` on the same supertype: a scheme
# that has not declared its stability limit gets a hard error, not a number. The fallback that stood
# here returned 0.3, which is not a conservative choice — it sits ABOVE `IFHeun`'s 0.25 — so a new
# scheme with a tighter limit would have been handed too large a timestep silently, and 0.3 appeared
# in no docstring or doc page a reader could check it against. A stability limit is a property of the
# scheme, so the scheme states it or the run refuses to guess.
_base_cfl(::IFHeun) = 0.25
_base_cfl(::IFLowStorageRK3) = 0.5
# Same 0.5 as IFLowStorageRK3, and not by coincidence: every three-stage third-order explicit RK has
# the SAME stability function R(z) = 1 + z + z²/2 + z³/6, so the imaginary-axis limit √3 is shared
# and the advective ceiling with it.
_base_cfl(::IFSSPRK3) = 0.5
# Scaled from RK3's 0.5 by the imaginary-axis extents: 0.5 · y_s(CK)/√3 = 0.5 · 3.3407/1.7321,
# rounded DOWN — the ceiling stays conservative the same way the others are.
_base_cfl(::IFLowStorageRK4) = 0.96

# Scale the base ceiling by the active dealiasing: factor = (2/3)/f, f the retained Nyquist fraction
# (2/3 for TwoThirds ⇒ unchanged, 1 for HouLi ⇒ ×2/3, since it keeps modes to Nyquist, and 2√2/3 for
# PhaseShift ⇒ ×1/√2).
recommended_cfl(scheme::AbstractIntegrator, domain::Domain) =
  _base_cfl(scheme) * (2 // 3) / _retained_nyquist_fraction(domain.dealiasing)


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section). A register set
# is its leading register through the field library's `show` (grid, element type, storage), the
# names of the registers it holds — the set is the scheme's signature, `stage1, nonlinear` for the
# low-storage schemes against `stage1, stage2, velocity_predictor_spectral` for `IFHeun` — and the
# scalar set riding along, through its own display, or `no scalar` — the closing deposit refuses a
# scalar state whose buffers carry none.

_registers(buffers, names) = join((String(n) for n in names if !isnothing(getfield(buffers, n))), ", ")

Base.show(io::IO, buffers::ScalarBuffers) =
  print(io, "ScalarBuffers(", buffers.stage1, ", registers ",
        _registers(buffers, (:stage1, :stage2, :predictor_spectral, :nonlinear)), ")")

function Base.show(io::IO, buffers::FieldIntegratorBuffers)
  print(io, "FieldIntegratorBuffers(", buffers.stage1, ", registers ",
        _registers(buffers, (:stage1, :stage2, :velocity_predictor_spectral, :nonlinear)))
  isnothing(buffers.scalar) ? print(io, ", no scalar") : print(io, ", scalar ", buffers.scalar)
  print(io, ")")
end


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# ParticlePropagator — the map that advances the tracer positions in time. The schemes are the Adams
# family: a step integrates the polynomial through the last few samples of the velocity at the
# particles (`AB`), and may then correct the result with one more sample taken at the positions it
# predicted (`ABM`, of which `TrajectoryHeun` is the one-step member). The samples are the trail the
# observables cache keeps, so a scheme owns no storage at the particles' scale: the positions are
# advanced in place, and the velocity at the predicted positions is written into the trail cached value the
# closing deposit is about to fill.
#
# The step needs only the velocity field at the end of the step, which the field solver has just
# deposited, so the tracer advance stays decoupled from the field Runge–Kutta internals.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    AbstractParticleIntegrator

This is the supertype of the particle integration schemes, which advance the tracer positions
one step, the Lagrangian counterpart of the field side's
[`AbstractIntegrator`](@ref GBGCloudPhysics.Propagator.AbstractIntegrator). A scheme is a
value (`TrajectoryHeun()`, `ABM(4)`), given to a run as the `particle_scheme` of its
[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) and passed to
[`advect!`](@ref).

The family has two branches: [`AB`](@ref), which reuses the Lagrangian samples the run already
deposits and interpolates once per step, and [`ABM`](@ref), which interpolates a second time to
correct the step, with [`TrajectoryHeun`](@ref) its one-step member. Which trade a run wants is for its user
to measure — one interpolation per step against a smaller error at equal order.
"""
abstract type AbstractParticleIntegrator end


"""
    ABM(k)

The ``k``-step Adams–Bashforth–Moulton predictor–corrector advances the tracer positions to order
``k + 1``: an [`AB`](@ref) step over ``k`` samples predicts the positions, the velocity is
interpolated there, and the ``k``-step Adams–Moulton formula corrects the step with it. The
argument `k` counts the samples the predictor integrates over, from `1` to `7`, and `ABM(1)` is
[`TrajectoryHeun`](@ref). Beyond `7` the quadrature that computes the weights is no longer exact.

Writing ``\\boldsymbol{f}_{n-j} = \\boldsymbol{u}(t_{n-j}, \\boldsymbol{X}(t_{n-j}))`` for the
deposited samples of the velocity at the particles, one step of [`advect!`](@ref) is

```math
\\begin{aligned}
\\boldsymbol{X}^{*} &= \\boldsymbol{X} + \\sum_{j=0}^{k-1} b_j \\boldsymbol{f}_{n-j}, &
\\boldsymbol{f}^{*} &= \\boldsymbol{u}(t_{n+1}, \\boldsymbol{X}^{*}), \\\\
\\boldsymbol{X} &\\leftarrow \\boldsymbol{X} + \\beta^{*} \\boldsymbol{f}^{*}
  + \\sum_{j=0}^{k-1} \\beta_j \\boldsymbol{f}_{n-j},
\\end{aligned}
```

with positions wrapped into the box. The weights ``b_j`` integrate, over the step, the polynomial
through the ``k`` samples, and ``\\beta^{*}``, ``\\beta_j`` the polynomial through those and
``\\boldsymbol{f}^{*}`` (Hairer, Nørsett & Wanner 1993). They are recomputed every step from the samples' actual times, because the
run's timestep changes from one iteration to the next.

Against `AB(k + 1)`, which has the same order and keeps the same number of samples, this scheme
interpolates twice per step and makes a smaller error.

The run's trails of the velocity at the particles
([`velocity_at_droplets_trail`](@ref GBGCloudPhysics.Cache.velocity_at_droplets_trail) and its siblings)
keep ``k + 1`` samples under this scheme. The scheme has no samples to work from at the start, so
the first ``k - 1`` steps are taken with `ABM(1)`, …, `ABM(k - 1)`. Those lower-order steps leave
an error of third order behind, and every step between the trail's samples is a full one after
``2k - 1`` iterations: a measurement that needs the full accuracy discards those iterations.

# References
- Hairer, E., Nørsett, S. P. & Wanner, G. (1993). [*Solving Ordinary Differential Equations I: Nonstiff Problems.*](https://doi.org/10.1007/978-3-540-78862-1) 2nd ed., Springer.

# Fields
The scheme stores no fields: `k` is carried as a type parameter.
"""
struct ABM{k} <: AbstractParticleIntegrator
  function ABM{k}() where {k}
    (k isa Int && 1 <= k <= 7) ||
      throw(ArgumentError("`ABM(k)` takes a number of steps `k` from 1 to 7, got $k: the " *
                          "four-point Gauss–Legendre rule that integrates the weights is exact " *
                          "only through the degree `k = 7` needs, so a longer scheme would be " *
                          "given silently wrong coefficients"))
    return new{k}()
  end
end

ABM(k::Integer) = ABM{Int(k)}()


"""
    TrajectoryHeun()

The Heun scheme integrates the trajectories to second order in time from the velocity at the two
ends of the step; it is the one-step member `ABM(1)` of the [`ABM`](@ref) family. It advances the
positions with the start-of-step Lagrangian velocity the previous iteration's closing particle
[`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) left in the cache and the
end-of-step velocity field the solver has just produced.

It keeps two samples of the velocity at the particles, the current one and the one before. One
step of [`advect!`](@ref) over ``\\Delta t`` is

```math
\\begin{aligned}
\\boldsymbol{v}_1 &= \\boldsymbol{u}(t_n, \\boldsymbol{X}), &
\\boldsymbol{X}^{*} &= \\boldsymbol{X} + \\Delta t \\boldsymbol{v}_1, \\\\
\\boldsymbol{v}_2 &= \\boldsymbol{u}(t_{n+1}, \\boldsymbol{X}^{*}), &
\\boldsymbol{X} &\\leftarrow \\boldsymbol{X} + \\tfrac{\\Delta t}{2}(\\boldsymbol{v}_1 + \\boldsymbol{v}_2),
\\end{aligned}
```

with positions wrapped into ``[0, L)``, ``L`` the box side. With two samples the Lagrangian
acceleration [`time_derivative`](@ref GBGCloudPhysics.State.time_derivative) takes from
them is first order in time; `ABM(2)` keeps three.
"""
const TrajectoryHeun = ABM{1}


"""
    AB(k)

The variable-step Adams–Bashforth scheme of order ``k`` integrates the trajectories, buying accuracy
in time at no extra field evaluation and no extra interpolation per step; the pseudospectral code
TurTLE uses it for its tracers, at ``k = 4`` (Lalescu et al. 2022). The argument `k` is the
number of samples used, from `1` to `8`, the order beyond which the quadrature that computes the
weights is no longer exact. `AB(1)` is forward Euler, too inaccurate for a run.

Where [`ABM`](@ref) interpolates a second time, at predicted positions, Adams–Bashforth
reuses the Lagrangian samples the run has already deposited at earlier instants and stops there.
One step of [`advect!`](@ref) is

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
first ``k - 1`` steps are taken with `ABM(1)`, …, `ABM(k - 1)`. Those lower-order steps leave
an error of third order behind, and every step between the trail's samples is a full one after
``2k - 2`` iterations: a measurement that needs the full accuracy discards those iterations.

The interval of stability shrinks fast with ``k``. A displacement of the trajectory in a direction
the flow compresses at the rate ``\\lambda`` is damped only while ``\\lambda\\Delta t`` stays below
``0.30`` for `AB(4)`, ``0.088`` for `AB(6)` and ``0.024`` for `AB(8)`, and a region of intense
strain can exceed the last two at an ordinary timestep. The corrected scheme of the same order,
`ABM(k - 1)`, keeps ``1.9``, ``1.0`` and ``0.58``: above ``k = 4`` it is the one to use.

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


# What the run and the step ask of a scheme: how many samples its predictor integrates over,
# whether a full step corrects the prediction, and its order of accuracy.
_steps(::ABM{k}) where {k} = k
_steps(::AB{k}) where {k} = k
_corrects(::ABM) = true
_corrects(::AB) = false
_order_of_accuracy(::ABM{k}) where {k} = k + 1
_order_of_accuracy(::AB{k}) where {k} = k

# The trail keeps what the scheme has alive at once. `ABM(k)` corrects with the velocity at the
# predicted positions while it still reads all `k` samples, so it needs one cached value more; between
# steps that cached value holds one more real sample.
trail_capacity(::ABM{k}) where {k} = k + 1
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


# One step over `h` from `J` samples of the trail, corrected or not. The positions are advanced in
# place: first to the prediction X*, then — when corrected — by the difference between the
# Adams–Moulton and the Adams–Bashforth sums, which is the same update written so that no second
# set of positions is needed. The unwrapped positions take the same terms through the grid-free
# form, so the two records share every displacement by construction.
function _advance_positions!(::Val{J}, corrected::Bool, particles::PhaseParticles, interpolation_scheme,
                             u, domain::Domain, trail::ParticleTrail, h::Float64, traversal) where {J}
  newest = trail[0]
  T = eltype(newest.value)
  samples = ntuple(i -> trail[1 - i].value, Val(J))
  nodes = ntuple(i -> trail[1 - i].time - newest.time, Val(J))    # 0, then negative
  b = _adams_weights(nodes, h)
  # ONE fused J-term displacement, wrap included (PF decision 73).
  prediction = ntuple(i -> (T(b[i]), samples[i]), Val(J))
  displace!(particles.positions, domain.grid, prediction...)
  particles.unwrapped_positions === nothing || displace!(particles.unwrapped_positions, prediction...)
  corrected || return particles
  # f* is evaluated at the PREDICTED positions and is a stage value, never a sample — and it must
  # never be kept as the next step's newest sample: the two differ only by the predictor's error,
  # but that reuse would corrupt the recorded observable the Lagrangian statistics accumulate (never
  # approximate the thing you measure). It is written into the cached value the closing deposit fills, which
  # no read reaches meanwhile. The traversal order built over the particles serves this gather too:
  # the predicted positions sit one step's displacement from them, inside the tiles the order
  # groups, and the field library admits any same-length order.
  f★ = take_velocity_at_particles!(trail)
  interpolate!(f★, u, particles.positions, interpolation_scheme; traversal = _order(traversal))
  β = _adams_weights((h, nodes...), h)
  correction = ((T(β[1]), f★), ntuple(i -> (T(β[i + 1] - b[i]), samples[i]), Val(J))...)
  displace!(particles.positions, domain.grid, correction...)
  particles.unwrapped_positions === nothing || displace!(particles.unwrapped_positions, correction...)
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
- `domain` — the [`Domain`](@ref), which supplies the box side the positions are wrapped into.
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

While the trails hold fewer samples than the scheme integrates over, the step is taken with the
member of the [`ABM`](@ref) family that the samples present allow.
"""
function advect!(scheme::AbstractParticleIntegrator, state::DNSState, generator::DNSGenerator, domain::Domain,
                 cache::ObservablesCache, dt::Real;
                 droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = nothing)
  # A non-positive step would put the new sample at a repeated or earlier time, and the weights
  # divide by the differences of the times.
  (isfinite(dt) && dt > 0) ||
    throw(ArgumentError("`dt` must be positive and finite, got $dt: the samples a particle scheme " *
                        "integrates over must lie at increasing times"))
  trails = trails_for_particle_step(cache, trail_capacity(scheme))
  u = velocity_physical(cache)
  _advect_set!(scheme, state.droplets, trails.droplets, generator.interpolation_scheme, u, domain, Float64(dt), droplet_traversal)
  _advect_set!(scheme, state.ice, trails.ice, generator.interpolation_scheme, u, domain, Float64(dt), ice_traversal)
  _advect_set!(scheme, state.tracers, trails.tracers, generator.interpolation_scheme, u, domain, Float64(dt), tracer_traversal)
  # The positions changed, so the particles counter moves, once for the three sets, and the trails
  # read stale until the closing particle deposit.
  advance_particles_epoch!(cache)
  return state
end

_advect_set!(scheme, ::Nothing, trail, interpolation_scheme, u, domain, h, traversal) = nothing
function _advect_set!(scheme::AbstractParticleIntegrator, particles::PhaseParticles, trail::ParticleTrail,
                      interpolation_scheme, u, domain::Domain, h::Float64, traversal)
  if length(trail) >= _steps(scheme)
    # The full step: its number of samples is the scheme's own, known to the compiler.
    _advance_positions!(Val(_steps(scheme)), _corrects(scheme), particles, interpolation_scheme, u, domain,
                        trail, h, traversal)
  else
    # Short of samples the step is the predictor–corrector the samples present allow, whatever the
    # scheme: it is one order more accurate than the uncorrected step on the same samples.
    _advance_positions!(Val(length(trail)), true, particles, interpolation_scheme, u, domain, trail, h,
                        traversal)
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
  deposit_velocity_at_particles!(cache, t) do value, set
    interpolate!(value, u, _pick(state, set).positions, scheme; traversal = _order(_pick(traversals, set)))
  end
  return cache
end

_pick(x, ::Val{set}) where {set} = getfield(x, set)


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section): a scheme prints
# as the constructor call that rebuilds it.

Base.show(io::IO, ::ABM{k}) where {k} = k == 1 ? print(io, "TrajectoryHeun()") : print(io, "ABM(", k, ")")
Base.show(io::IO, ::AB{k}) where {k} = print(io, "AB(", k, ")")


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# The cloud's direct numerical simulation: its per-step storage and its step, the fields and the radii
# advanced together on the field scheme's stages.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    DNSBuffers(field, traversals, radii_accumulators)

The per-step storage of a DNS: the field scheme's
[`FieldIntegratorBuffers`](@ref GBGCloudPhysics.Propagator.FieldIntegratorBuffers),
the [`ParticleTraversal`](@ref GBGCloudPhysics.State.ParticleTraversal) the gathers and
scatters visit each set of particles in (a named tuple `(; droplets, ice, tracers)`, each entry
`nothing` for a set without one), and the Runge–Kutta accumulators of the radii of the droplets and
the ice particles (a named tuple `(; droplets, ice)`) — the radii ride the field scheme's stages,
so their accumulators sit beside the fields'.
"""
struct DNSBuffers{FB, TV, RA}
  field              :: FB
  traversals         :: TV
  radii_accumulators :: RA
end

_traversal_order(::Nothing) = nothing
_traversal_order(traversal::ParticleTraversal) = traversal.order


"""
    step!(scheme, state, generator, buffers, cache, dt)

The DNS form of the package's `step!`: advance the fields, the particle radii and the height of
`state` (a [`DNSState`](@ref)) by one step `dt` [s] under `scheme` — [`IFLowStorageRK3`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK3)
or [`IFLowStorageRK4`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK4) — with the
right-hand sides of `generator` (a [`DNSGenerator`](@ref)), the per-step storage `buffers` (a
[`DNSBuffers`](@ref)) and the run's cache. The velocity and the supersaturation advance as the
resolved flow's schemes advance them, and at every stage the mean supersaturation is evaluated in
closed form at the stage's radii and height, the fluctuation is interpolated to the droplets and the
ice particles, each radius takes its growth for that stage at the mean plus the fluctuation, and the
condensation, its mean removed, is scattered back and enters the fluctuation's right-hand side at
the same stage — so the coupling between particles and field is of the scheme's order, not a step
behind. At the step's end the height is ``h_n + u_\\text{vert}\\,\\Delta t`` and the mean the closed
form there. The positions do not move here: the particles are advected after the step, on the
velocity at its two ends. Returns `state`.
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
  sb = fb.scalar
  hu, hφ = fb.stage1, sb.stage1
  droplet_order = _traversal_order(buffers.traversals.droplets)
  ice_order = _traversal_order(buffers.traversals.ice)
  h, u_vert = state.h, state.u_vert
  c = zero(T)                                     # the stage's fraction of the step: c_{i+1} = c_i + d_i

  prepare!(resolved, state, domain, dt)

  for i in 1:S
    # The stage's height and its mean supersaturation, the closed form at the stage's radii.
    state.h = h + c * u_vert * dt_T
    state.mean_s_w = mean_water_supersaturation(generator, state)
    if i == 1
      u = velocity_physical(cache)
      ω = vorticity_physical(cache)
      φ = scalar_physical(cache)
      take_vorticity!(cache); take_velocity!(cache); take_scalar!(cache)
    else
      u, ω = take_velocity!(cache), take_vorticity!(cache)
      to_physical!(u, û, domain.transform_plans, fb.nonlinear)
      vorticity_physical!(ω, û, domain, fb.nonlinear)
      φ = take_scalar!(cache)
      to_physical!(φ, φ̂, domain.transform_plans, sb.nonlinear)
    end
    # The particles see the stage's supersaturation: gathered here, before the flux assembly consumes
    # the velocity's array and before the scalar's right-hand side is formed.
    _gather_supersaturation!(generator.s_at_particles.droplets, φ, state.droplets, state.mean_s_w, generator.interpolation_scheme, droplet_order)
    _gather_supersaturation!(generator.s_at_particles.ice, φ, state.ice, state.mean_s_w, generator.interpolation_scheme, ice_order)
    _growth_and_condensation!(generator, state)

    velocity_rhs!(fb.nonlinear, resolved, û, u, ω, domain)
    scalar_rhs!(sb.nonlinear, resolved, û, φ̂, u, φ, domain; displaced_velocity_current = true)
    _add_condensation_sink!(sb.nonlinear, generator, state, droplet_order, ice_order)

    if i == 1
      multiply!(hu, dt_T, fb.nonlinear)
      multiply!(hφ, dt_T, sb.nonlinear)
    else
      combine!(hu, a[i], hu, dt_T, fb.nonlinear)
      combine!(hφ, a[i], hφ, dt_T, sb.nonlinear)
    end
    _accumulate_radii!(buffers.radii_accumulators.droplets, generator.growth_rates.droplets, i == 1, a[i], dt_T)
    _accumulate_radii!(buffers.radii_accumulators.ice, generator.growth_rates.ice, i == 1, a[i], dt_T)
    ℰ = velocity_integrating_factor(resolved, d[i] * dt)
    _exponential_update!(û, one(T), û, b[i], hu, domain, ℰ)
    i < S && _exponential_rotate!(hu, domain, ℰ)
    ℰφ = scalar_integrating_factor(resolved, d[i] * dt)
    _exponential_update!(φ̂, one(T), φ̂, b[i], hφ, domain, ℰφ)
    i < S && _exponential_rotate!(hφ, domain, ℰφ)
    # The radii advance in r², landing on zero rather than overshooting a complete evaporation.
    _advance_radii!(state.droplets, buffers.radii_accumulators.droplets, b[i])
    _advance_radii!(state.ice, buffers.radii_accumulators.ice, b[i])
    c += d[i]
  end
  state.h = h + u_vert * dt_T
  state.mean_s_w = mean_water_supersaturation(generator, state)

  finalize!(resolved, state, domain)
  helmholtz_projection!(û, û, domain.multipliers)
  reality_projection!(û)
  reality_projection!(φ̂)
  advance_fields_epoch!(cache)
  return state
end

# The per-phase pieces of the step, each a no-op for an absent phase. A particle sees the mean plus
# the fluctuation interpolated to it (the stencil's weights sum to one).
_gather_supersaturation!(s, φ, ::Nothing, mean, interpolation_scheme, order) = nothing
function _gather_supersaturation!(s, φ, particles::PhaseParticles, mean, interpolation_scheme, order)
  interpolate!(s, φ, particles.positions, interpolation_scheme; traversal = order)
  point_values(s) .+= mean
  return s
end

_accumulate_radii!(::Nothing, rates, first::Bool, a, dt) = nothing
function _accumulate_radii!(hr, rates, first::Bool, a, dt)
  if first
    hr .= dt .* point_values(rates)
  else
    hr .= a .* hr .+ dt .* point_values(rates)
  end
  return hr
end

_advance_radii!(::Nothing, hr, b) = nothing
_advance_radii!(particles::PhaseParticles, hr, b) = (particles.r .= _advance_radius.(particles.r, b .* hr); particles)


"""
    allocate_buffers(scheme, state, cache, domain;
                     droplet_traversal = nothing, ice_traversal = nothing,
                     tracer_traversal = nothing)

The DNS form of the package's `allocate_buffers`: the [`DNSBuffers`](@ref) of a run — the field
scheme's per-step storage (a particle scheme has none of its own), the traversal order of each set
of particles, and the radii's Runge–Kutta accumulators — sized to `state` (a [`DNSState`](@ref)) on
`domain`.
"""
function allocate_buffers(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, state::DNSState, cache::ObservablesCache, domain::Domain;
                          droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = nothing)
  field = allocate_buffers(scheme, domain; scalar = true)
  accumulator(::Nothing) = nothing
  accumulator(particles::PhaseParticles) = fill!(similar(particles.r), zero(eltype(particles.r)))
  return DNSBuffers(field, (droplets = droplet_traversal, ice = ice_traversal, tracers = tracer_traversal),
                    (droplets = accumulator(state.droplets), ice = accumulator(state.ice)))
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
  deposit!(cache, state, generator, t; droplet_traversal = buffers.traversals.droplets,
           ice_traversal = buffers.traversals.ice, tracer_traversal = buffers.traversals.tracers)
  return cache
end

end # module Propagator
