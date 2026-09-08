"""
    Propagator

The interchangeable time-stepping schemes. A Langevin scheme advances a particle ensemble in place
through [`step!`](@ref); the parcel scheme returns a new state through [`propose`](@ref), the
parcel's two-number state being immutable.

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
- [`IntegratorBuffers`](@ref), [`allocate_buffers`](@ref) — the preallocated workspace a step writes
  into.
- [`step!`](@ref), [`propose`](@ref) — advance the state one timestep; [`order`](@ref) — the order a
  scheme declares for its step control.
- [`crosses`](@ref), [`land_on_crossing`](@ref) — did a parcel step carry a phase through complete
  evaporation, and the step length that lands exactly on it.
- [`StepController`](@ref), [`error_norm`](@ref), [`initial_step`](@ref) — the embedded-error step
  control of the parcel: the tolerance-weighted error norm, the PI controller, and the first step.
- [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) — store the observables at the new state,
  which a step leaves for you to do.
"""
module Propagator

using Random: randn!, AbstractRNG, default_rng

using ..State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState
using ..Generator: ParcelGenerator, LangevinGenerator, stage_growth_rates, rhs!, fluctuation_transition
using ..Cache: StochasticModelCache, ParcelCache, growth_rates, growth_jacobian, fluctuation_drift, conditional_rates,
               tracer_variance, take_closure!, take_drift!, advance_epoch!

export AbstractIntegrator, ExponentialHeun, ExponentialEuler, RosenbrockW34,
       IntegratorBuffers, allocate_buffers, step!, propose, order, crosses, land_on_crossing,
       StepController, error_norm, initial_step


"""
    AbstractIntegrator

Supertype of the time-stepping schemes. A Langevin scheme implements
[`step!`](@ref)`(scheme, state, generator, buffers, cache, t, dt; rng)`, advancing the ensemble
`state` by one timestep in place; a parcel scheme implements
[`propose`](@ref)`(scheme, state, generator, buffers, cache, t, dt)`, returning the advanced state
and its error estimate. Every scheme implements [`allocate_buffers`](@ref)`(scheme, state)`,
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
at ``t + \\Delta t``, and one Gaussian increment ``\\eta = c\\, \\xi``,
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
a particle sees within the step — which is what the corrector is second order in. The parcel-mean
supersaturations are reconstructed at each stage's own state and time; the scheme itself never
handles them.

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
writes into no arrays at all, so its workspace is empty and [`propose`](@ref) never reads it. Asking
for the workspace of a scheme that has no method here is an error.
"""
function allocate_buffers end

_similar_samples(x::PhaseSamples) = PhaseSamples(similar(x.r), similar(x.fluct_s_w))
_similar_tracers(::Nothing) = nothing
_similar_tracers(x::TracerSamples) = TracerSamples(similar(x.fluct_s_w))

allocate_buffers(::ExponentialHeun, state::StochasticModelState) =
  IntegratorBuffers(StochasticModelState(_similar_samples(state.droplets), _similar_samples(state.ice),
                                  _similar_tracers(state.tracers)),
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

# The fluctuations' transition over this step, from the generator: its decay factor and noise scale
# (the exact Ornstein–Uhlenbeck transition), at the deposited tracer variance when the run carries
# tracers. A branch on the state's shape, never on the generator's type.
_transition(generator, x::StochasticModelState, cache, Δt) =
  fluctuation_transition(generator, x.tracers === nothing ? nothing : tracer_variance(cache), Δt)


"""
    step!(scheme, state, generator, buffers, cache, t, dt; rng = Random.default_rng())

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
- `rng` — the random stream the Gaussian increments are drawn from.

The first stage reads the observables `cache` holds at the start of the step — the mean
supersaturations, the growth rates, the sink, the tracer variance — and recomputes none of them;
later stages are evaluated afresh from `generator`. Once the step completes, the values in `cache`
describe the state at `t`, not the one just produced, and reading them throws until you recompute
them with [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!): a loop you write yourself is
`step!` then `deposit!`.

Returns `state`.
"""
function step! end

function step!(::ExponentialHeun, state::StochasticModelState, generator::LangevinGenerator,
               buffers::IntegratorBuffers, cache::StochasticModelCache, t, dt; rng::AbstractRNG = default_rng())
  buffers.predictor === nothing && throw(ArgumentError("these `IntegratorBuffers` carry no predictor: they were not built for `ExponentialHeun` (use `allocate_buffers(ExponentialHeun(), state)`)"))
  x, x★ = state, buffers.predictor
  T = eltype(x.droplets.r)
  Δt = T(dt); half = Δt / 2
  nonstationary = x.tracers !== nothing
  α, c = _transition(generator, x, cache, Δt)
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
  d★ = StochasticModelState(PhaseSamples(R.droplets, nonstationary ? G★.droplets : nothing),
                     PhaseSamples(R.ice,      nonstationary ? G★.ice      : nothing),
                     nonstationary ? TracerSamples(G★.tracers) : nothing)
  rhs!(d★, generator, x★, t + Δt)
  # The trapezoid: r² by the mean of the two growth rates, s by the mean of the two sinks.
  x.droplets.r .= _advance_radius.(x.droplets.r, half .* (F.droplets .+ R.droplets))
  x.ice.r      .= _advance_radius.(x.ice.r,      half .* (F.ice      .+ R.ice))
  if nonstationary
    x.droplets.fluct_s_w .+= half .* G★.droplets
    x.ice.fluct_s_w      .+= half .* G★.ice
    x.tracers.fluct_s_w  .+= half .* G★.tracers
  end

  advance_epoch!(cache)                       # the step advanced the state — the cache goes stale
  return state
end

function step!(::ExponentialEuler, state::StochasticModelState, generator::LangevinGenerator,
               buffers::IntegratorBuffers, cache::StochasticModelCache, t, dt; rng::AbstractRNG = default_rng())
  buffers.noise === nothing && throw(ArgumentError("these `IntegratorBuffers` carry no arrays for the Gaussian increments: they were not built for `ExponentialEuler` (use `allocate_buffers(ExponentialEuler(), state)`)"))
  x, ξ = state, buffers.noise
  T = eltype(x.droplets.r)
  Δt = T(dt)
  α, c = _transition(generator, x, cache, Δt)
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
Jacobian and ``\\partial_t \\boldsymbol{f}`` its explicit time derivative at the start of the step
(both from [`growth_jacobian`](@ref GBGCloudPhysics.Cache.growth_jacobian), stored in the cache
there), each stage ``i = 1, \\dots, 4`` solves the ``2\\times2`` system

```math
\\Bigl(\\frac{\\boldsymbol{I}}{\\gamma\\Delta t} - \\boldsymbol{J}\\Bigr) \\boldsymbol{k}_i
  = \\boldsymbol{f}\\Bigl(t_n + c_i \\Delta t,\\; \\boldsymbol{u}_n + \\sum_{j<i} a_{ij} \\boldsymbol{k}_j\\Bigr)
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

allocate_buffers(::RosenbrockW34, ::ParcelState) = IntegratorBuffers(nothing, nothing, nothing)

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

# The growth d(r²)/dt at a stage state given as squared radii (y_w, y_i) at time t, for the step
# that started at x. A stage may propose a negative y — a droplet the stage would evaporate past
# nothing — which is read as a radius of zero for the reconstruction, while the growth keeps the
# law through it (`stage_growth_rates`): the linear continuation of r²(t) that lets the crossing be
# located as an event with no kink in the step. A controller that saw a kink here would reject and
# shorten its way to zero geometrically instead of landing on it — measured as 42 steps below 10 nm.
function _stage_growth(generator::ParcelGenerator, y_w, y_i, t, x::ParcelState)
  u = ParcelState(y_w > 0 ? sqrt(y_w) : zero(y_w), y_i > 0 ? sqrt(y_i) : zero(y_i))
  return stage_growth_rates(generator, u, x, t)
end

# The stages are written out (no loop over a stage register): the step is two scalars per stage,
# and a loop that rebinds a tuple of stages inside generator expressions would box it and cost
# an allocation per stage — measured as a 12× slowdown of the parcel run before this was unrolled.
"""
    propose(scheme, state, generator, buffers, cache, t, dt)
        -> (state, error, squared_radii)

Advance the parcel `state` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) from time
`t` by one timestep `dt` [s] under the concrete `scheme` (see [`RosenbrockW34`](@ref)), and return
`(state, error, squared_radii)`: the advanced state; the scheme's embedded error estimate — a tuple
of the two components, in the state's own units of metres, for [`error_norm`](@ref) to weigh; and
the named tuple `(; droplets, ice)` of the scheme's working variable ``r^2`` at the end of the step
**before** landing, negative where the step carried a phase past complete evaporation — the sign
[`crosses`](@ref) and [`land_on_crossing`](@ref) locate the event by.

The arguments are:
- `scheme` — the scheme to step with, [`RosenbrockW34`](@ref).
- `state` — the [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) at ``t``.
- `generator` — the [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator): the
  equations of motion and their conditions.
- `buffers` — the scheme's [`IntegratorBuffers`](@ref).
- `cache` — the run's [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache), current at ``t``.
- `t`, `dt` — the current time and the trial step [s].

The first stage reads the growth rates and the Jacobian `cache` holds at ``t``; the later stages
reconstruct the mean supersaturations at their own state and time and evaluate the growth law there.

The parcel state is immutable, so this is a pure step: nothing is mutated, and you adopt the
returned state. On acceptance, store the observables at that state yourself with
[`deposit!`](@ref GBGCloudPhysics.Generator.deposit!); a rejected step leaves `cache` current at
``t_n``, which is where the next trial needs it.
"""
function propose(::RosenbrockW34, x::ParcelState{T}, generator::ParcelGenerator, ::IntegratorBuffers,
              cache::ParcelCache, t, dt) where {T}
  Δt = T(dt)
  # The scheme's working variable is r², in which the growth law is linear and non-stiff; the state
  # is the radius, so the step squares on entry and takes the root on exit. The deposited rate is
  # d(r²)/dt, the law itself.
  y_w, y_i = x.r_w * x.r_w, x.r_i * x.r_i
  f1 = growth_rates(cache)
  J = growth_jacobian(cache)
  tableau = _tableau(T)
  invγΔt = inv(tableau.γ * Δt)
  m11, m12, m21, m22 = invγΔt - J.ww, -J.wi, -J.iw, invγΔt - J.ii
  det = m11 * m22 - m12 * m21
  A, C, c, d = tableau.A, tableau.C, tableau.c, tableau.d
  dT_w, dT_i = Δt * J.dt_w, Δt * J.dt_i
  # stage 1 — at the deposited start-of-step growth
  k1_w, k1_i = _solve2(m11, m12, m21, m22, det, f1.droplets + d[1] * dT_w, f1.ice + d[1] * dT_i)
  # stage 2
  f2 = _stage_growth(generator, y_w + A[2][1] * k1_w, y_i + A[2][1] * k1_i, t + c[2] * Δt, x)
  k2_w, k2_i = _solve2(m11, m12, m21, m22, det,
                       f2.droplets + d[2] * dT_w + C[2][1] / Δt * k1_w,
                       f2.ice      + d[2] * dT_i + C[2][1] / Δt * k1_i)
  # stage 3 — sits at the step's start (c₃ = 0, a₃ⱼ = 0): the deposited growth again
  k3_w, k3_i = _solve2(m11, m12, m21, m22, det,
                       f1.droplets + d[3] * dT_w + (C[3][1] * k1_w + C[3][2] * k2_w) / Δt,
                       f1.ice      + d[3] * dT_i + (C[3][1] * k1_i + C[3][2] * k2_i) / Δt)
  # stage 4
  f4 = _stage_growth(generator, y_w + A[4][1] * k1_w + A[4][2] * k2_w + A[4][3] * k3_w,
                                y_i + A[4][1] * k1_i + A[4][2] * k2_i + A[4][3] * k3_i, t + c[4] * Δt, x)
  k4_w, k4_i = _solve2(m11, m12, m21, m22, det,
                       f4.droplets + d[4] * dT_w + (C[4][1] * k1_w + C[4][2] * k2_w + C[4][3] * k3_w) / Δt,
                       f4.ice      + d[4] * dT_i + (C[4][1] * k1_i + C[4][2] * k2_i + C[4][3] * k3_i) / Δt)
  b, b̃ = tableau.b, tableau.b̃
  u_w = y_w + b[1] * k1_w + b[2] * k2_w + b[3] * k3_w + b[4] * k4_w
  u_i = y_i + b[1] * k1_i + b[2] * k2_i + b[3] * k3_i + b[4] * k4_i
  e_w = b̃[1] * k1_w + b̃[2] * k2_w                            # b̃₃ = b̃₄ = 0
  e_i = b̃[1] * k1_i + b̃[2] * k2_i
  # Out of the working variable: the state's radii, landing on zero rather than past it, and the
  # embedded error carried back with them at the start-of-step radius, e_r = e_{r²} / (2 r), so the
  # controller weighs it in the units the tolerances are stated in. A phase already at zero has no
  # error to carry: its rate is identically zero.
  return (ParcelState(u_w > 0 ? sqrt(u_w) : zero(u_w), u_i > 0 ? sqrt(u_i) : zero(u_i)),
          (x.r_w > 0 ? e_w / (2 * x.r_w) : zero(e_w), x.r_i > 0 ? e_i / (2 * x.r_i) : zero(e_i)),
          (droplets = u_w, ice = u_i))
end


#####################################################
#        Event location: complete evaporation       #
#####################################################

"""
    crosses(start, squared_radii)

Did a parcel step from `start` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) carry a
phase through complete evaporation? `squared_radii` is the working-variable tuple [`propose`](@ref)
returns; a phase crosses when it was present at the start (``r > 0``) and its ``r^2`` came out at or
below zero. A phase already at zero never re-crosses.
"""
crosses(start::ParcelState, squared_radii) =
  (start.r_w > 0 && squared_radii.droplets ≤ 0) || (start.r_i > 0 && squared_radii.ice ≤ 0)

"""
    land_on_crossing(scheme, state, generator, buffers, cache, t, dt,
                     proposal, squared_radii)

Locate the complete evaporation a step of length `dt` from `state` at time `t` crossed (`proposal`
and `squared_radii` being what [`propose`](@ref) returned for it), and return `(taken, landed)`: the
step length at which the first phase to vanish reaches ``r^2 = 0`` and the state of that step —
the phase exactly at zero, the run then continuing with it there. Every trial is one
[`propose`](@ref) of the scheme from the same start, so the values `cache` holds there stay valid
throughout.

The arguments are:
- `scheme`, `state`, `generator`, `buffers`, `cache`, `t` — as for [`propose`](@ref).
- `dt` — the step [s] that crossed.
- `proposal`, `squared_radii` — what [`propose`](@ref) returned for it: the landed state and the raw ``r^2``.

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
function land_on_crossing(scheme, x::ParcelState, generator, buffers, cache, t, dt, proposal::ParcelState, squared_radii)
  y0 = (droplets = x.r_w * x.r_w, ice = x.r_i * x.r_i)
  chord(a, b) = dt * a / (a - b)                       # where the line from (0, a) to (dt, b) reaches zero
  τ_w = x.r_w > 0 && squared_radii.droplets ≤ 0 ? chord(y0.droplets, squared_radii.droplets) : typeof(dt)(Inf)
  τ_i = x.r_i > 0 && squared_radii.ice      ≤ 0 ? chord(y0.ice,      squared_radii.ice)      : typeof(dt)(Inf)
  droplets = τ_w ≤ τ_i                                 # the phase that vanishes first
  pick(y) = droplets ? y.droplets : y.ice
  lo, f_lo = zero(dt), pick(y0)                        # r² > 0 at τ = 0
  hi, f_hi, landed = dt, pick(squared_radii), proposal # r² ≤ 0 at τ = dt
  side = 0
  for _ in 1:64
    hi - lo ≤ 1e-12 * dt && break
    τ = (f_hi * lo - f_lo * hi) / (f_hi - f_lo)         # the chord's zero (regula falsi)
    s, _, y = propose(scheme, x, generator, buffers, cache, t, τ)
    f = pick(y)
    if f ≤ 0
      hi, f_hi, landed = τ, f, s
      side == -1 && (f_lo /= 2); side = -1               # Illinois: the same side twice halves the other
      f == 0 && break
    else
      lo, f_lo = τ, f
      side == 1 && (f_hi /= 2); side = 1
    end
  end
  return hi, landed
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

The tolerance-weighted norm of a scheme's embedded `error` estimate (the tuple [`propose`](@ref)
returns) between the parcel states `state` and `state_new`,

```math
\\mathrm{err} = \\sqrt{\\frac{1}{2} \\sum_{\\phi} \\Bigl(\\frac{e_\\phi}{\\texttt{abstol} + \\max(\\lvert u_\\phi\\rvert, \\lvert u_\\phi^{\\mathrm{new}}\\rvert)\\, \\texttt{reltol}}\\Bigr)^2},
```

the Hairer–Nørsett–Wanner norm over the two radii [m]: a step is accepted when it is at most 1.

The arguments are:
- `error` — the embedded error estimate [`propose`](@ref) returned, in metres.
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
    initial_step(generator, state, cache, t; abstol, reltol, order = 3, dt_max = Inf)

The first step of a parcel run, by the estimate of Hairer, Nørsett & Wanner (1993, *Solving Ordinary
Differential Equations I*, §II.4): a trial step ``\\Delta t_0 = 0.01\\, d_0 / d_1`` from the
tolerance-weighted norms ``d_0`` of the state and ``d_1`` of its growth rate, an explicit Euler probe
to estimate the second derivative ``d_2``, and ``\\Delta t = \\min\\bigl(100\\,\\Delta t_0,\\ (0.01/\\max(d_1, d_2))^{1/(p+1)},\\ \\texttt{dt\\_max}\\bigr)``
for a scheme of order ``p``. The growth rate at `state` is taken from `cache` (a
[`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache)), which holds it already; the probe
evaluates the growth law once more.

The arguments are:
- `generator`, `state`, `cache` — the parcel's generator, its state, and the cache current at `t`.
- `t` — the time [s] the run starts from.
- `abstol`, `reltol` — the tolerances of the step control.
- `order` — the scheme's order, [`order`](@ref).
- `dt_max` — a cap on the estimate [s]."""
function initial_step(generator::ParcelGenerator, x::ParcelState{T}, cache::ParcelCache, t;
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
  u1 = ParcelState(root(x.r_w^2 + dt0 * g0.droplets), root(x.r_i^2 + dt0 * g0.ice))
  g1 = growth_rates(generator, u1, t + dt0)
  f1 = (droplets = radial(g1.droplets, u1.r_w), ice = radial(g1.ice, u1.r_i))
  d2 = rms((f1.droplets - f0.droplets) / sk_w, (f1.ice - f0.ice) / sk_i) / dt0
  dt1 = max(d1, d2) ≤ 1e-15 ? max(small, dt0 * T(1 // 10^3)) : T((1 // 100 / max(d1, d2))^(1 / (order + 1)))
  return min(100 * dt0, dt1, T(dt_max))
end

end # module Propagator
