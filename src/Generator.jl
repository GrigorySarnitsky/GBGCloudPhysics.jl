"""
The generator — the right-hand side a rung's time-stepping advances, reified as one value: a
[`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem) compiled for one rung into its
`conditions` (the thermodynamic coefficients, the conserved supersaturation invariant, the
concentrations, the growth laws and Damköhler knobs read off the process edges, the turbulence
parameters) behind a small verb protocol a scheme consumes:

- [`growth_rates`](@ref) / [`growth_rhs!`](@ref) — the per-particle growth of the radii at a
  stage state, the shared constitutive law of `Processes` applied to the supersaturation each
  particle sees;
- [`growth_jacobian`](@ref) — on the parcel rung, the Jacobian and the explicit time derivative of
  that growth, which a linearly-implicit scheme consumes;
- [`relaxation_rate`](@ref) — the linear relaxation of the supersaturation fluctuations, the
  exactly integrable part of their dynamics;
- [`estimate_closure`](@ref), [`fluctuation_sink!`](@ref), [`conditional_sink`](@ref) — on the
  nonstationary rung, the conditional condensation-rate closure estimated from the ensemble at a
  stage state, and the sink it puts on every particle's fluctuation;
- [`noise_amplitude`](@ref) — the diffusion coefficient of the fluctuation channel.

A scheme does only stage arithmetic over these verbs and never assembles the physics itself; the
verbs read the state through the `State` records and the mean supersaturations through
`Observables`. See `docs/ARCHITECTURE.md` §9.
"""
module Generator

using Statistics: mean, var
using GBGStreamingStatistics: Histogram1D, Histogram2D, observe!, observe_pairs!, density, conditional_mean, bandwidth

using ..Thermodynamics: thermodynamic_parameters
using ..Processes: DiffusionalGrowth, growth_rate
using ..Systems: CloudSystem, process_onto
using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState

export ParcelGenerator, LangevinGenerator,
       StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, squared_growth_rates, growth_rhs!, growth_rhs_radius!, growth_jacobian, relaxation_rate, noise_amplitude,
       estimate_closure, fluctuation_sink!, conditional_sink


#####################################################
#         Compiling a CloudSystem: conditions       #
#####################################################

# The rung-independent part of the compiled conditions: the thermodynamic coefficients at the
# reference state, the supersaturation-sink Damköhler knobs folded into A_2, the concentrations,
# the growth laws and rate knobs read off the condensation / deposition edges of the phase graph,
# the updraft forcing, and the radius cutoff. The conserved invariant s_w_inv is added by each
# generator, since it depends on the rung's initial condition (the spec radius for the parcel, the
# sampled ensemble for the Langevin rungs).
function compile_conditions(system::CloudSystem)
  ref = system.reference_state
  p = thermodynamic_parameters(ref.p_0, ref.T_0, ref.s_w_0)
  air  = system.phases.air
  cond = process_onto(system, :droplets)   # the condensation edge (vapor → droplets)
  dep  = process_onto(system, :ice)        # the deposition edge   (vapor → ice)
  p = merge(p, (A_2_w = cond.sink_scale * p.A_2_w, A_2_i = dep.sink_scale * p.A_2_i))  # supersaturation-sink Damköhler knob
  return merge(p, (u_vert = air.u_vert, n_w = system.phases.droplets.n, n_i = system.phases.ice.n,
    r_min = system.r_min,
    droplet_growth = cond.law, ice_growth = dep.law,
    rate_scale_w = cond.rate_scale, rate_scale_i = dep.rate_scale))
end

# The conserved supersaturation invariant s_w_inv = s_w(0) + Σ_phase A_2 (4/3)π (ρ/ρ_0) n ⟨r³⟩(0):
# the fixed combination of the mean supersaturation and the condensed water and ice that the
# supersaturation equation conserves (docs/ARCHITECTURE.md §9). ⟨r³⟩ is the spec radius cubed for
# the parcel and the ensemble mean for a sampled population.
supersaturation_invariant(p, s_w_0, r_w_cubed, r_i_cubed) = s_w_0 +
  p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * r_w_cubed +
  p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * r_i_cubed


#####################################################
#                 The parcel generator              #
#####################################################

"""
    ParcelGenerator(system)

The parcel rung's generator: `system` (a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem))
compiled under the well-mixed, monodisperse closures. Its `conditions` hold the compiled parameter
set, including the conserved invariant ``s_{\\text{w},\\text{inv}}`` evaluated at the phases'
initial radii, which the parcel solution exposes as its `parameters`.
"""
struct ParcelGenerator{P}
  conditions :: P
end

function ParcelGenerator(system::CloudSystem)
  p = compile_conditions(system)
  r_w = system.phases.droplets.r
  r_i = system.phases.ice.r
  s_w_inv = supersaturation_invariant(p, system.phases.air.s_w, r_w^3, r_i^3)
  return ParcelGenerator(merge(p, (s_w_inv = s_w_inv, r_w_initial = r_w, r_i_initial = r_i)))
end

# The one growth kernel of every rung, in the variable diffusional growth is linear in: the
# constitutive law *is* ∂ₜ r² = rate_scale · growth_rate(law, A_3, s, r), where the total
# supersaturation `s` already includes the local fluctuation. For the bare law this is 2 A_3 s —
# independent of r, so r² is exactly linear in t at frozen s and the growth carries no stiffness at
# all; the 1/r² blow-up of the retired log-radius formulation was an artefact of that coordinate
# (docs/ARCHITECTURE.md decision 22). Growth stops at or below the cutoff radius.
∂ₜr²(law, rate_scale, A_3, s, r, r_min) = r > r_min ? rate_scale * growth_rate(law, A_3, s, r) : zero(r)

# The derivative of the state itself, ∂ₜ r = (∂ₜ r²)/(2 r) — what the cache deposits and a solution
# interpolates with. Guarded independently of ∂ₜr² so a frozen particle never divides.
∂ₜr(law, rate_scale, A_3, s, r, r_min) = r > r_min ? rate_scale * growth_rate(law, A_3, s, r) / (2 * r) : zero(r)

"""
    growth_rates(generator, state, s_w, s_i)

The parcel-mean growth ``\\mathrm{d}r / \\mathrm{d}t = (\\mathrm{d} r^2/\\mathrm{d}t) / (2 r)`` [m/s]
of the droplet and ice radii held in `state` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)),
at the parcel-mean supersaturations `s_w` and `s_i` over water and ice, for the
[`ParcelGenerator`](@ref) `generator`. Each phase's rate is its edge's `rate_scale` times the
constitutive [`growth_rate`](@ref GBGCloudPhysics.Processes.growth_rate) of its law, and is forced to
zero once the radius has reached the cutoff ``r_\\text{min}`` (the phase is then evaporated or
sublimated). Returns the named tuple `(; droplets, ice)` of the two rates.

This is the derivative of the state, which the cache deposits and the solution interpolates with; a
scheme working in ``r^2`` reads [`squared_growth_rates`](@ref) instead.
"""
function growth_rates(generator::ParcelGenerator, state::ParcelState, s_w, s_i)
  p = generator.conditions
  return (droplets = ∂ₜr(p.droplet_growth, p.rate_scale_w, p.A_3_w, s_w, state.r_w, p.r_min),
          ice      = ∂ₜr(p.ice_growth,     p.rate_scale_i, p.A_3_i, s_i, state.r_i, p.r_min))
end

"""
    squared_growth_rates(generator, state, s_w, s_i)

The parcel-mean growth ``\\mathrm{d}r^2 / \\mathrm{d}t`` [m²/s] of the two phases at `state` and the
parcel-mean supersaturations `s_w`, `s_i` — [`growth_rates`](@ref) in the variable the parcel scheme
integrates in, where each phase's rate is its edge's `rate_scale` times the constitutive
[`growth_rate`](@ref GBGCloudPhysics.Processes.growth_rate) itself, with no division. Returns the
named tuple `(; droplets, ice)`.
"""
function squared_growth_rates(generator::ParcelGenerator, state::ParcelState, s_w, s_i)
  p = generator.conditions
  return (droplets = ∂ₜr²(p.droplet_growth, p.rate_scale_w, p.A_3_w, s_w, state.r_w, p.r_min),
          ice      = ∂ₜr²(p.ice_growth,     p.rate_scale_i, p.A_3_i, s_i, state.r_i, p.r_min))
end

# The growth law is linear in the supersaturation — g = 2 A_3 a_3(r) (s − s_K(r)) — so its
# s-derivative is exactly the difference of two evaluations one unit apart, whatever the corrections.
∂ₛgrowth_rate(law, A_3, s, r) = growth_rate(law, A_3, s + one(s), r) - growth_rate(law, A_3, s, r)

# The r-derivative at fixed s: identically zero for the bare law (no r-dependence at all), and a
# central difference for a law carrying corrections — a W-method keeps its order with an inexact
# Jacobian, so the approximation costs stability margin at most, never accuracy.
∂ᵣgrowth_rate(::DiffusionalGrowth{Nothing, Nothing}, A_3, s, r) = zero(r)
function ∂ᵣgrowth_rate(law::DiffusionalGrowth, A_3, s, r)
  h = sqrt(eps(one(r))) * r
  return (growth_rate(law, A_3, s, r + h) - growth_rate(law, A_3, s, r - h)) / (2h)
end

# One phase's growth f = ∂ₜr² = k g(s, r) (k the edge's rate_scale) differentiated at a state above
# the cutoff: ∂f/∂s and ∂f/∂r² at fixed s, the latter through ∂r/∂r² = 1/(2r). Below the cutoff
# f ≡ 0 and so are both. For the bare law ∂f/∂r² vanishes identically — the growth contributes
# nothing to the Jacobian, which is then the phase relaxation alone.
function _growth_partials(law, k, A_3, s, r, r_min)
  r > r_min || return (zero(r), zero(r))
  ∂s  = k * ∂ₛgrowth_rate(law, A_3, s, r)
  ∂r² = k * ∂ᵣgrowth_rate(law, A_3, s, r) / (2 * r)
  return ∂s, ∂r²
end

"""
    growth_jacobian(generator, state, s_w, s_i)

The Jacobian of the parcel's growth ([`squared_growth_rates`](@ref)) with respect to the scheme's
working variable ``(r_\\text{w}^2, r_\\text{i}^2)``, and its explicit time derivative, at `state` (a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) and the parcel-mean supersaturations `s_w`,
`s_i`, for the [`ParcelGenerator`](@ref) `generator` — what a linearly-implicit scheme consumes.
Returns the named tuple `(; ww, wi, iw, ii, dt_w, dt_i)`: the four entries
``\\partial f_\\phi / \\partial r_\\psi^2`` and the two ``\\partial f_\\phi / \\partial t``.

The coupling runs through the reconstructed supersaturation: with
``f_\\phi = k_\\phi\\, g_\\phi(s_\\phi, r_\\phi)`` and ``\\langle s_\\text{w} \\rangle`` a function of
both cubed radii and of ``t`` (the updraft forcing),

```math
\\frac{\\partial f_\\phi}{\\partial r_\\psi^2}
  = \\frac{\\partial f_\\phi}{\\partial s_\\phi} \\frac{\\partial s_\\phi}{\\partial r_\\psi^2}
  + \\delta_{\\phi\\psi} \\frac{\\partial f_\\phi}{\\partial r_\\phi^2}\\Big|_{s},
\\qquad
\\frac{\\partial s_\\text{w}}{\\partial r_\\psi^2} = -2\\pi A_{2,\\psi} \\tfrac{\\rho_\\psi}{\\rho_0} n_\\psi r_\\psi,
\\qquad
\\frac{\\partial s_\\text{i}}{\\partial x} = A_4 \\frac{\\partial s_\\text{w}}{\\partial x},
```

the ``s``-derivative of the law being exact (the law is linear in ``s``) and its ``r``-derivative
at fixed ``s`` exactly zero for the bare law and a central difference under corrections. A phase at
or below the cutoff has a zero row.

In this variable the bare law's diagonal entry is exactly minus the phase relaxation rate,
``\\partial f_\\text{w} / \\partial r_\\text{w}^2 = -4\\pi (\\rho_\\text{w}/\\rho_0) A_{2,\\text{w}} A_{3,\\text{w}} n_\\text{w} r_\\text{w} = -1/\\tau_\\text{phase}``,
of order ``10^{-2}\\,\\text{s}^{-1}`` and *decreasing* as a droplet shrinks — the growth carries no
stiffness of its own. The evaporation stiffness the retired log-radius formulation had to be
implicit about was an artefact of that coordinate (`docs/ARCHITECTURE.md` decision 22); the
linearly-implicit treatment is kept for the genuine stiffness the Kelvin term brings near
activation.
"""
function growth_jacobian(generator::ParcelGenerator, state::ParcelState, s_w, s_i)
  p = generator.conditions
  ∂s_w, ∂r²_w = _growth_partials(p.droplet_growth, p.rate_scale_w, p.A_3_w, s_w, state.r_w, p.r_min)
  ∂s_i, ∂r²_i = _growth_partials(p.ice_growth,     p.rate_scale_i, p.A_3_i, s_i, state.r_i, p.r_min)
  σ_w = -2 * π * p.A_2_w * p.ρ_w / p.ρ_0 * p.n_w * state.r_w      # ∂⟨s_w⟩/∂r_w²
  σ_i = -2 * π * p.A_2_i * p.ρ_i / p.ρ_0 * p.n_i * state.r_i      # ∂⟨s_w⟩/∂r_i²
  forcing = p.A_1 * p.g * p.u_vert                                 # ∂⟨s_w⟩/∂t
  return (ww = ∂s_w * σ_w + ∂r²_w,         wi = ∂s_w * σ_i,
          iw = ∂s_i * p.A_4 * σ_w,         ii = ∂s_i * p.A_4 * σ_i + ∂r²_i,
          dt_w = ∂s_w * forcing,           dt_i = ∂s_i * p.A_4 * forcing)
end


#####################################################
#     The Langevin generator and its closures       #
#####################################################

"""
    StationaryFluctuations()

The closure of the stationary Langevin rung: the supersaturation fluctuations are a stationary
Ornstein–Uhlenbeck process unaffected by the phase changes — constant variance ``\\sigma_{s_\\text{w}}^2``,
relaxation ``-s_\\text{w}'/\\tau_{s_\\text{w}}``, no conditional condensation-rate sink.
"""
struct StationaryFluctuations end

"""
    ConditionalRatesKDE(; bins = 256, query_points = 64)

The full closure of the nonstationary Langevin rung: the conditional condensation and deposition
rates ``\\langle C_\\phi' \\mid s_\\text{w}' \\rangle`` are estimated from the particle ensemble by
kernel smoothing of the size-versus-fluctuation statistics (the formulas are given with
[`NonstationaryLangevin`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevin)), through
GBGStreamingStatistics' binned summaries: at every stage state the fluctuations of the tracers, the
droplets and the ice are folded into one `Histogram1D` each over a common box (the data's range,
`bins` bins) and the (fluctuation, radius) pairs of the two condensed phases into one `Histogram2D`
each; the marginal densities and the conditional mean radii are then read out post hoc at the
normal-reference bandwidth of each summary (local-linear in the fluctuation), on a grid of
`query_points` points spanning the box, and the rates are tabulated there for linear
interpolation to the particles. The estimate at a
stage state is a [`KDEConditionalRates`](@ref), which carries the summaries — so any further
readout, a standard error included, is one GBGStreamingStatistics call away.

# Arguments
- `bins = 256` — the bins of each fluctuation summary; the bin width is about a fifth of the
  normal-reference bandwidth at ``10^4`` particles, which keeps the summary approximately
  sufficient.
- `query_points = 64` — the grid the rates are tabulated on; the interpolation to a particle is
  then ``O(1)`` per particle, and the readouts cost ``\\texttt{query\\_points} \\times \\texttt{bins}``
  kernel evaluations per stage, independent of the ensemble size.

!!! note "The readouts, not the ensemble, set the cost"
    A GBGStreamingStatistics readout costs one pass over the bins *and an allocation* per query
    point, so a stage's five readouts on the defaults take about 9 ms and 18 MiB whatever the
    ensemble size (a step of the nonstationary rung about 22 ms at ``10^3`` particles) — more than the per-particle work below ``10^4`` particles. Raising `bins` or
    `query_points` scales that linearly; a vectorized, preallocated fit in the statistics package
    would remove it.
"""
struct ConditionalRatesKDE
  bins         :: Int
  query_points :: Int
end
ConditionalRatesKDE(; bins::Integer = 256, query_points::Integer = 64) =
  (bins ≥ 16 && query_points ≥ 8) ? ConditionalRatesKDE(Int(bins), Int(query_points)) :
  throw(ArgumentError("`bins` must be at least 16 and `query_points` at least 8, got $bins and $query_points"))

"""
    ConditionalRatesLinear()

The linear (Gaussian) closure of the nonstationary Langevin rung: the conditional rates are
replaced by their regression slopes ``\\langle C_\\phi' s_\\text{w}' \\rangle / \\langle s_\\text{w}'^2 \\rangle``
times the fluctuation — the `fast_condensation_model` of
[`NonstationaryLangevin`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevin); the
estimate at a stage state is a [`LinearConditionalRates`](@ref).
"""
struct ConditionalRatesLinear end

"""
    LangevinGenerator(system, closure, r_w, r_i; turbulence...)

A Langevin rung's generator: `system` (a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem))
compiled for a sampled ensemble whose initial droplet and ice radii are the vectors `r_w`, `r_i`
[m] — they fix the conserved invariant ``s_{\\text{w},\\text{inv}}`` — under the fluctuation
`closure` ([`StationaryFluctuations`](@ref), [`ConditionalRatesKDE`](@ref) or
[`ConditionalRatesLinear`](@ref)). The keyword `turbulence` parameters (``\\sigma_{s_\\text{w}}``,
``\\tau_{s_\\text{w}}`` and, for the nonstationary rung, ``\\tau_{\\varepsilon_{s_\\text{w}}}``) are
merged into the compiled `conditions`, which the Langevin solutions expose as their `parameters`.
"""
struct LangevinGenerator{P, C}
  conditions :: P
  closure    :: C
end

function LangevinGenerator(system::CloudSystem, closure, r_w, r_i; turbulence...)
  p = compile_conditions(system)
  s_w_inv = supersaturation_invariant(p, system.phases.air.s_w, mean(r_w .^ 3), mean(r_i .^ 3))
  return LangevinGenerator(merge(p, (s_w_inv = s_w_inv,), values(turbulence)), closure)
end

"""
    growth_rhs!(dstate, generator, state, s_w, s_i)

Write into the radius slots of `dstate` the per-particle growth ``\\mathrm{d}r^2 / \\mathrm{d}t``
[m²/s] of every droplet and ice particle of `state` (an [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)),
each at the supersaturation it sees — the parcel means `s_w`, `s_i` plus its own fluctuation
(``s_\\text{i}' = A_4 s_\\text{w}'`` for ice) — for the [`LangevinGenerator`](@ref) `generator`.
The shared constitutive law of `Processes` is broadcast over each population, scaled by its edge's
`rate_scale`, and forced to zero at or below the cutoff ``r_\\text{min}``. `dstate` may be `state`
itself: the rates are formed elementwise over the radii they read. Returns `dstate`.

The rate is written in ``r^2``, the variable the Langevin schemes advance the growth in and the one
the law is linear in; the cache deposits ``\\mathrm{d}r/\\mathrm{d}t`` instead (see
[`growth_rhs_radius!`](@ref)), the derivative of the state.
"""
function growth_rhs!(d::EnsembleState, generator::LangevinGenerator, x::EnsembleState, s_w, s_i)
  p = generator.conditions
  d.droplets.r .= ∂ₜr².(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, s_w .+ x.droplets.fluct_s_w,      x.droplets.r, p.r_min)
  d.ice.r      .= ∂ₜr².(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, s_i .+ p.A_4 .* x.ice.fluct_s_w, x.ice.r,      p.r_min)
  return d
end

"""
    growth_rhs_radius!(dstate, generator, state, s_w, s_i)

Write into the radius slots of `dstate` the per-particle growth ``\\mathrm{d}r / \\mathrm{d}t`` [m/s]
— [`growth_rhs!`](@ref) in the state's own variable, ``(\\mathrm{d}r^2/\\mathrm{d}t)/(2r)``. This is
what a closing deposit stores, so that `growth_rates(cache)` reads as the derivative of the state
the run advances. Returns `dstate`.
"""
function growth_rhs_radius!(d::EnsembleState, generator::LangevinGenerator, x::EnsembleState, s_w, s_i)
  p = generator.conditions
  d.droplets.r .= ∂ₜr.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, s_w .+ x.droplets.fluct_s_w,      x.droplets.r, p.r_min)
  d.ice.r      .= ∂ₜr.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, s_i .+ p.A_4 .* x.ice.fluct_s_w, x.ice.r,      p.r_min)
  return d
end

"""
    relaxation_rate(generator)

The linear relaxation rate of the supersaturation fluctuations — the coefficient ``\\lambda`` in
``\\mathrm{d} s_\\text{w}' / \\mathrm{d}t = \\lambda s_\\text{w}' + \\dots`` — for the
[`LangevinGenerator`](@ref) `generator`: ``\\lambda = -1/\\tau_{s_\\text{w}}`` under
[`StationaryFluctuations`](@ref), and ``\\lambda = -(1/\\tau_{s_\\text{w}} + 1/\\tau_{\\varepsilon_{s_\\text{w}}})``
under the nonstationary closures. This is the exactly integrable part of the fluctuation dynamics:
its flow map over a step ``\\Delta t`` is ``\\mathrm{e}^{\\lambda \\Delta t}``.
"""
relaxation_rate(generator::LangevinGenerator{<:Any, StationaryFluctuations}) = -1 / generator.conditions.τ_s_w
relaxation_rate(generator::LangevinGenerator) = -(1 / generator.conditions.τ_s_w + 1 / generator.conditions.τ_ε_s_w)

"""
    noise_amplitude(generator, tracer_variance)

The diffusion coefficient ``b`` of the fluctuation channel, ``\\mathrm{d} s_\\text{w}' = \\dots + b\\, \\mathrm{d}W``,
for the [`LangevinGenerator`](@ref) `generator`: ``b = \\sqrt{2 \\sigma_{s_\\text{w}}^2 / \\tau_{s_\\text{w}}}``
under [`StationaryFluctuations`](@ref), where the constant variance is a parameter and
`tracer_variance` is ignored, and ``b = \\sqrt{2 \\langle s_\\text{w}'^2 \\rangle / \\tau_{s_\\text{w}}}``
under the nonstationary closures, with the variance `tracer_variance` read off the empty tracers
at the start of the step so that it evolves with the ensemble.
"""
noise_amplitude(generator::LangevinGenerator{<:Any, StationaryFluctuations}, tracer_variance) =
  √(2 * generator.conditions.σ_s_w^2 / generator.conditions.τ_s_w)
noise_amplitude(generator::LangevinGenerator, tracer_variance) =
  √(2 * tracer_variance / generator.conditions.τ_s_w)


#####################################################
#        The conditional-rate closure estimates     #
#####################################################

"""
    KDEConditionalRates

The kernel estimate of the conditional condensation and deposition rates at one stage state — what
[`estimate_closure`](@ref) returns under [`ConditionalRatesKDE`](@ref). The rates
``\\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle``, ``\\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle`` are
tabulated on the query `grid` in `C_w`, `C_i`; [`conditional_sink`](@ref) interpolates them linearly
to a particle's fluctuation (zero outside the grid, where the ensemble has no data). The
GBGStreamingStatistics summaries the tabulation was read from are carried too, with the bandwidths,
so a further readout — e.g. `conditional_expectation_with_standard_error(closure.droplets_joint,
identity, s; h = closure.h_w)` for the conditional mean radius with its standard error — is one
call away.

# Fields
- `tracers`, `droplets`, `ice` — the `Histogram1D` summaries of each population's fluctuations,
  over one common box.
- `droplets_joint`, `ice_joint` — the `Histogram2D` summaries of the (fluctuation, radius) pairs.
- `h_tracers`, `h_w`, `h_i` — the normal-reference bandwidths of the three fluctuation summaries.
- `grid` — the query grid; `C_w`, `C_i` — the rates tabulated on it.
- `A_2_w`, `A_2_i` — the supersaturation-sink coefficients that weight the rates in the sink.
"""
struct KDEConditionalRates{H1, H2, T, G}
  tracers        :: H1
  droplets       :: H1
  ice            :: H1
  droplets_joint :: H2
  ice_joint      :: H2
  h_tracers      :: T
  h_w            :: T
  h_i            :: T
  grid           :: G
  C_w            :: Vector{T}
  C_i            :: Vector{T}
  A_2_w          :: T
  A_2_i          :: T
end

"""
    LinearConditionalRates

The linear (Gaussian-closure) estimate of the conditional rates at one stage state — what
[`estimate_closure`](@ref) returns under [`ConditionalRatesLinear`](@ref): the regression slopes
``\\langle C_\\phi' s_\\text{w}' \\rangle / \\langle s_\\text{w}'^2 \\rangle`` of the two phases, so
that ``\\langle C_\\phi' \\mid s_\\text{w}' \\rangle \\approx \\texttt{slope}_\\phi\\, s_\\text{w}'``.

# Fields
- `slope_w`, `slope_i` — the regression slopes of the condensation and deposition rates.
- `A_2_w`, `A_2_i` — the supersaturation-sink coefficients of the two phases.
"""
struct LinearConditionalRates{T}
  slope_w :: T
  slope_i :: T
  A_2_w   :: T
  A_2_i   :: T
end

"""
    estimate_closure(generator, state, s_w, s_i)

Estimate the conditional-rate closure of the [`LangevinGenerator`](@ref) `generator` from the
ensemble `state` (an [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)) at the parcel-mean
supersaturations `s_w`, `s_i`: a [`KDEConditionalRates`](@ref) under
[`ConditionalRatesKDE`](@ref), a [`LinearConditionalRates`](@ref) under
[`ConditionalRatesLinear`](@ref), and `nothing` under [`StationaryFluctuations`](@ref), whose
fluctuations carry no sink. A scheme calls this at every stage state; the closing deposit stores
the estimate at the new instant in the cache.
"""
function estimate_closure end

estimate_closure(::LangevinGenerator{<:Any, StationaryFluctuations}, x::EnsembleState, s_w, s_i) = nothing

function estimate_closure(generator::LangevinGenerator{<:Any, ConditionalRatesKDE}, x::EnsembleState, s_w, s_i)
  p = generator.conditions
  return conditional_condensation_rates(generator.closure, x.droplets.r, x.ice.r, x.droplets.fluct_s_w,
                                        x.ice.fluct_s_w, x.tracers.fluct_s_w, s_w, s_i, p)
end

function estimate_closure(generator::LangevinGenerator{<:Any, ConditionalRatesLinear}, x::EnsembleState, s_w, s_i)
  p = generator.conditions
  slope_w, slope_i = linear_conditional_condensation_rate_factors(x.droplets.r, x.ice.r, x.droplets.fluct_s_w,
                                                                  x.ice.fluct_s_w, x.tracers.fluct_s_w, s_w, s_i, p)
  return LinearConditionalRates(promote(slope_w, slope_i, p.A_2_w, p.A_2_i)...)
end

"""
    conditional_sink(closure, s)

The sink the conditional-rate `closure` (a [`KDEConditionalRates`](@ref) or
[`LinearConditionalRates`](@ref)) puts on the fluctuation of one particle seeing ``s_\\text{w}' = s``:
``A_{2,\\text{w}} \\langle C_\\text{w}' \\mid s \\rangle + A_{2,\\text{i}} \\langle C_\\text{i}' \\mid s \\rangle``.
The fluctuation's drift is minus this, plus its linear relaxation.
"""
conditional_sink(c::KDEConditionalRates, s) = c.A_2_w * _interpolate(c.grid, c.C_w, s) + c.A_2_i * _interpolate(c.grid, c.C_i, s)
conditional_sink(c::LinearConditionalRates, s) = (c.A_2_w * c.slope_w + c.A_2_i * c.slope_i) * s

# Linear interpolation of a table on the uniform query grid; zero outside the grid, where the
# ensemble had no data to estimate from (the current code's f ≤ 1e-2 guard, reached geometrically).
function _interpolate(grid::AbstractRange, table::AbstractVector, s)
  u = (s - first(grid)) / step(grid)
  n = length(grid)
  (u < 0 || u > n - 1) && return zero(eltype(table))
  k = min(floor(Int, u), n - 2)
  θ = u - k
  return (1 - θ) * table[k + 1] + θ * table[k + 2]
end

"""
    fluctuation_sink!(dstate, generator, state, closure)

Write into the fluctuation slots of `dstate` the conditional-rate drift
``-\\texttt{conditional\\_sink}(\\texttt{closure}, s_\\text{w}')`` of every droplet, ice particle and
tracer of `state` (an [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)), for the
[`LangevinGenerator`](@ref) `generator` and the `closure` estimated at that state by
[`estimate_closure`](@ref). The linear relaxation is **not** included — a scheme advances it exactly
through [`relaxation_rate`](@ref). Under [`StationaryFluctuations`](@ref) there is no sink and this
does nothing. Returns `dstate`.
"""
function fluctuation_sink! end

fluctuation_sink!(d::EnsembleState, ::LangevinGenerator{<:Any, StationaryFluctuations}, x::EnsembleState, closure) = d

function fluctuation_sink!(d::EnsembleState, ::LangevinGenerator, x::EnsembleState, closure)
  d.droplets.fluct_s_w .= .-conditional_sink.(Ref(closure), x.droplets.fluct_s_w)
  d.ice.fluct_s_w      .= .-conditional_sink.(Ref(closure), x.ice.fluct_s_w)
  d.tracers.fluct_s_w  .= .-conditional_sink.(Ref(closure), x.tracers.fluct_s_w)
  return d
end


# The radius of every particle of a population, zero at or below the cutoff (an evaporated
# particle contributes no condensation), and the population's two moments the closure needs:
# ⟨r⟩ and ⟨r s⟩ with s the total supersaturation the particle sees — one fused pass, no temporaries.
function _radius_moments(radii, fluct, r_min, mean_s, factor)
  T = eltype(radii)
  sum_r = zero(T); sum_rs = zero(T)
  @inbounds for i in eachindex(radii, fluct)
    r = radii[i] > r_min ? radii[i] : zero(T)
    sum_r += r
    sum_rs += r * (mean_s + factor * fluct[i])
  end
  return sum_r / length(radii), sum_rs / length(radii)
end

# The common box of the three fluctuation populations, padded by 1 % of its width (a degenerate
# box — all fluctuations equal — is widened to a unit interval so the summaries stay well-formed).
function _fluctuation_box(a, b, c)
  lo = min(minimum(a), minimum(b), minimum(c)); hi = max(maximum(a), maximum(b), maximum(c))
  width = hi - lo
  width > 0 || (lo -= one(lo) / 2; hi += one(hi) / 2; width = hi - lo)
  return lo - width / 100, hi + width / 100
end

# Conditional condensation/deposition rates ⟨C' | s_w'⟩ estimated from the ensemble by kernel
# smoothing of GBGStreamingStatistics summaries (the full nSLM closure), tabulated on a query grid.
# For phase φ, ⟨C_φ' | s⟩ = 4π (ρ_φ/ρ_0) A_3,φ n_φ · [ f_φ(s) ⟨r_φ | s⟩ / f(s) · (⟨s_φ⟩ + s_φ) − ⟨r_φ s_φ⟩ ],
# with f the tracers' fluctuation density, f_φ the phase's, ⟨r_φ | s⟩ the conditional mean radius
# of the phase given its fluctuation, and s_φ the fluctuation over the phase's own surface (A_4 s
# for ice). Where the tracers' density is below 1e-2 — the tails — the rate is zero.
function conditional_condensation_rates(closure::ConditionalRatesKDE, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w,
                                        mean_s_w, mean_s_i, p)
  T = promote_type(eltype(fluct_s_w), typeof(mean_s_w))
  nbins, nquery = closure.bins, closure.query_points
  lo, hi = _fluctuation_box(fluct_s_w, fluct_s_w_w, fluct_s_w_i)
  # The three fluctuation summaries over the common box, and the two joint summaries with the radii
  # (the radius axis needs few cells: the conditional mean is exact in the cell power sums).
  tracers  = Histogram1D(lo, hi, nbins); observe!(tracers, fluct_s_w)
  droplets = Histogram1D(lo, hi, nbins); observe!(droplets, fluct_s_w_w)
  ice      = Histogram1D(lo, hi, nbins); observe!(ice, fluct_s_w_i)
  r_w_max = maximum(r -> r > p.r_min ? r : zero(T), r_w)
  r_i_max = maximum(r -> r > p.r_min ? r : zero(T), r_i)
  droplets_joint = Histogram2D(lo, hi, nbins, zero(T), max(r_w_max, eps(T)) * (1 + T(1e-3)), 8)
  ice_joint      = Histogram2D(lo, hi, nbins, zero(T), max(r_i_max, eps(T)) * (1 + T(1e-3)), 8)
  observe_pairs!(droplets_joint, fluct_s_w_w, map(r -> r > p.r_min ? r : zero(T), r_w))
  observe_pairs!(ice_joint,      fluct_s_w_i, map(r -> r > p.r_min ? r : zero(T), r_i))
  h_t = T(bandwidth(tracers)); h_w = T(bandwidth(droplets)); h_i = T(bandwidth(ice))

  var"⟨r_w⟩", var"⟨r_w s_w⟩" = _radius_moments(r_w, fluct_s_w_w, p.r_min, mean_s_w, one(T))
  var"⟨r_i⟩", var"⟨r_i s_i⟩" = _radius_moments(r_i, fluct_s_w_i, p.r_min, mean_s_i, T(p.A_4))
  prefactor_C_w = 4 * π * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w
  prefactor_C_i = 4 * π * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i

  # The post-hoc readouts on the query grid, and the rates tabulated there.
  grid = range(lo, hi, length = nquery)
  f   = density(tracers, grid; h = h_t)
  f_w = density(droplets, grid; h = h_w); m_w = conditional_mean(droplets_joint, grid; h = h_w)
  f_i = density(ice, grid; h = h_i);      m_i = conditional_mean(ice_joint, grid; h = h_i)
  C_w = Vector{T}(undef, nquery); C_i = Vector{T}(undef, nquery)
  @inbounds for k in 1:nquery
    s = grid[k]
    tail = !(f[k] > 1e-2)                                    # the tails, and any undefined readout
    C_w[k] = (tail || iszero(var"⟨r_w⟩") || !isfinite(m_w[k]) || !isfinite(f_w[k])) ? zero(T) :
      T(prefactor_C_w * (m_w[k] * f_w[k] / f[k] * (mean_s_w + s) - var"⟨r_w s_w⟩"))
    C_i[k] = (tail || iszero(var"⟨r_i⟩") || !isfinite(m_i[k]) || !isfinite(f_i[k])) ? zero(T) :
      T(prefactor_C_i * (m_i[k] * f_i[k] / f[k] * (mean_s_i + p.A_4 * s) - var"⟨r_i s_i⟩"))
  end
  return KDEConditionalRates(tracers, droplets, ice, droplets_joint, ice_joint, h_t, h_w, h_i, grid, C_w, C_i,
                             T(p.A_2_w), T(p.A_2_i))
end


# The regression slope ⟨C' s'⟩ / ⟨s'²⟩ of a phase's condensation rate C = pref · r · (⟨s⟩ + factor·s')
# on its fluctuation, with ⟨s'²⟩ the tracers' variance — one fused pass over the phase, no temporaries.
function _condensation_slope(radii, fluct, r_min, mean_s, factor, pref, variance)
  T = eltype(radii)
  sum_C = zero(T); sum_Cs = zero(T); sum_s = zero(T)
  @inbounds for i in eachindex(radii, fluct)
    r = radii[i] > r_min ? radii[i] : zero(T)
    C = pref * r * (mean_s + factor * fluct[i])
    sum_C += C; sum_Cs += C * fluct[i]; sum_s += fluct[i]
  end
  N = length(radii)
  return (sum_Cs / N - sum_C / N * sum_s / N) / variance
end

# Linear (Gaussian-closure) approximation of the conditional rates: the regression slopes
# ⟨C' s_w'⟩ / ⟨s_w'²⟩ used by the fast condensation model.
function linear_conditional_condensation_rate_factors(r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w,  mean_s_w, mean_s_i, p)
  var"⟨s_w'²⟩" = var(fluct_s_w)
  slope_w = _condensation_slope(r_w, fluct_s_w_w, p.r_min, mean_s_w, one(mean_s_w), 4 * π * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w, var"⟨s_w'²⟩")
  slope_i = _condensation_slope(r_i, fluct_s_w_i, p.r_min, mean_s_i, p.A_4,            4 * π * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i, var"⟨s_w'²⟩")
  return slope_w, slope_i
end

end # module Generator
