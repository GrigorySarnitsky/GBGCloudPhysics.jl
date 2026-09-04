"""
The generator — the right-hand side a rung's time-stepping advances, reified as one value: a
[`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem) compiled for one rung into its
`conditions` (the thermodynamic coefficients, the conserved supersaturation invariant, the
concentrations, the growth laws and Damköhler knobs read off the process edges, the turbulence
parameters) behind a small verb protocol a scheme consumes:

- [`growth_rates`](@ref) / [`growth_rhs!`](@ref) — the per-particle growth of the log-radii at a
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
using KernelDensity: kde, InterpKDE, pdf

using ..Thermodynamics: thermodynamic_parameters
using ..Processes: DiffusionalGrowth, growth_rate
using ..Systems: CloudSystem, process_onto
using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState

export ParcelGenerator, LangevinGenerator,
       StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, growth_rhs!, growth_jacobian, relaxation_rate, noise_amplitude,
       estimate_closure, fluctuation_sink!, conditional_sink


#####################################################
#         Compiling a CloudSystem: conditions       #
#####################################################

# The rung-independent part of the compiled conditions: the thermodynamic coefficients at the
# reference state, the supersaturation-sink Damköhler knobs folded into A_2, the concentrations,
# the growth laws and rate knobs read off the condensation / deposition edges of the phase graph,
# the updraft forcing, and the ln-radius cutoff. The conserved invariant s_w_inv is added by each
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
    r_min = system.r_min, ln_r_min = log(system.r_min),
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

"""
    growth_rates(generator, state, s_w, s_i)

The parcel-mean growth ``\\mathrm{d}\\ln r / \\mathrm{d}t = (\\mathrm{d} r^2/\\mathrm{d}t) / (2 r^2)``
of the droplet and ice radii held in `state` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)),
at the parcel-mean supersaturations `s_w` and `s_i` over water and ice, for the
[`ParcelGenerator`](@ref) `generator`. Each phase's rate is its edge's `rate_scale` times the
constitutive [`growth_rate`](@ref GBGCloudPhysics.Processes.growth_rate) of its law, and is forced to
zero once the radius has reached the cutoff ``r_\\text{min}`` (the phase is then evaporated or
sublimated). Returns the named tuple `(; droplets, ice)` of the two rates.
"""
function growth_rates(generator::ParcelGenerator, state::ParcelState, s_w, s_i)
  p = generator.conditions
  r_w = exp(state.ln_r_w); r_i = exp(state.ln_r_i)
  droplets = state.ln_r_w > p.ln_r_min ? p.rate_scale_w * growth_rate(p.droplet_growth, p.A_3_w, s_w, r_w) / (2 * r_w^2) : zero(r_w)
  ice      = state.ln_r_i > p.ln_r_min ? p.rate_scale_i * growth_rate(p.ice_growth,     p.A_3_i, s_i, r_i) / (2 * r_i^2) : zero(r_i)
  return (; droplets, ice)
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

# One phase's growth f = k g(s, r)/(2 r²) (k the edge's rate_scale) differentiated at a state above
# the cutoff: ∂f/∂s and ∂f/∂ln r at fixed s. Below the cutoff f ≡ 0 and so are both.
function _growth_partials(law, k, A_3, s, ln_r, ln_r_min)
  ln_r > ln_r_min || return (zero(ln_r), zero(ln_r))
  r = exp(ln_r)
  g = growth_rate(law, A_3, s, r)
  ∂s   = k * ∂ₛgrowth_rate(law, A_3, s, r) / (2 * r^2)
  ∂lnr = k * (∂ᵣgrowth_rate(law, A_3, s, r) * r - 2 * g) / (2 * r^2)
  return ∂s, ∂lnr
end

"""
    growth_jacobian(generator, state, s_w, s_i)

The Jacobian of the parcel's growth ([`growth_rates`](@ref)) with respect to the state
``(\\ln r_\\text{w}, \\ln r_\\text{i})``, and its explicit time derivative, at `state` (a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) and the parcel-mean supersaturations `s_w`,
`s_i`, for the [`ParcelGenerator`](@ref) `generator` — what a linearly-implicit scheme consumes.
Returns the named tuple `(; ww, wi, iw, ii, dt_w, dt_i)`: the four entries
``\\partial f_\\phi / \\partial \\ln r_\\psi`` and the two ``\\partial f_\\phi / \\partial t``.

The coupling runs through the reconstructed supersaturation: with
``f_\\phi = k_\\phi\\, g_\\phi(s_\\phi, r_\\phi) / (2 r_\\phi^2)`` and
``\\langle s_\\text{w} \\rangle`` a function of both cubed radii and of ``t`` (the updraft forcing),

```math
\\frac{\\partial f_\\phi}{\\partial \\ln r_\\psi}
  = \\frac{\\partial f_\\phi}{\\partial s_\\phi} \\frac{\\partial s_\\phi}{\\partial \\ln r_\\psi}
  + \\delta_{\\phi\\psi} \\frac{\\partial f_\\phi}{\\partial \\ln r_\\phi}\\Big|_{s},
\\qquad
\\frac{\\partial s_\\text{w}}{\\partial \\ln r_\\psi} = -3 A_{2,\\psi} \\tfrac{4}{3}\\pi \\tfrac{\\rho_\\psi}{\\rho_0} n_\\psi r_\\psi^3,
\\qquad
\\frac{\\partial s_\\text{i}}{\\partial x} = A_4 \\frac{\\partial s_\\text{w}}{\\partial x},
```

the ``s``-derivative of the law being exact (the law is linear in ``s``) and its ``r``-derivative
at fixed ``s`` exactly zero for the bare law and a central difference under corrections. A phase at
or below the cutoff has a zero row.
"""
function growth_jacobian(generator::ParcelGenerator, state::ParcelState, s_w, s_i)
  p = generator.conditions
  ∂s_w, ∂lnr_w = _growth_partials(p.droplet_growth, p.rate_scale_w, p.A_3_w, s_w, state.ln_r_w, p.ln_r_min)
  ∂s_i, ∂lnr_i = _growth_partials(p.ice_growth,     p.rate_scale_i, p.A_3_i, s_i, state.ln_r_i, p.ln_r_min)
  σ_w = -3 * p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * exp(3 * state.ln_r_w)   # ∂⟨s_w⟩/∂ln r_w
  σ_i = -3 * p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * exp(3 * state.ln_r_i)   # ∂⟨s_w⟩/∂ln r_i
  forcing = p.A_1 * p.g * p.u_vert                                                 # ∂⟨s_w⟩/∂t
  return (ww = ∂s_w * σ_w + ∂lnr_w,        wi = ∂s_w * σ_i,
          iw = ∂s_i * p.A_4 * σ_w,         ii = ∂s_i * p.A_4 * σ_i + ∂lnr_i,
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
    ConditionalRatesKDE()

The full closure of the nonstationary Langevin rung: the conditional condensation and deposition
rates ``\\langle C_\\phi' \\mid s_\\text{w}' \\rangle`` are estimated from the particle ensemble by
kernel density estimation of the size-versus-fluctuation statistics (the formulas are given with
[`NonstationaryLangevin`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevin)); the
estimate at a stage state is a [`KDEConditionalRates`](@ref).
"""
struct ConditionalRatesKDE end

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

# ∂ₜ ln r = (∂ₜ r²)/(2 r²) = growth_rate(law, A_3, s, r) · exp(-2 ln r)/2, where the total
# supersaturation `s` already includes the local fluctuation; growth stops below the cutoff radius.
# For the bare law the ×2 inside growth_rate and the ÷2 here cancel exactly, so this reproduces the
# validated models bitwise while letting Köhler/kinetic corrections compose for free.
∂ₜln_r(law, rate_scale, A_3, s, ln_r, ln_r_min) =
  ln_r > ln_r_min ? rate_scale * growth_rate(law, A_3, s, exp(ln_r)) * exp(-2 * ln_r) / 2 : zero(ln_r)

"""
    growth_rhs!(dstate, generator, state, s_w, s_i)

Write into the log-radius slots of `dstate` the per-particle growth ``\\mathrm{d}\\ln r / \\mathrm{d}t``
of every droplet and ice particle of `state` (an [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)),
each at the supersaturation it sees — the parcel means `s_w`, `s_i` plus its own fluctuation
(``s_\\text{i}' = A_4 s_\\text{w}'`` for ice) — for the [`LangevinGenerator`](@ref) `generator`.
The shared constitutive law of `Processes` is broadcast over each population, scaled by its edge's
`rate_scale`, and forced to zero below the cutoff ``r_\\text{min}``. `dstate` may be `state` itself:
the rates are formed elementwise over the log-radii they read. Returns `dstate`.
"""
function growth_rhs!(d::EnsembleState, generator::LangevinGenerator, x::EnsembleState, s_w, s_i)
  p = generator.conditions
  d.droplets.ln_r .= ∂ₜln_r.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, s_w .+ x.droplets.fluct_s_w,       x.droplets.ln_r, p.ln_r_min)
  d.ice.ln_r      .= ∂ₜln_r.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, s_i .+ p.A_4 .* x.ice.fluct_s_w,  x.ice.ln_r,      p.ln_r_min)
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

The kernel-density estimate of the conditional condensation and deposition rates at one stage
state — what [`estimate_closure`](@ref) returns under [`ConditionalRatesKDE`](@ref). Call its
fields on a fluctuation: `C_w(s)` and `C_i(s)` are ``\\langle C_\\text{w}' \\mid s_\\text{w}' = s \\rangle``
and ``\\langle C_\\text{i}' \\mid s_\\text{w}' = s \\rangle``; `A_2_w`, `A_2_i` the sink coefficients
that weight them in [`conditional_sink`](@ref).

# Fields
- `C_w`, `C_i` — the conditional rates as callables of the fluctuation.
- `A_2_w`, `A_2_i` — the supersaturation-sink coefficients of the two phases.
"""
struct KDEConditionalRates{FW, FI, T}
  C_w   :: FW
  C_i   :: FI
  A_2_w :: T
  A_2_i :: T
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
  C_w, C_i = conditional_condensation_rates(x.droplets.ln_r, x.ice.ln_r, x.droplets.fluct_s_w, x.ice.fluct_s_w,
                                            x.tracers.fluct_s_w, s_w, s_i, p)
  return KDEConditionalRates(C_w, C_i, promote(p.A_2_w, p.A_2_i)...)
end

function estimate_closure(generator::LangevinGenerator{<:Any, ConditionalRatesLinear}, x::EnsembleState, s_w, s_i)
  p = generator.conditions
  slope_w, slope_i = linear_conditional_condensation_rate_factors(x.droplets.ln_r, x.ice.ln_r, x.droplets.fluct_s_w,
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
conditional_sink(c::KDEConditionalRates, s) = c.A_2_w * c.C_w(s) + c.A_2_i * c.C_i(s)
conditional_sink(c::LinearConditionalRates, s) = (c.A_2_w * c.slope_w + c.A_2_i * c.slope_i) * s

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


# Conditional condensation/deposition rates ⟨C' | s_w'⟩ estimated from the ensemble by kernel
# density estimation (the full nSLM closure). Returned as callables of the fluctuation s.
function conditional_condensation_rates(ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w,  mean_s_w, mean_s_i, p)
  r_w = ifelse.(ln_r_w .> p.ln_r_min, exp.(ln_r_w), 0.0)
  r_i = ifelse.(ln_r_i .> p.ln_r_min, exp.(ln_r_i), 0.0)

  var"f(s_w')"                = InterpKDE(kde(fluct_s_w))
  var"f_w(s_w') ⟨r_w | s_w'⟩" = InterpKDE(kde(fluct_s_w_w, weights = r_w))
  var"f_i(s_w') ⟨r_i | s_w'⟩" = InterpKDE(kde(fluct_s_w_i, weights = r_i))

  var"⟨r_w⟩" = mean(r_w)
  var"⟨r_i⟩" = mean(r_i)

  var"⟨r_w s_w⟩" = mean(r_w .* (mean_s_w .+ fluct_s_w_w))
  var"⟨r_i s_i⟩" = mean(r_i .* (mean_s_i .+ p.A_4 * fluct_s_w_i))

  prefactor_C_w = 4 * π * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w
  prefactor_C_i = 4 * π * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i

  var"⟨C_w' | s_w'⟩"(s) = begin
    f = pdf(var"f(s_w')", s)
    if f ≤ 1e-2 || iszero(var"⟨r_w⟩")
      return 0.0
    end
    return prefactor_C_w * (var"⟨r_w⟩" * pdf(var"f_w(s_w') ⟨r_w | s_w'⟩", s) / f * (mean_s_w + s) - var"⟨r_w s_w⟩")
  end

  var"⟨C_i' | s_w'⟩"(s) = begin
    f = pdf(var"f(s_w')", s)
    if f ≤ 1e-2 || iszero(var"⟨r_i⟩")
      return 0.0
    end
    return prefactor_C_i * (var"⟨r_i⟩" * pdf(var"f_i(s_w') ⟨r_i | s_w'⟩", s) / f * (mean_s_i + p.A_4 * s) - var"⟨r_i s_i⟩")
  end

  return var"⟨C_w' | s_w'⟩", var"⟨C_i' | s_w'⟩"
end


# Linear (Gaussian-closure) approximation of the conditional rates: the regression slopes
# ⟨C' s_w'⟩ / ⟨s_w'²⟩ used by the fast condensation model.
function linear_conditional_condensation_rate_factors(ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w,  mean_s_w, mean_s_i, p)
  r_w = ifelse.(ln_r_w .> p.ln_r_min, exp.(ln_r_w), 0.0)
  r_i = ifelse.(ln_r_i .> p.ln_r_min, exp.(ln_r_i), 0.0)

  C_w = 4 * π * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w * r_w .* (mean_s_w .+ fluct_s_w_w)
  C_i = 4 * π * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i * r_i .* (mean_s_i .+ p.A_4 * fluct_s_w_i)

  var"⟨s_w'²⟩" = var(fluct_s_w)

  var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" = (mean(C_w .* fluct_s_w_w) - mean(C_w) * mean(fluct_s_w_w)) / var"⟨s_w'²⟩"
  var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" = (mean(C_i .* fluct_s_w_i) - mean(C_i) * mean(fluct_s_w_i)) / var"⟨s_w'²⟩"

  return var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩", var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩"
end

end # module Generator
