"""
    Generator

The right-hand side of a model's equations, evaluated at a state and a time. A generator holds
everything a simulation needs that does not change with the state — the thermodynamic
coefficients, the number concentrations, the growth laws and their scaling factors, the turbulence
parameters and the conserved supersaturation invariant fixed by the initial state — and computes
from them the growth of every particle, the mean supersaturations, the turbulent closure and the
sink on the fluctuations. A time-stepping scheme asks for these numbers and does only the
arithmetic of its stages.

The parcel model uses a [`ParcelGenerator`](@ref) and the Langevin models a
[`LangevinGenerator`](@ref); both hold the physical constants and material properties in a
[`Conditions`](@ref) struct.

- Growth and its derivatives: [`growth_rates`](@ref), [`stage_growth_rates`](@ref),
  [`growth_jacobian`](@ref), [`growth_rhs!`](@ref).
- The Langevin right-hand side and the dynamics of the fluctuations: [`rhs!`](@ref),
  [`fluctuation_transition`](@ref), [`relaxation_rate`](@ref), [`noise_amplitude`](@ref),
  [`fluctuation_sink!`](@ref), [`conditional_sink`](@ref).
- The turbulent closures and the estimates they produce: [`StationaryFluctuations`](@ref),
  [`ConditionalRatesKDE`](@ref), [`ConditionalRatesLinear`](@ref), [`estimate_closure`](@ref),
  [`KDEConditionalRates`](@ref), [`LinearConditionalRates`](@ref).
- Storing the observables of a step: [`deposit!`](@ref), [`empty_closure`](@ref).
"""
module Generator

using Statistics: mean, var
using GBGStreamingStatistics: Histogram1D, Histogram2D, observe!, observe_pairs!, density, conditional_mean, bandwidth

using ..Thermodynamics: thermodynamic_parameters
using ..Processes: DiffusionalGrowth, growth_rate
using ..Systems: CloudSystem, process_onto, CondensedPhase
using ..State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState
using ..Observables: mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii
import ..Cache: growth_rates, growth_jacobian
using ..Cache: StochasticModelCache, ParcelCache, take_growth!, take_drift!, deposit_growth!, deposit_closure!, deposit_drift!,
               deposit_numbers!, deposit_jacobian!

export Conditions, ParcelGenerator, LangevinGenerator,
       StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, stage_growth_rates, growth_jacobian, rhs!, fluctuation_transition,
       growth_rhs!, relaxation_rate, noise_amplitude, estimate_closure, fluctuation_sink!, conditional_sink,
       deposit!, empty_closure


#####################################################
#         Compiling a CloudSystem: conditions       #
#####################################################

"""
    Conditions(system; σ_s_w = NaN, τ_s_w = NaN, τ_ε_s_w = NaN)

The coefficients and material properties a simulation computes with, evaluated once from `system`
(a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)) at its reference state: the
thermodynamic coefficients, in the floating-point type of the reference state, the number
concentrations of the condensed phases, the growth laws of the condensation and deposition
processes with their dimensionless scaling factors, and the turbulence parameters a Langevin model
assumes. Nothing stored here depends on the state.

Two of the thermodynamic coefficients carry the phase change and are worth naming: ``A_3`` [m²/s]
sets how fast a particle grows by vapor diffusion, and ``A_2`` the rate at which the growing
particles deplete the supersaturation. Each process's `sink_scale`, which multiplies its
supersaturation sink, is already folded into the ``A_2`` stored here; its `rate_scale` is kept
separately, in `rate_scale_w` and `rate_scale_i`.

The arguments are:
- `system` — the scenario; its reference state fixes the floating-point type of every field.
- `σ_s_w`, `τ_s_w`, `τ_ε_s_w` — the turbulence parameters of a Langevin model. The parcel model
  has no turbulence and leaves them `NaN`; the stationary Langevin model takes `τ_ε_s_w = Inf`,
  meaning that the variance of the fluctuations is never dissipated.

The constructor rejects a non-finite updraft, a negative or non-finite concentration or scaling
factor, a negative standard deviation, and a non-positive correlation or dissipation time, naming
the field and the value in the error.

# Fields
- `p_0`, `T_0`, `s_w_0`, `q_v_0`, `ρ_0`, `ρ_w`, `ρ_i`, `A_1`, `A_2_w`, `A_2_i`, `A_3_w`, `A_3_i`,
  `A_4`, `ν`, `ϰ`, `R_a`, `R_v`, `g` — the reference state and the thermodynamic coefficients
  evaluated there, the ones computed by
  [`thermodynamic_parameters`](@ref GBGCloudPhysics.Thermodynamics.thermodynamic_parameters).
  Among them ``A_{3,\\text{w}}``, ``A_{3,\\text{i}}`` [m²/s] are the diffusional growth
  coefficients of a droplet and of an ice particle
  ([`A_3_w`](@ref GBGCloudPhysics.Thermodynamics.A_3_w),
  [`A_3_i`](@ref GBGCloudPhysics.Thermodynamics.A_3_i)) and ``A_{2,\\text{w}}``,
  ``A_{2,\\text{i}}`` the coefficients with which each phase depletes the supersaturation
  ([`A_2_w`](@ref GBGCloudPhysics.Thermodynamics.A_2_w),
  [`A_2_i`](@ref GBGCloudPhysics.Thermodynamics.A_2_i)), scaled by the `sink_scale` of the process.
- `u_vert`, `n_w`, `n_i` — the updraft [m/s] and the number concentrations [m⁻³].
- `droplet_growth`, `ice_growth` — the growth laws of the condensation and deposition processes.
- `rate_scale_w`, `rate_scale_i` — the dimensionless factors multiplying ``A_{3,\\text{w}}`` and
  ``A_{3,\\text{i}}``, and with them the growth rate of the droplets and of the ice.
- `σ_s_w`, `τ_s_w`, `τ_ε_s_w` — the fluctuations' standard deviation, correlation time [s] and
  dissipation time [s].
"""
struct Conditions{T, LW, LI}
  p_0   :: T
  T_0   :: T
  s_w_0 :: T
  q_v_0 :: T
  ρ_0   :: T
  ρ_w   :: T
  ρ_i   :: T
  A_1   :: T
  A_2_w :: T
  A_2_i :: T
  A_3_w :: T
  A_3_i :: T
  A_4   :: T
  ν     :: T
  ϰ     :: T
  R_a   :: T
  R_v   :: T
  g     :: T
  u_vert :: T
  n_w    :: T
  n_i    :: T
  droplet_growth :: LW
  ice_growth     :: LI
  rate_scale_w :: T
  rate_scale_i :: T
  σ_s_w   :: T
  τ_s_w   :: T
  τ_ε_s_w :: T
  function Conditions(p_0::T, T_0::T, s_w_0::T, q_v_0::T, ρ_0::T, ρ_w::T, ρ_i::T, A_1::T, A_2_w::T, A_2_i::T, A_3_w::T, A_3_i::T, A_4::T,
                      ν::T, ϰ::T, R_a::T, R_v::T, g::T, u_vert::T, n_w::T, n_i::T, droplet_growth::LW, ice_growth::LI,
                      rate_scale_w::T, rate_scale_i::T, σ_s_w::T, τ_s_w::T, τ_ε_s_w::T) where {T, LW, LI}
    isfinite(u_vert) || throw(ArgumentError("`u_vert` must be finite, got $u_vert"))
    isfinite(n_w) && n_w ≥ 0 || throw(ArgumentError("`n_w` must be a non-negative, finite concentration, got $n_w"))
    isfinite(n_i) && n_i ≥ 0 || throw(ArgumentError("`n_i` must be a non-negative, finite concentration, got $n_i"))
    isfinite(rate_scale_w) && rate_scale_w ≥ 0 || throw(ArgumentError("`rate_scale_w` must be a non-negative, finite scaling factor, got $rate_scale_w"))
    isfinite(rate_scale_i) && rate_scale_i ≥ 0 || throw(ArgumentError("`rate_scale_i` must be a non-negative, finite scaling factor, got $rate_scale_i"))
    isnan(σ_s_w) || σ_s_w ≥ 0 && isfinite(σ_s_w) || throw(ArgumentError("`σ_s_w` must be a non-negative, finite standard deviation, got $σ_s_w"))
    isnan(τ_s_w) || τ_s_w > 0 && isfinite(τ_s_w) || throw(ArgumentError("`τ_s_w` must be a positive, finite time [s], got $τ_s_w"))
    isnan(τ_ε_s_w) || τ_ε_s_w > 0 || throw(ArgumentError("`τ_ε_s_w` must be a positive time [s] (`Inf` for no dissipation), got $τ_ε_s_w"))
    new{T, LW, LI}(p_0, T_0, s_w_0, q_v_0, ρ_0, ρ_w, ρ_i, A_1, A_2_w, A_2_i, A_3_w, A_3_i, A_4, ν, ϰ, R_a, R_v, g,
                   u_vert, n_w, n_i, droplet_growth, ice_growth, rate_scale_w, rate_scale_i, σ_s_w, τ_s_w, τ_ε_s_w)
  end
end

function Conditions(system::CloudSystem; σ_s_w = NaN, τ_s_w = NaN, τ_ε_s_w = NaN)
  ref = system.reference_thermodynamic_state
  p = thermodynamic_parameters(ref.p_0, ref.T_0, ref.s_w_0)
  T = typeof(p.A_3_w)                       # the run's element type: the reference state's
  air  = system.phases.air
  cond = process_onto(system, :droplets)   # the condensation edge (vapor → droplets)
  dep  = process_onto(system, :ice)        # the deposition edge   (vapor → ice)
  return Conditions(p.p_0, p.T_0, p.s_w_0, p.q_v_0, p.ρ_0, p.ρ_w, p.ρ_i, p.A_1,
                    T(cond.sink_scale * p.A_2_w), T(dep.sink_scale * p.A_2_i),   # the supersaturation-sink Damköhler knobs, folded in
                    p.A_3_w, p.A_3_i, p.A_4, p.ν, p.ϰ, p.R_a, p.R_v, p.g,
                    T(air.u_vert), T(system.phases.droplets.n), T(system.phases.ice.n), cond.law, dep.law,
                    T(cond.rate_scale), T(dep.rate_scale), T(σ_s_w), T(τ_s_w), T(τ_ε_s_w))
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

The right-hand side of the parcel model for `system` (a
[`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)), under the well-mixed, monodisperse
assumptions of a parcel. Besides the coefficients and material properties of the system, it holds
the three numbers the initial state fixes: the conserved combination of the mean supersaturation
and the condensed water and ice, and the initial radii of the two phases.

# Fields
- `conditions`: the [`Conditions`](@ref) evaluated from the system.
- `s_w_inv`: the conserved supersaturation combination ``s_{\\text{w},\\text{inv}}``, evaluated at
  the initial radii of the two phases. The mean supersaturation at any later time is reconstructed
  from it, so it is the argument of that name taken by
  [`mean_s_w`](@ref GBGCloudPhysics.Observables.mean_s_w).
- `r_w_initial`, `r_i_initial` — the parcel's one radius per population, the radius given or ``\\langle r^3 \\rangle^{1/3}`` of the radii given: the initial radii [m] of the droplets and of the ice.
"""
struct ParcelGenerator{C, T}
  conditions  :: C
  s_w_inv     :: T
  r_w_initial :: T
  r_i_initial :: T
end

function ParcelGenerator(system::CloudSystem)
  p = Conditions(system)
  T = typeof(p.A_3_w)
  r_w = parcel_radius(system.phases.droplets, T)
  r_i = parcel_radius(system.phases.ice, T)
  s_w_inv = supersaturation_invariant(p, T(system.phases.air.s_w), r_w^3, r_i^3)
  return ParcelGenerator(p, s_w_inv, r_w, r_i)
end

# The one radius the parcel model gives a population: the radius itself when every particle has it
# — the path the validated runs took, kept bitwise — and otherwise the radius of the same water
# content, ⟨r³⟩^{1/3}, so that the parcel's invariant is the population's.
parcel_radius(phase::CondensedPhase, ::Type{T}) where {T} =
  phase.r isa Real ? T(phase.r) : T(cbrt(mean_cubed_radius(phase)))

# The one growth kernel of every rung, in the variable diffusional growth is linear in: the
# constitutive law *is* ∂ₜ r² = rate_scale · growth_rate(law, A_3, s, r), where the total
# supersaturation `s` already includes the local fluctuation. For the bare law this is 2 A_3 s —
# independent of r, so r² is exactly linear in t at frozen s and the growth carries no stiffness at
# all; the 1/r² blow-up of the retired log-radius formulation was an artefact of that coordinate
# (decision 22), and so was the cutoff radius that guarded it (decision 23). A particle that has
# evaporated completely sits at r = 0 and does not grow again: the one condition here is a modelling
# statement (nothing is left to grow on), not a length.
dr²dt(law, rate_scale, A_3, s, r) = r > 0 ? rate_scale * growth_rate(law, A_3, s, r) : zero(r)

# The parcel-mean supersaturations over water and ice at a state and time — the reconstruction of
# `Observables`, made once per verb so every verb takes (state, t) and none takes the means.
function _parcel_means(generator::ParcelGenerator, state::ParcelState, t)
  s_w = mean_s_w(state, t, generator.conditions, generator.s_w_inv)
  return s_w, mean_s_i(s_w, generator.conditions)
end

"""
    growth_rates(generator, state, t)

The parcel-mean growth ``\\mathrm{d}r^2 / \\mathrm{d}t`` [m²/s] of the droplet and ice radii held in
`state` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) at time `t` [s], for the
[`ParcelGenerator`](@ref) `generator`. The parcel-mean supersaturations over water and ice are
reconstructed from the state and the time, so a caller never supplies them. Each phase's rate is
the growth scaling factor of its process times the constitutive
[`growth_rate`](@ref GBGCloudPhysics.Processes.growth_rate) of its law, and is zero for a phase
that has evaporated or sublimated completely (``r = 0``). Returns the named tuple
`(; droplets, ice)` of the two rates.

The arguments are:
- `generator` — the [`ParcelGenerator`](@ref).
- `state` — the [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) the growth is evaluated at.
- `t` — the time [s], at which the mean supersaturations are reconstructed.

Diffusional growth is linear in ``r^2``, which is why the rate is given in that variable: it is the
one the schemes advance and the one the parcel solution interpolates in. The radial velocity
``\\mathrm{d}r/\\mathrm{d}t = (\\mathrm{d}r^2/\\mathrm{d}t)/(2r)`` is never formed, being singular
where a particle vanishes.
"""
function growth_rates(generator::ParcelGenerator, state::ParcelState, t)
  p = generator.conditions
  s_w, s_i = _parcel_means(generator, state, t)
  return (droplets = dr²dt(p.droplet_growth, p.rate_scale_w, p.A_3_w, s_w, state.r_w),
          ice      = dr²dt(p.ice_growth,     p.rate_scale_i, p.A_3_i, s_i, state.r_i))
end

# The growth law is linear in the supersaturation — g = 2 A_3 a_3(r) (s − s_K(r)) — so its
# s-derivative is exactly the difference of two evaluations one unit apart, whatever the corrections.
∂s_growth_rate(law, A_3, s, r) = growth_rate(law, A_3, s + one(s), r) - growth_rate(law, A_3, s, r)

# The r-derivative at fixed s: identically zero for the bare law (no r-dependence at all), and a
# central difference for a law carrying corrections — a W-method keeps its order with an inexact
# Jacobian, so the approximation costs stability margin at most, never accuracy.
∂r_growth_rate(::DiffusionalGrowth{Nothing, Nothing}, A_3, s, r) = zero(r)
function ∂r_growth_rate(law::DiffusionalGrowth, A_3, s, r)
  h = sqrt(eps(one(r))) * r
  return (growth_rate(law, A_3, s, r + h) - growth_rate(law, A_3, s, r - h)) / (2h)
end

# One phase's growth f = dr²dt = k g(s, r) (k the edge's rate_scale) differentiated at a state with
# the phase present: ∂f/∂s and ∂f/∂r² at fixed s, the latter through ∂r/∂r² = 1/(2r). At r = 0 the
# phase is gone, f ≡ 0 and so are both. For the bare law ∂f/∂r² vanishes identically — the growth
# contributes nothing to the Jacobian, which is then the phase relaxation alone.
function _growth_partials(law, k, A_3, s, r)
  r > 0 || return (zero(r), zero(r))
  ∂s  = k * ∂s_growth_rate(law, A_3, s, r)
  ∂r² = k * ∂r_growth_rate(law, A_3, s, r) / (2 * r)
  return ∂s, ∂r²
end

"""
    stage_growth_rates(generator, stage, start, t)

The growth ``\\mathrm{d}r^2 / \\mathrm{d}t`` [m²/s] at an intermediate stage of a step — `stage`, a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) whose radii may have been clipped to zero
from a negative ``r^2`` that the stage proposed — at the stage's time `t` [s], for the step that
began at `start`, for the [`ParcelGenerator`](@ref) `generator`. The parcel-mean supersaturations
are reconstructed at the stage. Returns `(; droplets, ice)`.

The arguments are:
- `generator` — the [`ParcelGenerator`](@ref).
- `stage` — the intermediate [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState), radii clipped to zero where the stage overshot.
- `start` — the state the step began at; a phase present there keeps its law through the stage.
- `t` — the stage's time [s].

A phase that is present at the start of the step keeps its growth law throughout the step, even
where a stage has overshot zero: continuing ``r^2(t)`` linearly past the crossing keeps the step
free of a kink, so that complete evaporation can be located as a simple sign change of ``r^2``. A
phase already gone at the start (``r = 0`` in `start`) stays at zero. [`growth_rates`](@ref)
applies the same law to a state, where a vanished phase is instead held at zero.
"""
function stage_growth_rates(generator::ParcelGenerator, stage::ParcelState, start::ParcelState, t)
  p = generator.conditions
  s_w, s_i = _parcel_means(generator, stage, t)
  continued(law, k, A_3, s, r, alive) = alive ? k * growth_rate(law, A_3, s, r) : zero(r)
  return (droplets = continued(p.droplet_growth, p.rate_scale_w, p.A_3_w, s_w, stage.r_w, start.r_w > 0),
          ice      = continued(p.ice_growth,     p.rate_scale_i, p.A_3_i, s_i, stage.r_i, start.r_i > 0))
end

"""
    growth_jacobian(generator, state, t)

The Jacobian of the parcel's growth ([`growth_rates`](@ref)) with respect to
``(r_\\text{w}^2, r_\\text{i}^2)``, and its explicit time derivative, at `state` (a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) and time `t` [s], for the
[`ParcelGenerator`](@ref) `generator` — the derivatives a linearly-implicit scheme needs. The
parcel-mean supersaturations are reconstructed from the state and the time.
Returns the named tuple `(; ww, wi, iw, ii, dt_w, dt_i)`: the four entries
``\\partial f_\\phi / \\partial r_\\psi^2`` and the two ``\\partial f_\\phi / \\partial t``.

The arguments are:
- `generator` — the [`ParcelGenerator`](@ref).
- `state` — the [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState).
- `t` — the time [s].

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

the ``s``-derivative of the law being exact (the law is linear in ``s``) and its ``r``-derivative at
fixed ``s`` exactly zero for the uncorrected law and a central difference where curvature, solute
or kinetic corrections are present. A phase that has vanished (``r = 0``) has a zero row.

In this variable the uncorrected law's diagonal entry is exactly minus the phase relaxation rate,
``\\partial f_\\text{w} / \\partial r_\\text{w}^2 = -4\\pi (\\rho_\\text{w}/\\rho_0) A_{2,\\text{w}} A_{3,\\text{w}} n_\\text{w} r_\\text{w} = -1/\\tau_\\text{phase}``,
of order ``10^{-2}\\,\\text{s}^{-1}`` and *decreasing* as a droplet shrinks — the growth carries no
stiffness of its own; the linearly-implicit treatment is kept for the genuine stiffness the Kelvin
term brings near activation.
"""
function growth_jacobian(generator::ParcelGenerator, state::ParcelState, t)
  p = generator.conditions
  s_w, s_i = _parcel_means(generator, state, t)
  ∂s_w, ∂r²_w = _growth_partials(p.droplet_growth, p.rate_scale_w, p.A_3_w, s_w, state.r_w)
  ∂s_i, ∂r²_i = _growth_partials(p.ice_growth,     p.rate_scale_i, p.A_3_i, s_i, state.r_i)
  σ_w = -2 * p.A_2_w * p.ρ_w / p.ρ_0 * p.n_w * state.r_w * π      # ∂⟨s_w⟩/∂r_w²  (π last: `2π` alone would be Float64)
  σ_i = -2 * p.A_2_i * p.ρ_i / p.ρ_0 * p.n_i * state.r_i * π      # ∂⟨s_w⟩/∂r_i²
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

The closure of the stationary Langevin model: the supersaturation fluctuations are a stationary
Ornstein–Uhlenbeck process unaffected by the phase changes — constant variance
``\\sigma_{s_\\text{w}}^2``, relaxation ``-s_\\text{w}'/\\tau_{s_\\text{w}}``, and no sink from the
conditional condensation rate.
"""
struct StationaryFluctuations end

"""
    ConditionalRatesKDE(; bins = 256, query_points = 64)

The full closure of the nonstationary Langevin model: the conditional condensation and deposition
rates ``\\langle C_\\phi' \\mid s_\\text{w}' \\rangle`` are estimated from the particle ensemble by
kernel smoothing of the size-versus-fluctuation statistics. The formulas are given with
[`NonstationaryLangevin`](@ref GBGCloudPhysics.StochasticModels.NonstationaryLangevin).

At every state the fluctuations of the tracers, the droplets and the ice are each accumulated into
a `Histogram1D` of the `GBGStreamingStatistics` package over a common interval — the range of the
data, in `bins` bins — and the (fluctuation, radius) pairs of the two condensed phases each into a
`Histogram2D`. The marginal densities and the conditional mean radii are then evaluated from those
histograms at the normal-reference bandwidth of each, a local-linear estimate in the fluctuation,
on a grid of `query_points` points spanning the interval. The rates are tabulated on that grid and
interpolated linearly to the individual particles.

The estimate at a given state is a [`KDEConditionalRates`](@ref), which keeps the histograms, so
any further quantity — a standard error included — can still be evaluated from them.

The arguments are:
- `bins = 256` — the number of bins of each fluctuation histogram; the bin width is about a fifth
  of the normal-reference bandwidth at ``10^4`` particles, so that the histogram loses almost
  nothing relative to the raw sample.
- `query_points = 64` — the grid the rates are tabulated on; interpolating to a particle is then
  ``O(1)`` per particle, and evaluating the estimates costs
  ``\\texttt{query\\_points} \\times \\texttt{bins}`` kernel evaluations per stage, independent of the
  ensemble size.

!!! note "The kernel estimates, not the ensemble, set the cost"
    Evaluating a kernel estimate costs one pass over the bins *and an allocation* per query point,
    so the five estimates of one stage take about 9 ms and 18 MiB on the defaults whatever the
    ensemble size (a step of the nonstationary model about 22 ms at ``10^3`` particles) — more
    than the per-particle work below ``10^4`` particles. Raising `bins` or `query_points` scales
    that linearly. The times and the memory are not intrinsic to the estimator: they come from the
    allocation `GBGStreamingStatistics` makes per query, and a vectorized readout writing into a
    preallocated vector would remove them.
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

The linear (Gaussian) closure of the nonstationary Langevin model: the conditional rates are
replaced by their regression slopes ``\\langle C_\\phi' s_\\text{w}' \\rangle / \\langle s_\\text{w}'^2 \\rangle``
times the fluctuation — the `closure = ConditionalRatesLinear()` of a
[`NonstationaryLangevin`](@ref GBGCloudPhysics.StochasticModels.NonstationaryLangevin). The
estimate at a given state is a [`LinearConditionalRates`](@ref).
"""
struct ConditionalRatesLinear end

"""
    LangevinGenerator(system, closure, r_w, r_i; σ_s_w, τ_s_w, τ_ε_s_w = nothing)

The right-hand side of a Langevin model for `system` (a
[`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)) and a sampled ensemble whose initial
droplet and ice radii are the vectors `r_w`, `r_i` [m], under the fluctuation `closure`
([`StationaryFluctuations`](@ref), [`ConditionalRatesKDE`](@ref) or
[`ConditionalRatesLinear`](@ref)).

The arguments are:
- `system` — the scenario.
- `closure` — the closure for the supersaturation fluctuations.
- `r_w`, `r_i` — the initial radii [m] of the droplets and of the ice particles; their mean cubes
  fix the field `s_w_inv` below.
- `σ_s_w`, `τ_s_w` — the standard deviation and the correlation time [s] of the fluctuations.
- `τ_ε_s_w` — the dissipation time [s] of the variance of the fluctuations, for the nonstationary
  model. Omitting it, or passing `nothing`, means that the variance is never dissipated, and is
  recorded as `τ_ε_s_w = Inf`; the two are the same thing, and it is what the stationary model
  uses.

# Fields
- `conditions`: the [`Conditions`](@ref) evaluated from the system, holding both its coefficients
  and the turbulence parameters.
- `closure`: the closure for the supersaturation fluctuations, as given.
- `s_w_inv`: the conserved supersaturation combination ``s_{\\text{w},\\text{inv}}``, fixed by the
  initial mean cubed radii of the two populations; the mean supersaturation at any later time is
  reconstructed from it.
"""
struct LangevinGenerator{C, K, T}
  conditions :: C
  closure    :: K
  s_w_inv    :: T
end

function LangevinGenerator(system::CloudSystem, closure, r_w, r_i; σ_s_w, τ_s_w, τ_ε_s_w = nothing)
  # The turbulence parameters are named, not splatted: a misspelt keyword is refused here, by the
  # language, rather than accepted into the conditions and missed later as an absent field.
  p = Conditions(system; σ_s_w, τ_s_w, τ_ε_s_w = τ_ε_s_w === nothing ? Inf : τ_ε_s_w)   # Inf: the stationary rung dissipates nothing
  T = typeof(p.A_3_w)
  s_w_inv = supersaturation_invariant(p, T(system.phases.air.s_w), T(mean(r_w .^ 3)), T(mean(r_i .^ 3)))
  return LangevinGenerator(p, closure, s_w_inv)
end

"""
    growth_rhs!(dstate, generator, state, s_w, s_i)

Write into the radius arrays of `dstate` the per-particle growth ``\\mathrm{d}r^2 / \\mathrm{d}t``
[m²/s] of every droplet and ice particle of `state` (an [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState)),
each at the supersaturation it sees — the parcel means `s_w`, `s_i` plus its own fluctuation
(``s_\\text{i}' = A_4 s_\\text{w}'`` for ice) — for the [`LangevinGenerator`](@ref) `generator`.
The growth law is applied to every particle of each population, scaled by the growth scaling factor
of its process, and gives zero for a particle that has evaporated or sublimated completely
(``r = 0``). Returns `dstate`.

The arguments are:
- `dstate` — the [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState) written into (its radius arrays).
- `generator` — the [`LangevinGenerator`](@ref).
- `state` — the ensemble the rates are evaluated at.
- `s_w`, `s_i` — the parcel-mean supersaturations over water and ice at that state.

The rate is given in ``r^2``, the variable diffusional growth is linear in and the one the Langevin
schemes advance; it is also what is stored as `growth_rates(cache)`. This is the growth part of the
right-hand side alone, and it takes the mean supersaturations as given; [`rhs!`](@ref) computes the
whole right-hand side and reconstructs the means itself.
"""
function growth_rhs!(d::StochasticModelState, generator::LangevinGenerator, x::StochasticModelState, s_w, s_i)
  p = generator.conditions
  d.droplets.r .= dr²dt.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, s_w .+ x.droplets.fluct_s_w,      x.droplets.r)
  d.ice.r      .= dr²dt.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, s_i .+ p.A_4 .* x.ice.fluct_s_w, x.ice.r)
  return d
end

"""
    relaxation_rate(generator)

The linear relaxation rate of the supersaturation fluctuations — the coefficient ``\\lambda`` in
``\\mathrm{d} s_\\text{w}' / \\mathrm{d}t = \\lambda s_\\text{w}' + \\dots`` — for the
[`LangevinGenerator`](@ref) `generator`: ``\\lambda = -1/\\tau_{s_\\text{w}}`` under
[`StationaryFluctuations`](@ref), and ``\\lambda = -(1/\\tau_{s_\\text{w}} + 1/\\tau_{\\varepsilon_{s_\\text{w}}})``
under the nonstationary closures. This is the exactly integrable part of the dynamics of the
fluctuations: over a step ``\\Delta t`` it multiplies a fluctuation by
``\\mathrm{e}^{\\lambda \\Delta t}``.
"""
relaxation_rate(generator::LangevinGenerator{<:Any, StationaryFluctuations}) = -1 / generator.conditions.τ_s_w
relaxation_rate(generator::LangevinGenerator) = -(1 / generator.conditions.τ_s_w + 1 / generator.conditions.τ_ε_s_w)

"""
    noise_amplitude(generator, tracer_variance)

The diffusion coefficient ``b`` of the fluctuation channel, ``\\mathrm{d} s_\\text{w}' = \\dots + b\\, \\mathrm{d}W``,
for the [`LangevinGenerator`](@ref) `generator`: ``b = \\sqrt{2 \\sigma_{s_\\text{w}}^2 / \\tau_{s_\\text{w}}}``
under [`StationaryFluctuations`](@ref), where the constant variance is a parameter and
`tracer_variance` is ignored, and ``b = \\sqrt{2 \\langle s_\\text{w}'^2 \\rangle / \\tau_{s_\\text{w}}}``
under the nonstationary closures, with `tracer_variance` the variance of the tracer particles'
fluctuations at the start of the step, so that the amplitude evolves with the ensemble.

This is the continuous-time coefficient. A scheme does not apply it as ``b \\sqrt{\\Delta t}`` over
a step: it takes the increment's standard deviation from [`fluctuation_transition`](@ref), which
under [`StationaryFluctuations`](@ref) is the exact Ornstein–Uhlenbeck transition built from ``b``
and under the nonstationary closures is instead the scale that carries the variance across the step
exactly, and which differs from ``b \\sqrt{\\Delta t}`` at first order in ``\\Delta t``.
"""
noise_amplitude(generator::LangevinGenerator{<:Any, StationaryFluctuations}, tracer_variance) =
  √(2 * generator.conditions.σ_s_w^2 / generator.conditions.τ_s_w)
noise_amplitude(generator::LangevinGenerator, tracer_variance) =
  √(2 * tracer_variance / generator.conditions.τ_s_w)



"""
    rhs!(dstate, generator, state, t)

The whole right-hand side of a Langevin model at the state `state` (an
[`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState)) and the time `t` [s], for the
[`LangevinGenerator`](@ref) `generator`, written into `dstate`: the growth
``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of every droplet and ice particle into its radius arrays and
— when `dstate` carries tracer particles, that is for the nonstationary model — the sink from the
conditional rates on every droplet's, ice particle's and tracer's fluctuation into its fluctuation
arrays. The parcel-mean supersaturations are reconstructed from `state` at `t` and the closure is
estimated from the ensemble, each once, and both parts of the right-hand side use them.

The arguments are:
- `dstate` — the arrays written into: the radius arrays for the growth, the fluctuation arrays for the sink (present only where the model carries tracer particles).
- `generator` — the [`LangevinGenerator`](@ref).
- `state` — the state the right-hand side is evaluated at.
- `t` — the time [s] of that state.

Returns the named tuple `(; mean_s_w, mean_s_i, mean_r_w_cubed, mean_r_i_cubed, closure)`: the two
mean supersaturations, the mean cubed radii ``\\langle r^3 \\rangle`` [m³] of the droplets and of
the ice, and the closure estimate (`nothing` for the stationary model). `dstate` must not alias
`state`.
"""
function rhs!(d::StochasticModelState, generator::LangevinGenerator, x::StochasticModelState, t)
  p = generator.conditions
  r_w_cubed, r_i_cubed = mean_cubed_radius(x.droplets.r), mean_cubed_radius(x.ice.r)
  s_w = mean_s_w_from_cubed_radii(r_w_cubed, r_i_cubed, t, p, generator.s_w_inv)
  s_i = mean_s_i(s_w, p)
  growth_rhs!(d, generator, x, s_w, s_i)
  closure = estimate_closure(generator, x, s_w, s_i)
  d.tracers === nothing || fluctuation_sink!(d, generator, x, closure)
  return (mean_s_w = s_w, mean_s_i = s_i, mean_r_w_cubed = r_w_cubed, mean_r_i_cubed = r_i_cubed, closure = closure)
end

"""
    fluctuation_transition(generator, tracer_variance, dt)

The exact Ornstein–Uhlenbeck transition of a supersaturation fluctuation over a step `dt` [s], for
the [`LangevinGenerator`](@ref) `generator`: the named tuple `(; decay, noise)` with
``\\texttt{decay} = \\mathrm{e}^{\\lambda\\,\\Delta t}``, the factor by which the linear relaxation
alone multiplies a fluctuation (``\\lambda`` being [`relaxation_rate`](@ref)), and
``\\texttt{noise}`` the standard deviation of the matching Gaussian increment. A scheme advances a
fluctuation as ``s \\leftarrow \\texttt{decay}\\,(s + \\Delta t\\, G) + \\texttt{noise}\\,\\xi``
with ``\\xi \\sim \\mathcal{N}(0, 1)``.

The arguments are:
- `generator` — the [`LangevinGenerator`](@ref).
- `tracer_variance` — the current variance ``\\langle s_\\text{w}'^2 \\rangle`` of the tracer particles' fluctuations, or `nothing` for the stationary model.
- `dt` — the step [s], in the same floating-point type as the state.

The increment's scale is fixed by the variance the transition must carry across the step:

- under [`StationaryFluctuations`](@ref), ``\\texttt{noise}^2 = \\sigma_{s_\\text{w}}^2 (1 - \\texttt{decay}^2)``
  — the stationary Ornstein–Uhlenbeck transition, exact in distribution for any step
  (`tracer_variance` is ignored; pass `nothing`);
- under the nonstationary closures, ``\\texttt{noise}^2 = \\langle s_\\text{w}'^2 \\rangle \\bigl(\\mathrm{e}^{-2\\Delta t/\\tau_{\\varepsilon_{s_\\text{w}}}} - \\texttt{decay}^2\\bigr)``
  with ``\\langle s_\\text{w}'^2 \\rangle`` the `tracer_variance` at the start of the step — the scale that makes the
  step's mean-field variance recursion ``\\langle s_\\text{w}'^2 \\rangle \\to \\langle s_\\text{w}'^2 \\rangle\\, \\mathrm{e}^{-2\\Delta t/\\tau_{\\varepsilon_{s_\\text{w}}}}``
  (the variance equation of [`NonstationaryLangevin`](@ref GBGCloudPhysics.StochasticModels.NonstationaryLangevin)
  without particles) **exact for any step**. Freezing the continuous-time amplitude
  [`noise_amplitude`](@ref) over the step instead — ``\\texttt{noise}^2 = b^2 (\\texttt{decay}^2 - 1)/(2\\lambda)``
  — is first order: the variance drifts by ``2 T \\Delta t / (\\tau_{s_\\text{w}} \\tau_{\\varepsilon_{s_\\text{w}}})``
  over a run of length ``T`` (measured, and derived). The two
  scales agree to first order in ``\\Delta t``.

The sink ``G`` from the conditional rates is not part of the transition; a scheme integrates it
explicitly.
"""
function fluctuation_transition end

function fluctuation_transition(generator::LangevinGenerator{<:Any, StationaryFluctuations}, tracer_variance, dt)
  λ = relaxation_rate(generator)
  b = noise_amplitude(generator, tracer_variance)
  decay = exp(λ * dt)
  return (decay = decay, noise = b * sqrt((decay^2 - 1) / (2λ)))     # = σ √(1 − decay²)
end

function fluctuation_transition(generator::LangevinGenerator, tracer_variance, dt)
  decay = exp(relaxation_rate(generator) * dt)
  carried = exp(-2 * dt / generator.conditions.τ_ε_s_w)               # the variance's own decay over the step
  return (decay = decay, noise = sqrt(tracer_variance * max(carried - decay^2, zero(carried))))
end


#####################################################
#      Closing an iteration: the deposit           #
#####################################################

"""
    deposit!(cache, state, generator, t)

Store in `cache` the observables of the `state` a step has just produced: the mean cubed radii and
the mean supersaturations at time `t`, the per-particle growth rates, and — under a nonstationary
closure — the variance of the tracer fluctuations, the closure estimate and the per-particle drift.
The values are recorded as belonging to the current iteration, so that they can afterwards be read
through the accessors of the cache.

The arguments are:
- `cache` — the [`StochasticModelCache`](@ref GBGCloudPhysics.Cache.StochasticModelCache) or [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache) written into.
- `state` — the state just produced.
- `generator` — the generator of the model being advanced.
- `t` — the time [s] the state stands at.

A `Simulation` stores the observables of the initial state when it is built and calls this after
every step. In a loop you write yourself, call it after each `step!`, and after any change of the
state made outside the loop and announced with
[`state_modified!`](@ref GBGCloudPhysics.Cache.state_modified!).

Returns `cache`.
"""
function deposit!(cache::StochasticModelCache, state::StochasticModelState, generator::LangevinGenerator, t)
  # A tracer-carrying state deposited into a cache built without drift slots would advance its
  # sink and never observe it; the mispairing is a construction mistake, named here.
  (state.tracers === nothing) == (cache.fluctuation_drift === nothing) ||
    throw(ArgumentError("this state and this cache disagree about the tracer particles: the state " *
                        (state.tracers === nothing ? "carries none" : "carries them") *
                        " and the cache was built " * (cache.fluctuation_drift === nothing ? "without them" : "with them") *
                        "; build both from the same ensemble"))
  nonstationary = state.tracers !== nothing
  g = take_growth!(cache)
  d = nonstationary ? take_drift!(cache) : nothing
  registers = StochasticModelState(PhaseSamples(g.droplets, nonstationary ? d.droplets : nothing),
                            PhaseSamples(g.ice,      nonstationary ? d.ice      : nothing),
                            nonstationary ? TracerSamples(d.tracers) : nothing)
  r = rhs!(registers, generator, state, t)
  deposit_numbers!(cache, r.mean_s_w, r.mean_s_i, r.mean_r_w_cubed, r.mean_r_i_cubed,
                   nonstationary ? var(state.tracers.fluct_s_w) : NaN)
  deposit_growth!(cache)
  deposit_closure!(cache, r.closure)
  nonstationary && deposit_drift!(cache)
  return cache
end

function deposit!(cache::ParcelCache, state::ParcelState, generator::ParcelGenerator, t)
  deposit_numbers!(cache, _parcel_means(generator, state, t)...)
  deposit_growth!(cache, growth_rates(generator, state, t))
  deposit_jacobian!(cache, growth_jacobian(generator, state, t))
  return cache
end

"""
    empty_closure(generator, state)

An empty closure estimate of the type this model's closure produces: exactly what
[`estimate_closure`](@ref) returns for the [`LangevinGenerator`](@ref) `generator` and an ensemble
shaped like `state`, but with unit-width intervals and zero tables. A cache is built with it,

    StochasticModelCache(state; closure = empty_closure(generator, state))

and the first [`deposit!`](@ref) replaces it with the estimate at that state; nothing reads it in
between. Returns `nothing` under [`StationaryFluctuations`](@ref), which has no closure.
"""
function empty_closure end

empty_closure(::LangevinGenerator{<:Any, StationaryFluctuations}, ::StochasticModelState) = nothing

function empty_closure(generator::LangevinGenerator{<:Any, ConditionalRatesKDE}, x::StochasticModelState)
  p, c = generator.conditions, generator.closure
  T = promote_type(eltype(x.tracers.fluct_s_w), typeof(p.A_2_w))
  lo, hi = -one(T), one(T)
  fluctuations() = Histogram1D(lo, hi, c.bins)
  joint() = Histogram2D(lo, hi, c.bins, zero(T), one(T), 8)
  grid = range(lo, hi, length = c.query_points)
  return KDEConditionalRates(fluctuations(), fluctuations(), fluctuations(), joint(), joint(), one(T), one(T), one(T),
                             grid, zeros(T, c.query_points), zeros(T, c.query_points), T(p.A_2_w), T(p.A_2_i))
end

function empty_closure(generator::LangevinGenerator{<:Any, ConditionalRatesLinear}, x::StochasticModelState)
  p = generator.conditions
  return LinearConditionalRates(promote(zero(eltype(x.droplets.r)), zero(eltype(x.tracers.fluct_s_w)), p.A_2_w, p.A_2_i)...)
end



#####################################################
#        The conditional-rate closure estimates     #
#####################################################

"""
    KDEConditionalRates

The kernel estimate of the conditional condensation and deposition rates at one state of the
ensemble — what [`estimate_closure`](@ref) returns under [`ConditionalRatesKDE`](@ref). The rates
``\\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle``, ``\\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle`` are
tabulated on the query `grid` in `C_w`, `C_i`; [`conditional_sink`](@ref) interpolates them linearly
to a particle's fluctuation, and gives zero outside the grid, where the ensemble has no data. The
histograms the tabulation was computed from are kept as well, with their bandwidths, so that
further quantities can still be evaluated from them with the readout functions of the
`GBGStreamingStatistics` package, which is where the histogram types come from. For instance
`conditional_expectation_with_standard_error(closure.droplets_joint, identity, s; h = closure.h_w)`,
that package's readout, gives the conditional mean radius with its standard error.

# Fields
- `tracers`, `droplets`, `ice` — the `GBGStreamingStatistics.Histogram1D` of each population's
  fluctuations, over one common interval.
- `droplets_joint`, `ice_joint` — the `GBGStreamingStatistics.Histogram2D` of the
  (fluctuation, radius) pairs.
- `h_tracers`, `h_w`, `h_i` — the normal-reference bandwidths of the three fluctuation histograms.
- `grid` — the query grid; `C_w`, `C_i` — the rates tabulated on it.
- `A_2_w`, `A_2_i` — the coefficients with which the two rates enter the supersaturation sink.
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

The linear (Gaussian-closure) estimate of the conditional rates at one state of the ensemble —
what [`estimate_closure`](@ref) returns under [`ConditionalRatesLinear`](@ref): the regression slopes
``\\langle C_\\phi' s_\\text{w}' \\rangle / \\langle s_\\text{w}'^2 \\rangle`` of the two phases, so
that ``\\langle C_\\phi' \\mid s_\\text{w}' \\rangle \\approx \\texttt{slope}_\\phi\\, s_\\text{w}'``.

# Fields
- `slope_w`, `slope_i` — the regression slopes of the condensation and deposition rates.
- `A_2_w`, `A_2_i` — the coefficients with which the two rates enter the supersaturation sink.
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
ensemble `state` (an [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState)) at the parcel-mean
supersaturations `s_w`, `s_i`: a [`KDEConditionalRates`](@ref) under
[`ConditionalRatesKDE`](@ref), a [`LinearConditionalRates`](@ref) under
[`ConditionalRatesLinear`](@ref), and `nothing` under [`StationaryFluctuations`](@ref), whose
fluctuations have no such sink. The estimate is made afresh at every stage of a step, and
[`deposit!`](@ref) stores the one belonging to the state at the end of the step.

The arguments are:
- `generator` — the [`LangevinGenerator`](@ref); its closure selects the estimator.
- `state` — the ensemble the estimate is drawn from.
- `s_w`, `s_i` — the parcel-mean supersaturations at that state."""
function estimate_closure end

estimate_closure(::LangevinGenerator{<:Any, StationaryFluctuations}, x::StochasticModelState, s_w, s_i) = nothing

function estimate_closure(generator::LangevinGenerator{<:Any, ConditionalRatesKDE}, x::StochasticModelState, s_w, s_i)
  p = generator.conditions
  return conditional_condensation_rates(generator.closure, x.droplets.r, x.ice.r, x.droplets.fluct_s_w,
                                        x.ice.fluct_s_w, x.tracers.fluct_s_w, s_w, s_i, p)
end

function estimate_closure(generator::LangevinGenerator{<:Any, ConditionalRatesLinear}, x::StochasticModelState, s_w, s_i)
  p = generator.conditions
  slope_w, slope_i = linear_conditional_condensation_rate_factors(x.droplets.r, x.ice.r, x.droplets.fluct_s_w,
                                                                  x.ice.fluct_s_w, x.tracers.fluct_s_w, s_w, s_i, p)
  return LinearConditionalRates(promote(slope_w, slope_i, p.A_2_w, p.A_2_i)...)
end

"""
    conditional_sink(closure, s)

The sink that the `closure` for the conditional rates (a [`KDEConditionalRates`](@ref) or a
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

Write into the fluctuation arrays of `dstate` the drift
``-\\texttt{conditional\\_sink}(\\texttt{closure}, s_\\text{w}')`` that the conditional rates exert on
every droplet, ice particle and tracer of `state` (an
[`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState)), for the
[`LangevinGenerator`](@ref) `generator` and the `closure` estimated at that state by
[`estimate_closure`](@ref). The linear relaxation is **not** included — a scheme advances it exactly
with [`relaxation_rate`](@ref). Under [`StationaryFluctuations`](@ref) there is no such sink and
this does nothing. Returns `dstate`.

The arguments are:
- `dstate` — the arrays written into (the fluctuation arrays).
- `generator` — the [`LangevinGenerator`](@ref).
- `state` — the ensemble whose fluctuations the sink is evaluated at.
- `closure` — the estimate [`estimate_closure`](@ref) returned for that state."""
function fluctuation_sink! end

fluctuation_sink!(d::StochasticModelState, ::LangevinGenerator{<:Any, StationaryFluctuations}, x::StochasticModelState, closure) = d

function fluctuation_sink!(d::StochasticModelState, ::LangevinGenerator, x::StochasticModelState, closure)
  d.droplets.fluct_s_w .= .-conditional_sink.(Ref(closure), x.droplets.fluct_s_w)
  d.ice.fluct_s_w      .= .-conditional_sink.(Ref(closure), x.ice.fluct_s_w)
  d.tracers.fluct_s_w  .= .-conditional_sink.(Ref(closure), x.tracers.fluct_s_w)
  return d
end


# The population's two moments the closure needs: ⟨r⟩ and ⟨r s⟩ with s the total supersaturation
# the particle sees — one fused pass, no temporaries. An evaporated particle has r = 0 and
# contributes nothing, by the arithmetic.
function _radius_moments(radii, fluct, mean_s, factor)
  T = eltype(radii)
  sum_r = zero(T); sum_rs = zero(T)
  @inbounds for i in eachindex(radii, fluct)
    r = radii[i]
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
  r_w_max = T(maximum(r_w))
  r_i_max = T(maximum(r_i))
  droplets_joint = Histogram2D(lo, hi, nbins, zero(T), max(r_w_max, eps(T)) * (1 + T(1e-3)), 8)
  ice_joint      = Histogram2D(lo, hi, nbins, zero(T), max(r_i_max, eps(T)) * (1 + T(1e-3)), 8)
  observe_pairs!(droplets_joint, fluct_s_w_w, r_w)
  observe_pairs!(ice_joint,      fluct_s_w_i, r_i)
  h_t = T(bandwidth(tracers)); h_w = T(bandwidth(droplets)); h_i = T(bandwidth(ice))

  var"⟨r_w⟩", var"⟨r_w s_w⟩" = _radius_moments(r_w, fluct_s_w_w, mean_s_w, one(T))
  var"⟨r_i⟩", var"⟨r_i s_i⟩" = _radius_moments(r_i, fluct_s_w_i, mean_s_i, T(p.A_4))
  prefactor_C_w = 4 * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w * π            # π last: the product stays in the conditions' type
  prefactor_C_i = 4 * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i * π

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
function _condensation_slope(radii, fluct, mean_s, factor, pref, variance)
  T = eltype(radii)
  sum_C = zero(T); sum_Cs = zero(T); sum_s = zero(T)
  @inbounds for i in eachindex(radii, fluct)
    C = pref * radii[i] * (mean_s + factor * fluct[i])
    sum_C += C; sum_Cs += C * fluct[i]; sum_s += fluct[i]
  end
  N = length(radii)
  return (sum_Cs / N - sum_C / N * sum_s / N) / variance
end

# Linear (Gaussian-closure) approximation of the conditional rates: the regression slopes
# ⟨C' s_w'⟩ / ⟨s_w'²⟩ used by the fast condensation model.
function linear_conditional_condensation_rate_factors(r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w,  mean_s_w, mean_s_i, p)
  var"⟨s_w'²⟩" = var(fluct_s_w)
  slope_w = _condensation_slope(r_w, fluct_s_w_w, mean_s_w, one(mean_s_w), 4 * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w * π, var"⟨s_w'²⟩")
  slope_i = _condensation_slope(r_i, fluct_s_w_i, mean_s_i, p.A_4,            4 * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i * π, var"⟨s_w'²⟩")
  return slope_w, slope_i
end

end # module Generator
