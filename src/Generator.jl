"""
    Generator

The right-hand side of a model's equations, evaluated at a state. A generator holds everything a
simulation needs that does not change with the state — the reference state, the thermodynamic
coefficients evaluated there, the growth laws and their multipliers, the model — with the
statistics of the turbulent fluctuations a Langevin model assumes — and the conserved
supersaturation invariant fixed by the initial state — and computes from them the growth of every particle, the mean supersaturation
in closed form, the turbulent closure and the sink on the fluctuations. A time-stepping scheme asks
for these numbers and does only the arithmetic of its stages.

The parcel model uses a [`ParcelGenerator`](@ref) and the Langevin models a
[`LangevinGenerator`](@ref); both hold the physical constants and material properties in a
[`Conditions`](@ref) struct.

- Growth and its derivatives: [`growth_rates`](@ref), [`stage_growth_rates`](@ref),
  [`growth_jacobian`](@ref), [`growth_rhs!`](@ref).
- The Langevin right-hand side and the dynamics of the fluctuations: [`rhs!`](@ref),
  [`fluctuation_transition`](@ref), [`relaxation_rate`](@ref), [`noise_amplitude`](@ref),
  [`fluctuation_sink!`](@ref), [`conditional_sink`](@ref).
- The models: [`ParcelModel`](@ref), [`StationaryLangevin`](@ref), [`NonstationaryLangevin`](@ref).
- The turbulent closures and the estimates they produce: [`ConditionalRatesKDE`](@ref), [`ConditionalRatesLinear`](@ref), [`estimate_closure`](@ref),
  [`KDEConditionalRates`](@ref), [`LinearConditionalRates`](@ref).
- Storing the observables of a step: [`deposit!`](@ref), [`empty_closure`](@ref).

A direct numerical simulation is the [`DNS`](@ref) model, with a [`DNSGenerator`](@ref): the
resolved flow's right-hand side, the cloud's [`Conditions`](@ref), and the coupling between the
particles and the supersaturation field.
- [`FlowConditions`](@ref) — the physical conditions of the resolved flow (the viscosity, the scalar
  diffusivity, the forcings).
- [`ResolvedGenerator`](@ref) — those conditions with the working arrays the right-hand side is
  assembled in.
- [`prepare!`](@ref) — open a step: advance the forcings' internal state.
- [`velocity_rhs!`](@ref), [`scalar_rhs!`](@ref) — the explicit right-hand sides (each dealiased term
  plus its additive forcing source) at a stage state.
- [`velocity_integrating_factor`](@ref), [`scalar_integrating_factor`](@ref) — each field's viscous
  or diffusive integrating factor, with any linear forcing rate folded in.
- [`finalize!`](@ref) — apply the post-step forcing projections.
- [`particle_growth_rates!`](@ref), [`add_supersaturation_depletion!`](@ref),
  [`add_depletion_linear_term!`](@ref) — the coupling of the particles and the supersaturation field.
"""
module Generator

using Statistics: mean, var
using GBGStreamingStatistics: Histogram1D, Histogram2D, observe!, observe_pairs!, density, conditional_mean, bandwidth
using GBGPeriodicFields

import ..Thermodynamics
using ..Processes: DiffusionalGrowth, growth_rate
using ..SimulationDomain: FixedDomain, DealiasingStrategy, TwoThirds, HouLi, PhaseShift, _real_type,
                          new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical
using ..State: ParcelState, PhaseSample, LangevinState, PhaseParticles, DNSState
using ..Observables: mean_s_w, mean_cubed_radius, vorticity_physical!, liquid_water_mixing_ratio, ice_water_mixing_ratio,
                     mean_ice_supersaturation, supersaturation_invariant
import ..Observables: mean_water_supersaturation
import ..Cache: growth_rates, growth_jacobian
using ..Cache: LangevinCache, ParcelCache, take_growth!, take_drift!, deposit_growth!, deposit_closure!, deposit_drift!,
               deposit_numbers!, deposit_jacobian!
using ..Forcing: AbstractForcing, DeferredForcing, NoForcing, VarianceController, steady_linear_rate, project_forcing!,
                 prepare_forcing!, add_forcing_source!, _stated_state, _stated_variance

export Conditions, ParcelModel, StationaryLangevin, NonstationaryLangevin,
       ParcelGenerator, LangevinGenerator,
       ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, stage_growth_rates, growth_jacobian, rhs!, fluctuation_transition, noise_correction,
       growth_rhs!, relaxation_rate, noise_amplitude, estimate_closure, fluctuation_sink!, conditional_sink,
       deposit!, empty_closure,
       FlowConditions, ResolvedGenerator,
       prepare!, velocity_rhs!, scalar_rhs!, velocity_integrating_factor, scalar_integrating_factor, finalize!,
       DNS, DNSGenerator, particle_growth_rates!, add_supersaturation_depletion!, add_depletion_linear_term!


#####################################################
#                  The conditions                   #
#####################################################

"""
    Conditions(; p_0, T_0, s_w_0, droplet_growth = DiffusionalGrowth(),
               ice_growth = DiffusionalGrowth(), λ_3_w = 1, λ_3_i = 1, λ_2_w = 1,
               λ_2_i = 1)
    Conditions(p_0, T_0, s_w_0, droplet_growth, ice_growth,
               λ_3_w, λ_3_i, λ_2_w, λ_2_i)

The coefficients and material properties a simulation computes with: the reference state, the
growth laws of the droplets and of the ice, four dimensionless multipliers, and the
thermodynamic coefficients evaluated once at the reference state. Every number is stored in
`Float64`; a computation in another floating-point type converts a coefficient where it meets the
state. Nothing stored here depends on the state, and nothing on the model; the concentrations and
the updraft are the state's.

The arguments are:
- `p_0`, `T_0`, `s_w_0` — the reference pressure [Pa], temperature [K] and supersaturation over
  water at which the coefficients are evaluated.
- `droplet_growth`, `ice_growth` — the growth laws of the droplets and of the ice particles, each a
  [`DiffusionalGrowth`](@ref GBGCloudPhysics.Processes.DiffusionalGrowth).
- `λ_3_w`, `λ_3_i` — dimensionless multipliers of ``A_{3,\\text{w}}`` and ``A_{3,\\text{i}}`` in the
  growth of the droplets and of the ice; 1 is the physical value.
- `λ_2_w`, `λ_2_i` — dimensionless multipliers of ``A_{2,\\text{w}}`` and ``A_{2,\\text{i}}`` in the
  supersaturation sink of the droplets and of the ice; 1 is the physical value.

Two of the thermodynamic coefficients carry the phase change and are worth naming: ``A_3`` [m²/s]
sets how fast a particle grows by vapor diffusion, and ``A_2`` the rate at which the growing
particles deplete the supersaturation. The stored ``A_2`` and ``A_3`` are the thermodynamic ones;
the multipliers are applied where the coefficients are used, never folded into them.

The constructor rejects a non-finite reference state and a negative or non-finite
multiplier, naming the argument and the value in the error. The keyword form takes the reference
state and defaults the rest to the physical laws and multipliers; the positional form takes every
argument. One `Conditions` value describes one cloud for every model: pass the same value to the
[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) of each.

# Examples
```julia
conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)   # 700 hPa, −15 °C
slow_ice   = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, λ_3_i = 0.5)
```

# Fields
- `p_0`, `T_0`, `s_w_0`, `droplet_growth`, `ice_growth`, `λ_3_w`, `λ_3_i`, `λ_2_w`, `λ_2_i` — as
  above.
- `A_1`, `A_2_w`, `A_2_i`, `A_3_w`, `A_3_i`, `A_4` — the coefficients of the supersaturation
  equation at the reference state ([`A_1`](@ref GBGCloudPhysics.Thermodynamics.A_1),
  [`A_2_w`](@ref GBGCloudPhysics.Thermodynamics.A_2_w), [`A_2_i`](@ref GBGCloudPhysics.Thermodynamics.A_2_i),
  [`A_3_w`](@ref GBGCloudPhysics.Thermodynamics.A_3_w), [`A_3_i`](@ref GBGCloudPhysics.Thermodynamics.A_3_i),
  [`A_4`](@ref GBGCloudPhysics.Thermodynamics.A_4)).
- `ρ_0`, `ν`, `ϰ` — the density [kg/m³], kinematic viscosity [m²/s] and vapor diffusivity [m²/s] of
  the air at the reference state.
- `ρ_w`, `ρ_i`, `g` — the densities of liquid water and of ice [kg/m³] and the gravitational
  acceleration [m/s²].
"""
struct Conditions{DG, IG}
  p_0            :: Float64
  T_0            :: Float64
  s_w_0          :: Float64
  droplet_growth :: DG
  ice_growth     :: IG
  λ_3_w          :: Float64
  λ_3_i          :: Float64
  λ_2_w          :: Float64
  λ_2_i          :: Float64
  A_1            :: Float64
  A_2_w          :: Float64
  A_2_i          :: Float64
  A_3_w          :: Float64
  A_3_i          :: Float64
  A_4            :: Float64
  ρ_0            :: Float64
  ν              :: Float64
  ϰ              :: Float64
  ρ_w            :: Float64
  ρ_i            :: Float64
  g              :: Float64
  function Conditions(p_0::Real, T_0::Real, s_w_0::Real, droplet_growth::DG, ice_growth::IG,
                      λ_3_w::Real, λ_3_i::Real, λ_2_w::Real, λ_2_i::Real) where {DG, IG}
    isfinite(p_0) && p_0 > 0 || throw(ArgumentError("`p_0` must be a positive, finite pressure [Pa], got $p_0"))
    isfinite(T_0) && T_0 > 0 || throw(ArgumentError("`T_0` must be a positive, finite temperature [K], got $T_0"))
    isfinite(s_w_0) || throw(ArgumentError("`s_w_0` must be finite, got $s_w_0"))
    for (name, λ) in (("λ_3_w", λ_3_w), ("λ_3_i", λ_3_i), ("λ_2_w", λ_2_w), ("λ_2_i", λ_2_i))
      isfinite(λ) && λ ≥ 0 || throw(ArgumentError("`$name` must be a non-negative, finite multiplier, got $λ"))
    end
    p, T, s = Float64(p_0), Float64(T_0), Float64(s_w_0)
    # The coefficients from the relations themselves, at the reference state, in Float64: the
    # numbers `thermodynamic_parameters` gives at the same arguments, bit for bit.
    return new{DG, IG}(p, T, s, droplet_growth, ice_growth,
                       Float64(λ_3_w), Float64(λ_3_i), Float64(λ_2_w), Float64(λ_2_i),
                       Float64(Thermodynamics.A_1(T, s)), Float64(Thermodynamics.A_2_w(p, T, s)),
                       Float64(Thermodynamics.A_2_i(p, T, s)), Float64(Thermodynamics.A_3_w(p, T)),
                       Float64(Thermodynamics.A_3_i(p, T)), Float64(Thermodynamics.A_4(T)),
                       Float64(Thermodynamics.ρ_a(p, T)), Float64(Thermodynamics.ν(p, T)), Float64(Thermodynamics.ϰ(p, T)),
                       Float64(Thermodynamics.ρ_w), Float64(Thermodynamics.ρ_i), Float64(Thermodynamics.g))
  end
end

# The keyword form carries the defaults, as HT's `FlowConditions` has both forms: the physical
# laws and multipliers, the reference state required.
Conditions(; p_0, T_0, s_w_0, droplet_growth = DiffusionalGrowth(), ice_growth = DiffusionalGrowth(),
           λ_3_w = 1, λ_3_i = 1, λ_2_w = 1, λ_2_i = 1) =
  Conditions(p_0, T_0, s_w_0, droplet_growth, ice_growth, λ_3_w, λ_3_i, λ_2_w, λ_2_i)

# The conditions' numbers in the element type `T` of the state they meet, the multipliers among
# them: what a verb computes with. The laws are passed through as they are.
_typed(p::Conditions, ::Type{T}) where {T} =
  (A_1 = T(p.A_1), A_2_w = T(p.A_2_w), A_2_i = T(p.A_2_i), A_3_w = T(p.A_3_w), A_3_i = T(p.A_3_i),
   A_4 = T(p.A_4), ρ_0 = T(p.ρ_0), ρ_w = T(p.ρ_w), ρ_i = T(p.ρ_i), g = T(p.g),
   λ_3_w = T(p.λ_3_w), λ_3_i = T(p.λ_3_i), λ_2_w = T(p.λ_2_w), λ_2_i = T(p.λ_2_i),
   droplet_growth = p.droplet_growth, ice_growth = p.ice_growth)


#####################################################
#                 The parcel generator              #
#####################################################

"""
    ParcelGenerator(conditions, model, s_w_inv)

The right-hand side of the parcel model under `conditions` (a [`Conditions`](@ref)), with the
well-mixed, monodisperse assumptions of a parcel: every particle sees the same air. Besides the
coefficients and material properties and the model value `model` (a [`ParcelModel`](@ref), which
states how the run is computed), it holds the one number the initial state fixes,
`s_w_inv`, the conserved combination of the mean supersaturation and the condensed water and ice
([`supersaturation_invariant`](@ref GBGCloudPhysics.Observables.supersaturation_invariant) of the
initial state), in the floating-point type of the run. A [`Simulation`](@ref
GBGCloudPhysics.SimulationRun.Simulation) builds it.

# Fields
- `conditions`: the [`Conditions`](@ref).
- `model`: the [`ParcelModel`](@ref).
- `s_w_inv`: the conserved supersaturation combination ``s_{\\text{w},\\text{inv}}``; the mean
  supersaturation at any later state is the closed form from it
  ([`mean_water_supersaturation`](@ref GBGCloudPhysics.Observables.mean_water_supersaturation)).
"""
struct ParcelGenerator{C <: Conditions, M, T}
  conditions :: C
  model      :: M
  s_w_inv    :: T
end

# The mean supersaturation over water at a parcel state or a trial stage: the closed form of the
# budget at the state's radii, concentrations and height, the state's own `s_w` not read. The
# scheme completes every stage and every new state with it.
function mean_water_supersaturation(generator::ParcelGenerator, x::ParcelState)
  p = generator.conditions
  return mean_water_supersaturation(generator.s_w_inv, liquid_water_mixing_ratio(x.n_w, x.r_w, p),
                                    ice_water_mixing_ratio(x.n_i, x.r_i, p), x.h, p)
end


# The one growth kernel of every rung, in the variable diffusional growth is linear in: the
# constitutive law *is* ∂ₜ r² = λ_3 · growth_rate(law, A_3, s, r), where the total
# supersaturation `s` already includes the local fluctuation. For the bare law this is 2 A_3 s —
# independent of r, so r² is exactly linear in t at frozen s and the growth carries no stiffness at
# all; the 1/r² blow-up of the retired log-radius formulation was an artefact of that coordinate
# (decision 22), and so was the cutoff radius that guarded it (decision 23). A particle that has
# evaporated completely sits at r = 0 and does not grow again: the one condition here is a modelling
# statement (nothing is left to grow on), not a length.
dr²dt(law, λ_3, A_3, s, r) = r > 0 ? λ_3 * growth_rate(law, A_3, s, r) : zero(r)

# The parcel-mean supersaturations over water and ice of a state: its own over water, and the one
# over ice that follows from it.
_parcel_means(generator::ParcelGenerator, state::ParcelState) =
  (state.s_w, mean_ice_supersaturation(state.s_w, generator.conditions.A_4))

"""
    growth_rates(generator, state)

The parcel-mean growth ``\\mathrm{d}r^2 / \\mathrm{d}t`` [m²/s] of the droplet and ice radii held in
`state` (a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)), for the
[`ParcelGenerator`](@ref) `generator`, at the state's mean supersaturation over water and the one
over ice that follows from it. Each phase's rate is
the growth scaling factor of its process times the constitutive
[`growth_rate`](@ref GBGCloudPhysics.Processes.growth_rate) of its law, and is zero for a phase
that has evaporated or sublimated completely (``r = 0``). Returns the named tuple
`(; droplets, ice)` of the two rates.

The arguments are:
- `generator` — the [`ParcelGenerator`](@ref).
- `state` — the [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) the growth is evaluated at.

Diffusional growth is linear in ``r^2``, which is why the rate is given in that variable: it is the
one the schemes advance and the one the parcel solution interpolates in. The radial velocity
``\\mathrm{d}r/\\mathrm{d}t = (\\mathrm{d}r^2/\\mathrm{d}t)/(2r)`` is never formed, being singular
where a particle vanishes.
"""
function growth_rates(generator::ParcelGenerator, state::ParcelState{T}) where {T}
  p = _typed(generator.conditions, T)
  s_w, s_i = _parcel_means(generator, state)
  return (droplets = dr²dt(p.droplet_growth, p.λ_3_w, p.A_3_w, s_w, state.r_w),
          ice      = dr²dt(p.ice_growth,     p.λ_3_i, p.A_3_i, s_i, state.r_i))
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

# One phase's growth f = dr²dt = k g(s, r) (k the multiplier λ_3) differentiated at a state with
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
    stage_growth_rates(generator, stage, start)

The growth ``\\mathrm{d}r^2 / \\mathrm{d}t`` [m²/s] at an intermediate stage of a step — `stage`, a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) whose radii may have been clipped to zero
from a negative ``r^2`` that the stage proposed, and whose mean supersaturation is the closed form
at its radii and height — for the step that began at `start`, for the [`ParcelGenerator`](@ref)
`generator`. Returns `(; droplets, ice)`.

The arguments are:
- `generator` — the [`ParcelGenerator`](@ref).
- `stage` — the intermediate [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState), radii clipped to zero where the stage overshot.
- `start` — the state the step began at; a phase present there keeps its law through the stage.

A phase that is present at the start of the step keeps its growth law throughout the step, even
where a stage has overshot zero: continuing ``r^2(t)`` linearly past the crossing keeps the step
free of a kink, so that complete evaporation can be located as a simple sign change of ``r^2``. A
phase already gone at the start (``r = 0`` in `start`) stays at zero. [`growth_rates`](@ref)
applies the same law to a state, where a vanished phase is instead held at zero.
"""
function stage_growth_rates(generator::ParcelGenerator, stage::ParcelState{T}, start::ParcelState) where {T}
  p = _typed(generator.conditions, T)
  s_w, s_i = _parcel_means(generator, stage)
  continued(law, k, A_3, s, r, alive) = alive ? k * growth_rate(law, A_3, s, r) : zero(r)
  return (droplets = continued(p.droplet_growth, p.λ_3_w, p.A_3_w, s_w, stage.r_w, start.r_w > 0),
          ice      = continued(p.ice_growth,     p.λ_3_i, p.A_3_i, s_i, stage.r_i, start.r_i > 0))
end

"""
    growth_jacobian(generator, state)

The Jacobian of the parcel's growth ([`growth_rates`](@ref)) with respect to
``(r_\\text{w}^2, r_\\text{i}^2)`` and the height ``h``, at `state` (a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)), for the [`ParcelGenerator`](@ref)
`generator` — the derivatives a linearly-implicit scheme needs. Returns the named tuple
`(; ww, wi, iw, ii, h_w, h_i)`: the four entries ``\\partial f_\\phi / \\partial r_\\psi^2`` and
the two ``\\partial f_\\phi / \\partial h``, which a scheme multiplies by the updraft
``u_\\text{vert}`` for the explicit time derivative.

The coupling runs through the closed-form supersaturation: with
``f_\\phi = k_\\phi\\, g_\\phi(s_\\phi, r_\\phi)`` and ``\\langle s_\\text{w} \\rangle`` a function of
both cubed radii and of ``h`` (``\\partial \\langle s_\\text{w} \\rangle / \\partial h = A_1 g``),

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
or accommodation corrections are present. A phase that has vanished (``r = 0``) has a zero row.

In this variable the uncorrected law's diagonal entry is exactly minus the phase relaxation rate,
``\\partial f_\\text{w} / \\partial r_\\text{w}^2 = -4\\pi (\\rho_\\text{w}/\\rho_0) A_{2,\\text{w}} A_{3,\\text{w}} n_\\text{w} r_\\text{w} = -1/\\tau_\\text{phase}``,
of order ``10^{-2}\\,\\text{s}^{-1}`` and *decreasing* as a droplet shrinks — the growth carries no
stiffness of its own; the linearly-implicit treatment is kept for the genuine stiffness the Kelvin
term brings near activation.
"""
function growth_jacobian(generator::ParcelGenerator, state::ParcelState{T}) where {T}
  p = _typed(generator.conditions, T)
  s_w, s_i = _parcel_means(generator, state)
  ∂s_w, ∂r²_w = _growth_partials(p.droplet_growth, p.λ_3_w, p.A_3_w, s_w, state.r_w)
  ∂s_i, ∂r²_i = _growth_partials(p.ice_growth,     p.λ_3_i, p.A_3_i, s_i, state.r_i)
  σ_w = -2 * (p.λ_2_w * p.A_2_w) * p.ρ_w / p.ρ_0 * state.n_w * state.r_w * π      # ∂⟨s_w⟩/∂r_w²  (π last: `2π` alone would be Float64)
  σ_i = -2 * (p.λ_2_i * p.A_2_i) * p.ρ_i / p.ρ_0 * state.n_i * state.r_i * π      # ∂⟨s_w⟩/∂r_i²
  forcing = p.A_1 * p.g                                            # ∂⟨s_w⟩/∂h
  return (ww = ∂s_w * σ_w + ∂r²_w,         wi = ∂s_w * σ_i,
          iw = ∂s_i * p.A_4 * σ_w,         ii = ∂s_i * p.A_4 * σ_i + ∂r²_i,
          h_w = ∂s_w * forcing,            h_i = ∂s_i * p.A_4 * forcing)
end


#####################################################
#     The Langevin generator and its closures       #
#####################################################

"""
    ConditionalRatesKDE(; bins = 256, query_points = 64)

The full closure of the nonstationary Langevin model: the conditional condensation and deposition
rates ``\\langle C_\\phi' \\mid s_\\text{w}' \\rangle`` are estimated from the particle ensemble by
kernel smoothing of the statistics of the particles' condensation rates given their fluctuation. The formulas are given with
[`NonstationaryLangevin`](@ref GBGCloudPhysics.Generator.NonstationaryLangevin).

At every state the fluctuations of the tracers, the droplets and the ice are each accumulated into
a `Histogram1D` of the `GBGStreamingStatistics` package over a common interval — the range of the
data, in `bins` bins — and the (fluctuation, condensation rate) pairs of the two condensed phases
each into a `Histogram2D`, a particle's condensation rate being what its own growth law takes from
the vapour. The marginal densities and the conditional mean rates are then evaluated from those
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
[`NonstationaryLangevin`](@ref GBGCloudPhysics.Generator.NonstationaryLangevin). The
estimate at a given state is a [`LinearConditionalRates`](@ref).
"""
struct ConditionalRatesLinear end

#####################################################
#                    The models                     #
#####################################################

# A model value holds what its model assumes, the parameters of its equations and how a run of it
# is computed. Every number is held in Float64, as the conditions' are; the run's element type is
# the model's `element_type`. The keyword constructors, whose defaults are the schemes, are in
# `Propagator`, which defines the schemes.

"""
    ParcelModel(; integration_scheme = RosenbrockW34(), reltol = 1e-6, abstol = 1e-12,
                element_type = Float64)

The well-mixed parcel model: one mean droplet radius and one mean ice radius, growing in the
parcel-mean supersaturations over water and over ice with no turbulent fluctuations. The mean
supersaturation is not integrated but recovered at each instant from a conserved combination of
supersaturation and condensed water, leaving the two radii as the only integrated variables, which
the scheme advances as ``r^2``; the run locates the instant a phase evaporates completely. A phase
is described by one radius: a population given by its radii is refused, since one radius in
their place would keep the water and change the sink. The model follows no individual particle,
so a phase's `number_of_particles` is not read.

The arguments are:
- `integration_scheme` — the scheme, by default the linearly implicit
  [`RosenbrockW34`](@ref GBGCloudPhysics.Propagator.RosenbrockW34) under embedded-error step-size
  control.
- `reltol`, `abstol` — the relative and the absolute [m] tolerance the step-size control judges
  the scheme's embedded error estimate against; positive.
- `element_type` — the floating-point type the run is carried out in, `Float64` or `Float32`.

# Examples
```julia
conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
air        = GasPhase(s_w = 0.0)
droplets   = CondensedPhase(n = 20e6, r = 5e-6)
ice        = CondensedPhase(n = 0.1e6, r = 1e-6)

sim = Simulation(ParcelModel(); conditions, air, droplets, ice)
glaciated = GlaciationCriterion(; ice_fraction = 1)
run!(sim) do sim; !glaciated(sim) end             # to glaciation
current_time(sim)                                 # the glaciation time [s]

precise = ParcelModel(reltol = 1e-8, abstol = 1e-14)
```
"""
struct ParcelModel{S, T}
  integration_scheme :: S
  reltol             :: Float64
  abstol             :: Float64
  element_type       :: Type{T}
  function ParcelModel(integration_scheme::S, reltol::Real, abstol::Real, element_type::Type{T}) where {S, T}
    isfinite(reltol) && reltol > 0 || throw(ArgumentError("`reltol` must be a positive, finite tolerance, got $reltol"))
    isfinite(abstol) && abstol > 0 || throw(ArgumentError("`abstol` must be a positive, finite tolerance [m], got $abstol"))
    return new{S, _element_type(element_type)}(integration_scheme, Float64(reltol), Float64(abstol), element_type)
  end
end

# The run's floating-point type: a concrete IEEE type, the two the package is tested in.
_element_type(::Type{T}) where {T <: Union{Float32, Float64}} = T
_element_type(T) = throw(ArgumentError("`element_type` must be `Float64` or `Float32`, got $T"))

_positive_time(value, name) = isfinite(value) && value > 0 ? Float64(value) :
  throw(ArgumentError("`$name` must be a positive, finite time [s], got $value"))

"""
    StationaryLangevin(; var_s_w, τ_s_w, dt, integration_scheme = IFHeun(),
                       element_type = Float64)

The Stationary Langevin Model (SLM), in which the turbulent supersaturation fluctuations are
statistically stationary — of fixed variance, unaffected by the phase change. The model follows a
sample of droplets and ice particles, and evolves each particle's radius together with the
supersaturation fluctuation along its trajectory, an Ornstein–Uhlenbeck process of variance
``\\sigma_{s_\\text{w}}^2`` and autocorrelation time ``\\tau_{s_\\text{w}}``. The sample sizes
are the phases' own, `number_of_particles` of each
[`CondensedPhase`](@ref GBGCloudPhysics.State.CondensedPhase) (or the number of radii it gives);
they need not be the physical particle numbers, which enter only through the concentrations: they
set how well the size distributions are sampled.

The arguments are:
- `var_s_w` — the variance ``\\sigma_{s_\\text{w}}^2`` of the supersaturation fluctuations;
  non-negative, zero being the well-mixed limit in which every particle sees the mean.
- `τ_s_w` — their Lagrangian autocorrelation time ``\\tau_{s_\\text{w}}`` [s]; positive.
- `dt` — the fixed timestep [s].
- `integration_scheme` — the scheme the run steps with,
  [`IFHeun`](@ref GBGCloudPhysics.Propagator.IFHeun) or
  [`IFEuler`](@ref GBGCloudPhysics.Propagator.IFEuler).
- `element_type` — the floating-point type the run is carried out in, `Float64` or `Float32`.

# Examples

```julia
using GBGCloudPhysics, Statistics

# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water
conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
air        = GasPhase(s_w = 0.0)                              # no updraft
droplets   = CondensedPhase(n = 20e6, r = 5e-6, number_of_particles = 10^4)
ice        = CondensedPhase(n = 0.1e6, r = 1e-6, number_of_particles = 10^3)

model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.01)  # 2 %, 60 s
sim   = Simulation(model; conditions, air, droplets, ice)

t, r_w, r_i = Float64[], Float64[], Float64[]
every_second = every_steps(100)
run!(sim) do sim
  if every_second(sim)
    push!(t, current_time(sim))
    push!(r_w, mean(sim.state.droplets.r) / 1e-6)  # ⟨r_w⟩ [μm]
    push!(r_i, mean(sim.state.ice.r) / 1e-6)       # ⟨r_i⟩ [μm]
  end
  return current_time(sim) < 350.0
end
```

The callback reads every sampled radius off the state and keeps the droplet and the ice mean
radii, in micrometres, once a second of the run. Drawing them takes
`Plots`, `LaTeXStrings` and the `PGFPlotsX` backend, none of them dependencies of this package:

```julia
using Plots, LaTeXStrings
pgfplotsx()

label_w = L"\$\\langle r_\\mathrm{w} \\rangle\$, [\$\\mu\$m]"
label_i = L"\$\\langle r_\\mathrm{i} \\rangle\$, [\$\\mu\$m]"

plot(t, [r_w, r_i], label = [label_w label_i], legend = :topleft,
  xlabel = L"\$t\$, [s]", xlims = (0, 350), ylims = (0, 60), size = (640, 480))

savefig("stationary_langevin_solution.svg")
```

This should result in the following plot:

![Stationary Langevin Model radii plot](stationary_langevin_solution.svg)

# The Stationary Langevin Model

The Stationary Langevin Model (SLM) assumes a statistically stationary state of turbulent
supersaturation fluctuations, which is unaffected by the phase change of droplets and ice
particles. In particular, both the variance ``\\sigma_{s_\\text{w}}^2 = \\langle s_\\text{w}'^2 \\rangle`` and its dissipation rate ``\\varepsilon_{s_\\text{w}}`` are constant in time, and ``s_\\text{w}'`` is Gaussian-distributed. Turbulent fluctuations do, however, affect the growth of droplets and ice particles; in that regard the particle dynamics is enslaved to that of supersaturation fluctuations. Below we list the SLM equations. The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics)

The parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle`` and ``\\langle s_\\text{i} \\rangle`` over water and ice evolve as

```math
\\begin{aligned}
  \\frac{\\mathrm{d} \\langle s_\\text{w} \\rangle}{\\mathrm{d} t}
  &= A_1 g u_\\text{vert} - A_{2, \\text{w}} \\langle C_\\text{w} \\rangle - A_{2, \\text{i}} \\langle C_\\text{i} \\rangle, \\\\
  \\langle s_\\text{i} \\rangle
  &= A_4 (\\langle s_\\text{w} \\rangle + 1) - 1.
\\end{aligned}
```

The parcel-mean condensation and deposition rates ``\\langle C_\\text{w} \\rangle`` and ``\\langle C_\\text{i} \\rangle`` are computed as
```math
  \\langle C_\\text{w} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} \\langle n_\\text{w} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{w}^3 \\rangle}{\\mathrm{d}t}, \\qquad
  \\langle C_\\text{i} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{i}}{\\rho_0} \\langle n_\\text{i} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{i}^3 \\rangle}{\\mathrm{d}t},
```

using the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle`` and ``\\langle r_\\text{i}^3 \\rangle`` of droplets and ice particles. Those are calculated over ``N_\\text{w}`` droplets and ``N_\\text{i}`` ice particles:

```math
\\langle r_\\text{w}^3 \\rangle = \\frac{1}{N_\\text{w}} \\sum_{\\alpha = 1}^{N_\\text{w}} r_{\\text{w}, \\alpha}^3 \\quad
\\langle r_\\text{i}^3 \\rangle = \\frac{1}{N_\\text{i}} \\sum_{\\alpha = 1}^{N_\\text{i}} r_{\\text{i}, \\alpha}^3.
```

The radii of each droplet and ice particle evolve according to

```math
\\begin{aligned}
  \\frac{\\mathrm{d} r_\\text{w}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{w}} \\bigl( \\langle s_\\text{w} \\rangle + s_\\text{w}' \\bigr) && \\text{if \$ r_\\text{w} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned} \\\\
  \\frac{\\mathrm{d} r_\\text{i}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{i}} \\bigl(\\langle s_\\text{i} \\rangle + s_\\text{i}' \\bigr) && \\text{if \$ r_\\text{i} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned}
\\end{aligned}
```

where the fluctuating supersaturation along each particle's trajectory is governed by the following stochastic differential equation:

```math
\\begin{aligned}
  \\frac{\\mathrm{d} s_\\text{w}'}{\\mathrm{d} t}
  &= -\\frac{1}{\\tau_{s_\\text{w}}} s_\\text{w}' + \\sqrt \\frac{2 \\sigma_{s_\\text{w}}^2}{\\tau_{s_\\text{w}}} \\frac{\\mathrm{d} W}{\\mathrm{d} t}, \\\\
  s_\\text{i}' &= A_4 s_\\text{w}'.
\\end{aligned}
```

Here ``W(t)`` is a Wiener process with independent realizations for each particle. Turbulence is characterized by the supersaturation variance ``\\sigma_{s_\\text{w}}^2`` and its Lagrangian autocorrelation time ``\\tau_{s_\\text{w}}``,

```math
\\tau_{s_\\text{w}} = \\frac{1}{\\sigma_{s_\\text{w}}^2} \\int_0^{\\infty} \\langle s_\\text{w}'(t) s_\\text{w}'(0) \\rangle \\, \\mathrm{d} t.
```

Both ``\\sigma_{s_\\text{w}}^2`` and ``\\tau_{s_\\text{w}}`` are parameters of the model, constant in time.
"""
struct StationaryLangevin{S, T}
  var_s_w            :: Float64
  τ_s_w              :: Float64
  dt                 :: Float64
  integration_scheme :: S
  element_type       :: Type{T}
  function StationaryLangevin(var_s_w::Real, τ_s_w::Real, dt::Real, integration_scheme::S, element_type::Type{T}) where {S, T}
    # Zero is admitted: the well-mixed limit, which reduces the model to the parcel's equations.
    isfinite(var_s_w) && var_s_w ≥ 0 || throw(ArgumentError("`var_s_w` must be a non-negative, finite variance, got $var_s_w"))
    return new{S, _element_type(element_type)}(Float64(var_s_w), _positive_time(τ_s_w, "τ_s_w"), _positive_time(dt, "dt"),
                                               integration_scheme, element_type)
  end
end

"""
    NonstationaryLangevin(; τ_s_w, τ_ε_s_w, closure, dt, integration_scheme = IFHeun(),
                          element_type = Float64)

The Nonstationary Langevin Model (nSLM). Like [`StationaryLangevin`](@ref), but the
supersaturation variance evolves dynamically — depleted by the phase change and by dissipation —
and is sampled by *empty tracers*, Lagrangian particles without a condensed phase that follow the
parcel's supersaturation field. The initial spread of the fluctuations and the number of tracers
are the air's ([`GasPhase`](@ref GBGCloudPhysics.State.GasPhase), `var_s_w` or `fluct_s_w`, and
`number_of_tracers`, at least two for a variance); the sample sizes of the droplets and the ice
are the phases' own, as on the stationary model.

The arguments are:
- `τ_s_w` — the Lagrangian autocorrelation time ``\\tau_{s_\\text{w}}`` [s] of the fluctuations; positive.
- `τ_ε_s_w` — the dissipation time ``\\tau_{\\varepsilon_{s_\\text{w}}}`` [s] of their variance;
  positive, `Inf` for no dissipation.
- `closure` — how the conditional condensation and deposition rates in the fluctuation equation
  below — the mean rates among the particles that currently see a given fluctuation
  ``s_\\text{w}'`` — are estimated from the particle sample:
  [`ConditionalRatesKDE`](@ref) by kernel density estimation, so the fluctuation distributions of
  droplets, ice particles and tracers may take any shape, or [`ConditionalRatesLinear`](@ref) by
  their linear (Gaussian-closure) approximation, in which each conditional rate is proportional
  to ``s_\\text{w}'`` — cheaper, and exact when those distributions are jointly Gaussian. The two
  lead to different equations, so neither is a default.
- `dt`, `integration_scheme`, `element_type` — as on [`StationaryLangevin`](@ref).

# Examples

```julia
using GBGCloudPhysics, Statistics

# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water
conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
air        = GasPhase(s_w = 0.0, var_s_w = 0.02^2, number_of_tracers = 10^4)
droplets   = CondensedPhase(n = 20e6, r = 5e-6, number_of_particles = 10^3)
ice        = CondensedPhase(n = 0.1e6, r = 1e-6, number_of_particles = 10^3)

model = NonstationaryLangevin(τ_s_w = 60.0, τ_ε_s_w = 60.0,
                              closure = ConditionalRatesKDE(), dt = 0.01)
sim   = Simulation(model; conditions, air, droplets, ice)

t, r_w, r_i = Float64[], Float64[], Float64[]
every_second = every_steps(100)
run!(sim) do sim
  if every_second(sim)
    push!(t, current_time(sim))
    push!(r_w, mean(sim.state.droplets.r) / 1e-6)  # ⟨r_w⟩ [μm]
    push!(r_i, mean(sim.state.ice.r) / 1e-6)       # ⟨r_i⟩ [μm]
  end
  return current_time(sim) < 350.0
end
```

The callback reads every sampled radius off the state and keeps the droplet and the ice mean
radii, in micrometres, once a second of the run. That run takes
minutes: the kernel-density closure costs about 20 ms a step at these sizes, and
`closure = ConditionalRatesLinear()` is far cheaper. Drawing the radii takes `Plots`,
`LaTeXStrings` and the `PGFPlotsX` backend, none of them dependencies of this package:

```julia
using Plots, LaTeXStrings
pgfplotsx()

label_w = L"\$\\langle r_\\mathrm{w} \\rangle\$, [\$\\mu\$m]"
label_i = L"\$\\langle r_\\mathrm{i} \\rangle\$, [\$\\mu\$m]"

plot(t, [r_w, r_i], label = [label_w label_i], legend = :topleft,
  xlabel = L"\$t\$, [s]", xlims = (0, 350), ylims = (0, 60), size = (640, 480))

savefig("nonstationary_langevin_solution.svg")
```

This should result in the following plot:

![Nonstationary Langevin Model radii plot](nonstationary_langevin_solution.svg)

# The Nonstationary Langevin Model

The Nonstationary Langevin Model (nSLM) assumes that the supersaturation evolution along the paths of droplets, ice particles or empty tracers is governed by the same equation, although the distributions of ``s_\\text{w}'`` might differ between the three kinds of particles. The empty tracers are supposed to sample the Eulerian distribution of supersaturation fluctuations, thus they represent Lagrangian particles uniformly distributed across the parcel (the flow is incompressible). We also neglect the supersaturation production due to the vertical velocity fluctuations inside the parcel and keep only the production of the mean supersaturation due to the motion of the parcel as a whole.

Below we list the nSLM equations. The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics)

The parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle`` and ``\\langle s_\\text{i} \\rangle`` over water and ice evolve as

```math
\\begin{aligned}
  \\frac{\\mathrm{d} \\langle s_\\text{w} \\rangle}{\\mathrm{d} t}
  &= A_1 g u_\\text{vert} - A_{2, \\text{w}} \\langle C_\\text{w} \\rangle - A_{2, \\text{i}} \\langle C_\\text{i} \\rangle, \\\\
  \\langle s_\\text{i} \\rangle
  &= A_4 (\\langle s_\\text{w} \\rangle + 1) - 1.
\\end{aligned}
```

The parcel-mean condensation and deposition rates ``\\langle C_\\text{w} \\rangle`` and ``\\langle C_\\text{i} \\rangle`` are computed as
```math
  \\langle C_\\text{w} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} \\langle n_\\text{w} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{w}^3 \\rangle}{\\mathrm{d}t}, \\qquad
  \\langle C_\\text{i} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{i}}{\\rho_0} \\langle n_\\text{i} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{i}^3 \\rangle}{\\mathrm{d}t}.
```

The radii of each droplet and ice particle evolve according to

```math
\\begin{aligned}
  \\frac{\\mathrm{d} r_\\text{w}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{w}} \\bigl( \\langle s_\\text{w} \\rangle + s_\\text{w}' \\bigr) && \\text{if \$ r_\\text{w} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned} \\\\
  \\frac{\\mathrm{d} r_\\text{i}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{i}} \\bigl(\\langle s_\\text{i} \\rangle + s_\\text{i}' \\bigr) && \\text{if \$ r_\\text{i} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned}
\\end{aligned}
```

where the fluctuating supersaturation along each particle's trajectory is governed by the following stochastic differential equation:

```math
\\begin{aligned}
  \\frac{\\mathrm{d} s_\\text{w}'}{\\mathrm{d} t}
  &= -A_{2, \\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}', t \\rangle - A_{2, \\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}', t \\rangle - \\biggl( \\frac{1}{\\tau_{s_\\text{w}}} + \\frac{1}{\\tau_{\\varepsilon_{s_\\text{w}}}} \\biggr) s_\\text{w}' + \\sqrt \\frac{2 \\langle s_\\text{w}'^2 \\rangle}{\\tau_{s_\\text{w}}} \\frac{\\mathrm{d} W}{\\mathrm{d} t}, \\\\
  s_\\text{i}' &= A_4 s_\\text{w}'.
\\end{aligned}
```

Here ``W(t)`` is a Wiener process with independent realizations for each particle, and the supersaturation variance ``\\langle s_\\text{w}'^2 \\rangle`` is that over the empty tracers. Turbulence is characterized by the two timescales, ``\\tau_{s_\\text{w}}`` and ``\\tau_{\\varepsilon_{s_\\text{w}}}``. The role of ``\\tau_{\\varepsilon_{s_\\text{w}}}`` is easiest to understand from the equation for ``\\langle s_\\text{w}'^2 \\rangle`` that follows from the nSLM:

```math
  \\frac{\\mathrm{d} \\langle s_\\text{w}'^2 \\rangle}{\\mathrm{d} t}
	= -2 A_{2,\\text{w}} \\langle C_\\text{w}' s_\\text{w}' \\rangle - 2 A_{2,\\text{i}} \\langle C_\\text{i}' s_\\text{w}' \\rangle - \\frac{2 \\langle s_\\text{w}'^2 \\rangle}{\\tau_{\\varepsilon_{s_\\text{w}}}}.
```

The last term is the dissipation of the variance; the longer ``\\tau_{\\varepsilon_{s_\\text{w}}}``, the weaker it is. In the limit ``\\tau_{\\varepsilon_{s_\\text{w}}} \\to \\infty`` the term vanishes and the equations describe a forced supersaturation field, in which dissipation is perfectly countered by the forcing — reached by giving the model `τ_ε_s_w = Inf`. The variance is then still depleted by the growing particles through the term before it, so this is not the stationary model, in which the variance never changes at all.

The fluctuating conditional condensation and deposition rates are

```math
\\langle C_\\phi' \\mid s_\\text{w}' \\rangle
	= \\frac{f_\\phi(s_\\text{w}', t)}{f(s_\\text{w}', t)} \\langle C_\\phi \\mid s_\\text{w}', t \\rangle - \\langle C_\\phi \\rangle,
\\qquad
C_\\phi = 2 \\pi \\frac{\\rho_\\phi}{\\rho_0} n_\\phi\\, r \\frac{\\mathrm{d} r^2}{\\mathrm{d} t},
```

for the droplets ``\\phi = \\text{w}`` and the ice ``\\phi = \\text{i}``, with ``C_\\phi`` the condensation rate of one
particle: the rate at which its growth, by the phase's own law at the supersaturation it sees, takes
water from the vapour. For the uncorrected law ``\\mathrm{d} r^2/\\mathrm{d} t = 2 \\lambda_3 A_3 s`` this is
``C_\\text{w} = 4 \\pi (\\rho_\\text{w}/\\rho_0) \\lambda_{3,\\text{w}} A_{3, \\text{w}} n_\\text{w} r s_\\text{w}``.

Here ``f_\\text{w}(s_\\text{w}')``, ``f_\\text{i}(s_\\text{w}')`` and ``f(s_\\text{w}')`` are probability density functions of supersaturation fluctuations among water droplets, ice particles and empty tracers respectively, estimated from the particle ensemble. The model's `closure = ConditionalRatesLinear()` replaces these by their linear (Gaussian-closure) approximation.
"""
struct NonstationaryLangevin{C, S, T}
  τ_s_w              :: Float64
  τ_ε_s_w            :: Float64
  closure            :: C
  dt                 :: Float64
  integration_scheme :: S
  element_type       :: Type{T}
  function NonstationaryLangevin(τ_s_w::Real, τ_ε_s_w::Real, closure::C, dt::Real, integration_scheme::S,
                                 element_type::Type{T}) where {C, S, T}
    closure isa Union{ConditionalRatesKDE, ConditionalRatesLinear} ||
      throw(ArgumentError("`closure` must be a `ConditionalRatesKDE` or a `ConditionalRatesLinear`, got $(typeof(closure))"))
    τ_ε_s_w > 0 || throw(ArgumentError("`τ_ε_s_w` must be a positive time [s], or `Inf` for no dissipation, got $τ_ε_s_w"))
    return new{C, S, _element_type(element_type)}(_positive_time(τ_s_w, "τ_s_w"), Float64(τ_ε_s_w), closure,
                                                  _positive_time(dt, "dt"), integration_scheme, element_type)
  end
end

const LangevinModel = Union{StationaryLangevin, NonstationaryLangevin}


"""
    LangevinGenerator(conditions, model, s_w_inv)

The right-hand side of a Langevin model under `conditions` (a [`Conditions`](@ref)): the model
value `model` (a [`StationaryLangevin`](@ref) or a [`NonstationaryLangevin`](@ref)) states the
parameters of the fluctuations' equation and, on the nonstationary model, the closure, and
`s_w_inv` is the conserved combination of the mean supersaturation and the condensed water and
ice that the initial state fixes
([`supersaturation_invariant`](@ref GBGCloudPhysics.Observables.supersaturation_invariant)), in
the run's floating-point type. A [`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation)
builds it.

# Fields
- `conditions`: the [`Conditions`](@ref).
- `model`: the model value, whose parameters the verbs read, converted to the run's type where
  they meet the state.
- `s_w_inv`: the conserved supersaturation combination ``s_{\\text{w},\\text{inv}}``; the mean
  supersaturation at any later state is the closed form from it
  ([`mean_water_supersaturation`](@ref GBGCloudPhysics.Observables.mean_water_supersaturation)).
"""
struct LangevinGenerator{M, C <: Conditions, T}
  conditions :: C
  model      :: M
  s_w_inv    :: T
end
LangevinGenerator(conditions::C, model::M, s_w_inv::T) where {C <: Conditions, M <: LangevinModel, T} =
  LangevinGenerator{M, C, T}(conditions, model, s_w_inv)

# The model's parameters in the run's type T, the invariant's: the times, and the stationary
# model's standard deviation σ_s_w = √var_s_w, taken in Float64 before the conversion.
_run_type(::LangevinGenerator{<:Any, <:Any, T}) where {T} = T
_τ_s_w(g::LangevinGenerator) = _run_type(g)(g.model.τ_s_w)
_τ_ε_s_w(g::LangevinGenerator) = _run_type(g)(g.model.τ_ε_s_w)
_σ_s_w(g::LangevinGenerator) = _run_type(g)(sqrt(g.model.var_s_w))
_closure(g::LangevinGenerator) = g.model.closure

const StationaryGenerator = LangevinGenerator{<:StationaryLangevin}
const KDEGenerator = LangevinGenerator{<:NonstationaryLangevin{ConditionalRatesKDE}}
const LinearGenerator = LangevinGenerator{<:NonstationaryLangevin{ConditionalRatesLinear}}

# The mean supersaturation over water at a Langevin state or a predictor: the closed form of the
# budget at the state's radii, concentrations and height, the state's own `mean_s_w` not read. The
# scheme completes the predictor and every new state with it.
function mean_water_supersaturation(generator::LangevinGenerator, x::LangevinState)
  p = generator.conditions
  none = zero(x.mean_s_w)
  return mean_water_supersaturation(generator.s_w_inv, _liquid_water(x.droplets, p, none), _ice_water(x.ice, p, none), x.h, p)
end

# The water a condensed phase of a Langevin state holds, and its mean cubed radius; an absent phase
# (`nothing`) holds no water and has no mean radius, which the cache stores as NaN and refuses to read.
_liquid_water(::Nothing, p, none) = none
_liquid_water(phase::PhaseSample, p, none) = liquid_water_mixing_ratio(phase.n, phase.r, p)
_ice_water(::Nothing, p, none) = none
_ice_water(phase::PhaseSample, p, none) = ice_water_mixing_ratio(phase.n, phase.r, p)
_mean_cubed(::Nothing, none) = none / none
_mean_cubed(phase::PhaseSample, none) = mean_cubed_radius(phase.r)

"""
    growth_rhs!(dstate, generator, state, s_w, s_i)

Write into the radius arrays of `dstate` the per-particle growth ``\\mathrm{d}r^2 / \\mathrm{d}t``
[m²/s] of every droplet and ice particle of `state` (an [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState)),
each at the supersaturation it sees — the parcel means `s_w`, `s_i` plus its own fluctuation
(``s_\\text{i}' = A_4 s_\\text{w}'`` for ice) — for the [`LangevinGenerator`](@ref) `generator`.
The growth law is applied to every particle of each population, scaled by the growth scaling factor
of its process, and gives zero for a particle that has evaporated or sublimated completely
(``r = 0``). Returns `dstate`.

The arguments are:
- `dstate` — the derivatives written into, the named tuple `(; droplets, ice, tracers)` of [`PhaseSample`](@ref GBGCloudPhysics.State.PhaseSample)s (their radius arrays).
- `generator` — the [`LangevinGenerator`](@ref).
- `state` — the ensemble the rates are evaluated at.
- `s_w`, `s_i` — the parcel-mean supersaturations over water and ice at that state.

The rate is given in ``r^2``, the variable diffusional growth is linear in and the one the Langevin
schemes advance; it is also what is stored as `growth_rates(cache)`. This is the growth part of the
right-hand side alone, and it takes the mean supersaturations as given; [`rhs!`](@ref) computes the
whole right-hand side and reconstructs the means itself.
"""
function growth_rhs!(d, generator::LangevinGenerator, x::LangevinState, s_w, s_i)
  p = _typed(generator.conditions, typeof(x.mean_s_w))
  x.droplets === nothing ||
    (d.droplets.r .= dr²dt.(Ref(p.droplet_growth), p.λ_3_w, p.A_3_w, s_w .+ x.droplets.fluct_s_w,      x.droplets.r))
  x.ice === nothing ||
    (d.ice.r      .= dr²dt.(Ref(p.ice_growth),     p.λ_3_i, p.A_3_i, s_i .+ p.A_4 .* x.ice.fluct_s_w, x.ice.r))
  return d
end

"""
    relaxation_rate(generator)

The linear relaxation rate of the supersaturation fluctuations — the coefficient ``\\lambda`` in
``\\mathrm{d} s_\\text{w}' / \\mathrm{d}t = \\lambda s_\\text{w}' + \\dots`` — for the
[`LangevinGenerator`](@ref) `generator`: ``\\lambda = -1/\\tau_{s_\\text{w}}`` on the
[`StationaryLangevin`](@ref) model, and ``\\lambda = -(1/\\tau_{s_\\text{w}} + 1/\\tau_{\\varepsilon_{s_\\text{w}}})``
on the [`NonstationaryLangevin`](@ref) model. This is the exactly integrable part of the dynamics of the
fluctuations: over a step ``\\Delta t`` it multiplies a fluctuation by
``\\mathrm{e}^{\\lambda \\Delta t}``.
"""
relaxation_rate(generator::StationaryGenerator) = -1 / _τ_s_w(generator)
relaxation_rate(generator::LangevinGenerator) = -(1 / _τ_s_w(generator) + 1 / _τ_ε_s_w(generator))

"""
    noise_amplitude(generator, tracer_variance)

The diffusion coefficient ``b`` of the fluctuation channel, ``\\mathrm{d} s_\\text{w}' = \\dots + b\\, \\mathrm{d}W``,
for the [`LangevinGenerator`](@ref) `generator`: ``b = \\sqrt{2 \\sigma_{s_\\text{w}}^2 / \\tau_{s_\\text{w}}}``
on the [`StationaryLangevin`](@ref) model, whose constant variance is a parameter and
`tracer_variance` is ignored, and ``b = \\sqrt{2 \\langle s_\\text{w}'^2 \\rangle / \\tau_{s_\\text{w}}}``
on the nonstationary model, with `tracer_variance` the variance of the tracer particles'
fluctuations at the start of the step, so that the amplitude evolves with the ensemble.

This is the continuous-time coefficient. A scheme does not apply it as ``b \\sqrt{\\Delta t}`` over
a step: it takes the increment's standard deviation from [`fluctuation_transition`](@ref), which
on the stationary model is the exact Ornstein–Uhlenbeck transition built from ``b``
and on the nonstationary model is instead the scale that carries the variance across the step
exactly, and which differs from ``b \\sqrt{\\Delta t}`` at first order in ``\\Delta t``.
"""
noise_amplitude(generator::StationaryGenerator, tracer_variance) =
  √(2 * _σ_s_w(generator)^2 / _τ_s_w(generator))
noise_amplitude(generator::LangevinGenerator, tracer_variance) =
  √(2 * tracer_variance / _τ_s_w(generator))



"""
    rhs!(dstate, generator, state)

The whole right-hand side of a Langevin model at the state `state` (an
[`LangevinState`](@ref GBGCloudPhysics.State.LangevinState)), for the
[`LangevinGenerator`](@ref) `generator`, written into `dstate`: the growth
``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of every droplet and ice particle into its radius arrays and
— when `dstate` carries tracer particles, that is for the nonstationary model — the sink from the
conditional rates on every droplet's, ice particle's and tracer's fluctuation into its fluctuation
arrays. The mean supersaturation over water is the state's own, the one over ice follows from
it, and the closure is estimated from the ensemble once; both parts of the right-hand side use
them.

The arguments are:
- `dstate` — the derivatives written into, the named tuple `(; droplets, ice, tracers)` of [`PhaseSample`](@ref GBGCloudPhysics.State.PhaseSample)s: the radius arrays for the growth, the fluctuation arrays for the sink (present only where the model carries tracer particles).
- `generator` — the [`LangevinGenerator`](@ref).
- `state` — the state the right-hand side is evaluated at.

Returns the named tuple `(; mean_s_w, mean_s_i, mean_r_w_cubed, mean_r_i_cubed, closure)`: the two
mean supersaturations, the mean cubed radii ``\\langle r^3 \\rangle`` [m³] of the droplets and of
the ice (`NaN` for a phase the state does not have), and the closure estimate (`nothing` for the
stationary model). `dstate` must not alias `state`.
"""
function rhs!(d, generator::LangevinGenerator, x::LangevinState)
  p = generator.conditions
  r_w_cubed, r_i_cubed = _mean_cubed(x.droplets, zero(x.mean_s_w)), _mean_cubed(x.ice, zero(x.mean_s_w))
  s_w = x.mean_s_w
  s_i = mean_ice_supersaturation(s_w, p.A_4)
  growth_rhs!(d, generator, x, s_w, s_i)
  closure = estimate_closure(generator, x, s_w, s_i)
  d.tracers === nothing || fluctuation_sink!(d, generator, x, closure)
  return (mean_s_w = s_w, mean_s_i = s_i, mean_r_w_cubed = r_w_cubed, mean_r_i_cubed = r_i_cubed, closure = closure)
end

"""
    fluctuation_transition(generator, state, t, dt)

The exact Ornstein–Uhlenbeck transition of a supersaturation fluctuation over the step from `t` to
`t + dt` [s] that starts at `state`, for the [`LangevinGenerator`](@ref) `generator`: the named tuple `(; decay, noise)` with
``\\texttt{decay} = \\mathrm{e}^{\\lambda\\,\\Delta t}``, the factor by which the linear relaxation
alone multiplies a fluctuation (``\\lambda`` being [`relaxation_rate`](@ref)), and
``\\texttt{noise}`` the standard deviation of the matching Gaussian increment. A scheme advances a
fluctuation as ``s \\leftarrow \\texttt{decay}\\,(s + \\Delta t\\, G) + \\texttt{noise}\\,\\xi``
with ``\\xi \\sim \\mathcal{N}(0, 1)``.

The arguments are:
- `generator` — the [`LangevinGenerator`](@ref).
- `state` — the [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState) at the step's start; on the nonstationary model its tracers give the variance ``\\langle s_\\text{w}'^2 \\rangle`` of the fluctuations (the sample variance, `Statistics.var`).
- `t` — the step's start [s]; the transition does not depend on it.
- `dt` — the step [s], in the same floating-point type as the state.

The increment's scale is fixed by the variance the transition must carry across the step:

- on the [`StationaryLangevin`](@ref) model, ``\\texttt{noise}^2 = \\sigma_{s_\\text{w}}^2 (1 - \\texttt{decay}^2)``
  — the stationary Ornstein–Uhlenbeck transition, exact in distribution for any step;
- on the [`NonstationaryLangevin`](@ref) model, ``\\texttt{noise}^2 = \\langle s_\\text{w}'^2 \\rangle \\bigl(\\mathrm{e}^{-2\\Delta t/\\tau_{\\varepsilon_{s_\\text{w}}}} - \\texttt{decay}^2\\bigr)``
  with ``\\langle s_\\text{w}'^2 \\rangle`` the tracers' variance at the start of the step — the scale that makes the
  step's mean-field variance recursion ``\\langle s_\\text{w}'^2 \\rangle \\to \\langle s_\\text{w}'^2 \\rangle\\, \\mathrm{e}^{-2\\Delta t/\\tau_{\\varepsilon_{s_\\text{w}}}}``
  (the variance equation of [`NonstationaryLangevin`](@ref GBGCloudPhysics.Generator.NonstationaryLangevin)
  without particles) **exact for any step**. Freezing the continuous-time amplitude
  [`noise_amplitude`](@ref) over the step instead — ``\\texttt{noise}^2 = b^2 (\\texttt{decay}^2 - 1)/(2\\lambda)``
  — is first order: the variance drifts by ``2 T \\Delta t / (\\tau_{s_\\text{w}} \\tau_{\\varepsilon_{s_\\text{w}}})``
  over a run of length ``T`` (measured, and derived). The two
  scales agree to first order in ``\\Delta t``.

The sink ``G`` from the conditional rates is not part of the transition; a scheme integrates it
explicitly.
"""
function fluctuation_transition end

function fluctuation_transition(generator::StationaryGenerator, x::LangevinState, t, dt)
  λ = relaxation_rate(generator)
  b = noise_amplitude(generator, nothing)
  decay = exp(λ * dt)
  return (decay = decay, noise = b * sqrt((decay^2 - 1) / (2λ)))     # = σ √(1 − decay²)
end

function fluctuation_transition(generator::LangevinGenerator, x::LangevinState, t, dt)
  tracer_variance = var(x.tracers.fluct_s_w)
  decay = exp(relaxation_rate(generator) * dt)
  carried = exp(-2 * dt / _τ_ε_s_w(generator))               # the variance's own decay over the step
  return (decay = decay, noise = sqrt(tracer_variance * max(carried - decay^2, zero(carried))))
end

"""
    noise_correction(generator, state, drift, t, dt)

The factor ``c`` by which the corrector of [`IFHeun`](@ref GBGCloudPhysics.Propagator.IFHeun)
multiplies the Gaussian increment of the step from `t` to `t + dt` [s] that starts at `state`, for
the [`LangevinGenerator`](@ref) `generator`; `drift` is the sink ``G`` at `state`, the named tuple
`(; droplets, ice, tracers)` of arrays (`nothing` on the stationary model).

On the [`StationaryLangevin`](@ref) model ``c = 1``. On the [`NonstationaryLangevin`](@ref) model the
increment's scale ([`fluctuation_transition`](@ref)) is the tracers' variance ``V_n`` at the step's
start, carried exactly across the step without the sink; but the sink drains the variance within the
step, and a scale frozen at the start makes the scheme first order in the variance. The factor
restores the second order:

```math
c = \\sqrt{1 + \\kappa/2}, \\qquad
\\kappa = \\frac{\\mathrm{E}[V^{*}]}{V_n\\, \\mathrm{e}^{-2\\Delta t/\\tau_{\\varepsilon_{s_\\text{w}}}}} - 1, \\qquad
\\mathrm{E}[V^{*}] = \\operatorname{var}\\bigl(\\texttt{decay}\\,(s' + \\Delta t\\, G)\\bigr) + \\texttt{noise}^2,
```

``\\mathrm{E}[V^{*}]`` the predictor's expected variance over the tracers given the step's start, which
does not depend on the step's increments. Without a sink ``\\kappa = 0`` and ``c = 1``, so the
sink-free variance stays exact; ``c = 1`` also when ``V_n = 0``.
"""
function noise_correction end

noise_correction(generator::StationaryGenerator, x::LangevinState, G, t, dt) = one(dt)

function noise_correction(generator::LangevinGenerator, x::LangevinState, G, t, dt)
  s, g = x.tracers.fluct_s_w, G.tracers
  V_n = var(s)
  iszero(V_n) && return one(V_n)
  decay, noise = fluctuation_transition(generator, x, t, dt)
  carried = exp(-2 * dt / _τ_ε_s_w(generator))
  # var(decay (s + Δt G)) over the tracers, in two passes and no temporary.
  m = zero(V_n)
  @inbounds for k in eachindex(s, g)
    m += decay * (s[k] + dt * g[k])
  end
  m /= length(s)
  v = zero(V_n)
  @inbounds for k in eachindex(s, g)
    v += (decay * (s[k] + dt * g[k]) - m)^2
  end
  v /= length(s) - 1
  κ = (v + noise^2) / (V_n * carried) - 1
  return sqrt(1 + κ / 2)
end


#####################################################
#      Closing an iteration: the deposit           #
#####################################################

"""
    deposit!(cache, state, generator)

Store in `cache` the observables of the `state` a step has just produced. On a Langevin model:
the mean cubed radii and the mean supersaturations, the per-particle growth rates, and — under a
nonstationary closure — the variance of the tracer fluctuations, the closure estimate and the
per-particle drift. On the parcel model: the mean supersaturations, the growth rates and their
Jacobian. The values are recorded as belonging to the current iteration, so that they can
afterwards be read through the accessors of the cache.

The arguments are:
- `cache` — the [`LangevinCache`](@ref GBGCloudPhysics.Cache.LangevinCache) or [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache) written into.
- `state` — the state just produced.
- `generator` — the generator of the model being advanced.

A `Simulation` stores the observables of the initial state when it is built and calls this after
every step. In a loop you write yourself, call it after each `step!`.

Returns `cache`.
"""
function deposit!(cache::LangevinCache, state::LangevinState, generator::LangevinGenerator)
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
  derivatives = (droplets = _derivative(g.droplets, nonstationary ? d.droplets : nothing),
                 ice      = _derivative(g.ice,      nonstationary ? d.ice      : nothing),
                 tracers  = nonstationary ? PhaseSample(nothing, d.tracers, nothing) : nothing)
  r = rhs!(derivatives, generator, state)
  deposit_numbers!(cache, r.mean_s_w, r.mean_s_i, r.mean_r_w_cubed, r.mean_r_i_cubed,
                   nonstationary ? var(state.tracers.fluct_s_w) : NaN)
  deposit_growth!(cache)
  deposit_closure!(cache, r.closure)
  nonstationary && deposit_drift!(cache)
  return cache
end

# The derivative of one phase: its growth rates and, on the nonstationary model, its drift; an
# absent phase has none. A rate carries no concentration.
_derivative(::Nothing, drift) = nothing
_derivative(growth::AbstractVector, drift) = PhaseSample(growth, drift, nothing)

function deposit!(cache::ParcelCache, state::ParcelState, generator::ParcelGenerator)
  deposit_numbers!(cache, _parcel_means(generator, state)...)
  deposit_growth!(cache, growth_rates(generator, state))
  deposit_jacobian!(cache, growth_jacobian(generator, state))
  return cache
end

"""
    empty_closure(generator, state)

An empty closure estimate of the type this model's closure produces: exactly what
[`estimate_closure`](@ref) returns for the [`LangevinGenerator`](@ref) `generator` and an ensemble
shaped like `state`, but with unit-width intervals and zero tables. A cache is built with it,

    LangevinCache(state; closure = empty_closure(generator, state))

and the first [`deposit!`](@ref) replaces it with the estimate at that state; nothing reads it in
between. Returns `nothing` on the [`StationaryLangevin`](@ref) model, which has no closure.
"""
function empty_closure end

empty_closure(::StationaryGenerator, ::LangevinState) = nothing

function empty_closure(generator::KDEGenerator, x::LangevinState)
  c = _closure(generator)
  T = eltype(x.tracers.fluct_s_w)
  p = _typed(generator.conditions, T)
  lo, hi = -one(T), one(T)
  fluctuations() = Histogram1D(lo, hi, c.bins)
  joint() = Histogram2D(lo, hi, c.bins, zero(T), one(T), 8)
  # An absent phase has no summaries and no bandwidth, as in an estimate.
  fluctuations(::Nothing) = nothing; fluctuations(::PhaseSample) = fluctuations()
  joint(::Nothing) = nothing;        joint(::PhaseSample) = joint()
  width(::Nothing) = nothing;        width(::PhaseSample) = one(T)
  grid = range(lo, hi, length = c.query_points)
  return KDEConditionalRates(fluctuations(), fluctuations(x.droplets), fluctuations(x.ice), joint(x.droplets), joint(x.ice),
                             one(T), width(x.droplets), width(x.ice), grid, zeros(T, c.query_points), zeros(T, c.query_points),
                             p.λ_2_w * p.A_2_w, p.λ_2_i * p.A_2_i)
end

function empty_closure(generator::LinearGenerator, x::LangevinState)
  p = _typed(generator.conditions, eltype(x.tracers.fluct_s_w))
  return LinearConditionalRates(promote(zero(x.mean_s_w), zero(eltype(x.tracers.fluct_s_w)),
                                        p.λ_2_w * p.A_2_w, p.λ_2_i * p.A_2_i)...)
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
that package's readout, gives the droplets' conditional mean condensation rate with its standard
error.

# Fields
- `tracers`, `droplets`, `ice` — the `GBGStreamingStatistics.Histogram1D` of each population's
  fluctuations, over one common interval.
- `droplets_joint`, `ice_joint` — the `GBGStreamingStatistics.Histogram2D` of the
  (fluctuation, condensation rate) pairs of each phase's particles.
- `h_tracers`, `h_w`, `h_i` — the normal-reference bandwidths of the three fluctuation histograms.
- `grid` — the query grid; `C_w`, `C_i` — the rates tabulated on it.
- `A_2_w`, `A_2_i` — the coefficients with which the two rates enter the supersaturation sink.

A phase the ensemble does not have has no histograms and no bandwidth (`nothing`), and its rate is
zero on the whole grid.
"""
struct KDEConditionalRates{H1, HW, HI, JW, JI, T, BW, BI, G}
  tracers        :: H1
  droplets       :: HW
  ice            :: HI
  droplets_joint :: JW
  ice_joint      :: JI
  h_tracers      :: T
  h_w            :: BW
  h_i            :: BI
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
``\\langle C_\\phi' s_\\text{w}' \\rangle / \\langle s_\\text{w}'^2 \\rangle`` of the two phases' particles'
own condensation rates (see [`NonstationaryLangevin`](@ref)) on their fluctuations, with the tracers'
variance in the denominator, so that
``\\langle C_\\phi' \\mid s_\\text{w}' \\rangle \\approx \\texttt{slope}_\\phi\\, s_\\text{w}'``.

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
ensemble `state` (an [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState)) at the parcel-mean
supersaturations `s_w`, `s_i`: a [`KDEConditionalRates`](@ref) under
[`ConditionalRatesKDE`](@ref), a [`LinearConditionalRates`](@ref) under
[`ConditionalRatesLinear`](@ref), and `nothing` on the [`StationaryLangevin`](@ref) model,
whose fluctuations have no such sink. The estimate is made afresh at every stage of a step, and
[`deposit!`](@ref) stores the one belonging to the state at the end of the step.

The arguments are:
- `generator` — the [`LangevinGenerator`](@ref); its closure selects the estimator.
- `state` — the ensemble the estimate is drawn from.
- `s_w`, `s_i` — the parcel-mean supersaturations at that state."""
function estimate_closure end

estimate_closure(::StationaryGenerator, x::LangevinState, s_w, s_i) = nothing

function estimate_closure(generator::KDEGenerator, x::LangevinState, s_w, s_i)
  p = _typed(generator.conditions, eltype(x.tracers.fluct_s_w))
  return conditional_condensation_rates(_closure(generator), x.droplets, x.ice, x.tracers.fluct_s_w, s_w, s_i, p)
end

function estimate_closure(generator::LinearGenerator, x::LangevinState, s_w, s_i)
  p = _typed(generator.conditions, eltype(x.tracers.fluct_s_w))
  slope_w, slope_i = linear_conditional_condensation_rate_factors(x.droplets, x.ice, x.tracers.fluct_s_w, s_w, s_i, p)
  return LinearConditionalRates(promote(slope_w, slope_i, p.λ_2_w * p.A_2_w, p.λ_2_i * p.A_2_i)...)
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
[`LangevinState`](@ref GBGCloudPhysics.State.LangevinState)), for the
[`LangevinGenerator`](@ref) `generator` and the `closure` estimated at that state by
[`estimate_closure`](@ref). The linear relaxation is **not** included — a scheme advances it exactly
with [`relaxation_rate`](@ref). On the tracers the sink enters with its sample mean over the
tracers removed: the tracers sample the air's fluctuation about the mean supersaturation, whose
mean is zero, and the sink must not move it. On the [`StationaryLangevin`](@ref) model there is no
such sink and this does nothing. Returns `dstate`.

The arguments are:
- `dstate` — the arrays written into (the fluctuation arrays).
- `generator` — the [`LangevinGenerator`](@ref).
- `state` — the ensemble whose fluctuations the sink is evaluated at.
- `closure` — the estimate [`estimate_closure`](@ref) returned for that state."""
function fluctuation_sink! end

fluctuation_sink!(d, ::StationaryGenerator, x::LangevinState, closure) = d

function fluctuation_sink!(d, ::LangevinGenerator, x::LangevinState, closure)
  x.droplets === nothing || (d.droplets.fluct_s_w .= .-conditional_sink.(Ref(closure), x.droplets.fluct_s_w))
  x.ice === nothing      || (d.ice.fluct_s_w      .= .-conditional_sink.(Ref(closure), x.ice.fluct_s_w))
  d.tracers.fluct_s_w  .= .-conditional_sink.(Ref(closure), x.tracers.fluct_s_w)
  d.tracers.fluct_s_w  .-= mean(d.tracers.fluct_s_w)              # the sink moves no mean: ⟨s'⟩ = 0
  return d
end


# The common box of the fluctuation populations — the tracers' and those of the phases present —
# padded by 1 % of its width (a degenerate box — all fluctuations equal — is widened to a unit
# interval so the summaries stay well-formed).
_fluctuations_present(a, ::Nothing, ::Nothing) = (a,)
_fluctuations_present(a, b::PhaseSample, ::Nothing) = (a, b.fluct_s_w)
_fluctuations_present(a, ::Nothing, c::PhaseSample) = (a, c.fluct_s_w)
_fluctuations_present(a, b::PhaseSample, c::PhaseSample) = (a, b.fluct_s_w, c.fluct_s_w)
function _fluctuation_box(populations::Tuple)
  lo = minimum(minimum, populations); hi = maximum(maximum, populations)
  width = hi - lo
  width > 0 || (lo -= one(lo) / 2; hi += one(hi) / 2; width = hi - lo)
  return lo - width / 100, hi + width / 100
end

# The condensation rate of one particle [kg/kg/s per unit concentration factor folded in]: the rate
# at which it changes the phase's mixing ratio, 2π (ρ_φ/ρ_0) n_φ r (d r²/dt), with d r²/dt the
# generator's own law — composed (Köhler, accommodation) and scaled by λ_3 — at the supersaturation
# the particle sees, ⟨s_φ⟩ + factor·s' (factor 1 for water, A_4 for ice). It is what the particle's
# growth takes from the vapour, so the conditional sink and the particles' growth are one law.
_particle_condensation(law, λ_3, A_3, mean_s, factor, pref, r, s′) = pref * r * dr²dt(law, λ_3, A_3, mean_s + factor * s′, r)

# One phase's part of the kernel closure: its fluctuation summary, its joint summary with the
# particles' condensation rates (the rate axis needs few cells: the conditional mean is exact in
# the cell power sums), its bandwidth, and ⟨C_φ' | s⟩ tabulated on the query grid against the
# tracers' density `f`. An absent phase has none of them and a rate of zero.
function _phase_rates(::Nothing, lo, hi, nbins, grid, f, mean_s, factor, ρ, A_3, law, λ_3, p, ::Type{T}) where {T}
  return (fluctuations = nothing, joint = nothing, h = nothing, C = zeros(T, length(grid)))
end
function _phase_rates(phase::PhaseSample, lo, hi, nbins, grid, f, mean_s, factor, ρ, A_3, law, λ_3, p, ::Type{T}) where {T}
  fluctuations = Histogram1D(lo, hi, nbins); observe!(fluctuations, phase.fluct_s_w)
  pref = 2 * ρ / p.ρ_0 * phase.n * π                       # π last: the product stays in the ensemble's type
  rates = _particle_condensation.(Ref(law), λ_3, A_3, mean_s, factor, pref, phase.r, phase.fluct_s_w)
  c_lo, c_hi = extrema(rates)
  pad = max(c_hi - c_lo, abs(c_hi), abs(c_lo), floatmin(T)) * T(1e-3)    # a range that holds every rate, equal ones too
  joint = Histogram2D(lo, hi, nbins, c_lo - pad, c_hi + pad, 8)
  observe_pairs!(joint, phase.fluct_s_w, rates)
  mean_C = mean(rates)
  h = T(bandwidth(fluctuations))
  f_φ = density(fluctuations, grid; h); m_φ = conditional_mean(joint, grid; h)
  C = Vector{T}(undef, length(grid))
  @inbounds for k in eachindex(grid)
    tail = !(f[k] > 1e-2)                                    # the tails, and any undefined readout
    C[k] = (tail || !isfinite(m_φ[k]) || !isfinite(f_φ[k])) ? zero(T) : T(m_φ[k] * f_φ[k] / f[k] - mean_C)
  end
  return (fluctuations = fluctuations, joint = joint, h = h, C = C)
end

# Conditional condensation/deposition rates ⟨C' | s_w'⟩ estimated from the ensemble by kernel
# smoothing of GBGStreamingStatistics summaries (the full nSLM closure), tabulated on a query grid.
# For phase φ, ⟨C_φ' | s⟩ = f_φ(s) ⟨C_φ | s⟩ / f(s) − ⟨C_φ⟩, with C_φ the particles' own condensation
# rates (`_particle_condensation`), f the tracers' fluctuation density, f_φ the phase's, ⟨C_φ | s⟩ the
# phase's conditional mean rate given its fluctuation and ⟨C_φ⟩ its mean; the conditions `p` in the
# ensemble's element type. Where the tracers' density is below 1e-2 — the tails — the rate is zero.
function conditional_condensation_rates(closure::ConditionalRatesKDE, droplets, ice, fluct_s_w, mean_s_w, mean_s_i, p)
  T = promote_type(eltype(fluct_s_w), typeof(mean_s_w))
  nbins, nquery = closure.bins, closure.query_points
  lo, hi = _fluctuation_box(_fluctuations_present(fluct_s_w, droplets, ice))
  tracers = Histogram1D(lo, hi, nbins); observe!(tracers, fluct_s_w)
  h_t = T(bandwidth(tracers))
  # The post-hoc readouts on the query grid, and the rates tabulated there.
  grid = range(lo, hi, length = nquery)
  f = density(tracers, grid; h = h_t)
  w = _phase_rates(droplets, lo, hi, nbins, grid, f, mean_s_w, one(T), p.ρ_w, p.A_3_w, p.droplet_growth, p.λ_3_w, p, T)
  i = _phase_rates(ice,      lo, hi, nbins, grid, f, mean_s_i, T(p.A_4), p.ρ_i, p.A_3_i, p.ice_growth, p.λ_3_i, p, T)
  return KDEConditionalRates(tracers, w.fluctuations, i.fluctuations, w.joint, i.joint, h_t, w.h, i.h, grid, w.C, i.C,
                             T(p.λ_2_w * p.A_2_w), T(p.λ_2_i * p.A_2_i))
end


# The regression slope ⟨C' s'⟩ / ⟨s'²⟩ of a phase's particles' condensation rates C on their
# fluctuation, with ⟨s'²⟩ the tracers' variance — one fused pass over the phase, no temporaries.
# An absent phase condenses nothing: its slope is zero.
_condensation_slope(::Nothing, mean_s, factor, ρ, A_3, law, λ_3, p, variance) = zero(mean_s)
function _condensation_slope(phase::PhaseSample, mean_s, factor, ρ, A_3, law, λ_3, p, variance)
  radii, fluct = phase.r, phase.fluct_s_w
  pref = 2 * ρ / p.ρ_0 * phase.n * π
  T = eltype(radii)
  sum_C = zero(T); sum_Cs = zero(T); sum_s = zero(T)
  @inbounds for i in eachindex(radii, fluct)
    C = _particle_condensation(law, λ_3, A_3, mean_s, factor, pref, radii[i], fluct[i])
    sum_C += C; sum_Cs += C * fluct[i]; sum_s += fluct[i]
  end
  N = length(radii)
  return (sum_Cs / N - sum_C / N * sum_s / N) / variance
end

# Linear (Gaussian-closure) approximation of the conditional rates: the regression slopes
# ⟨C' s_w'⟩ / ⟨s_w'²⟩ used by the fast condensation model.
function linear_conditional_condensation_rate_factors(droplets, ice, fluct_s_w, mean_s_w, mean_s_i, p)
  var"⟨s_w'²⟩" = var(fluct_s_w)
  slope_w = _condensation_slope(droplets, mean_s_w, one(mean_s_w), p.ρ_w, p.A_3_w, p.droplet_growth, p.λ_3_w, p, var"⟨s_w'²⟩")
  slope_i = _condensation_slope(ice,      mean_s_i, p.A_4,         p.ρ_i, p.A_3_i, p.ice_growth,     p.λ_3_i, p, var"⟨s_w'²⟩")
  return slope_w, slope_i
end

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Generator — the flow's equations of motion: the incompressible Navier–Stokes right-hand side in
# rotational form, the passive-scalar advection, and the exact viscous/diffusive integrating factor.
# In the Mori–Zwanzig reading (ARCHITECTURE §8) this is the generator of the full dynamics — the RHS
# the numerical propagator (Propagator) advances; the `Observables` are the functions of that state.
#
# The momentum equation is advanced as ∂û/∂t = −ℙ(ω×u)^ − ν|κ|²û (+ forcing), ω×u the Lamb vector, with the viscous term
# integrated exactly through the integrating factor ℰ = exp((A − ν|κ|²)Δt), A the steady linear-forcing
# rate where there is one (its coefficients given here, the factor applied in Propagator). This module owns the nonlinear-term assembly and the integrating factor;
# everything diagonal-in-Fourier is a GBGPeriodicFields operator.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    FlowConditions(; viscosity, diffusivity, velocity_forcing, scalar_forcing)

The physical conditions the generator is built from — the kinematic viscosity ``\\nu``
(`viscosity`, [m²/s]), the diffusivity ``\\varkappa`` [m²/s] of the scalar (`diffusivity`; for the
supersaturation field the single diffusivity of vapor and heat the thermodynamic coefficients are
evaluated with), and the velocity and scalar forcing strategies (`velocity_forcing`,
`scalar_forcing`, both [`AbstractForcing`](@ref GBGCloudPhysics.Forcing.AbstractForcing)).

Read through the [`ResolvedGenerator`](@ref) a scheme is handed —
[`step!`](@ref GBGCloudPhysics.Propagator.step!) never holds conditions itself.

# Arguments
All keyword, all required:
- `viscosity` — the kinematic viscosity ``\\nu`` [m²/s].
- `diffusivity` — the scalar diffusivity ``\\varkappa`` [m²/s].
- `velocity_forcing`, `scalar_forcing` — the forcing strategies for the velocity and the scalar, each
  an `AbstractForcing` (pass `NoForcing()` to leave a field undriven).

!!! warning "A strategy with mutable bookkeeping cannot drive both fields"
    Its bookkeeping belongs to one field, so passing the same *mutable* strategy instance as both
    `velocity_forcing` and `scalar_forcing` throws an `ArgumentError` naming it. Build two. The
    package's own strategies carry nothing between calls and may be shared.

!!! warning "A defaulted controller settling time never drives the scalar"
    A [`VarianceController`](@ref GBGCloudPhysics.Forcing.VarianceController) whose
    `turnover_time` was left at its default derives the settling time from a kinetic-energy law,
    which is meaningless for a scalar variance — passed as `scalar_forcing` with a positive gain
    it throws an `ArgumentError`. Pass the flow's turnover time explicitly.

# Fields
The plain constructor `FlowConditions(viscosity, diffusivity, velocity_forcing, scalar_forcing)` takes the
four fields directly, in the order shown:
- `viscosity`, `diffusivity` — ``\\nu`` and ``\\varkappa``, as the keywords of the same names, stored as
  `Float64`.
- `velocity_forcing`, `scalar_forcing` — the two forcing strategies, as the keywords of the same names.
"""
struct FlowConditions{VF<:AbstractForcing, SF<:AbstractForcing}
  viscosity::Float64
  diffusivity::Float64
  velocity_forcing::VF
  scalar_forcing::SF

  # The guards live in the INNER constructor so that no construction path skips them — the docstring
  # advertises the plain positional form alongside the keyword one, and both must honour the same
  # contract (the auto-generated positional form once bypassed the guards; a run built through it
  # could carry ν ≤ 0, ϰ ≤ 0, or one mutable forcing driving both fields, and each failed far from
  # the call that caused it).
  function FlowConditions(viscosity::Float64, diffusivity::Float64, velocity_forcing::VF,
                          scalar_forcing::SF) where {VF<:AbstractForcing, SF<:AbstractForcing}
    # A non-positive diffusivity is not a physical regime, and nothing downstream notices — the
    # run's blow-up guard reads the velocity, which stays perfectly finite while the scalar is
    # entirely NaN — so the check belongs here, where the value arrives.
    isfinite(viscosity) && viscosity > 0 ||
      throw(ArgumentError("`viscosity` must be positive and finite [m²/s], got $viscosity"))
    isfinite(diffusivity) && diffusivity > 0 ||
      throw(ArgumentError("`diffusivity` must be positive and finite [m²/s], got $diffusivity"))
    # One instance driving both fields conflates their bookkeeping — but only for a strategy that HAS
    # per-field state to conflate. An immutable forcing (`VarianceRescaling`, `Linear`, `ConstantPower`)
    # carries only its band and its target, so sharing one is harmless; `===` would not even
    # distinguish two separately-built copies of it, since Julia compares immutables by value. The
    # hazard is exactly the mutable strategies, whose working storage and random stream are per-field. Caught
    # here rather than left to a docstring warning, since the run would otherwise proceed quietly wrong.
    ismutable(velocity_forcing) && velocity_forcing === scalar_forcing &&
      throw(ArgumentError("the same $(nameof(typeof(velocity_forcing))) instance was given as both " *
                          "`velocity_forcing` and `scalar_forcing`; that strategy carries per-field " *
                          "state, so construct one instance per forced field"))
    # A defaulted controller settling time is Bassenne's kinetic-energy law — valid only when the
    # target IS a kinetic energy. Bound to the scalar, the derived tℓ would scale with the scalar's
    # amplitude unit and break the scalar equation's exact linearity in φ (owner-ruled 2026-08-25).
    # At gain = 0 the restoring term vanishes and tℓ never enters the dynamics, so the marginal
    # law stays legal whatever the provenance.
    scalar_forcing isa VarianceController && scalar_forcing.turnover_time_derived &&
      scalar_forcing.gain > 0 &&
      throw(ArgumentError("this `VarianceController` is bound as `scalar_forcing` but its " *
                          "`turnover_time` was left at the default, which derives the settling " *
                          "time from a kinetic-energy law; a scalar variance is not an energy, so " *
                          "the derived value would depend on the scalar's amplitude unit. Pass " *
                          "`turnover_time` explicitly — the flow's large-eddy turnover time " *
                          "2k/(3ε) is the physical choice."))
    return new{VF, SF}(viscosity, diffusivity, velocity_forcing, scalar_forcing)
  end
end

# The positional form with non-Float64 diffusivities promotes, then runs the same inner guards.
FlowConditions(viscosity::Real, diffusivity::Real, velocity_forcing::AbstractForcing,
               scalar_forcing::AbstractForcing) =
  FlowConditions(Float64(viscosity), Float64(diffusivity), velocity_forcing, scalar_forcing)


"""
    scalar_diffusivity(conditions) -> Float64

The scalar diffusivity ``\\varkappa`` the [`FlowConditions`](@ref) `conditions` carry for the scalar.
"""
scalar_diffusivity(conditions::FlowConditions) = conditions.diffusivity

FlowConditions(; viscosity, diffusivity, velocity_forcing, scalar_forcing) =
  FlowConditions(Float64(viscosity), Float64(diffusivity), velocity_forcing, scalar_forcing)


# Phase-shift dealiasing scratch + the two translation kernels (present only when `dealiasing isa
# PhaseShift`). The kernels are built once from the half-cell displacement; the scalar fields are
# `nothing` for a velocity-only run.
struct PhaseShiftBuffers{K, KB, VS, VP, SS, SP}
  to_shifted::K                   # translation kernel: recover a field on the grid displaced by +½ cell
  back::K                         # translation kernel: shift a displaced term back to the grid
  back_dealiased::KB              # back ∘ the spherical truncation, composed once — the final averaging convolve's kernel
  velocity_shifted::VS            # û on the displaced grid, then the displaced nonlinear term
  u_shifted::VP                   # velocity recovered on the displaced grid
  omega_shifted::VP               # vorticity recovered on the displaced grid
  scalar_shifted::SS              # φ̂ on the displaced grid, then the displaced flux divergence (or nothing)
  scalar_copy::SS                 # recovery scratch for the displaced scalar (or nothing)
  phi_shifted::SP                 # scalar recovered on the displaced grid (or nothing)
end

# Build the two translation kernels once (offset = half a cell), their composition with the
# spherical truncation (the averaging convolve applies both in one pass), and the
# displaced-evaluation scratch; the scalar fields only when a scalar is evolved. A scalar kernel
# translates a vector or scalar field alike.
function PhaseShiftBuffers(domain::FixedDomain, scalar::Bool)
  δ = 0.5 .* domain.grid.grid_spacing
  back = translation_kernel(domain.multipliers, δ)
  return PhaseShiftBuffers(
    translation_kernel(domain.multipliers, .-δ),              # sample on the +½-cell grid (negated offset)
    back,
    convolve(domain.dealias, back),                           # 𝔻 ∘ back — kilobytes, never a field
    new_vector_field_spectral(domain),
    new_vector_field_physical(domain), new_vector_field_physical(domain),
    scalar ? new_scalar_field_spectral(domain) : nothing,
    scalar ? new_scalar_field_spectral(domain) : nothing,
    scalar ? new_scalar_field_physical(domain) : nothing,
  )
end


# The rate a forcing folds into the integrating factor, or `nothing`. `steady_linear_rate` is handed no field, so
# a rate is steady by construction (decision 106); what is checked here is only that the integrating
# factor can take it — a radial kernel, evaluated per mode, or a stored scalar field.
function _steady_rate(domain::FixedDomain, forcing)
  rate = steady_linear_rate(forcing, domain)
  rate === nothing || rate isa RadialKernel || rate isa ScalarFieldSpectral ||
    throw(ArgumentError("$(nameof(typeof(forcing)))'s steady_linear_rate returned a " *
                        "$(nameof(typeof(rate))); the integrating factor takes a radial kernel, a " *
                        "scalar field in spectral representation, or `nothing`."))
  return rate
end


# Does this forcing define a method the run cannot call — one written to an earlier, shorter form of the function?
# `add_forcing_source!` gained the stage field and the diffusivity, `prepare_forcing!` the forcing's
# evolving state. The arity is the whole question, so the method table is enumerated rather than
# asked through `which`, which resolves a call, not a definition.
function _defines_outdated_method(f, forcing, arguments::Int)
  overrides = false
  callable = false
  for m in methods(f, Tuple{typeof(forcing), Vararg{Any}})
    signature = Base.unwrap_unionall(m.sig)
    length(signature.parameters) >= 2 || continue
    accepted = signature.parameters[2]
    accepted isa TypeVar && (accepted = accepted.ub)
    accepted === AbstractForcing && continue        # the do-nothing fallback itself
    overrides = true
    # the function type plus the function's arguments, or a vararg that can absorb them
    (m.isva || length(signature.parameters) >= arguments + 1) && (callable = true)
  end
  # The question is whether a callable method EXISTS, not whether every method is one. Julia
  # auto-generates a short stub for an optional trailing argument, and a strategy may keep an old
  # overload for its own harness; both dispatch correctly on the run-shaped call, and an
  # every-method test locks them out of building a generator at all.
  return overrides && !callable
end


"""
    ResolvedGenerator(domain, conditions; scalar = false)

The `ResolvedGenerator` packs the flow's generator into one value a scheme can hold. It carries the
[`FlowConditions`](@ref) parameter record together with the assembly working storage its evaluations write
through: the quadratic-product fields, any steady forcing rate, and — when the domain
dealiases by [`PhaseShift`](@ref GBGCloudPhysics.SimulationDomain.PhaseShift) — the
buffers for evaluating on the half-cell-shifted grid.

That working storage is the generator's own storage, distinct from the run's
[`ObservablesCache`](@ref GBGCloudPhysics.Cache.ObservablesCache). The two
do meet at one point: the physical quadratic products are formed *in place over the cache's arrays*,
the negated Lamb vector ``\\boldsymbol{u}\\times\\boldsymbol{\\omega}`` over the cached vorticity and the scalar flux over the
cached velocity, so no product field in physical representation is allocated anywhere.

A time-marching scheme consumes the generator through a fixed protocol: [`prepare!`](@ref) once per
step, [`velocity_rhs!`](@ref) / [`scalar_rhs!`](@ref) at each stage state,
[`velocity_integrating_factor`](@ref) / [`scalar_integrating_factor`](@ref) for the exact linear
subflows, and [`finalize!`](@ref) after the completed step. The scheme does only stage arithmetic, so
it can never assemble the right-hand side from a mismatched intermediate state.

# Arguments
- `domain` — the [`FixedDomain`](@ref) the assembly storage is sized on.
- `conditions` — the `FlowConditions` the generator resolves: the viscosity, the scalar
  diffusivity, and the two forcing strategies.
- `scalar = false` — pass `true` when the run carries a passive scalar, as a scalar-forced run must.

[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) builds one for
you.

!!! note "One optimization crosses two protocol functions"
    Under `PhaseShift`, `velocity_rhs!` leaves the stage's displaced velocity (the velocity
    recovered on the grid shifted by half a cell) fresh for the same stage's `scalar_rhs!` to
    reuse. Neither function's signature carries the handoff: the generator records which `û` the
    displaced velocity was taken of, and `scalar_rhs!` reuses the working storage only when that record
    matches its own `û` and its caller promises, through its keyword `displaced_velocity_current`,
    that the working storage is still fresh. The record is never load-bearing: a mismatch only forces a
    rebuild of the same value.

# Fields
- `conditions` — the `FlowConditions` parameter record (``\\nu``, ``\\varkappa``, the forcings).
- `product_spectral` — the quadratic products' spectral image (the transformed negated Lamb vector
  ``\\boldsymbol{u}\\times\\boldsymbol{\\omega}``, or the transformed scalar flux
  ``\\boldsymbol{u}\\varphi``). In physical representation each product is formed in place over an
  operand's own array — the negated Lamb vector over the vorticity's, the flux over the velocity's —
  so no physical product array exists.
- `phase_shift` — the displaced-evaluation working storage and translation kernels (`PhaseShift` dealiasing
  only), else `nothing`.
- `velocity_rate`, `scalar_rate` — each field's steady linear forcing rate
  ``A(\\boldsymbol{\\kappa})``, as its forcing's
  [`steady_linear_rate`](@ref GBGCloudPhysics.Forcing.steady_linear_rate) returned it when
  the generator was built. For [`Linear`](@ref GBGCloudPhysics.Forcing.Linear) it is a
  radial kernel, evaluated per mode from the wavenumber magnitude and never stored. The
  integrating-factor functions return them alongside the viscous coefficient, so the forcing rides the
  exact linear solve instead of being added afterwards. Each is `nothing` for a field driven any
  other way, and `scalar_rate` also for a scalar-free generator.
- `displaced_velocity_source` — the `û` whose displaced velocity the `phase_shift` buffer holds,
  left fresh by `velocity_rhs!` for the same stage's `scalar_rhs!` (`PhaseShift` only). Reuse takes
  two conditions together: this record must match the caller's `û`, and the caller must promise
  through `displaced_velocity_current` that the working storage is still fresh. The record alone can only
  force a rebuild.
- `velocity_forcing_state`, `scalar_forcing_state` — each forcing's evolving state for the step
  `prepare!` opened, taken from the run's state so the forcing's per-stage source term can read it; `nothing` for a
  forcing that evolves none.
"""
mutable struct ResolvedGenerator{C<:FlowConditions, PS, PB, RK, SR}
  const conditions::C
  const product_spectral::PS
  const phase_shift::PB
  const velocity_rate::RK
  const scalar_rate::SR
  # PhaseShift: WHICH û the displaced velocity in u_shifted was built from, or `nothing` when the
  # scratch is stale. Identity rather than a bare freshness flag, because the reuse is only valid for
  # the very field the shift was taken of — a flag says "fresh" just as readily about a different
  # stage's velocity, and the mismatch is silent.
  displaced_velocity_source::Any
  # Each forcing's evolving state for the step `prepare!` opened, taken from the run's state so the
  # per-stage source term can read it: the right-hand-side verbs are handed a stage FIELD, not the
  # record it came from. Refreshed every step beside the working storage above, and `nothing` for a strategy
  # with no state of its own.
  velocity_forcing_state::Any
  scalar_forcing_state::Any
end

function ResolvedGenerator(domain::FixedDomain, conditions::FlowConditions; scalar::Bool = false)
  # `scalar = false` means this generator assembles no scalar right-hand side, so a scalar forcing
  # given alongside it has nowhere to act — it is never prepared, never applied, and never says so.
  # A run built this way integrates a scalar the forcing was supposed to drive and reports nothing
  # wrong, which is the quiet-wrong-answer this constructor already refuses in its sibling case.
  scalar || conditions.scalar_forcing isa NoForcing ||
    throw(ArgumentError("a $(nameof(typeof(conditions.scalar_forcing))) scalar forcing was given, " *
                        "but this generator is built with `scalar = false` and assembles no scalar " *
                        "right-hand side, so the forcing could never be applied. Pass " *
                        "`scalar = true`, or leave `scalar_forcing` at `NoForcing()`."))
  # `add_forcing_source!` gained the stage field and the diffusivity when state-dependent forcings
  # moved onto it, and `prepare_forcing!` the forcing's evolving state when that state moved into the run's
  # state. A strategy still written to an old form defines a method the run never calls —
  # dispatch simply falls through to the do-nothing default — so the forcing goes silently
  # unapplied. Refuse at construction.
  for forcing in (conditions.velocity_forcing, conditions.scalar_forcing)
    _defines_outdated_method(prepare_forcing!, forcing, 5) &&
      throw(ArgumentError("$(nameof(typeof(forcing))) defines prepare_forcing! with fewer than " *
                          "five arguments. Its form is now " *
                          "`prepare_forcing!(forcing, forcing_state, field, domain, dt)` — it is " *
                          "handed the forcing's evolving state, which the run's `ResolvedFields` keeps " *
                          "(see `initial_forcing_state`). A method written to the old form is never " *
                          "called, so the forcing would be silently ignored."))
    _defines_outdated_method(add_forcing_source!, forcing, 6) &&
      throw(ArgumentError("$(nameof(typeof(forcing))) defines add_forcing_source! with fewer than " *
                          "six arguments. Its form is now " *
                          "`add_forcing_source!(forcing, forcing_state, N̂, field, domain, diffusivity)` " *
                          "— it is called at every Runge-Kutta stage and is handed the forcing's " *
                          "evolving state, that stage's own field, and the diffusivity acting on it. " *
                          "A method written to an old form is never called, so the forcing would be " *
                          "silently ignored."))
  end
  return ResolvedGenerator(conditions,
                    new_vector_field_spectral(domain),
                    domain.dealiasing isa PhaseShift ? PhaseShiftBuffers(domain, scalar) : nothing,
                    _steady_rate(domain, conditions.velocity_forcing),
                    scalar ? _steady_rate(domain, conditions.scalar_forcing) : nothing,
                    nothing, nothing, nothing)
end


"""
    prepare!(generator, state, domain, dt)

Open a step of the generator: advance each forcing's evolving state, kept in the run's state, once
(the forcing's [`prepare_forcing!`](@ref GBGCloudPhysics.Forcing.prepare_forcing!)). A
scheme calls this once before its Runge–Kutta stages; the stage evaluations then consume what it
prepared. The steady per-mode linear forcing rates are not touched here: they were fixed once, when
the generator was built.

# Arguments
- `generator` — the [`ResolvedGenerator`](@ref) being opened.
- `state` — the start-of-step [`ResolvedFields`](@ref GBGCloudPhysics.State.ResolvedFields)
  the forcings read, whose evolving states they advance.
- `domain` — the [`FixedDomain`](@ref) on which the forcings advance their states.
- `dt` — the timestep the forcings prepare for.

Returns `generator`.
"""
function prepare!(generator::ResolvedGenerator, state, domain::FixedDomain, dt::Real)
  generator.displaced_velocity_source = nothing     # a new step opens with the displaced working storage stale
  generator.velocity_forcing_state = state.velocity_forcing_state
  generator.scalar_forcing_state = state.scalar_forcing_state
  conditions = generator.conditions
  prepare_forcing!(conditions.velocity_forcing, state.velocity_forcing_state, state.velocity_spectral, domain, dt)
  state.scalar_spectral === nothing ||
    prepare_forcing!(conditions.scalar_forcing, state.scalar_forcing_state, state.scalar_spectral, domain, dt)
  return generator
end


"""
    finalize!(generator, state, domain)

Close a step of the generator: apply each of its forcings' post-step projections (the
[`project_forcing!`](@ref GBGCloudPhysics.Forcing.project_forcing!) — e.g. the energy
rescale of a [`VarianceRescaling`](@ref GBGCloudPhysics.Forcing.VarianceRescaling)) to the
advanced state, velocity first, then the scalar when the run carries one. A scheme calls this once
after its final stage, so everything that follows the step — the diagnostics, the derived
observables, the tracer advance — sees the forced end-of-step fields. The name is this protocol's
step-closing function, unrelated to `Base.finalize`, Julia's garbage-collection finalizer vocabulary.

# Arguments
- `generator` — the [`ResolvedGenerator`](@ref) whose forcings project.
- `state` — the advanced [`ResolvedFields`](@ref GBGCloudPhysics.State.ResolvedFields) the
  projections act on.
- `domain` — the [`FixedDomain`](@ref) they act over.

Returns `state`.
"""
function finalize!(generator::ResolvedGenerator, state, domain::FixedDomain)
  project_forcing!(generator.conditions.velocity_forcing, state.velocity_spectral, domain)
  state.scalar_spectral === nothing || project_forcing!(generator.conditions.scalar_forcing, state.scalar_spectral, domain)
  return state
end





# The κ = 0 (mean) mode of the assembled advective term is removed EXACTLY. The continuous law is
# momentum conservation on a periodic box: ⟨ω×u⟩ = 0, since ω×u is a gradient plus a divergence.
# Discretely it holds only to roundoff, and the mode has no restoring term — the Leray projection
# legitimately keeps constants (ℙ(0) = I) and the integrating factor is exp(0) = 1 there — so the
# residual is integrated undamped and, the flow being chaotic, grows at the Lyapunov rate: measured 3%
# of u′ after 3000 Float32 steps. Every reference DNS pins this mode. The projection sits BETWEEN the
# nonlinear assembly and the forcing source on purpose: the exact law covers the advective term alone,
# so a forcing that deliberately drives a mean remains expressible and honest. An O(1) write, below
# field scale — outside the pass ledgers by the same rule as the tracers' M×3 reads.
"""
    velocity_rhs!(N̂, generator, û, u, ω_consumed, domain)

Assemble the explicit right-hand side of the momentum equation into `N̂` — the dealiased,
Leray-projected rotational nonlinear term plus any additive forcing source. Two arguments are
written, not one: `N̂` receives the result, and `ω_consumed` is consumed in place — the
`_consumed` suffix marks it, since Julia's `!` convention flags only the first.

# Arguments
- `N̂` — the field in spectral representation receiving the assembled term.
- `generator` — the [`ResolvedGenerator`](@ref) whose conditions and assembly working storage are used.
- `û` — the stage velocity in spectral representation, only read: [`PhaseShift`](@ref GBGCloudPhysics.SimulationDomain.PhaseShift)'s
  evaluation on the half-cell-shifted grid consults it, and a mask strategy ([`TwoThirds`](@ref),
  [`HouLi`](@ref)) leaves it unused.
- `u` — the stage velocity in physical representation, only read.
- `ω_consumed` — the stage vorticity in physical representation, consumed (see the note below).
- `domain` — the [`FixedDomain`](@ref) whose dealiasing strategy and transforms assemble the term.

In physical space the rotational form writes the convective term through the Lamb vector
``\\boldsymbol{\\omega}\\times\\boldsymbol{u}``, by the identity

```math
(\\boldsymbol{u}\\cdot\\nabla)\\boldsymbol{u} = \\nabla\\bigl(\\tfrac{1}{2}\\lvert\\boldsymbol{u}\\rvert^{2}\\bigr) + \\boldsymbol{\\omega}\\times\\boldsymbol{u},
```

so that, with the Leray–Helmholtz projection ``\\mathbb{P}`` onto divergence-free fields absorbing the
pressure and the ``\\nabla\\bigl(\\tfrac{1}{2}\\lvert\\boldsymbol{u}\\rvert^{2}\\bigr)`` gradient, the momentum equation
becomes

```math
\\partial_t\\boldsymbol{u} = -\\mathbb{P} (\\boldsymbol{\\omega}\\times\\boldsymbol{u}) + \\nu\\nabla^{2}\\boldsymbol{u} + \\boldsymbol{f}.
```

Here ``\\boldsymbol{f}`` is the forcing. The term computed is the spectral image of ``-\\mathbb{P} (\\boldsymbol{\\omega}\\times\\boldsymbol{u})``,
dealiased by the domain's [`DealiasingStrategy`](@ref), plus the per-stage additive source of the
generator's velocity forcing (its
[`add_forcing_source!`](@ref GBGCloudPhysics.Forcing.add_forcing_source!)). Its minus
sign costs nothing: the product is formed as the negated Lamb vector
``\\boldsymbol{u}\\times\\boldsymbol{\\omega}``, operands in the order that carries the sign.

A mask strategy (`TwoThirds`, `HouLi`) forms the term once from `u`, `ω_consumed` and multiplies
by the domain's dealiasing multiplier, leaving `û` unused; `PhaseShift` forms it twice — from `u`,
`ω_consumed`, and from the fields recovered on a grid displaced by half a cell (using `û` and the
generator's displaced-evaluation working storage) — averages the two to cancel the aliasing, then truncates
spherically with that multiplier.

Two linear pieces are deliberately not in `N̂`: the viscous term and the exactly-linear part of a
forcing are advanced exactly by the integrating factor ([`velocity_integrating_factor`](@ref)).

The advective term's ``\\kappa = 0`` mode is zeroed exactly
(``\\langle\\boldsymbol{\\omega}\\times\\boldsymbol{u}\\rangle = 0`` holds discretely only to
roundoff, and the mean mode has no viscous damping); the forcing source, added after, may carry a mean.

Returns `N̂`.

!!! note "The vorticity argument is read and then overwritten"
    The negated Lamb vector is formed in place over the vorticity's array — the backend's cross product may
    write into one of its operands — so `ω_consumed` must hold the vorticity on entry and no longer
    does on return, while `u` is only read. This is what keeps a product field in physical
    representation from existing at all; passing a copy instead would cost a resident ``N^{3}``
    vector (``N`` the grid points per axis), which the package's preference for the smallest working set forbids.

    Which operand is consumed follows the physics, not the argument position: the negated Lamb
    vector forms over the vorticity here, and the scalar flux over the velocity in
    [`scalar_rhs!`](@ref) — which is why both name the consumed argument rather than leaving a caller
    to infer it. Only the spectral product working storage remains on the generator, and the operation
    allocates nothing.
"""
velocity_rhs!(N̂, generator::ResolvedGenerator, û, u, ω_consumed, domain::FixedDomain) =
  (_velocity_nonlinear!(domain.dealiasing, N̂, generator, û, u, ω_consumed, domain);
   mean_free_projection!(N̂);
   add_forcing_source!(generator.conditions.velocity_forcing, generator.velocity_forcing_state, N̂, û,
                       domain, generator.conditions.viscosity))

# Mask strategies (TwoThirds / HouLi): one evaluation, the low-pass kernel folded into the
# projection's own pass (the kernel-composed ℙ arity) — one pass fewer than project-then-convolve.
function _velocity_nonlinear!(::DealiasingStrategy, nonlinear, generator, û, u, ω_consumed, domain::FixedDomain)
  _velocity_advective_term!(nonlinear, u, ω_consumed, domain, generator.product_spectral, domain.dealias)
  return nonlinear
end

# Phase-shift: average the primary and the half-cell-displaced evaluation (cancels the odd-parity
# aliases); the spherical `domain.dealias` truncation removes the surviving two-axis aliases, folded
# into the passes rather than swept separately — the primary carries it inside its projection, and
# the displaced term picks it up through the composed shift-back∘truncation kernel of the averaging
# convolve, so no whole-field truncation pass remains.
function _velocity_nonlinear!(::PhaseShift, nonlinear, generator, û, u, ω_consumed, domain::FixedDomain)
  phase_shift = generator.phase_shift
  product_spectral = generator.product_spectral
  T = field_scalar_type(nonlinear)
  _velocity_advective_term!(nonlinear, u, ω_consumed, domain, product_spectral, domain.dealias)   # primary, truncated
  convolve!(phase_shift.velocity_shifted, û, phase_shift.to_shifted)                                   # û on the displaced grid
  to_physical!(phase_shift.u_shifted, phase_shift.velocity_shifted, domain.transform_plans, product_spectral)
  vorticity_physical!(phase_shift.omega_shifted, phase_shift.velocity_shifted, domain, product_spectral)
  # The displaced assembly consumes ω_shifted only, so u_shifted still holds this stage's displaced
  # velocity — left fresh for the scalar assembly of the SAME stage (the freshness contract that
  # deletes its re-recovery, decision 45).
  generator.displaced_velocity_source = û
  _velocity_advective_term!(phase_shift.velocity_shifted, phase_shift.u_shifted, phase_shift.omega_shifted, domain, product_spectral)
  # Shift-back, two-grid average, and truncation in ONE α/β convolve: ½·(𝔻⊙back)⊙(displaced) +
  # ½·(primary, already truncated) — the composed kernel is built once at construction.
  convolve!(nonlinear, phase_shift.velocity_shifted, phase_shift.back_dealiased, T(1 // 2), T(1 // 2))
  return nonlinear
end

# The pseudospectral −ℙ(ω×u) in spectral representation, taken as ℙ(u×ω): the Lamb vector is ω×u, and
# the operand order below is the whole of the sign — no negation pass. An optional dealias kernel folds
# into the projection's own pass (the kernel-composed arity; `nothing` gives the raw projected term).
# The negated Lamb vector is formed IN PLACE over ω's array: the backend's cross product reads each grid
# point's whole fiber before writing, so the destination may be an operand, and the product needs no
# physical register of its own (ω is dead the instant after the cross — the projection's spectral
# image carries the term from here).
function _velocity_advective_term!(out, u, ω, domain::FixedDomain, product_spectral, kernel = nothing)
  cross!(ω, u, ω)
  to_spectral!(product_spectral, ω, domain.transform_plans)
  kernel === nothing ? helmholtz_projection!(out, product_spectral, domain.multipliers) :
                       helmholtz_projection!(out, product_spectral, domain.multipliers, kernel)
  return out
end


"""
    velocity_integrating_factor(generator, δt)

The function gives the velocity's exact linear subflow over a substep ``\\delta t`` (`δt`) as the
parameters of its exponential rather than a materialized kernel. The `generator` (a [`ResolvedGenerator`](@ref))
supplies the viscosity ``\\nu`` and the linear forcing rate; `δt` is the sub-interval the stage advances.

The linear part of the momentum equation — the diffusion
``\\partial_t\\boldsymbol{u} = \\nu\\nabla^{2}\\boldsymbol{u}``, plus any linear forcing rate
``A(\\boldsymbol{\\kappa})``, fixed when the generator was built — is solved exactly in spectral
representation by the per-mode multiplier

```math
\\mathcal{E}(\\boldsymbol{\\kappa}) = \\exp\\bigl((A(\\boldsymbol{\\kappa}) - \\nu\\lvert\\boldsymbol{\\kappa}\\rvert^{2}) \\delta t\\bigr),
```

with ``A = 0`` when no linear forcing is active. Multiplying a field by ``\\mathcal{E}`` advances its
viscous (and linear-forcing) part exactly — machine-exact, with no stability restriction; only a
scheme's explicit stage combination carries truncation error.

A scheme applies the multiplier through the backend's fused exponential convolution
(`exponential_convolve!`),
which evaluates it per mode from the wavenumber arrays: nothing is built, stored, or swept for it.
Returns the named tuple `(; coefficient, offset_scale, offset)` that function takes:
``\\texttt{coefficient} = -\\nu\\delta t`` (the factor on ``\\lvert\\boldsymbol{\\kappa}\\rvert^{2}``),
``\\texttt{offset\\_scale} = \\delta t``, and ``\\texttt{offset} = A(\\boldsymbol{\\kappa})``, a radial
kernel or a stored field, or `nothing` without a linear forcing.
"""
velocity_integrating_factor(generator::ResolvedGenerator, δt::Real) =
  (coefficient = -generator.conditions.viscosity * δt, offset_scale = δt,
   offset = generator.velocity_rate)


"""
    scalar_integrating_factor(generator, δt)

The function gives the passive scalar's exact linear subflow over a substep `δt` as the same exponential parameters
[`velocity_integrating_factor`](@ref) returns for `generator`, with the scalar diffusivity
``\\varkappa`` in place of
``\\nu`` and the scalar forcing's linear rate in place of the velocity's.
"""
scalar_integrating_factor(generator::ResolvedGenerator, δt::Real) =
  (coefficient = -scalar_diffusivity(generator.conditions) * δt,
   offset_scale = δt,
   offset = generator.scalar_rate)


"""
    scalar_rhs!(N̂, generator, û, φ̂, u_consumed, φ, domain;
                displaced_velocity_current = false)

Assemble the explicit right-hand side of the passive-scalar equation into `N̂` — the dealiased
advection term plus any additive forcing source. Two arguments are written, not one: `N̂` receives
the result, and `u_consumed` is consumed in place — the `_consumed` suffix marks it, since Julia's
`!` convention flags only the first.

# Arguments
- `N̂` — the field in spectral representation receiving the assembled term.
- `generator` — the [`ResolvedGenerator`](@ref) whose conditions and assembly working storage are used.
- `û`, `φ̂` — the stage velocity and scalar in spectral representation, only read: [`PhaseShift`](@ref GBGCloudPhysics.SimulationDomain.PhaseShift)
  consults them, and a mask strategy leaves both unused.
- `u_consumed` — the stage velocity in physical representation, consumed (see the note below).
- `φ` — the stage scalar in physical representation, only read.
- `domain` — the [`FixedDomain`](@ref) whose dealiasing strategy and transforms assemble the term.
- `displaced_velocity_current = false` — the reuse promise for `PhaseShift`'s displaced velocity,
  explained below.

In conservative form the advection is ``-\\nabla\\cdot(\\boldsymbol{u}\\varphi)`` (equal to
``-\\boldsymbol{u}\\cdot\\nabla\\varphi`` since ``\\nabla\\cdot\\boldsymbol{u} = 0``). The conservative
form conserves the scalar mean exactly: the divergence has no ``\\boldsymbol{\\kappa}=\\boldsymbol{0}``
component, and the domain's dealiasing multiplier (the sharp ``2/3`` rule by default) leaves
that mode untouched.

The term is computed pseudospectrally as
``- \\operatorname{dealias}\\bigl(\\mathrm{i}\\boldsymbol{\\kappa}\\cdot\\widehat{\\boldsymbol{u}\\varphi}\\bigr)``,
plus the per-stage additive source of the generator's scalar forcing (its
[`add_forcing_source!`](@ref GBGCloudPhysics.Forcing.add_forcing_source!)).

The dealiasing strategy controls the aliasing of the quadratic product. A mask strategy
([`TwoThirds`](@ref), [`HouLi`](@ref)) forms the flux once from `u_consumed`, `φ`, leaving `û` and
`φ̂` unused. `PhaseShift` instead averages it with the flux recovered on a grid displaced
half a cell — using `φ̂` and the generator's displaced-evaluation working storage, and reading the displaced
velocity the same stage's [`velocity_rhs!`](@ref) left fresh there (a bare `scalar_rhs!` with no
preceding velocity evaluation rebuilds it from `û` instead) — before the spherical truncation.

The diffusion ``\\varkappa\\nabla^{2}\\varphi`` and the exactly-linear part of a forcing are not in
`N̂`: they are advanced exactly by [`scalar_integrating_factor`](@ref).

Pass `displaced_velocity_current = true` only if nothing has changed since this generator's
`velocity_rhs!` was called on the same `û` — a time-stepping scheme knows this because it evaluates
both right-hand sides at one stage before updating either field; a hand-written caller generally
does not. Reuse needs both the keyword and the generator's recorded source matching `û`. The
record alone can only force a rebuild, never a wrong reuse; the keyword is the load-bearing half —
containers are rewritten in place, so a false promise over the *same* container is quietly wrong,
where the default merely rebuilds (one shift, three inverse transforms) and stays correct.

The advective term's ``\\kappa = 0`` mode is zero exactly by construction, under every dealiasing
strategy: the divergence multiplier ``\\mathrm{i}\\boldsymbol{\\kappa}`` vanishes identically at
``\\boldsymbol{\\kappa} = \\boldsymbol{0}``, so no further step removes it. That exactness matters,
since the mean of ``\\varphi`` has no diffusive damping. The forcing source, added after, may carry
a mean.

Returns `N̂`.

!!! note "The assembly consumes the velocity argument"
    The flux ``\\boldsymbol{u}\\varphi`` is formed in place over the velocity's array (a pointwise
    product may write into an operand), so on return `u_consumed` no longer holds the velocity; `φ`
    is only read. As in `velocity_rhs!`, the consumed argument is fixed by the physics rather than
    by its position in the signature, and is named for it. Only the spectral product working storage remains
    on the generator, and the operation allocates nothing.
"""
scalar_rhs!(N̂, generator::ResolvedGenerator, û, φ̂, u_consumed, φ, domain::FixedDomain;
            displaced_velocity_current::Bool = false) =
  (_scalar_nonlinear!(domain.dealiasing, N̂, generator, û, φ̂, u_consumed, φ, domain,
                      displaced_velocity_current);
   add_forcing_source!(generator.conditions.scalar_forcing, generator.scalar_forcing_state, N̂, φ̂, domain,
                       scalar_diffusivity(generator.conditions)))

# Mask strategies: one flux evaluation, then the divergence with the low-pass kernel AND the −∇·
# sign folded into its own pass (the kernel-composed arity, α = −1) — one pass fewer.
function _scalar_nonlinear!(::DealiasingStrategy, nonlinear, generator, û, φ̂, u_consumed, φ, domain::FixedDomain,
                            displaced_velocity_current::Bool = false)
  _scalar_flux_divergence!(nonlinear, u_consumed, φ, domain, generator.product_spectral, domain.dealias, -1)
  return nonlinear
end

# Phase-shift: average the primary and half-cell-displaced flux divergences (cancels the odd-parity
# aliases); the spherical truncation and the −∇· sign fold into the passes — the primary carries
# both inside its divergence, the displaced term picks the truncation up through the composed
# shift-back∘truncation kernel and the sign through the averaging α — so no whole-field truncation
# pass remains.
function _scalar_nonlinear!(::PhaseShift, nonlinear, generator, û, φ̂, u_consumed, φ, domain::FixedDomain,
                            displaced_velocity_current::Bool = false)
  phase_shift = generator.phase_shift
  # The generator's `scalar` keyword gates the displaced-scalar scratch as well as the forcing-rate
  # array, so a generator built without it has nowhere to recover φ̂ on the displaced grid. Reaching
  # that here surfaced as a `MethodError` from inside the field library, naming a dependency's
  # internals rather than the keyword the caller set.
  phase_shift.scalar_shifted === nothing &&
    throw(ArgumentError("this generator was built with `scalar = false`, so it carries no " *
                        "displaced-scalar scratch and cannot assemble a scalar right-hand side " *
                        "under `PhaseShift` dealiasing. Rebuild it with `scalar = true`."))
  product_spectral = generator.product_spectral
  T = field_scalar_type(nonlinear)
  _scalar_flux_divergence!(nonlinear, u_consumed, φ, domain, product_spectral, domain.dealias, -1)   # primary −𝔻∇·(uφ)
  # The same stage's velocity assembly left the displaced velocity fresh in u_shifted (its displaced
  # assembly consumes only ω_shifted), so the re-recovery — one shift convolve and three inverse
  # transforms — exists only on the fallback path a hand-run bare `scalar_rhs!` takes (decision 45).
  # The reuse needs BOTH: the caller's assurance that no field has changed since `velocity_rhs!`
  # (only a scheme evaluating both right-hand sides at one stage can give it), and a matching `û`.
  # Identity alone is not enough — these containers are written in place, so the same object holds a
  # different stage's velocity a moment later and `===` cannot tell the two apart. Defaulting to the
  # rebuild makes a hand-run pairing correct rather than quietly wrong.
  if !(displaced_velocity_current && generator.displaced_velocity_source === û)
    convolve!(phase_shift.velocity_shifted, û, phase_shift.to_shifted)                                   # û on the displaced grid
    to_physical!(phase_shift.u_shifted, phase_shift.velocity_shifted, domain.transform_plans, product_spectral)
  end
  generator.displaced_velocity_source = nothing     # the flux below consumes u_shifted
  convolve!(phase_shift.scalar_shifted, φ̂, phase_shift.to_shifted)                                       # φ̂ on the displaced grid
  to_physical!(phase_shift.phi_shifted, phase_shift.scalar_shifted, domain.transform_plans, phase_shift.scalar_copy)
  _scalar_flux!(product_spectral, phase_shift.u_shifted, phase_shift.phi_shifted, domain)                # (u_s φ_s)^, formed over u_s
  divergence!(phase_shift.scalar_shifted, product_spectral, domain.multipliers)                          # displaced ∇·, still on the displaced grid
  # The shift-back symbol commutes through the iκ· contraction (iκ·(ĝ v̂) = ĝ (iκ·v̂)), so it rides
  # the averaging convolve with the truncation composed in and the sign on α:
  # −½·(𝔻⊙back)⊙(displaced ∇·) + ½·(primary, already −𝔻∇·).
  convolve!(nonlinear, phase_shift.scalar_shifted, phase_shift.back_dealiased, T(-1 // 2), T(1 // 2))
  return nonlinear
end

# ∇·(uφ) in spectral representation — with an optional dealias kernel and sign folded into the
# divergence's own pass (the kernel-composed arity; `nothing` gives the raw divergence).
function _scalar_flux_divergence!(out, u, φ, domain::FixedDomain, product_spectral,
                                  kernel = nothing, α = 1)
  _scalar_flux!(product_spectral, u, φ, domain)
  if kernel === nothing
    # No kernel to fold `α` into, so it is applied here. Dropping it — as this branch did — silently
    # returned +∇·(uφ) to a caller who asked for the −∇· the scalar equation needs.
    divergence!(out, product_spectral, domain.multipliers)
    isone(α) || multiply!(out, α, out)
  else
    divergence!(out, product_spectral, domain.multipliers, kernel, α, 0)
  end
  return out
end

# The flux uφ (a vector), transformed to spectral into `flux_spectral`. The flux is formed IN PLACE
# over u's array (the pointwise multiply writes each grid point from its own operands, so the
# destination may be an operand): u is dead the instant after the multiply, and the flux needs no
# physical register of its own.
function _scalar_flux!(flux_spectral, u, φ, domain::FixedDomain)
  multiply!(u, φ, u)
  to_spectral!(flux_spectral, u, domain.transform_plans)
  return flux_spectral
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section). The conditions
# print their two numbers and nest each forcing's own display; the generator prints its conditions,
# its assembly working storage through the field library's `show` (the grid and storage it was built on),
# and the two things a caller is refused on — whether it carries the displaced-grid working storage of
# `PhaseShift` and whether that working storage extends to a scalar. The rate cached values are filled only under a
# `Linear` forcing (its `steady_linear_rate`), so their absence is a fact of the conditions, not of
# the moment. An optional part prints through its own display when present and as `no …` when not.

Base.show(io::IO, conditions::FlowConditions) =
  print(io, "FlowConditions(viscosity ", conditions.viscosity, ", diffusivity ", conditions.diffusivity,
        ", velocity_forcing ", conditions.velocity_forcing, ", scalar_forcing ", conditions.scalar_forcing, ")")

function Base.show(io::IO, buffers::PhaseShiftBuffers)
  print(io, "PhaseShiftBuffers(", buffers.velocity_shifted)
  isnothing(buffers.scalar_shifted) ? print(io, ", no scalar") :
    print(io, ", scalar_shifted ", buffers.scalar_shifted)
  print(io, ")")
end

_show_optional(io::IO, name, value, absent) =
  isnothing(value) ? print(io, ", no ", absent) : print(io, ", ", name, " ", value)

function Base.show(io::IO, generator::ResolvedGenerator)
  print(io, "ResolvedGenerator(", generator.conditions, ", product_spectral ", generator.product_spectral)
  _show_optional(io, "phase_shift", generator.phase_shift, "phase-shift scratch")
  _show_optional(io, "velocity_rate", generator.velocity_rate, "velocity-rate slot")
  _show_optional(io, "scalar_rate", generator.scalar_rate, "scalar-rate slot")
  print(io, ")")
end


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# The cloud's direct numerical simulation: the model, its generator, and the coupling's right-hand side.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    DNS(domain; velocity_forcing, supersaturation_forcing, k = nothing, ε = nothing,
        var_s_w = nothing, field_integration_scheme = IFLowStorageRK3(),
        cfl = recommended_cfl(field_integration_scheme, domain), max_dt = Inf,
        particle_integration_scheme = AB(3), shortened_first_steps = true,
        interpolation_scheme = CatmullRom, traversal_mode = :automatic,
        unwrapped = false)
    DNS(; grid_points_per_axis, side_length, dealiasing = TwoThirds(),
        element_type = Float64, array_family = Array, kwargs...)

Direct numerical simulation of the cloud parcel: the turbulent velocity and the supersaturation
field are resolved on the grid of `domain` (a
[`FixedDomain`](@ref GBGCloudPhysics.SimulationDomain.FixedDomain)), and every droplet and ice
particle is followed through them, growing on the supersaturation it meets and returning its
condensation to the field. Nothing is assumed about the fluctuations: their statistics are an
outcome of the run. The second form builds the domain on a cube of side `side_length` [m] with
`grid_points_per_axis` points along each axis and passes the other keywords on.

The arguments are:
- `velocity_forcing`, `supersaturation_forcing` — how the velocity and the supersaturation
  fluctuation are forced, each a forcing of the [`Forcing`](@ref GBGCloudPhysics.Forcing) module,
  built or in its keyword form; `NoForcing()` for none. A keyword form that leaves its strength
  out takes it from the levels below.
- `k`, `ε` — the stationary state the velocity forcing holds: the kinetic energy ``k`` [m²/s²] or
  the dissipation rate ``\\varepsilon`` [m²/s³], at most one, or neither when the forcing states its
  own target; the other is predicted
  ([`predicted_stationary_state`](@ref GBGCloudPhysics.SimulationRun.predicted_stationary_state)).
- `var_s_w` — the variance of the supersaturation fluctuations the supersaturation forcing holds
  when it is left without a target, and the level the field is seeded at.
- `field_integration_scheme`, `cfl`, `max_dt` — the fields' scheme,
  [`IFLowStorageRK3`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK3) or
  [`IFLowStorageRK4`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK4); the advective Courant
  number of the step; a ceiling on the step [s].
- `particle_integration_scheme`, `interpolation_scheme` — the scheme the particles move with,
  [`AB`](@ref GBGCloudPhysics.Propagator.AB)`(k)`, and the grid-to-point scheme every gather and
  scatter at the particles uses. `AB(3)` with `CatmullRom` is the pair for `IFLowStorageRK3`,
  `AB(4)` with `LalescuSpline(6)` the pair for `IFLowStorageRK4`.
- `shortened_first_steps` — whether the first steps are shortened while the particles' trails fill
  (below).
- `traversal_mode` — `:automatic` (the particles visited in the order of their cells, rebuilt
  from their positions each time they move, so a continued run repeats the original to the last
  bit), `:manual` (built once, rebuilt by the caller, which gives that up) or `:none`.
- `unwrapped` — whether the run also keeps the particles' unwrapped positions.

The particle scheme integrates over the last ``k`` samples of each particle's trail, and at the
start it has fewer: the first step is forward Euler, whose error over a full step would cut the
coupled run's order to two. Under `shortened_first_steps` the first step is
``\\tau (\\Delta t/\\tau)^{q/2}``, with ``\\Delta t`` the step the other bounds give, ``q`` the
smallest of ``k``, the field scheme's order and two more than the interpolant's smoothness, and
``\\tau`` the smaller of the Kolmogorov time ``\\sqrt{\\nu/\\varepsilon}`` and the phase
relaxation time of the mean supersaturation; each later step is at most twice the one before.
A step given by hand is refused while the trails fill, and taken as given afterwards.

A forced field with no level is refused, and so is a level beside `NoForcing()`, which nothing
would hold; a level stated twice, by the keyword and by the forcing's own target, is refused as
well. A forced field starts seeded at the level its forcing holds, an unforced one at rest: still
air, a uniform supersaturation.

The resolved turbulent velocity and
supersaturation fields of a resolved turbulent flow, with the droplets and ice particles carried through
them as Lagrangian particles that grow on the supersaturation they meet and give their
condensation back to the field. The velocity obeys the incompressible Navier–Stokes equations,
forced to a stated kinetic energy; the supersaturation ``s_\\text{w}`` obeys

```math
\\frac{\\mathrm{d} s_\\text{w}}{\\mathrm{d} t}
  = \\varkappa \\nabla^2 s_\\text{w} + A_1 g u_\\text{vert} - A_{2,\\text{w}} C_\\text{w} - A_{2,\\text{i}} C_\\text{i} + \\mathfrak{F}^{(s)},
```

with the condensation rate ``C_\\phi(\\boldsymbol{x}) = \\tfrac{4}{3}\\pi (\\rho_\\phi/\\rho_0) \\sum_\\alpha G(\\boldsymbol{x} - \\boldsymbol{x}_\\alpha)\\, \\mathrm{d}r_\\alpha^3/\\mathrm{d}t``
of each phase scattered from its particles onto the grid by the same stencil that reads the field
at a particle, and each particle's radius growing by the package's growth law at the
supersaturation interpolated to its position. The field carries the fluctuation ``s_\\text{w}'``
about the mean, which is the state's: the mean obeys the budget of the parcel, in closed form at the
particles' radii and the height the box has risen, and the fluctuation the same equation with the
uniform drive and the mean condensation removed.

# Examples
```julia
dns = DNS(; grid_points_per_axis = 64, side_length = 0.128,
          velocity_forcing = VarianceController(), k = 4e-3,
          supersaturation_forcing = VarianceController(), var_s_w = 0.02^2)
```
"""
struct DNS{D, VF, SF, FS, PS, I}
  domain                      :: D
  velocity_forcing            :: VF
  supersaturation_forcing     :: SF
  k                           :: Union{Nothing, Float64}
  ε                           :: Union{Nothing, Float64}
  var_s_w                     :: Union{Nothing, Float64}
  field_integration_scheme    :: FS
  cfl                         :: Float64
  max_dt                      :: Float64
  particle_integration_scheme :: PS
  shortened_first_steps       :: Bool
  interpolation_scheme        :: I
  traversal_mode              :: Symbol
  unwrapped                   :: Bool
  function DNS(domain::D, velocity_forcing::VF, supersaturation_forcing::SF, k, ε, var_s_w,
               field_integration_scheme::FS, cfl::Real, max_dt::Real, particle_integration_scheme::PS,
               shortened_first_steps::Bool, interpolation_scheme::I, traversal_mode::Symbol,
               unwrapped::Bool) where {D <: FixedDomain, VF, SF, FS, PS, I}
    level(x, name, meaning) = x === nothing ? nothing :
      (isfinite(x) && x > 0 ? Float64(x) : throw(ArgumentError("`$name` must be positive and finite, got $x: it is $meaning")))
    k = level(k, "k", "the kinetic energy [m²/s²] the velocity forcing holds")
    ε = level(ε, "ε", "the dissipation rate [m²/s³] the velocity forcing holds")
    var_s_w = level(var_s_w, "var_s_w", "the variance of the supersaturation fluctuations the forcing holds")
    k === nothing || ε === nothing ||
      throw(ArgumentError("the velocity's stationary state is given twice, by `k` and `ε`: give one, and the other is predicted"))
    _unforced(velocity_forcing) && (k !== nothing || ε !== nothing) &&
      throw(ArgumentError("a level `k` or `ε` is given beside `velocity_forcing = NoForcing()`, which holds none: " *
                          "give the forcing that holds it, or drop the level"))
    _unforced(supersaturation_forcing) && var_s_w !== nothing &&
      throw(ArgumentError("`var_s_w` is given beside `supersaturation_forcing = NoForcing()`, which holds none: " *
                          "give the forcing that holds it, or drop `var_s_w`"))
    (k !== nothing || ε !== nothing) && _stated_state(velocity_forcing) !== nothing &&
      throw(ArgumentError("the velocity's stationary state is given twice, by `$(k === nothing ? "ε" : "k")` and by " *
                          "the velocity forcing's own target: give it once, and leave the forcing's target out to fill it"))
    var_s_w !== nothing && _stated_variance(supersaturation_forcing) !== nothing &&
      throw(ArgumentError("the supersaturation's variance is given twice, by `var_s_w` and by the supersaturation " *
                          "forcing's own target: give it once, and leave the forcing's target out to fill it"))
    !_unforced(velocity_forcing) && k === nothing && ε === nothing && _stated_state(velocity_forcing) === nothing &&
      throw(ArgumentError("the velocity is forced and no level is stated: give `k` or `ε`, or the forcing's own target"))
    isfinite(cfl) && cfl > 0 || throw(ArgumentError("`cfl` must be a positive, finite number, got $cfl"))
    max_dt > 0 || throw(ArgumentError("`max_dt` must be positive, got $max_dt"))
    traversal_mode in (:automatic, :manual, :none) ||
      throw(ArgumentError("`traversal_mode` must be `:automatic`, `:manual` or `:none`, got :$traversal_mode"))
    return new{D, VF, SF, FS, PS, I}(domain, velocity_forcing, supersaturation_forcing, k, ε, var_s_w,
                                     field_integration_scheme, Float64(cfl), Float64(max_dt), particle_integration_scheme,
                                     shortened_first_steps, interpolation_scheme, traversal_mode, unwrapped)
  end
end

_unforced(f) = f isa NoForcing || f isa DeferredForcing{NoForcing}


"""
    DNSGenerator(domain, resolved, conditions, model, s_w_inv, droplets, ice)

The right-hand sides of a DNS on `domain` (a [`FixedDomain`](@ref GBGCloudPhysics.SimulationDomain.FixedDomain)):
the resolved flow's ([`ResolvedGenerator`](@ref GBGCloudPhysics.Generator.ResolvedGenerator),
`resolved` — the Navier–Stokes and scalar-advection terms with their forcings), the cloud's
coefficients ([`Conditions`](@ref GBGCloudPhysics.Generator.Conditions), `conditions` — the
thermodynamic coefficients, the growth laws and their multipliers), the model value `model` (a
[`DNS`](@ref), its forcings built on `domain`), the conserved supersaturation
combination `s_w_inv` fixed by the initial state
([`supersaturation_invariant`](@ref GBGCloudPhysics.Observables.supersaturation_invariant)), and the
grid-to-point scheme every gather and scatter at the particles uses (the model's). `droplets` and
`ice` are the state's [`PhaseParticles`](@ref GBGCloudPhysics.State.PhaseParticles), or `nothing`
for a phase the box does not hold; their concentrations and counts give the multiplicities.
`Simulation` builds one. The coupling's right-hand side is
[`particle_growth_rates!`](@ref), [`add_supersaturation_depletion!`](@ref) and
[`add_depletion_linear_term!`](@ref).

# Fields
- `domain`, `resolved`, `conditions`, `model`, `s_w_inv`, `interpolation_scheme` — as above.
- `multiplicity_w`, `multiplicity_i` — the physical particles each computational droplet or ice
  particle stands for: the concentration the particles carry times the box's volume over their
  number.
- `cell_volume` — the volume [m³] of one grid cell, which turns a scattered quantity into a density.
"""
struct DNSGenerator{D, RG, C, M, SI, T, S}
  domain               :: D
  resolved             :: RG
  conditions           :: C
  model                :: M
  s_w_inv              :: SI
  interpolation_scheme :: S
  multiplicity_w       :: T
  multiplicity_i       :: T
  cell_volume          :: T
end

function DNSGenerator(domain::FixedDomain, resolved::ResolvedGenerator, conditions::Conditions, model::DNS, s_w_inv,
                      droplets::Union{Nothing, PhaseParticles}, ice::Union{Nothing, PhaseParticles})
  T = _real_type(domain)
  volume = prod(T.(domain.grid.domain_size))
  multiplicity(::Nothing) = zero(T)
  multiplicity(particles::PhaseParticles) = particles.n * volume / length(particles.r)
  return DNSGenerator(domain, resolved, conditions, model, s_w_inv === nothing ? nothing : T(s_w_inv), model.interpolation_scheme,
                      multiplicity(droplets), multiplicity(ice), T(prod(domain.grid.grid_spacing)))
end


# The mean supersaturation over water of a DNS state: the closed form of the budget at the
# particles' radii and concentrations and the state's height, an absent phase holding no water.
function mean_water_supersaturation(generator::DNSGenerator{<:Any, <:Any, <:Any, <:Any, <:Real}, x::DNSState)
  p, T = generator.conditions, typeof(generator.s_w_inv)
  q_w = x.droplets === nothing ? zero(T) : liquid_water_mixing_ratio(x.droplets.n, x.droplets.r, p)
  q_i = x.ice === nothing      ? zero(T) : ice_water_mixing_ratio(x.ice.n, x.ice.r, p)
  return mean_water_supersaturation(generator.s_w_inv, q_w, q_i, x.h, p)
end


"""
    particle_growth_rates!(droplet_growth_rate, ice_growth_rate, generator;
                           droplet_s_w, ice_s_w, droplet_r², ice_r²)

Write each droplet's and each ice particle's growth rate ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s]
into `droplet_growth_rate` and `ice_growth_rate`, by the growth laws of the `generator`'s
[`Conditions`](@ref) and their multipliers ``\\lambda_{3,\\text{w}}``, ``\\lambda_{3,\\text{i}}``,
at the supersaturation over water given per particle (`droplet_s_w`, `ice_s_w`; an ice particle
grows at ``s_\\text{i} = A_4 (1 + s_\\text{w}) - 1``) and the squared radius given per particle
(`droplet_r²`, `ice_r²` [m²], never negative). A particle of zero radius has nothing to grow on
and its rate is zero. Every argument of an absent phase is `nothing`. Returns `nothing`.
"""
function particle_growth_rates!(droplet_growth_rate, ice_growth_rate, generator::DNSGenerator;
                                droplet_s_w, ice_s_w, droplet_r², ice_r²)
  T = typeof(generator.cell_volume)
  p = _typed(generator.conditions, T)
  droplet_growth_rate === nothing ||
    (droplet_growth_rate .= dr²dt.(Ref(p.droplet_growth), p.λ_3_w, p.A_3_w, droplet_s_w, sqrt.(droplet_r²)))
  ice_growth_rate === nothing ||
    (ice_growth_rate .= dr²dt.(Ref(p.ice_growth), p.λ_3_i, p.A_3_i, p.A_4 .* (one(T) .+ ice_s_w) .- one(T), sqrt.(ice_r²)))
  return nothing
end


"""
    add_supersaturation_depletion!(supersaturation_depletion, generator, domain;
        droplet_r²_before, droplet_r²_after, ice_r²_before, ice_r²_after,
        droplet_positions, ice_positions, droplet_weights, ice_weights,
        droplet_traversal = nothing, ice_traversal = nothing,
        physical_working, spectral_working)

Add to `supersaturation_depletion` (a scalar field in spectral representation on `domain`) the
depletion of the supersaturation fluctuation by the water the particles took between two squared
radii, `…_r²_before` and `…_r²_after` [m²]: each particle's
``\\lambda_2 A_2 \\tfrac{4}{3}\\pi (\\rho/\\rho_0)\\, m\\, (r_\\text{after}^3 - r_\\text{before}^3)``,
with ``\\rho = \\rho_\\text{w}`` or ``\\rho_\\text{i}`` and ``m`` the phase's multiplicity, divided by
the cell volume and scattered onto the grid at `…_positions` by the generator's interpolation
scheme, the adjoint of the interpolation that reads the field at a particle. The scattered field
is transformed, dealiased, and its mean dropped: the mean supersaturation is held apart, in closed
form. Summed over a step from its start, the depletion is the water the particles took from the
vapour in that step, in units of supersaturation.

The arguments are:
- `…_weights` — one value per particle (`ScalarPointValues`), overwritten with what each particle
  scatters.
- `…_traversal` — the order the particles are visited in, or `nothing`.
- `physical_working`, `spectral_working` — a scalar field in each representation on `domain`,
  overwritten: the first holds the scattered depletion on return, before its transform.

Every argument of an absent phase is `nothing`. Returns `supersaturation_depletion`.
"""
function add_supersaturation_depletion!(supersaturation_depletion, generator::DNSGenerator, domain::FixedDomain;
                                        droplet_r²_before, droplet_r²_after, ice_r²_before, ice_r²_after,
                                        droplet_positions, ice_positions, droplet_weights, ice_weights,
                                        droplet_traversal = nothing, ice_traversal = nothing,
                                        physical_working, spectral_working)
  T = typeof(generator.cell_volume)
  p = _typed(generator.conditions, T)
  fill!(field_data(physical_working), zero(T))
  scheme = generator.interpolation_scheme
  if droplet_weights !== nothing
    c_w = T(4) / 3 * (p.λ_2_w * p.A_2_w) * p.ρ_w / p.ρ_0 * generator.multiplicity_w / generator.cell_volume * T(π)   # π last: `4/3π` alone is Float64
    point_values(droplet_weights) .= c_w .* (sqrt.(droplet_r²_after) .^ 3 .- sqrt.(droplet_r²_before) .^ 3)
    anterpolate!(physical_working, droplet_positions, droplet_weights, scheme, one(T), one(T); traversal = droplet_traversal)
  end
  if ice_weights !== nothing
    c_i = T(4) / 3 * (p.λ_2_i * p.A_2_i) * p.ρ_i / p.ρ_0 * generator.multiplicity_i / generator.cell_volume * T(π)
    point_values(ice_weights) .= c_i .* (sqrt.(ice_r²_after) .^ 3 .- sqrt.(ice_r²_before) .^ 3)
    anterpolate!(physical_working, ice_positions, ice_weights, scheme, one(T), one(T); traversal = ice_traversal)
  end
  to_spectral!(spectral_working, physical_working, domain.transform_plans)
  view(field_data(spectral_working), 1:1, 1:1, 1:1) .= zero(eltype(field_data(spectral_working)))   # the mean, through a view: a device array too
  convolve!(supersaturation_depletion, spectral_working, domain.dealias, one(T), one(T))             # D̂ ← D̂ + dealias(increment)
  return supersaturation_depletion
end


"""
    add_depletion_linear_term!(N̂, generator, supersaturation_depletion)

Add to the supersaturation fluctuation's right-hand side `N̂` (spectral) the linear operator of its
equation applied to the step's `supersaturation_depletion`, with the opposite sign:
``(\\varkappa \\lvert\\boldsymbol{\\kappa}\\rvert^2 - A(\\boldsymbol{\\kappa}))\\,\\hat{D}``, with
``\\varkappa`` the diffusivity and ``A`` the linear forcing's rate where the supersaturation is forced
linearly. Through a step the scheme advances the fluctuation plus the depletion,
``s' + D``, whose equation carries no condensation term but this one, because the integrating factor
acts on the sum. Returns `N̂`.
"""
function add_depletion_linear_term!(N̂, generator::DNSGenerator, supersaturation_depletion)
  resolved, domain = generator.resolved, generator.domain
  T = _real_type(domain)
  ϰ = T(scalar_diffusivity(resolved.conditions))
  _add_linear_term!(N̂, supersaturation_depletion, ϰ, resolved.scalar_rate, domain.multipliers, T)
  return N̂
end

_add_linear_term!(N̂, D̂, ϰ, ::Nothing, multipliers, ::Type{T}) where {T} =
  convolve!(N̂, D̂, radial_kernel(κ² -> ϰ * κ², multipliers), one(T), one(T))
function _add_linear_term!(N̂, D̂, ϰ, rate::RadialKernel, multipliers, ::Type{T}) where {T}
  A = rate.sigma
  return convolve!(N̂, D̂, radial_kernel(κ² -> ϰ * κ² - A(κ²), multipliers), one(T), one(T))
end
function _add_linear_term!(N̂, D̂, ϰ, rate::ScalarFieldSpectral, multipliers, ::Type{T}) where {T}
  convolve!(N̂, D̂, radial_kernel(κ² -> ϰ * κ², multipliers), one(T), one(T))
  field_data(N̂) .-= field_data(rate) .* field_data(D̂)
  return N̂
end


end # module Generator
