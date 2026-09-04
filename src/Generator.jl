"""
The generator — the right-hand side a rung's time-stepping advances, reified as one value: a
[`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem) compiled for one rung into its
`conditions` (the thermodynamic coefficients, the conserved supersaturation invariant, the
concentrations, the growth laws and Damköhler knobs read off the process edges, the turbulence
parameters) behind a small verb protocol a scheme consumes:

- [`growth_rates`](@ref) / [`growth_rhs!`](@ref) — the per-particle growth of the log-radii at a
  stage state, the shared constitutive law of `Processes` applied to the supersaturation each
  particle sees;
- [`fluctuation_rhs!`](@ref) — the drift of the supersaturation fluctuations: their linear
  relaxation ([`relaxation_rate`](@ref)) and, on the nonstationary rung, the conditional
  condensation-rate sink of the chosen closure;
- [`noise_amplitude`](@ref) — the diffusion coefficient of the fluctuation channel.

A scheme does only stage arithmetic over these verbs and never assembles the physics itself; the
verbs read the state through the `State` records and the mean supersaturations through
`Observables`. See `docs/ARCHITECTURE.md` §9.
"""
module Generator

using Statistics: mean, var
using KernelDensity: kde, InterpKDE, pdf

using ..Thermodynamics: thermodynamic_parameters
using ..Processes: growth_rate
using ..Systems: CloudSystem, process_onto
using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState

export ParcelGenerator, LangevinGenerator,
       StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
       growth_rates, growth_rhs!, fluctuation_rhs!, relaxation_rate, noise_amplitude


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
[`NonstationaryLangevin`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevin)).
"""
struct ConditionalRatesKDE end

"""
    ConditionalRatesLinear()

The linear (Gaussian) closure of the nonstationary Langevin rung: the conditional rates are
replaced by their regression slopes ``\\langle C_\\phi' s_\\text{w}' \\rangle / \\langle s_\\text{w}'^2 \\rangle``
times the fluctuation — the `fast_condensation_model` of
[`NonstationaryLangevin`](@ref GBGCloudPhysics.StatisticalModels.NonstationaryLangevin).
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
`rate_scale`, and forced to zero below the cutoff ``r_\\text{min}``. Returns `dstate`.
"""
function growth_rhs!(d::EnsembleState, generator::LangevinGenerator, x::EnsembleState, s_w, s_i)
  p = generator.conditions
  d.droplets.ln_r .= ∂ₜln_r.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, s_w .+ x.droplets.fluct_s_w,       x.droplets.ln_r, p.ln_r_min)
  d.ice.ln_r      .= ∂ₜln_r.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, s_i .+ p.A_4 .* x.ice.fluct_s_w,  x.ice.ln_r,      p.ln_r_min)
  return d
end

"""
    relaxation_rate(generator)

The linear relaxation rate of the supersaturation fluctuations — the coefficient ``-\\lambda`` in
``\\mathrm{d} s_\\text{w}' / \\mathrm{d}t = -\\lambda s_\\text{w}' + \\dots`` — for the
[`LangevinGenerator`](@ref) `generator`: ``\\lambda = 1/\\tau_{s_\\text{w}}`` under
[`StationaryFluctuations`](@ref), and ``\\lambda = 1/\\tau_{s_\\text{w}} + 1/\\tau_{\\varepsilon_{s_\\text{w}}}``
under the nonstationary closures. This is the exactly integrable part of the fluctuation dynamics.
"""
relaxation_rate(generator::LangevinGenerator{<:Any, StationaryFluctuations}) = -1 / generator.conditions.τ_s_w
relaxation_rate(generator::LangevinGenerator) = -(1 / generator.conditions.τ_s_w + 1 / generator.conditions.τ_ε_s_w)

"""
    fluctuation_rhs!(dstate, generator, state, s_w, s_i)

Write into the fluctuation slots of `dstate` the drift of the supersaturation fluctuation
``s_\\text{w}'`` of every particle of `state` (an [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)):
the linear relaxation at the [`relaxation_rate`](@ref) and, under the nonstationary closures of
the [`LangevinGenerator`](@ref) `generator`, minus the conditional condensation and deposition
sinks ``A_{2,\\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle + A_{2,\\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle``
evaluated at each particle's fluctuation, with the parcel means `s_w`, `s_i` entering the rates.
Returns `dstate`.
"""
function fluctuation_rhs!(d::EnsembleState, generator::LangevinGenerator{<:Any, StationaryFluctuations},
                          x::EnsembleState, s_w, s_i)
  inv_τ = relaxation_rate(generator)
  d.droplets.fluct_s_w .= inv_τ .* x.droplets.fluct_s_w
  d.ice.fluct_s_w      .= inv_τ .* x.ice.fluct_s_w
  return d
end

function fluctuation_rhs!(d::EnsembleState, generator::LangevinGenerator{<:Any, ConditionalRatesKDE},
                          x::EnsembleState, s_w, s_i)
  p = generator.conditions
  inv_τ = relaxation_rate(generator)
  var"⟨C_w' | s_w'⟩", var"⟨C_i' | s_w'⟩" =
    conditional_condensation_rates(x.droplets.ln_r, x.ice.ln_r, x.droplets.fluct_s_w, x.ice.fluct_s_w, x.tracers.fluct_s_w, s_w, s_i, p)
  d.droplets.fluct_s_w .= inv_τ .* x.droplets.fluct_s_w .- p.A_2_w .* var"⟨C_w' | s_w'⟩".(x.droplets.fluct_s_w) .- p.A_2_i .* var"⟨C_i' | s_w'⟩".(x.droplets.fluct_s_w)
  d.ice.fluct_s_w      .= inv_τ .* x.ice.fluct_s_w      .- p.A_2_w .* var"⟨C_w' | s_w'⟩".(x.ice.fluct_s_w)      .- p.A_2_i .* var"⟨C_i' | s_w'⟩".(x.ice.fluct_s_w)
  d.tracers.fluct_s_w  .= inv_τ .* x.tracers.fluct_s_w  .- p.A_2_w .* var"⟨C_w' | s_w'⟩".(x.tracers.fluct_s_w)  .- p.A_2_i .* var"⟨C_i' | s_w'⟩".(x.tracers.fluct_s_w)
  return d
end

function fluctuation_rhs!(d::EnsembleState, generator::LangevinGenerator{<:Any, ConditionalRatesLinear},
                          x::EnsembleState, s_w, s_i)
  p = generator.conditions
  inv_τ = relaxation_rate(generator)
  var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩", var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" =
    linear_conditional_condensation_rate_factors(x.droplets.ln_r, x.ice.ln_r, x.droplets.fluct_s_w, x.ice.fluct_s_w, x.tracers.fluct_s_w, s_w, s_i, p)
  d.droplets.fluct_s_w .= inv_τ .* x.droplets.fluct_s_w .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* x.droplets.fluct_s_w .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* x.droplets.fluct_s_w
  d.ice.fluct_s_w      .= inv_τ .* x.ice.fluct_s_w      .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* x.ice.fluct_s_w      .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* x.ice.fluct_s_w
  d.tracers.fluct_s_w  .= inv_τ .* x.tracers.fluct_s_w  .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* x.tracers.fluct_s_w  .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* x.tracers.fluct_s_w
  return d
end

"""
    noise_amplitude(generator, state)

The diffusion coefficient ``b`` of the fluctuation channel, ``\\mathrm{d} s_\\text{w}' = \\dots + b\\, \\mathrm{d}W``,
for the [`LangevinGenerator`](@ref) `generator` at `state`: ``b = \\sqrt{2 \\sigma_{s_\\text{w}}^2 / \\tau_{s_\\text{w}}}``
under [`StationaryFluctuations`](@ref) (the constant variance is a parameter), and
``b = \\sqrt{2 \\langle s_\\text{w}'^2 \\rangle / \\tau_{s_\\text{w}}}`` under the nonstationary closures,
with the variance read off the empty tracers of `state` so that it evolves with the ensemble.
"""
noise_amplitude(generator::LangevinGenerator{<:Any, StationaryFluctuations}, x::EnsembleState) =
  √(2 * generator.conditions.σ_s_w^2 / generator.conditions.τ_s_w)
noise_amplitude(generator::LangevinGenerator, x::EnsembleState) =
  √(2 * var(x.tracers.fluct_s_w) / generator.conditions.τ_s_w)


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
