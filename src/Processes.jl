"""
    Processes

This module holds the rate laws by which water is exchanged between the phases of a cloud: today the law of
diffusional particle growth, and collection kernels once collisions are described.

A growth law is assembled from a diffusional-growth term and two optional corrections — the
curvature-and-solute (Köhler/Kelvin) equilibrium supersaturation and the condensation
accommodation factor — each its own type, with `nothing` meaning that the correction is not included.
The function `growth_rate` gives the rate for a single particle and is broadcast over a population; the
same law is evaluated by every model of the package, from the parcel model to the Langevin models
and to the direct numerical simulation.

- [`DiffusionalGrowth`](@ref) — the growth law and its corrections.
- [`KöhlerKelvin`](@ref) — the curvature-and-solute equilibrium correction.
- [`AccommodationCorrection`](@ref) — the condensation accommodation correction.
- [`growth_rate`](@ref) — the growth rate of one particle.
- [`equilibrium_supersaturation`](@ref) — the Köhler curve.
- [`accommodation_factor`](@ref) — the accommodation factor.
"""
module Processes

export DiffusionalGrowth, KöhlerKelvin, AccommodationCorrection,
       growth_rate, equilibrium_supersaturation, accommodation_factor


#####################################################
#   Equilibrium supersaturation s_K(r): curvature   #
#   (Kelvin) and solute (Köhler) effects            #
#####################################################

"""
    equilibrium_supersaturation(model, r)

It returns the equilibrium supersaturation ``s_\\text{K}(r)`` of `model` (a `KöhlerKelvin`, or
`nothing`) at the surface of a droplet of radius `r` [m] — the
supersaturation at which the droplet neither grows nor evaporates; a droplet grows when the ambient
supersaturation exceeds it. Passing `nothing` disables the correction (``s_\\text{K} = 0``); see
[`KöhlerKelvin`](@ref) for the κ-Köhler model.
"""
equilibrium_supersaturation(::Nothing, r) = zero(r)

"""
    KöhlerKelvin(κ, r_dry, r_σ)

The κ-Köhler model of the equilibrium supersaturation at a droplet surface, combining the solute
(Köhler) and curvature (Kelvin) effects, after Petters & Kreidenweis (2007), is:
```math
  s_\\text{K}(r) = \\frac{r^3 - r_\\text{dry}^3}{r^3 - r_\\text{dry}^3 (1 - \\kappa)}
  \\exp\\biggl(\\frac{r_\\sigma}{r}\\biggr) - 1 .
```

# Arguments
- `κ` — the hygroscopicity parameter.
- `r_dry` — the dry-particle radius [m].
- `r_σ` — the Kelvin length [m].

# References
- Petters, M. D. & Kreidenweis, S. M. (2007). [*A single parameter representation of hygroscopic growth and cloud condensation nucleus activity*](https://doi.org/10.5194/acp-7-1961-2007). *Atmos. Chem. Phys.* 7, 1961–1971.

# Fields
- `κ`: hygroscopicity ``\\kappa`` — how strongly the dissolved aerosol depresses the equilibrium
  humidity (``\\approx 1.3`` for NaCl, ``\\approx 0.6`` for ammonium sulfate, ``\\approx 0.01`` for
  mineral dust, ``0`` for insoluble).
- `r_dry`: dry aerosol radius ``r_\\text{dry}`` [m]; the droplet cannot evaporate below it.
- `r_σ`: curvature length ``r_\\sigma = 2 \\sigma_\\text{w} / (R_\\text{v} \\rho_\\text{w} T_0)``
  [m], ``\\sigma_\\text{w}`` the surface tension of water, the others
  [`R_v`](@ref GBGCloudPhysics.Thermodynamics.R_v), [`ρ_w`](@ref GBGCloudPhysics.Thermodynamics.ρ_w) and the reference temperature `T_0`.
"""
struct KöhlerKelvin{T}
  κ     :: T
  r_dry :: T
  r_σ   :: T
end

# The parameters are taken in the radius's type, so the law keeps the type it is evaluated in: stored
# as given (a `Float64` from a literal), they promoted a `Float32` run to `Float64` (witness
# 2026-12-17-composed-law-keeps-the-element-type).
function equilibrium_supersaturation(e::KöhlerKelvin, r)
  κ, r_dry, r_σ = oftype(r, e.κ), oftype(r, e.r_dry), oftype(r, e.r_σ)
  return (r^3 - r_dry^3) / (r^3 - r_dry^3 * (1 - κ)) * exp(r_σ / r) - 1
end


#####################################################
#      Condensation accommodation factor a_3(r)     #
#####################################################

"""
    accommodation_factor(model, r)

It returns the dimensionless accommodation correction ``a_3(r) \\in (0, 1]`` of `model` (an
`AccommodationCorrection`, or `nothing`) to the growth rate of a particle of radius `r` [m], accounting for the breakdown of the continuum-diffusion picture at small
radii. Passing `nothing` disables it (``a_3 = 1``, the continuum limit); see [`AccommodationCorrection`](@ref).
"""
accommodation_factor(::Nothing, r) = one(r)

"""
    AccommodationCorrection(r_A_3)

This is the condensation accommodation correction to particle growth, in the single-length parametrization
```math
  a_3(r) = \\biggl(1 + \\frac{r_{A_3}}{r}\\biggr)^{-1},
```
which suppresses the growth of small particles (``a_3 \\to 1`` as ``r \\to \\infty``). The length
``r_{A_3}`` is set by the condensation accommodation coefficient.

# Fields
- `r_A_3`: the accommodation length ``r_{A_3}`` [m].
"""
struct AccommodationCorrection{T}
  r_A_3 :: T
end

accommodation_factor(a::AccommodationCorrection, r) = inv(1 + oftype(r, a.r_A_3) / r)   # in r's type, as above


#####################################################
#   The growth law: composition of the terms above  #
#####################################################

"""
    DiffusionalGrowth(; equilibrium_supersaturation = nothing,
                        accommodation_factor = nothing)

This is the diffusional growth law of a single condensed-phase particle, assembled from optional corrections.
A correction given as `nothing` is left out of the expression entirely and costs nothing to
evaluate. With both corrections omitted the law is the uncorrected
``\\mathrm{d}r^2/\\mathrm{d}t = 2 A_3 s``, appropriate to a particle large enough for curvature,
solute and accommodation effects to be negligible; ``A_3`` [m²/s] is the diffusional growth
coefficient of the phase and ``s`` the supersaturation the particle sees.

The law describes how vapor diffuses to one particle, and nothing else. The two dimensionless
factors with which a phase change can be rescaled — ``\\lambda_3``, multiplying the particle's growth
rate, and ``\\lambda_2``, multiplying the supersaturation sink the growing particles exert, together
setting the Damköhler numbers of the phase change — are not properties of the law: they are the
`λ_3_w`, `λ_3_i`, `λ_2_w`, `λ_2_i` (`_w` for the droplets, `_i` for the ice) of the [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions)
that carry the law. See [`growth_rate`](@ref).

# Arguments
- `equilibrium_supersaturation` — `nothing` (the default) or a [`KöhlerKelvin`](@ref) model of the equilibrium
  supersaturation ``s_\\text{K}(r)`` at the particle surface. `nothing` means
  ``s_\\text{K} = 0``, so that the particle grows whenever the ambient supersaturation is positive.
- `accommodation_factor` — `nothing` (the default) or an [`AccommodationCorrection`](@ref) giving the dimensionless
  accommodation factor ``a_3(r) \\in (0, 1]``. `nothing` means ``a_3 = 1``, the continuum limit.

# Fields
- `equilibrium_supersaturation`, `accommodation_factor` — the two corrections, as given.
"""
struct DiffusionalGrowth{E, A}
  equilibrium_supersaturation :: E
  accommodation_factor        :: A
end

DiffusionalGrowth(; equilibrium_supersaturation = nothing, accommodation_factor = nothing) =
  DiffusionalGrowth(equilibrium_supersaturation, accommodation_factor)

"""
    growth_rate(law, A_3, s, r)

The function returns the rate of change of the squared radius, ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s], of a single particle of
radius `r` [m] in supersaturation `s`, for the diffusional growth `law` ([`DiffusionalGrowth`](@ref))
with growth coefficient `A_3` [m²/s]:
```math
  \\frac{\\mathrm{d}r^2}{\\mathrm{d}t} = 2 A_3 a_3(r) \\bigl(s - s_\\text{K}(r)\\bigr), \\qquad r > 0,
```
and zero at ``r = 0``: a particle that has evaporated or sublimated completely stays at zero, the
law having no reactivation.

The expression is written for one particle and broadcast over a population,
`growth_rate.(Ref(law), A_3, s, r)`; every model of the package evaluates this same rate. It is
generic in the floating-point type, evaluated in the type of `r`, and allocates nothing. The
multiplier ``\\lambda_3`` of the conditions is not applied here: each model multiplies it onto the
rate when it forms its growth term.

# Arguments
- `law` — the `DiffusionalGrowth` law, with its corrections.
- `A_3` — the growth coefficient ``A_3`` [m²/s] of the phase, from the thermodynamics.
- `s` — the supersaturation the particle sees.
- `r` — its radius [m].
"""
growth_rate(law::DiffusionalGrowth, A_3, s, r) =
  r > 0 ? continued_growth_rate(law, A_3, s, r) : zero(promote_type(typeof(A_3), typeof(s), typeof(r)))

# The law's rate for a particle with r > 0, continued to every r. The parcel alone evaluates it past
# zero, at the trial stages of a step from a state where the phase is present: the trial r² carried
# through zero by it is the quantity whose root is the instant of complete evaporation. Every other
# caller asks `growth_rate`, which states what a particle at r = 0 does.
continued_growth_rate(law::DiffusionalGrowth, A_3, s, r) =
  2 * A_3 * accommodation_factor(law.accommodation_factor, r) * (s - equilibrium_supersaturation(law.equilibrium_supersaturation, r))

# The law's partial derivatives, which a linearly implicit scheme stepping in r² needs. In s: the law
# is linear in s, so the derivative is exactly the difference of two evaluations one unit apart,
# whatever the corrections. In r² at fixed s, through ∂r/∂r² = 1/(2r): identically zero for the bare
# law, which does not depend on r; a central difference for a law carrying corrections (a W-method
# keeps its order with an inexact Jacobian, so the approximation costs stability margin at most); and
# zero at r = 0, where the law is zero for every s.
∂s_growth_rate(law::DiffusionalGrowth, A_3, s, r) = growth_rate(law, A_3, s + one(s), r) - growth_rate(law, A_3, s, r)
∂r²_growth_rate(::DiffusionalGrowth{Nothing, Nothing}, A_3, s, r) = zero(r)
function ∂r²_growth_rate(law::DiffusionalGrowth, A_3, s, r)
  r > 0 || return zero(r)
  h = sqrt(eps(one(r))) * r
  return (growth_rate(law, A_3, s, r + h) - growth_rate(law, A_3, s, r - h)) / (2h) / (2 * r)
end


end # module Processes
