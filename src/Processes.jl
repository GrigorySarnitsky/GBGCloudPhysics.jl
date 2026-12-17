"""
    Processes

The rate laws by which water is exchanged between the phases of a cloud: today the law of
diffusional particle growth, and collection kernels once collisions are described.

A growth law is assembled from a diffusional-growth term and two optional corrections — the
curvature-and-solute (Köhler/Kelvin) equilibrium supersaturation and the condensation
accommodation factor — each its own type, with `nothing` meaning that the correction is not included.
[`growth_rate`](@ref) gives the rate for a single particle and is broadcast over a population; the
same law is evaluated by every model of the package, from the parcel model to the Langevin models
and to the direct numerical simulation to come.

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

Equilibrium supersaturation ``s_\\text{K}(r)`` at the surface of a droplet of radius `r` [m] — the
supersaturation at which the droplet neither grows nor evaporates; a droplet grows when the ambient
supersaturation exceeds it. Passing `nothing` disables the correction (``s_\\text{K} = 0``); see
[`KöhlerKelvin`](@ref) for the κ-Köhler model.
"""
equilibrium_supersaturation(::Nothing, r) = zero(r)

"""
    KöhlerKelvin(κ, r_dry, r_σ)

κ-Köhler model of the equilibrium supersaturation at a droplet surface, combining the solute
(Köhler) and curvature (Kelvin) effects, after Petters and Kreidenweis (2007),
[10.5194/acp-7-1961-2007](https://doi.org/10.5194/acp-7-1961-2007):
```math
  s_\\text{K}(r) = \\frac{r^3 - r_\\text{dry}^3}{r^3 - r_\\text{dry}^3 (1 - \\kappa)}
  \\exp\\biggl(\\frac{r_\\sigma}{r}\\biggr) - 1 .
```

The arguments are:
- `κ` — the hygroscopicity parameter.
- `r_dry` — the dry-particle radius [m].
- `r_σ` — the Kelvin length [m].

# Fields
- `κ`: hygroscopicity ``\\kappa`` — how strongly the dissolved aerosol depresses the equilibrium
  humidity (``\\approx 1.3`` for NaCl, ``\\approx 0.6`` for ammonium sulfate, ``\\approx 0.01`` for
  mineral dust, ``0`` for insoluble).
- `r_dry`: dry aerosol radius ``r_\\text{dry}`` [m]; the droplet cannot evaporate below it.
- `r_σ`: curvature length ``r_\\sigma = 2 \\sigma_\\text{w} / (R_\\text{v} \\rho_\\text{w} T_0)``
  [m], with ``\\sigma_\\text{w}`` the surface tension of water.
"""
struct KöhlerKelvin{T}
  κ     :: T
  r_dry :: T
  r_σ   :: T
end

equilibrium_supersaturation(e::KöhlerKelvin, r) =
  (r^3 - e.r_dry^3) / (r^3 - e.r_dry^3 * (1 - e.κ)) * exp(e.r_σ / r) - 1


#####################################################
#      Condensation accommodation factor a_3(r)     #
#####################################################

"""
    accommodation_factor(model, r)

Dimensionless condensation accommodation correction ``a_3(r) \\in (0, 1]`` to the growth rate of a
particle of radius `r` [m], accounting for the breakdown of the continuum-diffusion picture at small
radii. Passing `nothing` disables it (``a_3 = 1``, the continuum limit); see [`AccommodationCorrection`](@ref).
"""
accommodation_factor(::Nothing, r) = one(r)

"""
    AccommodationCorrection(r_A_3)

Condensation accommodation correction to particle growth, in the single-length parametrization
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

accommodation_factor(a::AccommodationCorrection, r) = inv(1 + a.r_A_3 / r)


#####################################################
#   The growth law: composition of the terms above  #
#####################################################

"""
    DiffusionalGrowth(; equilibrium_supersaturation = nothing,
                        accommodation_factor = nothing)

Diffusional growth law for a single condensed-phase particle, assembled from optional corrections.
A correction given as `nothing` is left out of the expression entirely and costs nothing to
evaluate. With both corrections omitted the law is the uncorrected
``\\mathrm{d}r^2/\\mathrm{d}t = 2 A_3 s``, appropriate to a particle large enough for curvature,
solute and accommodation effects to be negligible; ``A_3`` [m²/s] is the diffusional growth
coefficient of the phase and ``s`` the supersaturation the particle sees.

The arguments are:
- `equilibrium_supersaturation` — `nothing` (the default) or a [`KöhlerKelvin`](@ref) model of the equilibrium
  supersaturation ``s_\\text{K}(r)`` at the particle surface. `nothing` means
  ``s_\\text{K} = 0``, so that the particle grows whenever the ambient supersaturation is positive.
- `accommodation_factor` — `nothing` (the default) or an [`AccommodationCorrection`](@ref) giving the dimensionless
  accommodation factor ``a_3(r) \\in (0, 1]``. `nothing` means ``a_3 = 1``, the continuum limit.

The law describes how vapor diffuses to one particle, and nothing else. The two dimensionless
factors with which a phase change can be rescaled — `rate_scale`, multiplying the particle's growth
rate, and `sink_scale`, multiplying the supersaturation sink the growing particles exert, together
setting the Damköhler numbers of the phase change — are not properties of the law: they are given to
the condensation or deposition process that carries it. See [`growth_rate`](@ref).
"""
struct DiffusionalGrowth{E, A}
  equilibrium_supersaturation :: E
  accommodation_factor        :: A
end

DiffusionalGrowth(; equilibrium_supersaturation = nothing, accommodation_factor = nothing) =
  DiffusionalGrowth(equilibrium_supersaturation, accommodation_factor)

"""
    growth_rate(law, A_3, s, r)

Rate of change of the squared radius, ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s], of a single particle of
radius `r` [m] in supersaturation `s`, for the diffusional growth `law` ([`DiffusionalGrowth`](@ref))
with growth coefficient `A_3` [m²/s]:
```math
  \\frac{\\mathrm{d}r^2}{\\mathrm{d}t} = 2 A_3\\, a_3(r)\\, \\bigl(s - s_\\text{K}(r)\\bigr).
```
The arguments are:
- `law` — the [`DiffusionalGrowth`](@ref) law, with its corrections.
- `A_3` — the growth coefficient ``A_3`` [m²/s] of the phase, from the thermodynamics.
- `s` — the supersaturation the particle sees.
- `r` — its radius [m].

The expression is written for one particle and broadcast over a population,
`growth_rate.(Ref(law), A_3, s, r)`; every model of the package evaluates this same rate. It is
generic in the floating-point type and allocates nothing. The `rate_scale` factor of a condensation
or deposition process is not applied here: each model multiplies it onto the rate when it forms its
growth term.
"""
growth_rate(law::DiffusionalGrowth, A_3, s, r) =
  2 * A_3 * accommodation_factor(law.accommodation_factor, r) * (s - equilibrium_supersaturation(law.equilibrium_supersaturation, r))


end # module Processes
