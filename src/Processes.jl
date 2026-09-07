"""
    Processes

The constitutive rate laws a `Process` edge of a `CloudSystem` carries — today the composable law of
diffusional particle growth; collection kernels when a collision edge arrives. The edges themselves
(which phases exchange what, `Condensation`, `Deposition`) live in `Systems`; this module holds
what they compute with.

A growth law is assembled from a base diffusional-growth term and optional corrections — the
curvature-and-solute (Köhler/Kelvin) equilibrium and a kinetic/accommodation factor — each its own
type, with `nothing` meaning "disabled". The single representation-independent kernel
[`growth_rate`](@ref) is written for one particle and broadcast over a population; it is the same
law on every model rung (parcel, statistical, DNS).

- [`DiffusionalGrowth`](@ref) — the composable growth law.
- [`KöhlerKelvin`](@ref) — the curvature-and-solute equilibrium correction.
- [`KineticCorrection`](@ref) — the kinetic / accommodation correction.
- [`growth_rate`](@ref) — the one per-particle kernel every rung broadcasts.
- [`equilibrium_supersaturation`](@ref) — the Köhler curve.
- [`kinetic_factor`](@ref) — the kinetic factor.
"""
module Processes

export DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
       growth_rate, equilibrium_supersaturation, kinetic_factor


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
#      Kinetic / accommodation prefactor a_3(r)     #
#####################################################

"""
    kinetic_factor(model, r)

Dimensionless kinetic (accommodation) correction ``a_3(r) \\in (0, 1]`` to the growth rate of a
particle of radius `r` [m], accounting for the breakdown of the continuum-diffusion picture at small
radii. Passing `nothing` disables it (``a_3 = 1``, the continuum limit); see [`KineticCorrection`](@ref).
"""
kinetic_factor(::Nothing, r) = one(r)

"""
    KineticCorrection(r_A3)

Kinetic/accommodation correction to particle growth, in the single-length parametrization
```math
  a_3(r) = \\biggl(1 + \\frac{r_{A_3}}{r}\\biggr)^{-1},
```
which suppresses the growth of small particles (``a_3 \\to 1`` as ``r \\to \\infty``). The length
``r_{A_3}`` is set by the condensation accommodation coefficient.

# Fields
- `r_A3`: kinetic length ``r_{A_3}`` [m].
"""
struct KineticCorrection{T}
  r_A3 :: T
end

kinetic_factor(k::KineticCorrection, r) = inv(1 + k.r_A3 / r)


#####################################################
#   The growth law: composition of the terms above  #
#####################################################

"""
    DiffusionalGrowth(; equilibrium = nothing, kinetic = nothing)

Diffusional growth law for a single condensed-phase particle, assembled from optional corrections.
`equilibrium` is `nothing` or a [`KöhlerKelvin`](@ref) model of the equilibrium supersaturation
``s_\\text{K}(r)``; `kinetic` is `nothing` or a [`KineticCorrection`](@ref) giving ``a_3(r)``. With
both corrections disabled it is the bare law ``\\mathrm{d}r^2/\\mathrm{d}t = 2 A_3 s``.

The law is the pure constitutive physics of how vapor diffuses to a particle; the dimensionless
Damköhler knobs that scale a phase change — `rate_scale` (the particle-growth side) and `sink_scale`
(the supersaturation-sink side) — live on the condensation/deposition process in the `Systems`
module, not here. See [`growth_rate`](@ref).
"""
struct DiffusionalGrowth{E, K}
  equilibrium :: E
  kinetic     :: K
end

DiffusionalGrowth(; equilibrium = nothing, kinetic = nothing) =
  DiffusionalGrowth(equilibrium, kinetic)

"""
    growth_rate(law, A_3, s, r)

Rate of change of the squared radius, ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s], of a single particle of
radius `r` [m] in supersaturation `s`, for the diffusional growth `law` ([`DiffusionalGrowth`](@ref))
with growth coefficient `A_3` [m²/s]:
```math
  \\frac{\\mathrm{d}r^2}{\\mathrm{d}t} = 2 A_3\\, a_3(r)\\, \\bigl(s - s_\\text{K}(r)\\bigr).
```
This is the representation-independent per-particle kernel: written for one particle, it is broadcast
over a population (`growth_rate.(Ref(law), A_3, s, r)`) and is the same on every model rung. It is
generic in the floating-point type and allocation-free. A phase's `rate_scale` (see the `Systems`
module) multiplies this rate in each rung's growth term, where it is applied.


The arguments are:
- `law` — the [`DiffusionalGrowth`](@ref) law, with its corrections.
- `A_3` — the growth coefficient ``A_3`` [m²/s] of the phase, from the thermodynamics.
- `s` — the supersaturation the particle sees.
- `r` — its radius [m]."""
growth_rate(law::DiffusionalGrowth, A_3, s, r) =
  2 * A_3 * kinetic_factor(law.kinetic, r) * (s - equilibrium_supersaturation(law.equilibrium, r))


end # module Processes
