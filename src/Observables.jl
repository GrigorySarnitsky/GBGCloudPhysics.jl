"""
    Observables

The measured quantities computed from a state: the parcel-mean supersaturations, which are
*reconstructed* from a conserved combination of supersaturation and condensed water instead of
being integrated alongside the radii, the mean cubed radius they are built on, and how much water
the cloud holds in each phase. Each observable is a pure function of a state and of the run's
thermodynamic conditions.

- [`mean_s_w`](@ref) — the parcel-mean supersaturation over water of a state, reconstructed from the conserved combination.
- [`mean_water_supersaturation`](@ref) — the same reconstruction from the mixing ratios of the condensed phases.
- [`supersaturation_invariant`](@ref) — the conserved combination itself, from a supersaturation and the mixing ratios.
- [`mean_ice_supersaturation`](@ref) — the mean supersaturation over ice, from the one over water.
- [`mean_cubed_radius`](@ref) — the mean cubed radius ``\\langle r^3 \\rangle`` of a phase.
- [`liquid_water_mixing_ratio`](@ref), [`ice_water_mixing_ratio`](@ref) — the mass of each condensed phase per mass of air.
- [`water_content`](@ref) — the mass of a condensed phase per volume of air, from its mixing ratio.
- [`ice_fraction`](@ref) — the share of the condensed water that is ice.

A direct numerical simulation is measured on its resolved velocity and supersaturation fields:
- [`kinetic_energy`](@ref), [`scalar_variance`](@ref) — the turbulent kinetic energy and the scalar
  variance.
- [`dissipation`](@ref), [`scalar_dissipation`](@ref) — their dissipation rates.
- [`kinetic_energy_and_dissipation`](@ref), [`scalar_variance_and_dissipation`](@ref) — each pair
  from one pass over the field.
- [`kinetic_energy_and_dissipation_below_scale`](@ref) — the kinetic energy and dissipation held in
  scales below each box side ``l`` the grid offers.
- [`derivative_skewness`](@ref) — the velocity-derivative skewness, the classical marker of a
  developed cascade.
- [`max_speed`](@ref) — the fastest flow speed on the grid, which sets the advective-CFL step (its
  [`ObservablesCache`](@ref GBGCloudPhysics.Cache.ObservablesCache) method reads the value stored
  at the end of every time step).
- [`vorticity_physical!`](@ref) — the vorticity recovered in physical representation from the
  velocity's spectral representation, the one field-valued observable (its stored value is read
  with [`vorticity_physical`](@ref GBGCloudPhysics.Cache.vorticity_physical)).
- [`energy_spectrum`](@ref), [`integral_length`](@ref) — the measured energy spectrum and the integral
  length scale read from it.
- [`reynolds_box`](@ref), [`reynolds_taylor`](@ref), [`taylor_length`](@ref),
  [`kolmogorov_length`](@ref), [`kolmogorov_time`](@ref), [`kolmogorov_velocity`](@ref) — the
  Reynolds numbers and the Taylor and Kolmogorov scales from measured scalars, not a field.

Each field observable returns the field's own real element type, so a `Float32` run measures in
`Float32`. None dealiases first: the quadratic reductions are exactly alias-free when the
dealiasing leaves the Nyquist modes empty (see `kinetic_energy` for the condition;
[`HouLi`](@ref GBGCloudPhysics.SimulationDomain.HouLi) meets it only to machine precision), and the
cubic skewness carries a slight aliasing residual, which its docstring states per strategy.
"""
module Observables

using GBGPeriodicFields
using Statistics: mean                    # the mapped mean — PF extends it, Statistics owns the name

using ..Systems: CondensedPhase
using ..SimulationDomain: Domain, new_tensor_field_physical

export mean_cubed_radius, mean_s_w, mean_s_i, mean_water_supersaturation, mean_ice_supersaturation,
       supersaturation_invariant, liquid_water_mixing_ratio, ice_water_mixing_ratio, water_content, ice_fraction,
       kinetic_energy, dissipation, kinetic_energy_and_dissipation,
       kinetic_energy_and_dissipation_below_scale, max_speed, vorticity_physical!,
       scalar_variance, scalar_dissipation, scalar_variance_and_dissipation, derivative_skewness,
       energy_spectrum, integral_length, reynolds_box, reynolds_taylor, taylor_length,
       kolmogorov_length, kolmogorov_time, kolmogorov_velocity

"""
    mean_cubed_radius(r)

The mean cubed radius ``\\langle r^3 \\rangle`` [m³] of a phase from its radii: for the parcel's
single mean radius ``r^3``, for a sampled population the ensemble average
``\\frac{1}{N} \\sum_\\alpha r_\\alpha^3``.
"""
mean_cubed_radius(r::Real) = r^3
mean_cubed_radius(r::AbstractVector) = mapreduce(x -> x^3, +, r) / length(r)
mean_cubed_radius(phase::CondensedPhase) = mean_cubed_radius(phase.r)

"""
    mean_s_w(state, t, conditions, s_w_inv)

The mean supersaturation over water ``\\langle s_\\text{w} \\rangle`` of a Langevin model's
`state` at time `t` [s], obtained from its radii and concentrations without ever having been
integrated: the [`mean_water_supersaturation`](@ref) of the state's mixing ratios
``q_\\text{w}``, ``q_\\text{i}`` ([`liquid_water_mixing_ratio`](@ref),
[`ice_water_mixing_ratio`](@ref)) at the height ``h = u_\\text{vert} t`` the updraft has lifted
the parcel to,

```math
\\langle s_\\text{w} \\rangle = s_{\\text{w},\\text{inv}} + A_1 g u_\\text{vert} t
  - \\lambda_{2,\\text{w}} A_{2,\\text{w}} q_\\text{w} - \\lambda_{2,\\text{i}} A_{2,\\text{i}} q_\\text{i} .
```

The arguments are:
- `state` — a [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState), supplying the radii and the concentrations.
- `t` — the time [s].
- `conditions` — the run's [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions).
- `s_w_inv` — the conserved combination ``s_{\\text{w},\\text{inv}}`` fixed by the run's initial state.
"""
function mean_s_w end   # its methods on the state types are in `State`, which comes after this module (HT's order)

# The cached read of the mean supersaturation over ice; its methods and docstrings are the caches'.
function mean_s_i end

"""
    mean_water_supersaturation(s_w_inv, q_w, q_i, h, conditions)

The parcel-mean supersaturation over water at the height `h` [m], reconstructed from the conserved
combination `s_w_inv` and the mixing ratios `q_w`, `q_i` [kg/kg] of liquid water and ice:

```math
\\langle s_\\text{w} \\rangle = s_{\\text{w},\\text{inv}} + A_1 g h
  - \\lambda_{2,\\text{w}} A_{2,\\text{w}} q_\\text{w} - \\lambda_{2,\\text{i}} A_{2,\\text{i}} q_\\text{i} .
```

This is the supersaturation equation integrated in closed form: lifting the parcel by ``h`` (the
displacement from the height at which the run starts, ``h = u_\\text{vert} t`` in a steady
updraft) cools it and raises the supersaturation by ``A_1 g h``, and condensation and deposition
deplete the vapor in proportion to the water and ice condensed. What remains, ``s_{\\text{w},\\text{inv}}``,
is a constant of the motion, fixed by the initial supersaturation and the initial condensate
([`supersaturation_invariant`](@ref)). The coefficients are read off `conditions` (a
[`Conditions`](@ref GBGCloudPhysics.Generator.Conditions)) and computed with in the floating-point
type of `s_w_inv`.

The arguments are:
- `s_w_inv` — the conserved combination ``s_{\\text{w},\\text{inv}}``.
- `q_w`, `q_i` — the mixing ratios of liquid water and of ice.
- `h` — the height [m] the parcel has risen since the run's start.
- `conditions` — the run's conditions.
"""
function mean_water_supersaturation(s_w_inv, q_w, q_i, h, p)
  T = typeof(s_w_inv)
  return (s_w_inv + T(p.A_1) * T(p.g) * T(h)
          - T(p.λ_2_w) * T(p.A_2_w) * q_w
          - T(p.λ_2_i) * T(p.A_2_i) * q_i)
end

"""
    supersaturation_invariant(s_w, q_w, q_i, h, conditions)

The conserved combination of the mean supersaturation over water `s_w` at the height `h` [m] and
the mixing ratios `q_w`, `q_i` [kg/kg] of liquid water and ice,

```math
s_{\\text{w},\\text{inv}} = s_\\text{w} - A_1 g h
  + \\lambda_{2,\\text{w}} A_{2,\\text{w}} q_\\text{w} + \\lambda_{2,\\text{i}} A_{2,\\text{i}} q_\\text{i},
```

the inverse of [`mean_water_supersaturation`](@ref): the constant of the motion a run fixes from its
initial state, in the floating-point type of `s_w`.

The arguments are:
- `s_w` — the mean supersaturation over water.
- `q_w`, `q_i` — the mixing ratios of liquid water and of ice.
- `h` — the height [m] the parcel has risen since the run's start.
- `conditions` — the run's [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions).
"""
function supersaturation_invariant(s_w, q_w, q_i, h, p)
  T = typeof(s_w)
  return (s_w - T(p.A_1) * T(p.g) * T(h)
          + T(p.λ_2_w) * T(p.A_2_w) * q_w
          + T(p.λ_2_i) * T(p.A_2_i) * q_i)
end

"""
    mean_ice_supersaturation(s_w, A_4)

The parcel-mean supersaturation over ice ``\\langle s_\\text{i} \\rangle = A_4 (\\langle s_\\text{w} \\rangle + 1) - 1``
from the mean supersaturation over water `s_w`: with a single supersaturation variable the two are
related by ``A_4`` ([`A_4`](@ref GBGCloudPhysics.Thermodynamics.A_4)), the ratio of the saturation
vapor pressures over water and over ice, here a bare number (`conditions.A_4`), taken in the
floating-point type of `s_w`.
"""
mean_ice_supersaturation(s_w, A_4) = oftype(s_w, A_4) * (s_w + 1) - 1

"""
    liquid_water_mixing_ratio(n_w, r_w, conditions)

The liquid water mixing ratio ``q_\\text{w}`` [kg/kg] — the mass of liquid water the cloud carries
per mass of air — of droplets at the number concentration `n_w` [m⁻³] with the radius or radii
`r_w` [m]:

```math
q_\\text{w} = \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} n_\\text{w} \\langle r_\\text{w}^3 \\rangle,
```

with the densities of liquid water ``\\rho_\\text{w}`` and of the air ``\\rho_0`` read off
`conditions` (a [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions)). `r_w` is one radius for
every droplet, or the radii of a sample, whose cubes are averaged ([`mean_cubed_radius`](@ref)).
The result is in the floating-point type of the radii.
"""
liquid_water_mixing_ratio(n_w, r_w, p) = _mixing_ratio(n_w, r_w, p.ρ_w, p.ρ_0)

"""
    ice_water_mixing_ratio(n_i, r_i, conditions)

The ice water mixing ratio ``q_\\text{i}`` [kg/kg] of ice particles at the number concentration
`n_i` [m⁻³] with the radius or radii `r_i` [m] — [`liquid_water_mixing_ratio`](@ref) for the other
phase,

```math
q_\\text{i} = \\frac{4}{3} \\pi \\frac{\\rho_\\text{i}}{\\rho_0} n_\\text{i} \\langle r_\\text{i}^3 \\rangle,
```

with the density of ice ``\\rho_\\text{i}``. Ice particles are counted as spheres of that density,
the same approximation their growth law makes.
"""
ice_water_mixing_ratio(n_i, r_i, p) = _mixing_ratio(n_i, r_i, p.ρ_i, p.ρ_0)

function _mixing_ratio(n, r, ρ, ρ_0)
  r³ = mean_cubed_radius(r)
  T = typeof(r³)
  return T(4π / 3) * (T(ρ) / T(ρ_0)) * n * r³
end

"""
    water_content(q, ρ_0)

The water content [kg/m³] — the mass of a condensed phase per volume of air — of the phase whose
mixing ratio is `q` [kg/kg], in air of density `ρ_0` [kg/m³] (`conditions.ρ_0`): ``\\rho_0 q``. It
is the liquid water content LWC of the liquid water mixing ratio
([`liquid_water_mixing_ratio`](@ref)) and the ice water content IWC of the ice one. Divide by a
thousand for the grams per cubic metre clouds are usually quoted in.
"""
water_content(q, ρ_0) = oftype(q, ρ_0) * q

"""
    ice_fraction(q_w, q_i)

The share of the cloud's condensed water that is ice,

```math
f_\\text{i} = \\frac{q_\\text{i}}{q_\\text{w} + q_\\text{i}},
```

from the mixing ratios `q_w`, `q_i` of liquid water and of ice. It runs from zero in a cloud of
droplets alone to one the instant the last droplet has evaporated, which is the glaciation a
mixed-phase run ends at; a threshold on it — nine tenths, say — is the usual practical definition
of a glaciated cloud. Air holding no condensed water at all has no such share, and the value is
`NaN` there.
"""
ice_fraction(q_w, q_i) = q_i / (q_w + q_i)

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Observables — the functions of the flow state that are measured: kinetic energy, dissipation, the
# velocity-derivative skewness, the scalar variance and its dissipation, the maximum flow speed
# (which feeds the CFL), and the field-valued vorticity recovery. In the Mori–Zwanzig reading
# (ARCHITECTURE §8) these are the observables of the `Generator`: three of them gate warm-up and
# their statistics are to be tracked by GBGStreamingStatistics. Most reduce a field to a scalar — a
# GBGPeriodicFields inner product or moment.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    kinetic_energy(u)
    kinetic_energy(û)

The function measures the turbulent kinetic energy
``\\texttt{kinetic\\_energy} \\equiv k = \\tfrac{1}{2}\\langle\\lvert\\boldsymbol{u}\\rvert^{2}\\rangle``
of the velocity field ``\\boldsymbol{u}`` (the `u` argument) as
``\\tfrac{1}{2}\\langle\\boldsymbol{u},\\boldsymbol{u}\\rangle`` with the normalized inner product,
so by Parseval's theorem it accepts the velocity in either representation — the field
``\\boldsymbol{u}`` or its spectral coefficients ``\\hat{\\boldsymbol{u}}`` — to the same value. On
`VectorPointValues`, the
velocity at a set of points such as the tracked particles, it averages over them.

Like every quadratic reduction here, it
needs no dealiasing: the sum over spectral coefficients is exact, and the equivalent
physical-space mean is alias-free too, because a quadratic's zero mode folds in nothing
when ``2\\kappa_{\\max}^{\\mathrm{ret}} < N`` in units of the fundamental ``2\\pi/L`` (``N`` points per side ``L``,
retained-band limit ``\\kappa_{\\max}^{\\mathrm{ret}}``) — satisfied by the ``2/3``
rule, by [`PhaseShift`](@ref GBGCloudPhysics.SimulationDomain.PhaseShift)'s wider
``\\sqrt{2}N/3`` band, and by every narrower band.

[`HouLi`](@ref GBGCloudPhysics.SimulationDomain.HouLi) retains the full band out to the
Nyquist ``N/2``, where the only pairs that fold to zero are Nyquist modes its taper has
damped to machine precision — alias-free in practice, not exactly.
"""
kinetic_energy(u) = inner(u, u) / 2


"""
    dissipation(ω, viscosity)
    dissipation(û, domain, viscosity)

The function measures the mean kinetic-energy dissipation rate of a homogeneous flow, a single
number rather than a field:

```math
\\varepsilon = \\nu \\langle\\lvert\\boldsymbol{\\omega}\\rvert^{2}\\rangle = 2\\nu\\langle S_{ij}S_{ij}\\rangle,
```

the vorticity form and the strain-rate form, equal for a homogeneous, divergence-free flow
(periodicity alone removes the boundary terms; the remaining difference is the dilatation ``\\nabla\\cdot\\boldsymbol{u}``, zero for
the Leray-projected state a run advances), with the strain-rate tensor
``S_{ij} = \\tfrac{1}{2}(\\partial_{x_j}u_i + \\partial_{x_i}u_j)``.

Two methods measure the same rate; take the one whose input is already in hand. The vorticity
method, `dissipation(ω, viscosity)`, reduces the vorticity as the normalized inner product
(Parseval) — use it where ``\\boldsymbol{\\omega}`` exists for its own sake, as the cached vorticity
does. The velocity method, `dissipation(û, domain, viscosity)`, measures straight from the
velocity, with no vorticity formed at all — use it to measure off the state, where a
``\\boldsymbol{\\omega}`` would be built only to be reduced away.

# Arguments
- `ω` — the vorticity method: a vorticity field, in either representation, or its point values (then
  averaged over the points).
- `û` — the velocity method: the velocity in spectral representation.
- `domain` — the velocity method: the [`Domain`](@ref) supplying the
  ``\\lvert\\boldsymbol{\\kappa}\\rvert^{2}`` multiplier.
- `viscosity` — both methods: the kinematic viscosity ``\\nu``.

The velocity method trades the curl for a ``\\lvert\\boldsymbol{\\kappa}\\rvert^{2}``-weighted spectral
inner product against the `domain.squared_wavenumber_kernel` multiplier: from

```math
\\begin{aligned}
\\lvert\\boldsymbol{\\kappa}\\times\\hat{\\boldsymbol{u}}\\rvert^{2}
  &= \\lvert\\boldsymbol{\\kappa}\\rvert^{2}\\lvert\\hat{\\boldsymbol{u}}\\rvert^{2}
   - \\lvert\\boldsymbol{\\kappa}\\cdot\\hat{\\boldsymbol{u}}\\rvert^{2},
\\end{aligned}
```

the mean-square vorticity of a divergence-free velocity is its *Dirichlet energy* — the mean square
of its gradient, ``H^1`` in the Sobolev naming —
``\\langle\\lvert\\boldsymbol{\\omega}\\rvert^{2}\\rangle = \\langle\\hat{\\boldsymbol{u}},\\lvert\\boldsymbol{\\kappa}\\rvert^{2}\\hat{\\boldsymbol{u}}\\rangle``.

!!! warning "The velocity method holds only for a divergence-free field"
    The velocity method drops the ``\\lvert\\boldsymbol{\\kappa}\\cdot\\hat{\\boldsymbol{u}}\\rvert^{2}``
    term, so it holds only for a divergence-free velocity — exact for a state advanced by the
    Leray-projected dynamics, wrong for an arbitrary vector field. The vorticity method carries no
    such condition. (The scalar twin, [`scalar_dissipation`](@ref), is unconditional: a scalar has
    no solenoidal constraint to invoke.)
"""
function dissipation end

dissipation(ω, viscosity::Real) = (v = inner(ω, ω); oftype(v, viscosity) * v)

dissipation(û, domain::Domain, viscosity::Real) =
  (v = weighted_inner(û, domain.squared_wavenumber_kernel); oftype(v, viscosity) * v)


"""
    kinetic_energy_and_dissipation(û, domain, viscosity)

Measure the turbulent kinetic energy ``k`` and the viscous dissipation rate ``\\varepsilon``
together, from one pass over the velocity's spectral coefficients.

The two values are [`kinetic_energy(û)`](@ref GBGCloudPhysics.Observables.kinetic_energy) and [`dissipation(û, domain,
viscosity)`](@ref GBGCloudPhysics.Observables.dissipation) — each formula at its own home; the dissipation is identical to the last bit to its single
call, the kinetic energy equal to within summation-order roundoff (a few ulp: the single reduces
on a threaded tree, the pair serially) — but the pair costs one read of the coefficients and
one blocking device-to-host readback instead of two. Reach for it wherever both are
wanted at the same state, as for the eddy-turnover time ``k/\\varepsilon``.

# Arguments
- `û` — the velocity in spectral representation, divergence-free: the dissipation is measured by the
  velocity method of `dissipation`, exact only for a solenoidal field (its docstring carries the
  condition).
- `domain` — the [`Domain`](@ref GBGCloudPhysics.SimulationDomain.Domain) supplying the
  squared-wavenumber weights.
- `viscosity` — the kinematic viscosity ``\\nu`` scaling the dissipation.

Returns a named tuple `(kinetic_energy, dissipation)`, each in the field's own real element type.
"""
function kinetic_energy_and_dissipation(û, domain::Domain, viscosity::Real)
  whole, dirichlet = weighted_inner(û, (domain.unit_kernel, domain.squared_wavenumber_kernel))
  return (kinetic_energy = whole / 2, dissipation = oftype(dirichlet, viscosity) * dirichlet)
end


"""
    kinetic_energy_and_dissipation_below_scale(û, domain, viscosity)

The function measures the kinetic energy and the dissipation rate held in scales below a box side ``l``, for every side
``l = nL/N`` (``n = 1, \\dots, N``) of an ``N^{3}`` grid on a box of side ``L``.

Cut from the flow a cubic box of side ``l``, remove the box's own mean velocity, and take the kinetic
energy of what is left; averaged over every position of the box, that is ``k(l)``. The dissipation
``\\varepsilon(l)`` removes the box's mean strain rate instead, since removing the mean velocity leaves
every gradient unchanged: what is left is the dissipation inside the box once its mean uniform
deformation is taken out.

With ``C_l(\\boldsymbol{x}) = \\boldsymbol{x} + [-l/2, l/2]^{3}`` the cube of side ``l`` centred at
``\\boldsymbol{x}``, the box mean of the velocity is the field
``\\langle\\boldsymbol{u}\\rangle_l(\\boldsymbol{x}) = l^{-3}\\int_{C_l(\\boldsymbol{x})} \\boldsymbol{u}(\\boldsymbol{y})\\,\\mathrm{d}^{3}y``,
and ``\\langle S_{ij}\\rangle_l`` and ``\\langle\\boldsymbol{\\omega}\\rangle_l`` those of the strain-rate tensor
``S_{ij} = \\tfrac{1}{2}(\\partial_{x_j}u_i + \\partial_{x_i}u_j)`` and of the vorticity likewise. Then

```math
\\begin{aligned}
k(l) &= \\frac{1}{L^{3}} \\int_{\\Omega} \\biggl[\\frac{1}{l^{3}} \\int_{C_l(\\boldsymbol{x})}
  \\tfrac{1}{2}\\bigl\\lvert\\boldsymbol{u}(\\boldsymbol{y}) - \\langle\\boldsymbol{u}\\rangle_l(\\boldsymbol{x})\\bigr\\rvert^{2}\\,\\mathrm{d}^{3}y\\biggr]\\,\\mathrm{d}^{3}x, \\\\
\\varepsilon(l) &= \\frac{1}{L^{3}} \\int_{\\Omega} \\biggl[\\frac{1}{l^{3}} \\int_{C_l(\\boldsymbol{x})}
  2\\nu\\bigl(S_{ij}(\\boldsymbol{y}) - \\langle S_{ij}\\rangle_l(\\boldsymbol{x})\\bigr)^{2}\\,\\mathrm{d}^{3}y\\biggr]\\,\\mathrm{d}^{3}x \\\\
  &= \\frac{1}{L^{3}} \\int_{\\Omega} \\biggl[\\frac{1}{l^{3}} \\int_{C_l(\\boldsymbol{x})}
  \\nu\\bigl\\lvert\\boldsymbol{\\omega}(\\boldsymbol{y}) - \\langle\\boldsymbol{\\omega}\\rangle_l(\\boldsymbol{x})\\bigr\\rvert^{2}\\,\\mathrm{d}^{3}y\\biggr]\\,\\mathrm{d}^{3}x,
\\end{aligned}
```

over the periodic box ``\\Omega = [0, L)^{3}``, summed over ``i`` and ``j``. The strain form is the
dissipation itself; the vorticity form equals it for a divergence-free velocity, as in
`dissipation`, because the box mean of such a velocity is divergence-free too. Within one cube the mean square about the mean is
the mean square less the square of the mean, and periodicity makes the position average of a cube
average the whole-box average ``\\langle\\cdot\\rangle``; so
``k(l) = k - \\tfrac{1}{2}\\langle\\lvert\\langle\\boldsymbol{u}\\rangle_l\\rvert^{2}\\rangle`` and
``\\varepsilon(l) = \\varepsilon - 2\\nu\\langle\\langle S_{ij}\\rangle_l\\langle S_{ij}\\rangle_l\\rangle = \\varepsilon - \\nu\\langle\\lvert\\langle\\boldsymbol{\\omega}\\rangle_l\\rvert^{2}\\rangle``.
From the coefficients these are

```math
\\begin{aligned}
k(l) &= \\tfrac{1}{2}\\sum_{\\boldsymbol{\\kappa}} \\bigl[1 - W_l(\\boldsymbol{\\kappa})^{2}\\bigr] \\lvert\\hat{\\boldsymbol{u}}_{\\boldsymbol{\\kappa}}\\rvert^{2}, \\\\
\\varepsilon(l) &= \\nu \\sum_{\\boldsymbol{\\kappa}} \\lvert\\boldsymbol{\\kappa}\\rvert^{2} \\bigl[1 - W_l(\\boldsymbol{\\kappa})^{2}\\bigr] \\lvert\\hat{\\boldsymbol{u}}_{\\boldsymbol{\\kappa}}\\rvert^{2},
\\end{aligned}
```

with ``W_l(\\boldsymbol{\\kappa}) = \\prod_{a} \\operatorname{sinc}(\\kappa_a l/2)`` the transfer function of
the box mean, the sums in the normalized convention of [`kinetic_energy`](@ref). Both rise from zero
as ``l \\to 0`` to ``k`` and ``\\varepsilon`` at ``l = L``, where the box is the domain and only the mean
is removed. The value ``k(l)`` is the position average of the residual kinetic energy of a top-hat filter of
width ``l`` in Pope (2000, Exercise 13.22); in the inertial range it grows as ``(\\varepsilon l)^{2/3}``.

The box mean is that of the band-limited field the coefficients represent, not the mean of the grid
values inside the box, even for a side of a whole number of cells (the window is
`tophat_window`). Each value is the whole-field
reduction minus the retained part, so its relative precision is lower by the ratio ``k/k(l)``.

# Arguments
- `û` — the velocity in spectral representation, divergence-free: the dissipation is measured by the
  velocity method of [`dissipation`](@ref), exact only for a solenoidal field.
- `domain` — the [`Domain`](@ref GBGCloudPhysics.SimulationDomain.Domain) the
  velocity lives on, which fixes ``N``, ``L`` and the windows.
- `viscosity` — the kinematic viscosity ``\\nu`` scaling the dissipation.

Returns a named tuple `(scales, kinetic_energy, dissipation)` of three host vectors of length ``N``,
in the field's own real element type: the sides ``l``, then ``k(l)`` and ``\\varepsilon(l)`` at each.

!!! warning "An occasional diagnostic, not a per-step one"
    Each of the ``N`` sides is a weighted reduction over the ``N^{3}`` coefficients of `û`, so the
    cost grows as ``N^{4}``. Measure it between time steps now and then, not after every one. In `Float32` the
    subtraction above costs digits where ``k(l) \\ll k``, at the smallest sides of a field with little small-scale
    energy; measure in `Float64` where those sides matter.

# References
- Pope, S. B. (2000). [*Turbulent Flows.*](https://doi.org/10.1017/CBO9780511840531) Cambridge University Press.
"""
function kinetic_energy_and_dissipation_below_scale(û, domain::Domain, viscosity::Real)
  whole, dirichlet = weighted_inner(û, (domain.unit_kernel, domain.squared_wavenumber_kernel))
  T = typeof(whole)
  N = domain.grid.grid_size[1]
  L = domain.grid.domain_size[1]
  scales = [T(n * L / N) for n in 1:N]
  w² = ntuple(n -> (w = tophat_window(domain.multipliers, scales[n]); convolve(w, w)), N)
  κ²w² = map(v -> convolve(domain.squared_wavenumber_kernel, v), w²)
  retained = weighted_inner(û, (w²..., κ²w²...))       # ⟨|⟨u⟩_l|²⟩ for every side, then ⟨|⟨ω⟩_l|²⟩
  ν = oftype(whole, viscosity)
  return (; scales, kinetic_energy = [(whole - retained[n]) / 2 for n in 1:N],
          dissipation = [ν * (dirichlet - retained[N + n]) for n in 1:N])
end

"""
    max_speed(u)
    max_speed(cache)

The function measures the fastest flow speed on the grid, ``\\max_{\\boldsymbol{x}}\\lvert\\boldsymbol{u}(\\boldsymbol{x})\\rvert``,
of the velocity field `u` in physical representation, the speed that sets the advective-CFL
timestep. On `VectorPointValues`,
the velocity sampled at a set of points, the maximum runs over those points instead.
The magnitude is formed one grid point at a time and consumed by the maximum immediately,
so no magnitude field is materialized.

The second form reads the number back from an
[`ObservablesCache`](@ref GBGCloudPhysics.Cache.ObservablesCache), where the run writes it
at the end of every time step — the same quantity, measured once per step and served without a reduction (or a device readback); it throws an `ErrorException` when that
value is not current, like every cached read.

!!! note "A grid maximum, not a continuum supremum"
    The reduction runs over grid points, so between them the flow can be faster than any sampled
    value, which makes the sampled maximum an under-estimate, which
    [`recommended_cfl`](@ref GBGCloudPhysics.Propagator.recommended_cfl) accounts for when it sets
    its margin. A CFL condition bounds the *stability* of the explicit advective term; it is not by
    itself a guarantee of accuracy.

!!! note "Why this observable alone has a cached form"
    The cache holds exactly what a time step already computes and leaves alive at its end, a set
    fixed when the cache is built. The maximum speed qualifies because the run itself needs it: when
    the timestep adapts to the CFL condition, the next one is chosen from it, so the
    reduction happens whether or not anyone reads the value. Under a hand-fixed timestep ``\\Delta t`` nothing
    consumes it and the pass is spent anyway, since that set does not vary with how the run is
    driven. The observables [`kinetic_energy`](@ref) and [`dissipation`](@ref) have no cached form
    because no part of a step leaves one alive at its end; caching either would mean adding a
    reduction the run does not otherwise perform, which is the one thing the cache may not do.
"""
function max_speed end

# The fused mapped reduction, not `lpnorm(u, Inf)`, which materializes a magnitude field first. The map
# is the squared magnitude rather than `norm`: `norm` on a fibre is the overflow-safe algorithm,
# several times the cost of a plain sum of squares, and a velocity cannot overflow it. One square root
# of the maximum then gives the identical number, since the square root is monotone and correctly
# rounded, where mapping `norm` would take one per grid point.
_speed_squared(v) = sum(abs2, v)
max_speed(u) = sqrt(maximum(_speed_squared, u))


"""
    vorticity_physical!(ω, û, domain, spectral_scratch)

Compute the vorticity ``\\boldsymbol{\\omega} = \\nabla\\times\\boldsymbol{u}`` in physical
representation into `ω` — the field-valued observable each time step writes into the run's observables cache at its end. The
curl is formed as ``\\mathrm{i}\\boldsymbol{\\kappa}\\times\\hat{\\boldsymbol{u}}`` in spectral
representation and transformed to physical.

# Arguments
- `ω` — the vector field in physical representation receiving the vorticity.
- `û` — the velocity in spectral representation; only read, and left unchanged.
- `domain` — the [`Domain`](@ref) whose plans transform.
- `spectral_scratch` — a vector field in spectral representation the curl is formed in; consumed —
  its coefficients are undefined on return.

Returns `ω`.

The stored value is read back with
[`vorticity_physical`](@ref GBGCloudPhysics.Cache.vorticity_physical), which serves that
cached value or throws — measure with this function, read with that one.
"""
function vorticity_physical!(ω, û, domain::Domain, spectral_scratch)
  curl!(spectral_scratch, û, domain.multipliers)
  to_physical!(ω, spectral_scratch, domain.transform_plans)
  return ω
end


"""
    scalar_variance(φ)
    scalar_variance(φ̂)

The function measures the scalar variance ``\\langle\\varphi^{2}\\rangle`` of the scalar field `φ`
(for a mean-zero ``\\varphi``) as ``\\langle\\varphi,\\varphi\\rangle`` with the normalized inner product,
so by Parseval's theorem it accepts `φ` in either representation. On
`ScalarPointValues`, the
scalar at a set of points, the mean runs over them.
"""
scalar_variance(φ) = inner(φ, φ)


"""
    scalar_dissipation(φ̂, domain, diffusivity)

The function measures the mean scalar-variance dissipation rate
``\\varepsilon_\\varphi = 2\\varkappa \\langle\\lvert\\nabla\\varphi\\rvert^{2}\\rangle``.

# Arguments
- `φ̂` — the scalar field in spectral representation.
- `domain` — the [`Domain`](@ref) bundle.
- `diffusivity` — the scalar diffusivity ``\\varkappa``.

The gradient energy ``\\langle\\lvert\\nabla\\varphi\\rvert^{2}\\rangle`` — the mean square of the
scalar's gradient, the Dirichlet or ``H^{1}`` energy in the Sobolev naming — equals
``\\langle\\hat\\varphi,\\lvert\\boldsymbol{\\kappa}\\rvert^{2}\\hat\\varphi\\rangle``: a
``\\lvert\\boldsymbol{\\kappa}\\rvert^{2}``-weighted spectral inner product against the
`domain.squared_wavenumber_kernel` multiplier, formed straight from the spectral coefficients with
no physical gradient ``\\nabla\\varphi`` materialized.

It is the scalar twin of [`dissipation`](@ref)'s velocity method, and unconditional where that one
needs a divergence-free velocity. It is the only method: ``\\nabla\\varphi`` is never
recovered or cached, so there is no field-argument twin.
"""
scalar_dissipation(φ̂, domain::Domain, diffusivity::Real) =
  (v = weighted_inner(φ̂, domain.squared_wavenumber_kernel); 2 * oftype(v, diffusivity) * v)


"""
    scalar_variance_and_dissipation(φ̂, domain, diffusivity)

Measure the scalar variance ``\\langle\\varphi^{2}\\rangle`` and the scalar dissipation rate
``\\varepsilon_\\varphi`` together, from one pass over the scalar's spectral
coefficients: the scalar twin of [`kinetic_energy_and_dissipation`](@ref).

The two values are [`scalar_variance(φ̂)`](@ref GBGCloudPhysics.Observables.scalar_variance)
and [`scalar_dissipation(φ̂, domain, diffusivity)`](@ref GBGCloudPhysics.Observables.scalar_dissipation),
each formula at its own home. The dissipation is identical to the last bit to its single call, and the
variance equal to within summation-order roundoff, a few ulp. The pair costs one read of the
coefficients and one blocking device-to-host readback instead of two. Their ratio
``\\langle\\varphi^{2}\\rangle/\\varepsilon_\\varphi`` is the scalar's own decay time, which set
against the eddy-turnover time ``k/\\varepsilon`` gives the mechanical-to-scalar time-scale ratio.

# Arguments
- `φ̂` — the scalar field in spectral representation.
- `domain` — the [`Domain`](@ref GBGCloudPhysics.SimulationDomain.Domain) supplying the
  squared-wavenumber weights.
- `diffusivity` — the scalar diffusivity ``\\varkappa`` scaling the dissipation.

Returns a named tuple `(scalar_variance, scalar_dissipation)`, each in the field's own real element type.
"""
function scalar_variance_and_dissipation(φ̂, domain::Domain, diffusivity::Real)
  whole, dirichlet = weighted_inner(φ̂, (domain.unit_kernel, domain.squared_wavenumber_kernel))
  return (scalar_variance = whole, scalar_dissipation = 2 * oftype(dirichlet, diffusivity) * dirichlet)
end


# The exact isotropy constant relating the coordinate-free strain skewness to the classical longitudinal
# one: ⟨(∂u₁/∂x₁)³⟩/⟨(∂u₁/∂x₁)²⟩^{3/2} = C·⟨tr S³⟩/⟨S:S⟩^{3/2}, from ⟨tr S³⟩ = (105/8)⟨(∂u₁/∂x₁)³⟩ and
# ⟨S:S⟩ = (15/2)⟨(∂u₁/∂x₁)²⟩ for isotropic incompressible turbulence (Betchov 1956; verified numerically).
const _SKEWNESS_ISOTROPY_CONSTANT = (4 / 7) * sqrt(15 / 2)              # ≈ 1.5649


"""
    derivative_skewness(û, domain)

The function measures the velocity-derivative skewness ``S``, written coordinate-free as the normalized third invariant of
the strain-rate tensor ``\\boldsymbol{S} = \\operatorname{sym}\\nabla\\boldsymbol{u}`` (the italic ``S``
is the scalar skewness, the bold ``\\boldsymbol{S}`` the strain-rate tensor):

```math
\\begin{aligned}
S &= C_S \\frac{\\langle\\operatorname{tr}\\boldsymbol{S}^{3}\\rangle}{\\langle\\boldsymbol{S}:\\boldsymbol{S}\\rangle^{3/2}}
   = 3C_S \\frac{\\langle\\det\\boldsymbol{S}\\rangle}{\\langle\\boldsymbol{S}:\\boldsymbol{S}\\rangle^{3/2}}, \\\\
C_S &= \\tfrac{4}{7}\\sqrt{15/2} \\approx 1.5649.
\\end{aligned}
```

Because ``\\boldsymbol{S}`` is symmetric and, for the incompressible field, traceless,
``\\operatorname{tr}\\boldsymbol{S}^{3} = 3\\det\\boldsymbol{S}``. By isotropy this equals the classical
longitudinal skewness ``\\langle(\\partial_{x_1} u_1)^{3}\\rangle / \\langle(\\partial_{x_1} u_1)^{2}\\rangle^{3/2}``;
the constant follows from ``\\langle\\operatorname{tr}\\boldsymbol{S}^{3}\\rangle = \\tfrac{105}{8}\\langle(\\partial_{x_1} u_1)^{3}\\rangle``
and ``\\langle\\boldsymbol{S}:\\boldsymbol{S}\\rangle = \\tfrac{15}{2}\\langle(\\partial_{x_1} u_1)^{2}\\rangle``
(Betchov 1956). So the
reported value is the familiar ``S \\approx -0.5`` of developed turbulence, but from a genuine tensor
invariant rather than an axis-dependent gradient.

The strain is formed from `û` directly in spectral representation, without the full velocity
gradient, on the [`Domain`](@ref) `domain`, which also sizes the strain tensor this call
allocates in physical representation. The mean ``\\langle\\det\\boldsymbol{S}\\rangle`` forms each determinant inside the
reduction, storing no determinant field, and a field with no strain returns zero.

The denominator needs no physical field: for a solenoidal field
``\\langle\\boldsymbol{S}:\\boldsymbol{S}\\rangle = \\tfrac{1}{2}\\langle\\lvert\\boldsymbol{\\omega}\\rvert^{2}\\rangle``, the Dirichlet energy, reduced from `û`.

Because ``\\langle\\det\\boldsymbol{S}\\rangle`` is a cubic invariant, its grid mean carries a small
residual aliasing on a ``2/3``-truncated field — negligible for a well-resolved run, but, unlike the
quadratic reductions, not exactly alias-free. That account covers the sharp truncations: the wider
[`PhaseShift`](@ref GBGCloudPhysics.SimulationDomain.PhaseShift) ball carries the same kind of residual over its larger retained band, and [`HouLi`](@ref GBGCloudPhysics.SimulationDomain.HouLi)'s
smooth taper leaves a residual of its own shape that no bound here accounts for — on every strategy,
treat the skewness as an indicator, not an alias-controlled measurement.

The skewness ``S`` is the classic marker of *developed* turbulence: a random-phase (Gaussian) field has ``S \\approx 0``
(all odd invariants vanish), while fully developed isotropic turbulence has ``S \\approx -0.5`` (an
empirical, weakly Reynolds-number-dependent value) — the enstrophy-production / vortex-stretching signature. Reaching its plateau is a sign that a run's spin-up to a statistically stationary
state is over.

!!! note "This is the run's largest transient allocation"
    The rank-2 strain tensor is allocated per call rather than kept resident — an occasional
    diagnostic should not hold field-scale storage for a whole run — but while it lives it is the
    biggest single memory episode a default configuration reaches, larger than the resident working
    set. A run that samples it on an interval — as a gate on the skewness during a spin-up would —
    should size its memory for the diagnostic rather than for the steady state.

# References
- Betchov, R. (1956). [*An inequality concerning the production of vorticity in isotropic turbulence*](https://doi.org/10.1017/S0022112056000317). *J. Fluid Mech.* 1(5), 497–504.
"""
function derivative_skewness(û, domain::Domain)
  strain = symmetric_gradient(û, domain.multipliers)                   # Ŝ = sym∇u (fused; skips the full ∇u)
  strain_physical = new_tensor_field_physical(domain)
  to_physical!(strain_physical, strain, domain.transform_plans)            # S in physical space (Ŝ is consumed)
  # ⟨S:S⟩ = ½⟨|ω|²⟩ for a solenoidal field, read from û: a third of the data the physical tensor
  # holds, and measured at 256³ / Float32 24× closer to a Float64 reference (2026-10-01).
  ss = weighted_inner(û, domain.squared_wavenumber_kernel) / 2
  ss <= 0 && return zero(ss)      # degenerate strain: keep the field's element type, not a Float64 literal
  # ⟨det S⟩ as the fused mapped reduction: the determinant is formed per grid point in registers and
  # consumed by the mean immediately, so no determinant field is materialized.
  mean_det = mean(det, strain_physical)
  # `oftype` keeps a Float32 run measuring in Float32: a bare Float64 constant would promote it.
  return 3 * oftype(mean_det, _SKEWNESS_ISOTROPY_CONSTANT) * mean_det / ss^oftype(ss, 1.5)  # C · 3⟨det S⟩/⟨S:S⟩^{3/2}
end


"""
    energy_spectrum(û, domain)

The function measures the kinetic-energy spectral density ``E(\\kappa)`` of the velocity field `û`
(in spectral representation), where ``E(\\kappa)\\,\\mathrm{d}\\kappa`` is the turbulent kinetic energy
carried by wavenumber magnitudes in ``[\\kappa, \\kappa + \\mathrm{d}\\kappa]``, so
``k = \\int_0^\\infty E(\\kappa)\\,\\mathrm{d}\\kappa``. A model spectrum from the literature
predicts the same density, so the two compare value for value. The `domain` (a
[`Domain`](@ref)) supplies the wavenumber multipliers and the shell width.

Returns a named tuple `(; wavenumbers, energy)`: the shell-center wavenumber magnitudes ``\\kappa``
and the density estimate at each (positional destructuring `κ, E = energy_spectrum(û, domain)` also
works). Both come back as host `Vector`s whatever backend `û` lives on — the ``O(N)`` shell accumulators
return with the reduction, so a caller needs no transfer of its own.

Each value is the shell's energy — half the [`GBGPeriodicFields`](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/) radial spectrum, which sums
``\\lvert\\hat{\\boldsymbol{u}}\\rvert^2`` — divided by the shell width
``\\Delta\\kappa = 2\\pi/\\max_i L_i``, making Parseval the quadrature
``k = \\sum_n E(\\kappa_n) \\Delta\\kappa`` (exact by construction). At low ``\\kappa`` the
integer shells hold few lattice modes, so the density estimate is correspondingly lumpy there.
"""
function energy_spectrum(û, domain::Domain)
  shells, spec = radial_spectrum(û, domain.multipliers)
  # The DENSITY, not the bin sum: each shell's energy over the shell width Δκ = 2π/L, so the return
  # is the object the theory states laws about (E(κ) = C_K ε^{2/3} κ^{-5/3} is a density) and is
  # directly comparable to a model spectrum. On the default 2π box Δκ = 1 and the two
  # conventions coincide numerically — which is exactly how the bin-sum convention survived as long
  # as it did (owner-directed cutover, 2026-08-23).
  # In the spectrum's own element type: a bare `2π` is a Float64 and would promote a Float32 run —
  # the same leak class the element-type invariant test exists to catch (and did).
  # On a cuboid the shells are binned at the fine fundamental 2π/max L_i, as the field library bins.
  T = eltype(spec)
  Δκ = T(2π) / maximum(domain.grid.domain_size)
  return (; wavenumbers = shells, energy = spec ./ (2 * Δκ))
end


"""
    integral_length(û, domain)
    integral_length(spectrum)

The function measures the longitudinal integral length scale of the velocity field `û` from its
spectral density ``E(\\kappa)``,

```math
L_{11} = \\frac{3\\pi}{4} \\frac{\\int_0^\\infty E(\\kappa)/\\kappa\\,\\mathrm{d}\\kappa}{\\int_0^\\infty E(\\kappa)\\,\\mathrm{d}\\kappa}.
```

The integral scale ``L_{11}`` is the large-eddy scale: the one flow parameter a model spectrum
needs that the small scales do not fix.

The first form measures the spectrum with [`energy_spectrum`](@ref), one pass over the field,
and hands it to the second; the `domain` (a [`Domain`](@ref)) supplies the wavenumber
multipliers. The second form takes a `spectrum` already measured, the named tuple
`energy_spectrum` returns, so a caller who wants both the spectrum and the scale traverses the
field once.

The integrals above are the idealized continuous definition; they are evaluated as quadrature sums
over the shells, the common shell width canceling in the ratio. The cancellation is exact; what is
approximate is the *shell* itself: ``E_n`` is the exact sum over a shell's lattice modes, and
identifying it with ``E(\\kappa_n)\\Delta\\kappa`` is a midpoint quadrature whose error is largest
at the low shells, where the mode count departs most from the continuum ``4\\pi\\kappa^2``. Those
are also the shells this ratio weights most, so read ``L_{11}`` as resolution-limited at coarse
grids.

For reference, two related scales follow from the same spectrum. The transverse integral scale
is ``L_{22} = L_{11}/2`` (the incompressible-isotropic relation). The scale defined from the full
trace velocity correlation
``R_{ii}(r) = \\langle\\boldsymbol{u}(\\boldsymbol{x})\\cdot\\boldsymbol{u}(\\boldsymbol{x}+r\\boldsymbol{e})\\rangle``
(``\\boldsymbol{e}`` a unit vector) — with no directional projection — is

```math
\\begin{aligned}
L_{\\mathrm{E}} &= \\frac{\\pi}{2} \\frac{\\int_0^\\infty E(\\kappa)/\\kappa\\,\\mathrm{d}\\kappa}{\\int_0^\\infty E(\\kappa)\\,\\mathrm{d}\\kappa} \\\\
    &= \\tfrac{2}{3}L_{11} = \\tfrac{1}{3}(L_{11} + 2L_{22}),
\\end{aligned}
```

the isotropic average of the one longitudinal and two transverse contributions.

Returns a number in the spectrum's element type. A spectrum with no energy outside the
``\\kappa = 0`` shell has no integral scale and throws an `ArgumentError`.
"""
integral_length(û, domain::Domain) = integral_length(energy_spectrum(û, domain))

function integral_length(spectrum::NamedTuple{(:wavenumbers, :energy)})
  κ, E = spectrum
  # Both sums run where the spectrum lives — no scalar indexing, so a spectrum left on a device
  # works unchanged. The κ = 0 shell is excluded from both sums by the branch rather than by
  # skipping an index, which a fused broadcast cannot do. Excluding it from the denominator too
  # matters: testing `sum(E)` would let a field whose energy is entirely in the mean flow pass the
  # emptiness guard and return a meaningless zero.
  total = sum(broadcast((k, e) -> k > 0 ? e : zero(e), κ, E))
  weighted = sum(broadcast((k, e) -> k > 0 ? e / k : zero(e), κ, E))
  # A field with no energy has no integral scale, and 0/0 would hand back a silent NaN that then
  # propagates into every derived quantity — a Reynolds number, a turnover time — with nothing to
  # say where it came from. The seeders already refuse to produce such a field; a hand-built one can
  # still reach here.
  total > 0 ||
    throw(ArgumentError("this velocity field carries no energy, so it has no integral scale"))
  return oftype(weighted, 3 * π / 4) * weighted / total
end


"""
    reynolds_box(side_length, dissipation, viscosity)

The function computes the box Reynolds number ``\\mathrm{Re}_{\\mathrm{box}}`` from three scalars: the Reynolds number
of an eddy the size of the box, with the inertial-range velocity ``(\\varepsilon L)^{1/3}`` of that eddy
and the box side ``L``,

```math
\\mathrm{Re}_{\\mathrm{box}} = \\frac{(\\varepsilon L)^{1/3} L}{\\nu} = \\frac{\\varepsilon^{1/3} L^{4/3}}{\\nu} = \\frac{1}{\\tilde{\\nu}},
```

with ``\\tilde{\\nu}`` the viscosity in box units (length unit ``L``, velocity unit
``(\\varepsilon L)^{1/3}``). Use it as the Reynolds number on which the
kinetic energy in box units ``\\tilde{k}`` depends; [`reynolds_taylor`](@ref) gives the
Taylor-microscale Reynolds number of the same run. A run whose viscosity is set by
``\\kappa_{\\max}\\eta`` (``\\kappa_{\\max}`` the resolved-band limit) has ``\\mathrm{Re}_{\\mathrm{box}} = (L/\\eta)^{4/3}``, with ``\\eta`` the Kolmogorov length.

# Arguments
- `side_length` — the box side ``L``.
- `dissipation` — the dissipation rate ``\\varepsilon``, such as a run's measured time mean.
- `viscosity` — the kinematic viscosity ``\\nu``.

The arguments run from the largest scale to the smallest.

Returns a number in the floating-point type the arguments promote to. A non-positive or non-finite
`side_length` or `viscosity`, or a negative or non-finite `dissipation`, throws an `ArgumentError`.
"""
function reynolds_box(side_length::Real, dissipation::Real, viscosity::Real)
  L, ε, ν = promote(float(side_length), float(dissipation), float(viscosity))
  (isfinite(L) && L > 0) || throw(ArgumentError("`side_length` must be finite and positive, got $side_length"))
  (isfinite(ε) && ε >= 0) || throw(ArgumentError("`dissipation` must be finite and non-negative, got $dissipation"))
  (isfinite(ν) && ν > 0) || throw(ArgumentError("`viscosity` must be finite and positive, got $viscosity"))
  return cbrt(ε) * cbrt(L)^4 / ν
end


"""
    reynolds_taylor(kinetic_energy, dissipation, viscosity)

The function computes the Taylor-microscale Reynolds number ``\\mathrm{Re}_\\lambda = u'\\lambda/\\nu`` from three
scalars, with ``u' = \\sqrt{2k/3}`` the root-mean-square velocity of one component and
``\\lambda = \\sqrt{15\\nu u'^{2}/\\varepsilon}`` the Taylor microscale, which gives

```math
\\mathrm{Re}_\\lambda = \\sqrt{\\frac{20}{3}} \\frac{k}{\\sqrt{\\varepsilon\\nu}}.
```

It is the Reynolds number turbulence results are usually compared on. Its companion [`reynolds_box`](@ref) gives the
box Reynolds number of the same run, and the two are tied by the kinetic energy in box units
``\\tilde{k} = k/(\\varepsilon L)^{2/3}`` (``L`` the box side),
``\\mathrm{Re}_\\lambda = \\tilde{k}\\sqrt{(20/3)\\mathrm{Re}_{\\mathrm{box}}}``.

# Arguments
- `kinetic_energy` — the turbulent kinetic energy ``k``.
- `dissipation` — the dissipation rate ``\\varepsilon``.
- `viscosity` — the kinematic viscosity ``\\nu``.

The arguments run from the largest scale to the smallest.

Returns a number in the floating-point type the arguments promote to. A negative or non-finite
`kinetic_energy`, or a non-positive or non-finite `dissipation` or `viscosity`, throws an
`ArgumentError`.
"""
function reynolds_taylor(kinetic_energy::Real, dissipation::Real, viscosity::Real)
  k, ε, ν = promote(float(kinetic_energy), float(dissipation), float(viscosity))
  (isfinite(k) && k >= 0) || throw(ArgumentError("`kinetic_energy` must be finite and non-negative, got $kinetic_energy"))
  (isfinite(ε) && ε > 0) || throw(ArgumentError("`dissipation` must be finite and positive, got $dissipation"))
  (isfinite(ν) && ν > 0) || throw(ArgumentError("`viscosity` must be finite and positive, got $viscosity"))
  return sqrt(oftype(ε, 20) / 3) * k / sqrt(ε * ν)
end


"""
    taylor_length(kinetic_energy, dissipation, viscosity)

The function computes the Taylor microscale ``\\lambda = \\sqrt{15\\nu u'^{2}/\\varepsilon}`` from
three scalars, with ``u' = \\sqrt{2k/3}`` the root-mean-square velocity of one component, which gives

```math
\\lambda = \\sqrt{\\frac{10\\nu k}{\\varepsilon}}.
```

It is the length the velocity-derivative variance sets,
``\\langle(\\partial_{x_1} u_1)^{2}\\rangle = u'^{2}/\\lambda^{2}``, between the integral scale and
the Kolmogorov length, and the length in the Taylor-microscale Reynolds number
``\\mathrm{Re}_\\lambda = u'\\lambda/\\nu`` of [`reynolds_taylor`](@ref).

# Arguments
- `kinetic_energy` — the turbulent kinetic energy ``k``.
- `dissipation` — the dissipation rate ``\\varepsilon``.
- `viscosity` — the kinematic viscosity ``\\nu``.

The arguments run from the largest scale to the smallest.

Returns a number in the floating-point type the arguments promote to. A negative or non-finite
`kinetic_energy`, or a non-positive or non-finite `dissipation` or `viscosity`, throws an
`ArgumentError`.
"""
function taylor_length(kinetic_energy::Real, dissipation::Real, viscosity::Real)
  k, ε, ν = promote(float(kinetic_energy), float(dissipation), float(viscosity))
  (isfinite(k) && k >= 0) || throw(ArgumentError("`kinetic_energy` must be finite and non-negative, got $kinetic_energy"))
  (isfinite(ε) && ε > 0) || throw(ArgumentError("`dissipation` must be finite and positive, got $dissipation"))
  (isfinite(ν) && ν > 0) || throw(ArgumentError("`viscosity` must be finite and positive, got $viscosity"))
  return sqrt(oftype(ε, 10) * ν * k / ε)
end


"""
    kolmogorov_length(dissipation, viscosity)

The function computes the Kolmogorov length ``\\eta = (\\nu^3/\\varepsilon)^{1/4}`` from the dissipation rate
`dissipation` (``\\varepsilon``, such as a run's measured time mean or the stationary value it was set up
for) and the kinematic viscosity `viscosity` (``\\nu``): the scale at which viscosity terminates the
cascade. A run states its resolution through it, as the product ``\\kappa_{\\max}\\eta`` of the
resolved-band limit ``\\kappa_{\\max}`` and this length. The arguments run from the largest scale to the
smallest.

Returns a number in the floating-point type the arguments promote to. A non-positive or non-finite
`dissipation` or `viscosity` throws an `ArgumentError`.
"""
function kolmogorov_length(dissipation::Real, viscosity::Real)
  ε, ν = promote(float(dissipation), float(viscosity))
  (isfinite(ε) && ε > 0) || throw(ArgumentError("`dissipation` must be finite and positive, got $dissipation"))
  (isfinite(ν) && ν > 0) || throw(ArgumentError("`viscosity` must be finite and positive, got $viscosity"))
  return sqrt(sqrt(ν^3 / ε))                 # the fourth root, in the arguments' own type
end


"""
    kolmogorov_time(dissipation, viscosity)

The function computes the Kolmogorov time ``\\tau_\\eta = (\\nu/\\varepsilon)^{1/2}`` from the
dissipation rate `dissipation` (``\\varepsilon``) and the kinematic viscosity `viscosity` (``\\nu``):
the turnover time of an eddy of the Kolmogorov length ``\\eta`` ([`kolmogorov_length`](@ref)), and
the inverse root-mean-square strain rate, ``\\langle\\boldsymbol{S}:\\boldsymbol{S}\\rangle = 1/(2\\tau_\\eta^{2})``.
The arguments run from the largest scale to the smallest.

Returns a number in the floating-point type the arguments promote to. A non-positive or non-finite
`dissipation` or `viscosity` throws an `ArgumentError`.
"""
function kolmogorov_time(dissipation::Real, viscosity::Real)
  ε, ν = promote(float(dissipation), float(viscosity))
  (isfinite(ε) && ε > 0) || throw(ArgumentError("`dissipation` must be finite and positive, got $dissipation"))
  (isfinite(ν) && ν > 0) || throw(ArgumentError("`viscosity` must be finite and positive, got $viscosity"))
  return sqrt(ν / ε)
end


"""
    kolmogorov_velocity(dissipation, viscosity)

The function computes the Kolmogorov velocity ``u_\\eta = (\\varepsilon\\nu)^{1/4}`` from the
dissipation rate `dissipation` (``\\varepsilon``) and the kinematic viscosity `viscosity` (``\\nu``):
the velocity of an eddy of the Kolmogorov length ``\\eta`` ([`kolmogorov_length`](@ref)), whose
Reynolds number ``u_\\eta\\eta/\\nu`` is one, so that ``\\eta = u_\\eta\\tau_\\eta`` with
``\\tau_\\eta`` the Kolmogorov time ([`kolmogorov_time`](@ref)). The arguments run from the largest
scale to the smallest.

Returns a number in the floating-point type the arguments promote to. A non-positive or non-finite
`dissipation` or `viscosity` throws an `ArgumentError`.
"""
function kolmogorov_velocity(dissipation::Real, viscosity::Real)
  ε, ν = promote(float(dissipation), float(viscosity))
  (isfinite(ε) && ε > 0) || throw(ArgumentError("`dissipation` must be finite and positive, got $dissipation"))
  (isfinite(ν) && ν > 0) || throw(ArgumentError("`viscosity` must be finite and positive, got $viscosity"))
  return sqrt(sqrt(ε * ν))                   # the fourth root, in the arguments' own type
end

end # module Observables
