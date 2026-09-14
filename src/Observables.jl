"""
    Observables

The measured quantities computed from a state: the parcel-mean supersaturations, which are
*reconstructed* from a conserved combination of supersaturation and condensed water instead of
being integrated alongside the radii, the mean cubed radius they are built on, and how much water
the cloud holds in each phase. Each observable is a pure function of a state and of the run's
thermodynamic conditions.

- [`mean_s_w`](@ref) — the parcel-mean supersaturation over water, reconstructed from the conserved combination.
- [`mean_s_i`](@ref) — the one over ice, obtained from it.
- [`mean_cubed_radius`](@ref) — the mean cubed radius ``\\langle r^3 \\rangle`` of a phase.
- [`mean_s_w_from_cubed_radii`](@ref) — the same reconstruction from already-averaged ``\\langle r^3 \\rangle`` values.
- [`liquid_water_content`](@ref), [`ice_water_content`](@ref) — the mass of each condensed phase per volume of air.
- [`ice_fraction`](@ref) — the share of the condensed water that is ice.
"""
module Observables

using ..State: ParcelState, StochasticModelState
using ..Systems: CondensedPhase

export mean_cubed_radius, mean_s_w, mean_s_i, mean_s_w_from_cubed_radii,
       liquid_water_content, ice_water_content, ice_fraction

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

The parcel-mean supersaturation over water ``\\langle s_\\text{w} \\rangle`` at time `t` [s],
obtained from the radii in `state` without ever having been integrated:

```math
\\langle s_\\text{w} \\rangle = s_{\\text{w},\\text{inv}} + A_1 g u_\\text{vert} t
  - A_{2,\\text{w}} \\tfrac{4}{3}\\pi \\tfrac{\\rho_\\text{w}}{\\rho_0} n_\\text{w} \\langle r_\\text{w}^3 \\rangle
  - A_{2,\\text{i}} \\tfrac{4}{3}\\pi \\tfrac{\\rho_\\text{i}}{\\rho_0} n_\\text{i} \\langle r_\\text{i}^3 \\rangle .
```

This is the supersaturation equation integrated in closed form. Both of its terms are exact
functions of time and of the radii: the updraft forcing ``A_1 g u_\\text{vert}`` accumulates
linearly in `t`, while condensation and deposition deplete the vapor in proportion to the condensed
water and ice mass, that is to ``\\langle r^3 \\rangle`` ([`mean_cubed_radius`](@ref)). What remains,
``s_{\\text{w},\\text{inv}}``, is therefore a constant of the motion — fixed once and for all by the
initial supersaturation and the initial radii, and passed in here as `s_w_inv`. Only the radii need
to be advanced in time; the mean supersaturation follows from them at any instant.

The arguments are:
- `state` — a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) or [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState), supplying the mean cubed radii.
- `t` — the time [s], converted here to the element type of the conditions.
- `conditions` — the run's [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions): thermodynamic coefficients, densities and number concentrations.
- `s_w_inv` — the conserved combination ``s_{\\text{w},\\text{inv}}`` fixed by the run's initial state.
"""
mean_s_w(state::ParcelState, t, p, s_w_inv) =
  mean_s_w_from_cubed_radii(mean_cubed_radius(state.r_w), mean_cubed_radius(state.r_i), t, p, s_w_inv)
mean_s_w(state::StochasticModelState, t, p, s_w_inv) =
  mean_s_w_from_cubed_radii(mean_cubed_radius(state.droplets.r), mean_cubed_radius(state.ice.r), t, p, s_w_inv)

"""
    mean_s_w_from_cubed_radii(r_w_cubed, r_i_cubed, t, conditions, s_w_inv)

The same reconstruction as [`mean_s_w`](@ref), taking the mean cubed radii
``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle`` directly — the form to use
when those two averages have already been formed for another purpose. The time `t` is converted to
the element type of `conditions` here, the one place where the clock (always `Float64`) meets a
state quantity, so that a run started in `Float32` stays in `Float32` throughout.

The arguments are:
- `r_w_cubed`, `r_i_cubed` — the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle`` [m³].
- `t` — the time [s].
- `conditions` — the run's [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions).
- `s_w_inv` — the conserved combination fixed by the run's initial state."""
mean_s_w_from_cubed_radii(r_w_cubed, r_i_cubed, t, p, s_w_inv) = (s_w_inv + p.A_1 * p.g * p.u_vert * oftype(p.A_1, t)
  - p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * r_w_cubed
  - p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * r_i_cubed)

"""
    mean_s_i(s_w, conditions)

The parcel-mean supersaturation over ice ``\\langle s_\\text{i} \\rangle = A_4 (\\langle s_\\text{w} \\rangle + 1) - 1``
from the mean supersaturation over water `s_w`: with a single supersaturation variable the two are
related by ``A_4``, the ratio of the saturation vapor pressures over water and over ice, held in
`conditions`.
"""
mean_s_i(s_w, p) = p.A_4 * (s_w + 1) - 1

"""
    liquid_water_content(r_w_cubed, conditions)

The liquid water content ``\\mathrm{LWC}`` [kg/m³] — the mass of liquid water the cloud carries per
volume of air — of a droplet population whose mean cubed radius is `r_w_cubed`
``\\langle r_\\text{w}^3 \\rangle`` [m³]:

```math
\\mathrm{LWC} = \\frac{4}{3} \\pi \\rho_\\text{w} \\langle n_\\text{w} \\rangle \\langle r_\\text{w}^3 \\rangle,
```

with the density of liquid water ``\\rho_\\text{w}`` [kg/m³] and the droplet number concentration
``\\langle n_\\text{w} \\rangle`` [m⁻³] taken from `conditions`. The mean cubed radius is what
[`mean_cubed_radius`](@ref) returns, and every run's record carries the resulting series as `LWC`.

Divide by a thousand for the grams per cubic metre clouds are usually quoted in.
"""
liquid_water_content(r_w_cubed, p) = p.ρ_w * p.n_w * r_w_cubed * 4/3 * π

"""
    ice_water_content(r_i_cubed, conditions)

The ice water content ``\\mathrm{IWC}`` [kg/m³] of an ice population whose mean cubed radius is
`r_i_cubed` ``\\langle r_\\text{i}^3 \\rangle`` [m³] — [`liquid_water_content`](@ref) for the other
phase,

```math
\\mathrm{IWC} = \\frac{4}{3} \\pi \\rho_\\text{i} \\langle n_\\text{i} \\rangle \\langle r_\\text{i}^3 \\rangle,
```

with the density of ice ``\\rho_\\text{i}`` [kg/m³] and the concentration
``\\langle n_\\text{i} \\rangle`` [m⁻³] from `conditions`. Ice particles are counted as spheres of
that density, the same approximation their growth law makes.
"""
ice_water_content(r_i_cubed, p) = p.ρ_i * p.n_i * r_i_cubed * 4/3 * π

"""
    ice_fraction(r_w_cubed, r_i_cubed, conditions)

The share of the cloud's condensed water that is ice,

```math
f_\\text{i} = \\frac{\\mathrm{IWC}}{\\mathrm{LWC} + \\mathrm{IWC}},
```

from the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle``
[m³] of the two populations and the densities and concentrations in `conditions`. It runs from
zero in a cloud of droplets alone to one the instant the last droplet has evaporated, which is the
glaciation a mixed-phase run ends at; a threshold on it — nine tenths, say — is the usual practical
definition of a glaciated cloud.

Air holding no condensed water at all has no such share, and the value is `NaN` there.
"""
ice_fraction(r_w_cubed, r_i_cubed, p) =
  (ice = ice_water_content(r_i_cubed, p); ice / (liquid_water_content(r_w_cubed, p) + ice))

end # module Observables
