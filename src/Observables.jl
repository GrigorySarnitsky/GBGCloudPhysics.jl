"""
    Observables

The measured functions of the state. Today: the parcel-mean supersaturations, which are
*reconstructed* from the conserved invariant rather than integrated — the elimination every 0-D
rung rests on. Each observable is a pure function of a `State`
record and the rung's compiled conditions; the generator reads them at every stage and the
solution objects at every stored instant.

- [`mean_s_w`](@ref) — the parcel-mean supersaturation over water, reconstructed from the invariant.
- [`mean_s_i`](@ref) — the one over ice, from it.
- [`mean_cubed_radius`](@ref) — ⟨r³⟩ of a phase.
- [`mean_s_w_from_cubed_radii`](@ref) — the reconstruction from already-reduced ⟨r³⟩ values.
"""
module Observables

using ..State: ParcelState, EnsembleState

export mean_cubed_radius, mean_s_w, mean_s_i, mean_s_w_from_cubed_radii

"""
    mean_cubed_radius(r)

The mean cubed radius ``\\langle r^3 \\rangle`` [m³] of a phase from its radii: for the parcel's
single mean radius ``r^3``, for a sampled population the ensemble average
``\\frac{1}{N} \\sum_\\alpha r_\\alpha^3``.
"""
mean_cubed_radius(r::Real) = r^3
mean_cubed_radius(r::AbstractVector) = mapreduce(x -> x^3, +, r) / length(r)

"""
    mean_s_w(state, t, conditions, s_w_inv)

The parcel-mean supersaturation over water ``\\langle s_\\text{w} \\rangle`` at time `t` [s],
reconstructed from the conserved invariant `s_w_inv` ``= s_{\\text{w},\\text{inv}}`` and the `conditions`:

The arguments are:
- `state` — a [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) or [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState).
- `t` — the time [s]; the run's clock, cast to the conditions' element type here.
- `conditions` — the rung's compiled [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions) record.
- `s_w_inv` — the conserved invariant ``s_{\\text{w},\\text{inv}}`` the run fixed from its initial state (the generator's `s_w_inv`).

```math
\\langle s_\\text{w} \\rangle = s_{\\text{w},\\text{inv}} + A_1 g u_\\text{vert} t
  - A_{2,\\text{w}} \\tfrac{4}{3}\\pi \\tfrac{\\rho_\\text{w}}{\\rho_0} n_\\text{w} \\langle r_\\text{w}^3 \\rangle
  - A_{2,\\text{i}} \\tfrac{4}{3}\\pi \\tfrac{\\rho_\\text{i}}{\\rho_0} n_\\text{i} \\langle r_\\text{i}^3 \\rangle ,
```

the supersaturation equation integrated in closed form: the updraft forcing ``A_1 g u_\\text{vert}``
accumulates linearly while condensation and deposition deplete the vapor in proportion to the
condensed water and ice, ``\\langle r^3 \\rangle`` being [`mean_cubed_radius`](@ref). `state` is a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState) or an
[`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState); `conditions` the rung's compiled
parameter set.
"""
mean_s_w(state::ParcelState, t, p, s_w_inv) =
  mean_s_w_from_cubed_radii(mean_cubed_radius(state.r_w), mean_cubed_radius(state.r_i), t, p, s_w_inv)
mean_s_w(state::EnsembleState, t, p, s_w_inv) =
  mean_s_w_from_cubed_radii(mean_cubed_radius(state.droplets.r), mean_cubed_radius(state.ice.r), t, p, s_w_inv)

"""
    mean_s_w_from_cubed_radii(r_w_cubed, r_i_cubed, t, conditions, s_w_inv)

The reconstruction of [`mean_s_w`](@ref) from the already-reduced mean cubed radii
``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle`` — the form a closing deposit
uses, having formed the two reductions once for its own slots. `t` is the run's clock (`Float64`
on every rung); it enters the physics in the conditions' element type here — the one place time
meets a state quantity — so a `Float32` run stays `Float32`.


The arguments are:
- `r_w_cubed`, `r_i_cubed` — the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle`` [m³].
- `t` — the time [s].
- `conditions` — the rung's compiled [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions) record.
- `s_w_inv` — the conserved invariant the run fixed from its initial state."""
mean_s_w_from_cubed_radii(r_w_cubed, r_i_cubed, t, p, s_w_inv) = (s_w_inv + p.A_1 * p.g * p.u_vert * oftype(p.A_1, t)
  - p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * r_w_cubed
  - p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * r_i_cubed)

"""
    mean_s_i(s_w, conditions)

The parcel-mean supersaturation over ice ``\\langle s_\\text{i} \\rangle = A_4 (\\langle s_\\text{w} \\rangle + 1) - 1``
from the mean supersaturation over water `s_w` — the single-supersaturation relation, with ``A_4``
the ratio of the saturation vapor pressures over water and ice in `conditions`.
"""
mean_s_i(s_w, p) = p.A_4 * (s_w + 1) - 1

end # module Observables
