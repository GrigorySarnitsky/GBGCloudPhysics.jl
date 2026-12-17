"""
    State

The evolving state a model advances. There are two representations: [`ParcelState`](@ref), the
parcel-mean radii, and [`StochasticModelState`](@ref), the particle ensemble of the Langevin models,
assembled from one [`PhaseSamples`](@ref) per condensed phase together with the optional
[`TracerSamples`](@ref). A state holds only what is integrated, in the variable the physics is
written in — the radius ``r`` [m] itself, not some numerically convenient function of it. The mean
supersaturation is *not* part of the state: it is reconstructed at any instant from a conserved
combination of supersaturation and condensed water (`mean_s_w`).

- [`ParcelState`](@ref) — the parcel means, two radii.
- [`StochasticModelState`](@ref) — the particle ensemble of a Langevin model.
- [`PhaseSamples`](@ref) — one condensed phase's samples: radii and supersaturation fluctuations.
- [`TracerSamples`](@ref) — the empty tracers' fluctuations (nonstationary Langevin model).
"""
module State

import ..Observables: mean_s_w
using ..Observables: mean_s_w_from_cubed_radii, mean_cubed_radius

export ParcelState, PhaseSamples, TracerSamples, StochasticModelState

# The state stores the radius; an integration scheme is free to advance whatever function of it its
# own arithmetic prefers (`Propagator` works in r², in which diffusional growth is non-stiff).
"""
    ParcelState(r_w, r_i)

The parcel-model state: the parcel-mean droplet and ice radii ``r_\\text{w}``, ``r_\\text{i}`` [m].
The radius itself is what is stored — the quantity every observable and every growth law is already
written in. A radius reaches exactly zero when its particles evaporate completely, and stays there.
"""
struct ParcelState{T}
  r_w :: T
  r_i :: T
end

"""
    PhaseSamples(r, fluct_s_w)

The sampled particles of one condensed phase, held as one array of per-particle radii `r` (``r``
[m]) and one array of the supersaturation fluctuation `fluct_s_w` (``s_\\text{w}'``) each particle
sees along its trajectory. Both arrays have the population's length.
"""
struct PhaseSamples{L, S}
  r         :: L
  fluct_s_w :: S
end

"""
    TracerSamples(fluct_s_w)

The empty tracers of the nonstationary Langevin model — Lagrangian particles without a condensed
phase, which sample the parcel's Eulerian supersaturation-fluctuation distribution: their
per-tracer fluctuation `fluct_s_w` (``s_\\text{w}'``).
"""
struct TracerSamples{S}
  fluct_s_w :: S
end

"""
    StochasticModelState(droplets, ice, tracers)

The state of a Langevin model: the [`PhaseSamples`](@ref) of the `droplets` and of the `ice`, and
the [`TracerSamples`](@ref) `tracers` — or `nothing` for the stationary model, which carries no
tracers. An absent field has type `Nothing`, so a tracer-free run costs nothing at runtime.
"""
struct StochasticModelState{W, I, T}
  droplets :: W
  ice      :: I
  tracers  :: T
end

# The state-typed methods of the observables, here where the structs are visible (HT's order:
# `Observables` before `State`).
mean_s_w(state::ParcelState, t, p, s_w_inv) =
  mean_s_w_from_cubed_radii(mean_cubed_radius(state.r_w), mean_cubed_radius(state.r_i), t, p, s_w_inv)
mean_s_w(state::StochasticModelState, t, p, s_w_inv) =
  mean_s_w_from_cubed_radii(mean_cubed_radius(state.droplets.r), mean_cubed_radius(state.ice.r), t, p, s_w_inv)

end # module State
