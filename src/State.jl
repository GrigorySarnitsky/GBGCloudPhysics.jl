"""
    State

The evolving state a rung advances — a bare, inert record with every operation external: the
generator advances it and the observables read it, both as functions of the record. Two
representations, one per family of rungs: [`ParcelState`](@ref), the parcel means, and
[`EnsembleState`](@ref), the SoA particle ensemble of the Langevin rungs, assembled from one
[`PhaseSamples`](@ref) per condensed phase and the optional [`TracerSamples`](@ref). The state holds
only what is integrated, in the variable the physics is written in — the radius ``r`` [m], not a
numerically convenient function of it; the choice of working variable belongs to the scheme
(`Propagator`), not to the representation. The mean supersaturation is *not* state — it is
reconstructed from the conserved invariant by the `Observables` module.

- [`ParcelState`](@ref) — the parcel means, two radii.
- [`EnsembleState`](@ref) — the SoA particle ensemble of a Langevin rung.
- [`PhaseSamples`](@ref) — one condensed phase's samples: radii and fluctuations.
- [`TracerSamples`](@ref) — the empty tracers' fluctuations (nonstationary rung).
"""
module State

export ParcelState, PhaseSamples, TracerSamples, EnsembleState

"""
    ParcelState(r_w, r_i)

The parcel-model state: the parcel-mean droplet and ice radii ``r_\\text{w}``, ``r_\\text{i}`` [m].
The radius itself is the state — the physical quantity every observable and every constitutive law
already speaks — and a scheme integrates it through whatever function of it its own arithmetic
wants (`Propagator` works in ``r^2``, in which diffusional growth is non-stiff). A radius reaches
zero when its particle evaporates completely and stays there; positivity is not a property of the
coordinate but of the arithmetic every scheme lands with.
"""
struct ParcelState{T}
  r_w :: T
  r_i :: T
end

"""
    PhaseSamples(r, fluct_s_w)

The sampled particles of one condensed phase, as Structure-of-Arrays: the per-particle radii `r`
(``r``, [m]) and the supersaturation fluctuation `fluct_s_w` (``s_\\text{w}'``) each particle sees
along its trajectory. Both arrays have the population's length.
"""
struct PhaseSamples{L, S}
  r         :: L
  fluct_s_w :: S
end

"""
    TracerSamples(fluct_s_w)

The empty tracers of the nonstationary Langevin rung — Lagrangian particles without a condensed
phase that sample the parcel's Eulerian supersaturation-fluctuation distribution: their
per-tracer fluctuation `fluct_s_w` (``s_\\text{w}'``).
"""
struct TracerSamples{S}
  fluct_s_w :: S
end

"""
    EnsembleState(droplets, ice, tracers)

The state of a Langevin rung: the [`PhaseSamples`](@ref) of the `droplets` and of the `ice`, and
the [`TracerSamples`](@ref) `tracers` — or `nothing` for the stationary rung, which carries no
tracers. An absent slot is the type `Nothing`, so the compiler specializes the tracer-free
rung at no runtime cost.
"""
struct EnsembleState{W, I, T}
  droplets :: W
  ice      :: I
  tracers  :: T
end

end # module State
