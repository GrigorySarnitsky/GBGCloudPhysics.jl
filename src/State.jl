"""
The evolving state a rung advances — a bare, inert record with every operation external: the
generator advances it and the observables read it, both as functions of the record. Two
representations, one per family of rungs: [`ParcelState`](@ref), the parcel means, and
[`EnsembleState`](@ref), the SoA particle ensemble of the Langevin rungs, assembled from one
[`PhaseSamples`](@ref) per condensed phase and the optional [`TracerSamples`](@ref). The state holds
only what is integrated; the mean supersaturation is *not* state — it is reconstructed from the
conserved invariant by the `Observables` module. See `docs/ARCHITECTURE.md` §8 and §9.
"""
module State

export ParcelState, PhaseSamples, TracerSamples, EnsembleState

"""
    ParcelState(ln_r_w, ln_r_i)

The parcel-model state: the logarithms ``\\ln r_\\text{w}``, ``\\ln r_\\text{i}`` of the parcel-mean
droplet and ice radii [m]. Radii are evolved in log-space so they can never go negative.
"""
struct ParcelState{T}
  ln_r_w :: T
  ln_r_i :: T
end

"""
    PhaseSamples(ln_r, fluct_s_w)

The sampled particles of one condensed phase, as Structure-of-Arrays: the per-particle log-radii
`ln_r` (``\\ln r``, [m]) and the supersaturation fluctuation `fluct_s_w` (``s_\\text{w}'``) each
particle sees along its trajectory. Both arrays have the population's length.
"""
struct PhaseSamples{L, S}
  ln_r      :: L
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
