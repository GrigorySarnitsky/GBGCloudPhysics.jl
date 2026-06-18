"""
Declarative, representation-independent description of a cloud scenario — the `CloudSystem` a user
specifies and every model rung realizes — together with the `simulate` verb that realizes it.
See `docs/ARCHITECTURE.md` §2 and §7.
"""
module Systems

using ..Processes: DiffusionalGrowth

export ReferenceState, Population, CloudSystem, simulate

"""
    ReferenceState(; p_0, T_0, s_w_0 = 0)

Reference thermodynamic state about which the governing equations are linearized: pressure `p_0`
[Pa], temperature `T_0` [K], and reference supersaturation over water `s_w_0` (default `0`, i.e.
saturation).
"""
struct ReferenceState{T}
  p_0   :: T
  T_0   :: T
  s_w_0 :: T
end
ReferenceState(; p_0, T_0, s_w_0 = 0) = ReferenceState(promote(p_0, T_0, s_w_0)...)

"""
    Population(; n, r, growth = DiffusionalGrowth())

A monodisperse population of one condensed phase: number concentration `n` [m⁻³], initial radius
`r` [m], and the constitutive `growth` law ([`DiffusionalGrowth`](@ref)).
"""
struct Population{T, L}
  n      :: T
  r      :: T
  growth :: L
end
Population(; n, r, growth = DiffusionalGrowth()) = Population(promote(n, r)..., growth)

"""
    CloudSystem(; reference_state, droplets, ice, u_vert = 0, s_w = 0, r_min = 1e-8)

The physical scenario realized by every model: the `reference_state` ([`ReferenceState`](@ref)),
the `droplets` and `ice` [`Population`](@ref)s, the parcel updraft velocity `u_vert` [m/s], the
initial parcel-mean supersaturation `s_w`, and the numerical evaporation cutoff `r_min` [m]. The
same `CloudSystem` is representation-independent — any model rung can realize it.

`s_w` is the *initial* parcel-mean supersaturation — an initial condition that evolves — distinct
from the `reference_state`'s `s_w_0`, the fixed base state about which the governing equations are
linearized.
"""
struct CloudSystem{T, D, I}
  reference_state :: ReferenceState{T}
  droplets        :: Population{T, D}
  ice             :: Population{T, I}
  u_vert          :: T
  s_w             :: T
  r_min           :: T
end
function CloudSystem(; reference_state, droplets, ice,
                     u_vert = zero(reference_state.p_0),
                     s_w    = zero(reference_state.p_0),
                     r_min  = oftype(reference_state.p_0, 1e-8))
  CloudSystem(reference_state, droplets, ice, u_vert, s_w, r_min)
end

"""
    simulate(model, system::CloudSystem; kwargs...)

Realize a [`CloudSystem`](@ref) at the level of description given by `model` (e.g. a
`ParcelModel`) and return its solution object. Each model rung adds its own method; pointing
several models at the same `system` is the package's headline capability.
"""
function simulate end

end # module Systems
