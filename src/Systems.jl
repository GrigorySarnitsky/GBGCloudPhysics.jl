"""
Declarative, representation-independent description of a cloud scenario — the `CloudSystem` a user
specifies and every model rung realizes — together with the `simulate` verb that realizes it.
See `docs/ARCHITECTURE.md` §2 and §7.
"""
module Systems

using ..Processes: DiffusionalGrowth

export ReferenceState, Air, Population, CloudSystem, simulate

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
    Air(; s_w = 0, u_vert = 0, condensation_scale = (;))

The vapor phase — the supersaturation field that the condensed phases exchange with. It carries the
initial parcel-mean supersaturation over water `s_w`, the updraft velocity `u_vert` [m/s] that forces
the supersaturation equation, and `condensation_scale`, a per-phase dimensionless multiplier on the
condensation/deposition sink in that equation, given as `(droplets = …, ice = …)` (each defaults to
`1`; any omitted phase keeps `1`). Raising a `condensation_scale` strengthens how fast that phase
depletes supersaturation — its supersaturation Damköhler number — independently of the per-particle
growth rate (set by the growth law's `rate_scale`, see [`DiffusionalGrowth`](@ref)).

`s_w` here is the *initial* supersaturation, an initial condition that evolves — distinct from the
[`ReferenceState`](@ref)'s `s_w_0`, the fixed base state the governing equations are linearized about.
"""
struct Air{T, C}
  s_w                :: T
  u_vert             :: T
  condensation_scale :: C
end
Air(; s_w = 0, u_vert = 0, condensation_scale = (;)) =
  Air(promote(s_w, u_vert)..., merge((droplets = 1, ice = 1), condensation_scale))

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
    CloudSystem(; reference_state, air = Air(), droplets, ice, r_min = 1e-8)

The physical scenario realized by every model: the `reference_state` ([`ReferenceState`](@ref)), the
`air` ([`Air`](@ref) — the vapor phase, holding the initial supersaturation and the updraft forcing),
the `droplets` and `ice` [`Population`](@ref)s, and the numerical evaporation cutoff `r_min` [m]. The
same `CloudSystem` is representation-independent — any model rung can realize it.
"""
struct CloudSystem{T, A, D, I}
  reference_state :: ReferenceState{T}
  air             :: A
  droplets        :: Population{T, D}
  ice             :: Population{T, I}
  r_min           :: T
end
function CloudSystem(; reference_state, air = Air(), droplets, ice,
                     r_min = oftype(reference_state.p_0, 1e-8))
  CloudSystem(reference_state, air, droplets, ice, r_min)
end

"""
    simulate(model, system::CloudSystem; kwargs...)

Realize a [`CloudSystem`](@ref) at the level of description given by `model` (e.g. a
`ParcelModel`) and return its solution object. Each model rung adds its own method; pointing
several models at the same `system` is the package's headline capability.
"""
function simulate end

end # module Systems
