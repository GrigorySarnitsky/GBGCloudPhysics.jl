"""
    Systems

Declarative, representation-independent description of a cloud scenario — the `CloudSystem` a user
specifies and every model rung realizes — together with the `simulate` verb that realizes it.

A `CloudSystem` is a small **graph**: [`Phase`](@ref) nodes (the continuous carrier [`GasPhase`](@ref); the
dispersed particle [`CondensedPhase`](@ref)s) joined by [`Process`](@ref) edges ([`Condensation`](@ref),
[`Deposition`](@ref)) that exchange water between phases.

- [`CloudSystem`](@ref) — the scenario: a reference state and a phase/process graph.
- [`ReferenceState`](@ref) — the reference thermodynamic state — and the run's element type.
- [`GasPhase`](@ref) — the continuous carrier.
- [`CondensedPhase`](@ref) — a dispersed particle phase.
- [`Condensation`](@ref) — the vapor ↔ liquid edge.
- [`Deposition`](@ref) — the vapor ↔ ice edge.
- [`element_type`](@ref) — the floating-point type a run of the system is carried out in.
- [`simulate`](@ref) — the verb every rung extends.
"""
module Systems

using ..Processes: DiffusionalGrowth

export ReferenceState, Phase, GasPhase, CondensedPhase, element_type,
       Process, Condensation, Deposition, CloudSystem, simulate

"""
    ReferenceState(; p_0, T_0, s_w_0 = 0)

Reference thermodynamic state about which the governing equations are linearized: pressure `p_0`
[Pa], temperature `T_0` [K], and reference supersaturation over water `s_w_0` (default `0`, i.e.
saturation).


The arguments are:
- `p_0` — the reference pressure [Pa].
- `T_0` — the reference temperature [K].
- `s_w_0` — the reference supersaturation over water."""
struct ReferenceState{T}
  p_0   :: T
  T_0   :: T
  s_w_0 :: T
end
function ReferenceState(; p_0, T_0, s_w_0 = 0)
  # The front door validates; nothing below it guesses. Each refusal names the argument, its value
  # and the remedy.
  isfinite(p_0) && p_0 > 0 || throw(ArgumentError("`p_0` must be a positive, finite pressure [Pa], got $p_0"))
  isfinite(T_0) && T_0 > 0 || throw(ArgumentError("`T_0` must be a positive, finite temperature [K], got $T_0"))
  isfinite(s_w_0) || throw(ArgumentError("`s_w_0` must be finite, got $s_w_0"))
  return ReferenceState(promote(p_0, T_0, s_w_0)...)
end


#####################################################
#                   Phases (nodes)                  #
#####################################################

"""
    Phase

Abstract supertype of the phases that make up a [`CloudSystem`](@ref) — the nodes of its phase graph.
There are two kinds, with disjoint state: the single continuous carrier phase ([`GasPhase`](@ref), a
supersaturation field) and the dispersed particle phases ([`CondensedPhase`](@ref)s, size-resolved
ensembles of droplets or ice).
"""
abstract type Phase end

"""
    GasPhase(; s_w = 0, u_vert = 0)

The vapor phase — the continuous carrier whose supersaturation the condensed phases exchange with. It
carries the initial parcel-mean supersaturation over water `s_w` and the updraft velocity `u_vert`
[m/s] that forces the supersaturation equation. The per-phase strength of each condensation/deposition
sink is set by the `sink_scale` of the corresponding [`Condensation`](@ref)/[`Deposition`](@ref)
process, not here.

`s_w` here is the *initial* supersaturation, an initial condition that evolves — distinct from the
[`ReferenceState`](@ref)'s `s_w_0`, the fixed base state the governing equations are linearized about.
"""
struct GasPhase{T} <: Phase
  s_w    :: T
  u_vert :: T
end
function GasPhase(; s_w = 0, u_vert = 0)
  isfinite(s_w) || throw(ArgumentError("`s_w` must be finite, got $s_w"))
  isfinite(u_vert) || throw(ArgumentError("`u_vert` must be a finite velocity [m/s], got $u_vert"))
  return GasPhase(promote(s_w, u_vert)...)
end

"""
    CondensedPhase(; n, r)

A monodisperse population of one condensed phase: number concentration `n` [m⁻³] and initial radius
`r` [m]. The constitutive growth law that governs how this phase exchanges vapor is carried by the
[`Condensation`](@ref)/[`Deposition`](@ref) process targeting it, not by the population.
"""
struct CondensedPhase{T} <: Phase
  n :: T
  r :: T
end
function CondensedPhase(; n, r)
  isfinite(n) && n ≥ 0 || throw(ArgumentError("`n` must be a non-negative, finite concentration [m⁻³], got $n"))
  isfinite(r) && r ≥ 0 || throw(ArgumentError("`r` must be a non-negative, finite radius [m], got $r (a phase that starts at zero starts vanished)"))
  return CondensedPhase(promote(n, r)...)
end


#####################################################
#                 Processes (edges)                 #
#####################################################

"""
    Process

Abstract supertype of the mass-exchange processes — the edges of a [`CloudSystem`](@ref)'s phase
graph. Each process moves water between two phases along the [`DiffusionalGrowth`](@ref) law it
carries; summed over the edges, total water is conserved by construction. The concrete edges are
[`Condensation`](@ref) (vapor ↔ liquid) and [`Deposition`](@ref) (vapor ↔ ice).
"""
abstract type Process end

"""
    Condensation(source => target; law = DiffusionalGrowth(), rate_scale = 1, sink_scale = 1)

The condensation/evaporation process: the edge exchanging water between the vapor phase `source` and a
liquid-droplet [`CondensedPhase`](@ref) `target`, both named by their keys in the [`CloudSystem`](@ref)'s
phases (e.g. `:air => :droplets`). It carries the diffusional growth `law` ([`DiffusionalGrowth`](@ref))
and two dimensionless Damköhler knobs, each default `1`: `rate_scale` multiplies the per-particle
growth rate (the ``A_3`` side) and `sink_scale` multiplies how fast this phase depletes the
supersaturation (the ``A_2`` side). Both `1` reproduces the unscaled model.


The arguments are:
- `source => target` — the phases' keys in the [`CloudSystem`](@ref), vapor to liquid.
- `law` — the [`DiffusionalGrowth`](@ref) law the edge carries.
- `rate_scale`, `sink_scale` — the two Damköhler knobs."""
struct Condensation{L, S} <: Process
  source     :: Symbol
  target     :: Symbol
  law        :: L
  rate_scale :: S
  sink_scale :: S
end
Condensation(edge::Pair{Symbol, Symbol}; law = DiffusionalGrowth(), rate_scale = 1, sink_scale = 1) =
  Condensation(edge.first, edge.second, law, promote(rate_scale, sink_scale)...)

"""
    Deposition(source => target; law = DiffusionalGrowth(), rate_scale = 1, sink_scale = 1)

The deposition/sublimation process: the edge exchanging water between the vapor phase `source` and an
ice [`CondensedPhase`](@ref) `target` (named by their keys in the [`CloudSystem`](@ref), e.g.
`:air => :ice`). Same fields and Damköhler knobs as [`Condensation`](@ref), but for the vapor–ice
exchange.


The arguments are:
- `source => target` — the phases' keys, vapor to ice.
- `law` — the [`DiffusionalGrowth`](@ref) law the edge carries.
- `rate_scale`, `sink_scale` — the two Damköhler knobs."""
struct Deposition{L, S} <: Process
  source     :: Symbol
  target     :: Symbol
  law        :: L
  rate_scale :: S
  sink_scale :: S
end
Deposition(edge::Pair{Symbol, Symbol}; law = DiffusionalGrowth(), rate_scale = 1, sink_scale = 1) =
  Deposition(edge.first, edge.second, law, promote(rate_scale, sink_scale)...)


#####################################################
#                  The cloud system                 #
#####################################################

"""
    CloudSystem(; reference_state, air = GasPhase(), droplets, ice,
                processes = (Condensation(:air => :droplets), Deposition(:air => :ice)))

The physical scenario realized by every model: a `reference_state` ([`ReferenceState`](@ref)) and a
small graph of phases joined by mass-exchange processes. The phases are the continuous carrier `air`
([`GasPhase`](@ref)) and the `droplets` and `ice` [`CondensedPhase`](@ref)s; the `processes` are the
[`Condensation`](@ref) and [`Deposition`](@ref) edges (defaulting to the bare vapor→droplet and
vapor→ice exchanges). The same `CloudSystem` is representation-independent — any model rung can
realize it. A condensed particle that evaporates completely reaches radius zero and stays there;
there is no cutoff radius and no length scale of the numerics in the scenario.


The arguments are:
- `reference_state` — the [`ReferenceState`](@ref); its element type is the run's.
- `air` — the [`GasPhase`](@ref).
- `droplets`, `ice` — the two [`CondensedPhase`](@ref)s.
- `processes` — the tuple of edges, defaulting to bare condensation and deposition."""
struct CloudSystem{T, P, R}
  reference_state :: ReferenceState{T}
  phases          :: P
  processes       :: R
end

function CloudSystem(; reference_state, air = GasPhase(), droplets, ice,
                     processes = (Condensation(:air => :droplets), Deposition(:air => :ice)))
  phases = (air = air, droplets = droplets, ice = ice)
  CloudSystem(reference_state, phases, processes)
end

"""
    element_type(system)

The floating-point element type a run of `system` (a [`CloudSystem`](@ref)) is carried out in —
the reference state's — which every state, condition, cached observable and recorded series then
shares (`Float32` in, `Float32` throughout); the run's clock stays `Float64`. Phases given in another
type are converted to it when the system is compiled.
"""
element_type(::CloudSystem{T}) where {T} = T

# The process whose `target` is the phase keyed `target` in `system.phases` — the edge that grows that
# phase. Each rung's `compile` reads the growth law and Damköhler knobs off it. Runs once per
# simulate (not in the hot loop), so the dynamic lookup is fine; the values land concretely typed in p.
process_onto(system::CloudSystem, target::Symbol) =
  system.processes[findfirst(process -> process.target === target, system.processes)]

"""
    simulate(model, system::CloudSystem; kwargs...)

Realize a [`CloudSystem`](@ref) at the level of description given by `model` (e.g. a
`ParcelModel`) and hand back the run's recording. Each model rung adds its own method — sugar over
the run layer's `Simulation` and `run!` under the rung's recorder; pointing several models at the
same `system` is the package's headline capability.
"""
function simulate end

end # module Systems
