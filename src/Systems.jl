"""
    Systems

The description of a cloud scenario, independent of how it is afterwards simulated: the
`CloudSystem` a user specifies, together with the `simulate` function that runs a model on it.

A `CloudSystem` collects a reference thermodynamic state, the phases that are present — the
continuous, vapor-carrying air ([`GasPhase`](@ref)) and the dispersed particle populations
([`CondensedPhase`](@ref)) — and the processes that move water between them
([`Condensation`](@ref), [`Deposition`](@ref)).

- [`CloudSystem`](@ref) — the scenario: a reference state, the phases, and the processes joining them.
- [`ReferenceThermodynamicState`](@ref) — the reference thermodynamic state, which also fixes a run's floating-point type.
- [`Phase`](@ref) — supertype of the phases.
- [`GasPhase`](@ref) — the air and its supersaturation.
- [`CondensedPhase`](@ref) — a population of droplets or of ice particles.
- [`Process`](@ref) — supertype of the mass-exchange processes.
- [`Condensation`](@ref) — the exchange of water between vapor and liquid.
- [`Deposition`](@ref) — the exchange of water between vapor and ice.
- [`element_type`](@ref) — the floating-point type a run of the system is carried out in.
- [`simulate`](@ref) — run a model on a system.
"""
module Systems

using ..Processes: DiffusionalGrowth

export ReferenceThermodynamicState, Phase, GasPhase, CondensedPhase, element_type,
       Process, Condensation, Deposition, CloudSystem, simulate

"""
    ReferenceThermodynamicState(; p_0, T_0, s_w_0 = 0)

Reference thermodynamic state about which the governing equations are linearized: pressure `p_0`
[Pa], temperature `T_0` [K], and reference supersaturation over water `s_w_0` (default `0`, i.e.
saturation). Its floating-point type is the type the whole run is carried out in.

The arguments are:
- `p_0` — the reference pressure [Pa]; must be positive and finite.
- `T_0` — the reference temperature [K]; must be positive and finite.
- `s_w_0` — the reference supersaturation over water; must be finite.

# Fields
- `p_0`: the reference pressure [Pa].
- `T_0`: the reference temperature [K].
- `s_w_0`: the reference supersaturation over water.

The three are promoted to a common floating-point type, which is then the type of the whole run."""
struct ReferenceThermodynamicState{T}
  p_0   :: T
  T_0   :: T
  s_w_0 :: T
end
function ReferenceThermodynamicState(; p_0, T_0, s_w_0 = 0)
  # The front door validates; nothing below it guesses. Each refusal names the argument, its value
  # and the remedy.
  isfinite(p_0) && p_0 > 0 || throw(ArgumentError("`p_0` must be a positive, finite pressure [Pa], got $p_0"))
  isfinite(T_0) && T_0 > 0 || throw(ArgumentError("`T_0` must be a positive, finite temperature [K], got $T_0"))
  isfinite(s_w_0) || throw(ArgumentError("`s_w_0` must be finite, got $s_w_0"))
  return ReferenceThermodynamicState(promote(p_0, T_0, s_w_0)...)
end


#####################################################
#                   Phases (nodes)                  #
#####################################################

"""
    Phase

Abstract supertype of the phases that make up a [`CloudSystem`](@ref). There are two kinds, with
disjoint state: the single continuous carrier phase ([`GasPhase`](@ref), described by its
supersaturation) and the dispersed particle phases ([`CondensedPhase`](@ref), size-resolved
populations of droplets or of ice).
"""
abstract type Phase end

"""
    GasPhase(; s_w = 0, u_vert = 0)

The vapor phase — the continuous carrier the condensed phases exchange water with. It carries the
initial parcel-mean supersaturation over water `s_w` and the updraft velocity `u_vert` [m/s] that
forces the supersaturation equation. How strongly each condensed phase depletes the supersaturation
is set by the `sink_scale` of the [`Condensation`](@ref)/[`Deposition`](@ref) process concerned, not
here.

`s_w` here is the *initial* supersaturation, an initial condition that evolves — distinct from the
[`ReferenceThermodynamicState`](@ref)'s `s_w_0`, the fixed base state the governing equations are linearized about.

The arguments are:
- `s_w` — the initial parcel-mean supersaturation over water (default `0`, i.e. saturation); must
  be finite.
- `u_vert` — the updraft velocity [m/s] forcing the supersaturation (default `0`, no updraft);
  must be finite.

# Fields
- `s_w`: the initial parcel-mean supersaturation over water.
- `u_vert`: the updraft velocity [m/s].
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
`r` [m]. The growth law by which this phase exchanges water with the vapor is carried by the
[`Condensation`](@ref)/[`Deposition`](@ref) process that feeds it, not by the population itself.

The arguments are:
- `n` — the number concentration [m⁻³]; must be non-negative and finite. No default.
- `r` — the initial radius [m] of every particle of the population; must be non-negative and
  finite. No default; a population given `r = 0` starts out completely evaporated.

# Fields
- `n`: the number concentration [m⁻³].
- `r`: the initial radius [m].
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

Abstract supertype of the mass-exchange processes of a [`CloudSystem`](@ref). Each process moves
water between two phases according to the [`DiffusionalGrowth`](@ref) law it carries; summed over
all the processes, total water is conserved by construction. The concrete processes are
[`Condensation`](@ref), between vapor and liquid, and [`Deposition`](@ref), between vapor and ice.
"""
abstract type Process end

"""
    Condensation(source => target; law = DiffusionalGrowth(),
                 rate_scale = 1, sink_scale = 1)

Condensation and evaporation: the exchange of water between the vapor phase `source` and a
liquid-droplet [`CondensedPhase`](@ref) `target`, both named by their keys in the
[`CloudSystem`](@ref)'s phases (e.g. `:air => :droplets`). The process carries the diffusional
growth `law` ([`DiffusionalGrowth`](@ref)) and two dimensionless factors, each `1` by default, one
for each direction of the exchange: `rate_scale` multiplies the per-particle growth rate, that is
the coefficient ``A_{3,\\text{w}}`` [m²/s] that sets how fast a droplet grows by diffusion
([`A_3_w`](@ref GBGCloudPhysics.Thermodynamics.A_3_w)), and `sink_scale` multiplies the rate at
which the growing droplets deplete the supersaturation, that is the coefficient
``A_{2,\\text{w}}`` of the supersaturation equation
([`A_2_w`](@ref GBGCloudPhysics.Thermodynamics.A_2_w)). Scaling either one changes the Damköhler
number of that side of the exchange; leaving both at `1` reproduces the unscaled model.

The arguments are:
- `source => target` — the two phases' keys in the [`CloudSystem`](@ref), vapor to liquid.
- `law` — the diffusional growth law ([`DiffusionalGrowth`](@ref)) the exchange follows.
- `rate_scale` — dimensionless factor multiplying the growth coefficient ``A_{3,\\text{w}}`` of a
  droplet, and with it the per-particle growth rate.
- `sink_scale` — dimensionless factor multiplying the coefficient ``A_{2,\\text{w}}``, and with it
  the rate at which condensation depletes the supersaturation."""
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
    Deposition(source => target; law = DiffusionalGrowth(),
               rate_scale = 1, sink_scale = 1)

Deposition and sublimation: the exchange of water between the vapor phase `source` and an ice
[`CondensedPhase`](@ref) `target`, both named by their keys in the [`CloudSystem`](@ref)'s phases
(e.g. `:air => :ice`). Same arguments and same two dimensionless factors as
[`Condensation`](@ref), applied to the exchange between vapor and ice: `rate_scale` multiplies the
coefficient ``A_{3,\\text{i}}`` [m²/s] that sets how fast an ice particle grows by diffusion
([`A_3_i`](@ref GBGCloudPhysics.Thermodynamics.A_3_i)), and `sink_scale` the coefficient
``A_{2,\\text{i}}`` with which the growing ice depletes the supersaturation
([`A_2_i`](@ref GBGCloudPhysics.Thermodynamics.A_2_i)).

The arguments are:
- `source => target` — the two phases' keys in the [`CloudSystem`](@ref), vapor to ice.
- `law` — the diffusional growth law ([`DiffusionalGrowth`](@ref)) the exchange follows.
- `rate_scale` — dimensionless factor multiplying the growth coefficient ``A_{3,\\text{i}}`` of an
  ice particle, and with it the per-particle growth rate.
- `sink_scale` — dimensionless factor multiplying the coefficient ``A_{2,\\text{i}}``, and with it
  the rate at which deposition depletes the supersaturation."""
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
    CloudSystem(; reference_thermodynamic_state, air = GasPhase(), droplets, ice,
                processes = (Condensation(:air => :droplets), Deposition(:air => :ice)))

The physical scenario every model simulates: the water phases present — the `air`
([`GasPhase`](@ref)) that carries the vapor, together with the `droplets` and `ice`
[`CondensedPhase`](@ref)s — the `processes` that move water between them ([`Condensation`](@ref)
and [`Deposition`](@ref), by default the uncorrected exchanges from vapor to droplets and from
vapor to ice), and a `reference_thermodynamic_state` ([`ReferenceThermodynamicState`](@ref)) giving
the pressure, temperature and supersaturation at which the thermodynamic coefficients are evaluated. A `CloudSystem` says nothing about how it is solved, so the
same one can be handed to the parcel model and to either Langevin model in turn and their
predictions compared directly. A particle that evaporates completely reaches radius zero and stays
there; no numerical length scale enters the scenario.

The arguments are:
- `reference_thermodynamic_state` — the [`ReferenceThermodynamicState`](@ref); its floating-point type is the run's.
- `air` — the vapor phase, a [`GasPhase`](@ref).
- `droplets`, `ice` — the two [`CondensedPhase`](@ref)s.
- `processes` — the processes joining the phases, by default uncorrected condensation and deposition.

# Fields
- `reference_thermodynamic_state`: the [`ReferenceThermodynamicState`](@ref) the equations are linearized about.
- `phases`: the named tuple `(; air, droplets, ice)` of the phases present.
- `processes`: the tuple of [`Condensation`](@ref) and [`Deposition`](@ref) processes joining them.

# Examples
The ice grows at the droplets' expense, and the parcel model runs the scenario until the droplets
are gone:

```julia
# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water
reference = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

system = CloudSystem(
  reference_thermodynamic_state = reference,      # the base state
  air      = GasPhase(s_w = 0.0),                 # initial value; no updraft
  droplets = CondensedPhase(n = 20e6,  r = 5e-6), # 20 cm⁻³ of 5 μm
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6)) # 0.1 cm⁻³ of 1 μm

parcel_record = simulate(ParcelModel(), system)
parcel_record.t[end]                                     # the glaciation time [s]
parcel_record.r_i[end]                                   # the ice radius there [m]
```
"""
struct CloudSystem{T, P, R}
  reference_thermodynamic_state :: ReferenceThermodynamicState{T}
  phases                        :: P
  processes                     :: R
end

function CloudSystem(; reference_thermodynamic_state, air = GasPhase(), droplets, ice,
                     processes = (Condensation(:air => :droplets), Deposition(:air => :ice)))
  phases = (air = air, droplets = droplets, ice = ice)
  CloudSystem(reference_thermodynamic_state, phases, processes)
end

"""
    element_type(system)

The floating-point type a run of `system` (a [`CloudSystem`](@ref)) is carried out in — that of its
reference state — and which every state, coefficient, observable and recorded series then shares
(`Float32` in, `Float32` throughout); only the run's clock stays `Float64`. Phases given in another
type are converted to it when the run is set up.
"""
element_type(::CloudSystem{T}) where {T} = T

# The process whose `target` is the phase keyed `target` in `system.phases` — the edge that grows that
# phase. Each rung's `compile` reads the growth law and Damköhler knobs off it. Runs once per
# simulate (not in the hot loop), so the dynamic lookup is fine; the values land concretely typed in p.
process_onto(system::CloudSystem, target::Symbol) =
  system.processes[findfirst(process -> process.target === target, system.processes)]

"""
    simulate(model, system::CloudSystem; kwargs...)

Simulate a [`CloudSystem`](@ref) at the level of description given by `model` (for instance a
`ParcelModel`) and return the run's recorded solution. Every model adds its own method; each is a
convenience wrapper around building a `Simulation` for that model and driving it with `run!`,
recording as it goes. Keyword arguments are the model's own — tolerances for the parcel model, a
time step and random stream for the Langevin models.
"""
function simulate end

end # module Systems
