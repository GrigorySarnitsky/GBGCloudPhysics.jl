"""
    Systems

The description of a cloud scenario, independent of how it is afterwards simulated: the
`CloudSystem` a user specifies, together with the `simulate` function that runs a model on it.

A `CloudSystem` collects a reference thermodynamic state, the phases that are present — the
continuous, vapor-carrying air ([`GasPhase`](@ref)) and the dispersed particle populations
([`CondensedPhase`](@ref)) — the processes that move water between them
([`Condensation`](@ref), [`Deposition`](@ref)), and, when the air is turbulent, the statistics of
its supersaturation fluctuations ([`SupersaturationFluctuations`](@ref)).

- [`CloudSystem`](@ref) — the scenario: a reference state, the phases, and the processes joining them.
- [`ReferenceThermodynamicState`](@ref) — the reference thermodynamic state.
- [`Phase`](@ref) — supertype of the phases.
- [`GasPhase`](@ref) — the air: its supersaturation, its updraft and its turbulence.
- [`CondensedPhase`](@ref) — a population of droplets or of ice particles.
- [`SupersaturationFluctuations`](@ref) — the turbulent supersaturation fluctuations of the air: their spread and timescales.
- [`ForcedTurbulence`](@ref) — the air's turbulence as a direct numerical simulation states it: sustained by forcing at a given kinetic energy.
- [`PeriodicBox`](@ref) — the extent of the parcel, for a model that resolves space: a periodic box of given side lengths.
- [`Process`](@ref) — supertype of the mass-exchange processes.
- [`Condensation`](@ref) — the exchange of water between vapor and liquid.
- [`Deposition`](@ref) — the exchange of water between vapor and ice.
- [`simulate`](@ref) — run a model on a system.
"""
module Systems

using ..Processes: DiffusionalGrowth

export ReferenceThermodynamicState, Phase, GasPhase, CondensedPhase, initial_radii,
       SupersaturationFluctuations, ForcedTurbulence, PeriodicBox, Process, Condensation, Deposition, CloudSystem, simulate

"""
    ReferenceThermodynamicState(; p_0, T_0, s_w_0 = 0)

Reference thermodynamic state about which the governing equations are linearized: pressure `p_0`
[Pa], temperature `T_0` [K], and reference supersaturation over water `s_w_0` (default `0`, i.e.
saturation).

The arguments are:
- `p_0` — the reference pressure [Pa]; must be positive and finite.
- `T_0` — the reference temperature [K]; must be positive and finite.
- `s_w_0` — the reference supersaturation over water; must be finite.

# Fields
- `p_0`: the reference pressure [Pa].
- `T_0`: the reference temperature [K].
- `s_w_0`: the reference supersaturation over water.

The three are promoted to a common floating-point type; a run converts them to its `precision`."""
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
#                    Turbulence                     #
#####################################################

"""
    SupersaturationFluctuations(; σ_s_w, τ_s_w, τ_ε_s_w = Inf)

The turbulent supersaturation fluctuations of the air, as a cloud chamber or a field campaign
reports them: their standard deviation ``\\sigma_{s_\\text{w}}``, the Lagrangian autocorrelation
time ``\\tau_{s_\\text{w}}`` [s] over which a fluctuation persists along a particle's path, and the
time ``\\tau_{\\varepsilon_{s_\\text{w}}}`` [s] over which turbulence dissipates their variance.
Given to the [`GasPhase`](@ref) as its `turbulence`, they are what a model that follows particles
through turbulent air starts from and evolves with; the parcel model, in which every particle
sees the same air, takes no notice of them.

The arguments are:
- `σ_s_w` — the standard deviation ``\\sigma_{s_\\text{w}}`` of the fluctuations, a dimensionless
  fraction like the supersaturation itself; also the spread of the initial fluctuations a model
  draws. It must be non-negative and finite.
- `τ_s_w` — the autocorrelation time ``\\tau_{s_\\text{w}}`` [s],
  ``\\tau_{s_\\text{w}} = \\sigma_{s_\\text{w}}^{-2} \\int_0^\\infty \\langle s_\\text{w}'(t) s_\\text{w}'(0) \\rangle \\, \\mathrm{d}t``.
  It must be positive and finite.
- `τ_ε_s_w` — the dissipation time ``\\tau_{\\varepsilon_{s_\\text{w}}}`` [s] of the variance
  ``\\langle s_\\text{w}'^2 \\rangle``; it must be positive. The default `Inf` is a forced field,
  whose variance turbulence does not dissipate — the growing particles then deplete it and
  nothing else does. Only a model in which the variance evolves reads it: the stationary Langevin
  model holds the variance fixed at ``\\sigma_{s_\\text{w}}^2`` whatever this is.

# Fields
- `σ_s_w`: the standard deviation of the fluctuations.
- `τ_s_w`: their autocorrelation time [s].
- `τ_ε_s_w`: the dissipation time [s] of their variance.

The three are promoted to a common floating-point type; a run converts them to its `precision`.
"""
struct SupersaturationFluctuations{T}
  σ_s_w   :: T
  τ_s_w   :: T
  τ_ε_s_w :: T
end
function SupersaturationFluctuations(; σ_s_w, τ_s_w, τ_ε_s_w = Inf)
  isfinite(σ_s_w) && σ_s_w ≥ 0 || throw(ArgumentError("`σ_s_w` must be a non-negative, finite standard deviation, got $σ_s_w"))
  isfinite(τ_s_w) && τ_s_w > 0 || throw(ArgumentError("`τ_s_w` must be a positive, finite time [s], got $τ_s_w"))
  τ_ε_s_w > 0 || throw(ArgumentError("`τ_ε_s_w` must be a positive time [s] (`Inf` for a forced field, whose variance turbulence does not dissipate), got $τ_ε_s_w"))
  return SupersaturationFluctuations(promote(σ_s_w, τ_s_w, τ_ε_s_w)...)
end

# The same fluctuations in the run's precision. (A constructor method for this would be
# ambiguous with Base's identity constructor `T(x::T)`.)
in_precision(f::SupersaturationFluctuations, ::Type{T}) where {T} =
  SupersaturationFluctuations{T}(T(f.σ_s_w), T(f.τ_s_w), T(f.τ_ε_s_w))

"""
    ForcedTurbulence(; kinetic_energy, σ_s_w = 0, gain = 1)

The turbulence of the air as a direct numerical simulation states it: a turbulent velocity field
sustained by a forcing at the largest scales of the box, holding the turbulent kinetic energy
``k = \\tfrac{1}{2}\\langle \\lvert \\boldsymbol{u}' \\rvert^2 \\rangle`` [m²/s²] at
`kinetic_energy`, and — when `σ_s_w` is positive — a forcing of the supersaturation field holding
the standard deviation of its fluctuations at ``\\sigma_{s_\\text{w}}``. Both forcings are the
feedback controllers of the resolved flow ([`VarianceController`](@ref GBGCloudPhysics.FieldForcing.VarianceController)),
with the dimensionless `gain` setting how fast each restores its target. Everything else about
the fluctuations — their autocorrelation time, the dissipation of their variance — is an outcome
of the simulation, measured from its record rather than stated.

This is the representation a [`DNS`](@ref GBGCloudPhysics.CloudDNS.DNS) consumes. The Langevin
models consume the other, [`SupersaturationFluctuations`](@ref), and each refuses the other's
with the remedy named; the bridge from one to the other is measurement — a DNS record yields the
fluctuation statistics a Langevin model starts from.

The arguments are:
- `kinetic_energy` — the turbulent kinetic energy ``k`` [m²/s²] the velocity forcing holds; positive and finite.
- `σ_s_w` — the standard deviation of the supersaturation fluctuations held by the scalar forcing;
  non-negative and finite, `0` (the default) for an unforced supersaturation field.
- `gain` — the controllers' dimensionless gain; non-negative and finite.

# Fields
- `kinetic_energy`: ``k`` [m²/s²].
- `σ_s_w`: the held standard deviation of the supersaturation fluctuations, or `0`.
- `gain`: the controllers' gain.
"""
struct ForcedTurbulence{T}
  kinetic_energy :: T
  σ_s_w          :: T
  gain           :: T
end
function ForcedTurbulence(; kinetic_energy, σ_s_w = 0, gain = 1)
  isfinite(kinetic_energy) && kinetic_energy > 0 || throw(ArgumentError("`kinetic_energy` must be a positive, finite energy [m²/s²], got $kinetic_energy"))
  isfinite(σ_s_w) && σ_s_w ≥ 0 || throw(ArgumentError("`σ_s_w` must be a non-negative, finite standard deviation, got $σ_s_w"))
  isfinite(gain) && gain ≥ 0 || throw(ArgumentError("`gain` must be a non-negative, finite number, got $gain"))
  return ForcedTurbulence(promote(float(kinetic_energy), float(σ_s_w), float(gain))...)
end

# The fluctuations a model that follows particles through turbulent air needs, or a refusal that
# names the remedy: a scenario whose air states no turbulence — or states it as a forcing, which
# fixes the fluctuations' statistics only through a simulation — cannot be run by such a model.
function supersaturation_fluctuations(system)
  turbulence = system.phases.air.turbulence
  turbulence === nothing &&
    throw(ArgumentError("this model follows particles through turbulent air, and the air states no turbulence; " *
                        "give the GasPhase `turbulence = SupersaturationFluctuations(σ_s_w = …, τ_s_w = …)`"))
  turbulence isa ForcedTurbulence &&
    throw(ArgumentError("this model needs the statistics of the supersaturation fluctuations, and the air states its turbulence " *
                        "as a forcing; give the GasPhase `turbulence = SupersaturationFluctuations(σ_s_w = …, τ_s_w = …)` — " *
                        "measured from a DNS record with `SupersaturationFluctuations(record)`, or stated"))
  return turbulence
end

# The forcing a DNS realizes the air's turbulence with: a `ForcedTurbulence`, or `nothing` for
# still air; the fluctuation statistics of a Langevin model are refused, since a DNS cannot impose
# an autocorrelation time.
function forced_turbulence(system)
  turbulence = system.phases.air.turbulence
  turbulence isa SupersaturationFluctuations &&
    throw(ArgumentError("a DNS realizes the air's turbulence through a forcing, and the air states it as the statistics " *
                        "of the supersaturation fluctuations, which a DNS cannot impose; give the GasPhase " *
                        "`turbulence = ForcedTurbulence(kinetic_energy = …, σ_s_w = …)`, or `nothing` for still air"))
  return turbulence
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
    GasPhase(; s_w = 0, u_vert = 0, turbulence = nothing)

The air — the continuous carrier the condensed phases exchange water with. It carries the initial
parcel-mean supersaturation over water `s_w`, the updraft velocity `u_vert` [m/s] that forces the
supersaturation equation, and, when the air is turbulent, the statistics of its supersaturation
fluctuations ([`SupersaturationFluctuations`](@ref)): the spread about the mean `s_w` and the
timescales over which a fluctuation persists and its variance is dissipated. How strongly each
condensed phase depletes the supersaturation is set by the `sink_scale` of the
[`Condensation`](@ref)/[`Deposition`](@ref) process concerned, not here.

`s_w` here is the *initial* supersaturation, an initial condition that evolves — distinct from the
[`ReferenceThermodynamicState`](@ref)'s `s_w_0`, the fixed base state the governing equations are linearized about.

The arguments are:
- `s_w` — the initial parcel-mean supersaturation over water (default `0`, i.e. saturation); must
  be finite.
- `u_vert` — the updraft velocity [m/s] forcing the supersaturation (default `0`, no updraft);
  must be finite.
- `turbulence` — the air's turbulence: the [`SupersaturationFluctuations`](@ref) a Langevin
  model consumes, the [`ForcedTurbulence`](@ref) a direct numerical simulation realizes, or
  `nothing` (the default) for quiescent air, which the parcel model and a DNS of still air simulate.

# Fields
- `s_w`: the initial parcel-mean supersaturation over water.
- `u_vert`: the updraft velocity [m/s].
- `turbulence`: the [`SupersaturationFluctuations`](@ref), or `nothing`.
"""
struct GasPhase{T, U} <: Phase
  s_w        :: T
  u_vert     :: T
  turbulence :: U
end
function GasPhase(; s_w = 0, u_vert = 0, turbulence = nothing)
  isfinite(s_w) || throw(ArgumentError("`s_w` must be finite, got $s_w"))
  isfinite(u_vert) || throw(ArgumentError("`u_vert` must be a finite velocity [m/s], got $u_vert"))
  turbulence isa Union{Nothing, SupersaturationFluctuations, ForcedTurbulence} ||
    throw(ArgumentError("`turbulence` must be a `SupersaturationFluctuations`, a `ForcedTurbulence` or `nothing`, got $(typeof(turbulence))"))
  return GasPhase(promote(s_w, u_vert)..., turbulence)
end

"""
    CondensedPhase(; n, r)

A population of one condensed phase: its number concentration `n` [m⁻³] and its initial radii `r`
[m], given either as one radius every particle has — a monodisperse population — or as the radii
themselves, one per particle, from a measured spectrum or an earlier run. Each model reads the
population in its own terms: the parcel model as one radius, the Langevin models as one particle per
radius (see [`initial_state`](@ref GBGCloudPhysics.SimulationRun.initial_state)). The growth law by
which this phase exchanges water with the vapor is carried by the
[`Condensation`](@ref)/[`Deposition`](@ref) process that feeds it, not by the population itself.

The arguments are:
- `n` — the number concentration [m⁻³]; must be non-negative and finite. No default.
- `r` — either a single initial radius [m] for every particle, or a vector of radii, one per
  particle; every radius must be non-negative and finite, and a vector must not be empty. No
  default; a radius of `0` starts that particle out completely evaporated.

# Fields
- `n`: the number concentration [m⁻³].
- `r`: the initial radius [m], or the vector of initial radii.
"""
struct CondensedPhase{T, R} <: Phase
  n :: T
  r :: R          # one radius every particle has, or a vector of radii, one per particle
end
function CondensedPhase(; n, r)
  isfinite(n) && n ≥ 0 || throw(ArgumentError("`n` must be a non-negative, finite concentration [m⁻³], got $n"))
  if r isa AbstractVector
    isempty(r) && throw(ArgumentError("`r` given as the radii themselves must hold at least one"))
    all(x -> isfinite(x) && x ≥ 0, r) || throw(ArgumentError("`r` must hold non-negative, finite radii [m]"))
    T = promote_type(typeof(n), eltype(r))
    return CondensedPhase{T, Vector{T}}(T(n), Vector{T}(r))
  end
  isfinite(r) && r ≥ 0 || throw(ArgumentError("`r` must be a non-negative, finite radius [m], got $r (a phase that starts at zero starts vanished)"))
  n, r = promote(n, r)
  return CondensedPhase{typeof(n), typeof(n)}(n, r)
end

"""
    initial_radii(phase, T; count = nothing)

The radii a model that follows individual particles starts from, in the run's precision `T`: the
radii the [`CondensedPhase`](@ref) `phase` gives one per particle, as they are — or, when it gives
one radius for every particle, `count` copies of it. The two are the same population stated at
different levels of detail, so a count given alongside the radii themselves must agree with their
number.

The arguments are:
- `phase` — the population.
- `T` — the run's precision, a floating-point type.
- `count` — how many particles to sample when the phase gives a single radius; must be omitted or
  equal to their number when it gives the radii.
"""
function initial_radii(phase::CondensedPhase, ::Type{T}; count = nothing) where {T}
  r = phase.r
  if r isa AbstractVector
    count === nothing || count == length(r) ||
      throw(ArgumentError("the phase gives $(length(r)) radii but the model asks to sample $count particles; give one or the other"))
    return Vector{T}(r)
  end
  count === nothing &&
    throw(ArgumentError("the phase gives one radius for every particle, so the run must say how many to sample (`N_w`, `N_i`)"))
  return fill(T(r), count)
end


#####################################################
#                   The box                          #
#####################################################

"""
    PeriodicBox(L)
    PeriodicBox(L_1, L_2, L_3)

The extent of the cloud parcel a model that resolves space simulates: a periodic box with side
lengths `L_1`, `L_2`, `L_3` [m] — a cube of side `L` in the one-argument form. It is a property
of the cloud, not of a grid: two runs in boxes of different size are two different clouds, with a
different largest eddy and a different volume for the number concentrations to fill, whereas two
grids on one box are the same cloud at two resolutions. The models without space — the parcel and
the Langevin models — take no notice of it.

The arguments are the side lengths [m], each positive and finite.

# Fields
- `sides`: the triple of side lengths [m].
"""
struct PeriodicBox{T}
  sides :: NTuple{3, T}
end
function PeriodicBox(L_1::Real, L_2::Real, L_3::Real)
  all(L -> isfinite(L) && L > 0, (L_1, L_2, L_3)) ||
    throw(ArgumentError("the sides of a `PeriodicBox` must be positive, finite lengths [m], got $((L_1, L_2, L_3))"))
  return PeriodicBox(promote(L_1, L_2, L_3))
end
PeriodicBox(L::Real) = PeriodicBox(L, L, L)

# The box a model that resolves space needs, or a refusal that names the remedy.
function periodic_box(system)
  system.box === nothing &&
    throw(ArgumentError("this model resolves the cloud in space, and the system states no extent; " *
                        "give the CloudSystem `box = PeriodicBox(L)` (a cube of side L [m]) or `PeriodicBox(L_1, L_2, L_3)`"))
  return system.box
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
                box = nothing,
                processes = (Condensation(:air => :droplets), Deposition(:air => :ice)))

The physical scenario every model simulates: the water phases present — the `air`
([`GasPhase`](@ref)) that carries the vapor, with its updraft and, if it is turbulent, the
statistics of its supersaturation fluctuations, together with the `droplets` and `ice`
[`CondensedPhase`](@ref)s — the `processes` that move water between them ([`Condensation`](@ref)
and [`Deposition`](@ref), by default the uncorrected exchanges from vapor to droplets and from
vapor to ice), the `box` — the parcel's extent, a [`PeriodicBox`](@ref), which only a model that
resolves space reads — and a `reference_thermodynamic_state`
([`ReferenceThermodynamicState`](@ref)) giving the pressure, temperature and supersaturation at
which the thermodynamic coefficients are evaluated. A `CloudSystem` is the cloud at the start and
the laws it evolves under, in terms no model owns: it says nothing about how it is solved, so the
same one can be handed to the parcel model and to either Langevin model in turn and their
predictions compared directly, each model building its own starting state from it
([`initial_state`](@ref GBGCloudPhysics.SimulationRun.initial_state)) and taking from it what its
level of description can use — the parcel model, being well mixed, ignores the turbulence. A
particle that evaporates completely reaches radius zero and stays there; no numerical length scale
enters the scenario.

The arguments are:
- `reference_thermodynamic_state` — the [`ReferenceThermodynamicState`](@ref).
- `air` — the vapor phase, a [`GasPhase`](@ref), turbulent or not.
- `droplets`, `ice` — the two [`CondensedPhase`](@ref)s.
- `box` — the [`PeriodicBox`](@ref) the parcel occupies, or `nothing` (the default) when no
  model resolving space will be run on it.
- `processes` — the processes joining the phases, by default uncorrected condensation and deposition.

# Fields
- `reference_thermodynamic_state`: the [`ReferenceThermodynamicState`](@ref) the equations are linearized about.
- `phases`: the named tuple `(; air, droplets, ice)` of the phases present.
- `processes`: the tuple of [`Condensation`](@ref) and [`Deposition`](@ref) processes joining them.
- `box`: the [`PeriodicBox`](@ref), or `nothing`.

# Examples
The ice grows at the droplets' expense, and the parcel model runs the scenario until the droplets
are gone:

```julia
# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water, in turbulent air
reference    = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
fluctuations = SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0)

system = CloudSystem(
  reference_thermodynamic_state = reference,      # the base state
  air      = GasPhase(s_w = 0.0,                  # initial value; no updraft
                      turbulence = fluctuations), # 2 % fluctuations, 60 s
  droplets = CondensedPhase(n = 20e6,  r = 5e-6), # 20 cm⁻³ of 5 μm
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6)) # 0.1 cm⁻³ of 1 μm

parcel_record = simulate(ParcelModel(), system)
parcel_record.t[end]                                     # the glaciation time [s]
parcel_record.r_i[end]                                   # the ice radius there [m]
```
"""
struct CloudSystem{T, P, R, B}
  reference_thermodynamic_state :: ReferenceThermodynamicState{T}
  phases                        :: P
  processes                     :: R
  box                           :: B
end

function CloudSystem(; reference_thermodynamic_state, air = GasPhase(), droplets, ice, box = nothing,
                     processes = (Condensation(:air => :droplets), Deposition(:air => :ice)))
  box isa Union{Nothing, PeriodicBox} ||
    throw(ArgumentError("`box` must be a `PeriodicBox` or `nothing`, got $(typeof(box))"))
  phases = (air = air, droplets = droplets, ice = ice)
  CloudSystem(reference_thermodynamic_state, phases, processes, box)
end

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
recording as it goes. Keyword arguments are the run's — tolerances for the parcel model; a time
step, the numbers of sampled particles and the random stream for the Langevin models.
"""
function simulate end

end # module Systems
