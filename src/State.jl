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

A direct numerical simulation advances resolved fields and the particles carried through them:
- [`DNSState`](@ref) — the fields and the particles together.
- [`ResolvedFields`](@ref) — the velocity and the supersaturation in spectral representation, and
  any forcing's evolving state; the physical fields are recovered from it, never held in it.
- [`random_solenoidal_velocity_spectral!`](@ref), [`random_scalar_spectral!`](@ref) — the random
  initial conditions (a divergence-free velocity, a mean-zero scalar) that seed it.
- [`CloudParticles`](@ref) — the droplets, ice particles and empty tracers: one set of positions, and
  a radius per particle.
- [`Tracers`](@ref) — the positions (a `PointSet`), a selectable interpolation scheme, and opt-in
  unwrapped positions read by [`unwrapped_positions`](@ref).
- [`interpolate_at_particles!`](@ref) — read a field at the particle positions;
  [`new_vector_point_values`](@ref) and [`new_scalar_point_values`](@ref) allocate the arrays it fills.
- [`ParticleTrail`](@ref) — the last few samples of one quantity at the particles, each with its
  time; [`time_derivative!`](@ref) and [`time_derivative`](@ref) differentiate it in time along the
  trajectories. The run keeps one for the velocity, read through
  [`velocity_at_particles_trail`](@ref GBGCloudPhysics.Cache.velocity_at_particles_trail).
- [`ParticleTraversal`](@ref) — the memory-locality order the gathers visit the particles in, which
  changes no value; [`rebuild_traversal!`](@ref) refreshes it from the current positions.
"""
module State

using GBGPeriodicFields
using Random
using Random: AbstractRNG, default_rng
using Statistics: mean

using ..Systems: CloudSystem, periodic_box, initial_radii
using ..SimulationDomain: Domain, max_retained_wavenumber, new_vector_field_spectral, new_vector_field_physical,
                          new_scalar_field_spectral, new_scalar_field_physical, _real_type
import ..Observables: mean_s_w, mean_cubed_radius
using ..Observables: mean_s_w_from_cubed_radii,
                     kinetic_energy as measure_kinetic_energy, scalar_variance as measure_scalar_variance

export ParcelState, PhaseSamples, TracerSamples, StochasticModelState,
       ResolvedFields, random_solenoidal_velocity_spectral!, random_scalar_spectral!,
       Tracers, ParticleTraversal, rebuild_traversal!, interpolate_at_particles!,
       unwrapped_positions, new_vector_point_values, new_scalar_point_values,
       ParticleTrail, time_derivative!, time_derivative,
       CloudParticles, DNSState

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

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# State — the DNS realization of the Mori–Zwanzig State role: `ResolvedFields` (the evolving spectral
# velocity and scalar — the single source of truth; the physical fields are recovered from it, never
# held in the state) and the random initial conditions that seed a run. The physical representations
# are recovered where they are consumed — through the source-preserving four-argument form of PF's `to_physical!`
# (the state is never consumed; PF decision 64) and, for the vorticity, `Observables.vorticity_physical!`
# — and land in `Cache` (`ObservablesCache`); the per-step scratch lives with the scheme
# (`IntegratorBuffers` in `Propagator`). Everything is sized to a `Domain` from `SimulationDomain`.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# The seed spectrum's peak wavenumber κ_p from its shell. The seed is stated in units of the box's
# fundamental 2π/L, as the forcing bands are, so it has one shape on every box: an absolute κ_p
# was shell κ_p only on L = 2π, and on a 2 cm box the envelope underflowed on every mode.
_peak_wavenumber(domain, peak_shell) = peak_shell * (2π / domain.grid.domain_size[1])


# A peak at or beyond the retained band's limit puts most of the pre-rescale seed into shells the
# dealias mask holds empty — the energy rescale then inflates what little survives, and the run
# starts from a field nothing like the envelope's shape. The forcing-band warning's sibling
# (owner-ruled 2026-08-24).
function _warn_peak_beyond_cutoff(domain, peak_shell)
  cutoff_shell = max_retained_wavenumber(domain) / (2π / domain.grid.domain_size[1])
  peak_shell >= cutoff_shell &&
    @warn "the seed's spectrum peak, at shell $peak_shell, sits at or beyond the dealias cutoff " *
          "at shell $cutoff_shell: most of the drawn field lies in masked shells, and the energy " *
          "rescale will amplify the retained residue. Lower `peak_shell` well below the cutoff."
  return nothing
end


# The amplitude envelope exp(−|κ|²/2κ_p²), a radial symbol of |κ|² built as a lazy kernel (no field
# of coefficients). Its square times the shell's mode count, κ² exp(−κ²/κ_p²), peaks at κ_p. The
# closure captures converted VALUES only — a captured `Type` is not a bitstype and a GPU launch
# rejects it (PF's radial-kernel contract). The envelope vanishes at κ = 0, which IS the mean
# removal: the κ = 0 coefficient of a field is its spatial mean, so killing that mode leaves a
# mean-zero field with no physical-space pass. Without the guard the Gaussian is exp(0) = 1 there
# and the velocity seed carries a uniform mean flow — measured at 13.5% of the seeded energy —
# which is not homogeneous isotropic turbulence, inflates u' and the CFL speed, and sweeps every
# tracer.
function _seed_envelope(domain, peak_shell, ::Type{T}) where {T}
  zero_value = zero(T)
  rate = one(T) / (2 * T(_peak_wavenumber(domain, peak_shell))^2)
  return radial_kernel(k2 -> ifelse(k2 > zero_value, exp(-rate * k2), zero_value), domain.multipliers)
end


"""
    ResolvedFields(domain; scalar = false)
    ResolvedFields(velocity_spectral, scalar_spectral,
                   velocity_forcing_state = nothing, scalar_forcing_state = nothing)

This is the record of what a run advances: the evolving fields in spectral representation (the
single source of truth) and the evolving state of any forcing that carries one. The velocity, vorticity, and
scalar in physical representation are recoveries of the fields, not part of the record — since it
holds no derived copies, nothing in it can fall out of date. The
[`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) that closes each step recovers the
physical representations into the
[`ObservablesCache`](@ref GBGCloudPhysics.Cache.ObservablesCache).

The positional form wraps existing fields without copying them, which is how a state is handed to
[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) to adopt.

# Arguments
- `domain` — the [`Domain`](@ref) to build the fields on, in the first form.
- `scalar = false` — `true` to carry a passive scalar.
- `velocity_spectral`, `scalar_spectral` — existing fields in spectral representation, in the second
  form, wrapped as they are; `scalar_spectral` is `nothing` for a run without a scalar.
- `velocity_forcing_state`, `scalar_forcing_state` — the forcing states, in the second form. The first form, and the second without them,
  leave them empty; a `Simulation` fills them from its forcings, starting any forcing state the record does not already carry.

# Fields
- `velocity_spectral` — the velocity in spectral representation, ``\\hat{\\boldsymbol{u}}``.
- `scalar_spectral` — the scalar in spectral representation, ``\\hat\\varphi``, or `nothing` when the
  run carries no passive scalar.
- `velocity_forcing_state`, `scalar_forcing_state` — each forcing's evolving state. A forcing's
  [`initial_forcing_state`](@ref GBGCloudPhysics.Forcing.initial_forcing_state) creates
  it and its [`prepare_forcing!`](@ref GBGCloudPhysics.Forcing.prepare_forcing!) advances it
  once per step; it is `nothing` for a forcing without one, which is every forcing but
  [`StochasticOU`](@ref GBGCloudPhysics.Forcing.StochasticOU), whose state is a
  [`StochasticOUState`](@ref GBGCloudPhysics.Forcing.StochasticOUState). A stochastic forcing's
  process lives here rather than in the forcing, so this record is the whole evolving state of the
  run: saving it saves everything that advances.
"""
struct ResolvedFields{UH, PH, VF, SF}
  velocity_spectral::UH          # û (spectral) — the resolved velocity, the single source of truth
  scalar_spectral::PH            # φ̂ (spectral), or nothing when the run carries no scalar
  velocity_forcing_state::VF     # the velocity forcing's evolving state (decision 23(c)), or nothing
  scalar_forcing_state::SF       # the scalar forcing's evolving state, or nothing
end

# The seeders' default peak shell, which `Simulation` forwards as its own default, so the two cannot
# drift apart. Shell 2 starts the seed near the stationary state of a band forced at shells 1–2: it
# holds about 0.7 of its energy there (stationary: 0.53–0.77) and its L₁₁ is about 0.22 L (a model
# stationary spectrum gives 0.16–0.23 L); a peak at shell √2 holds 0.94, with L₁₁ ≈ 0.29 L.
const DEFAULT_PEAK_SHELL = 2.0

ResolvedFields(velocity_spectral, scalar_spectral, velocity_forcing_state = nothing) =
  ResolvedFields(velocity_spectral, scalar_spectral, velocity_forcing_state, nothing)

ResolvedFields(domain::Domain; scalar::Bool = false) =
  ResolvedFields(new_vector_field_spectral(domain), scalar ? new_scalar_field_spectral(domain) : nothing)

# Display (the convention is stated once, at `SimulationDomain`'s display section). The two
# representations-of-record, each through the field library's own `show` — grid, element type,
# storage — which is exactly what a run checks a state against; the scalar's absence is said aloud,
# and a forcing state appears only when one is carried.
function Base.show(io::IO, state::ResolvedFields)
  print(io, "ResolvedFields(û ", state.velocity_spectral)
  isnothing(state.scalar_spectral) ? print(io, ", no scalar") : print(io, ", φ̂ ", state.scalar_spectral)
  isnothing(state.velocity_forcing_state) || print(io, ", velocity forcing state ", state.velocity_forcing_state)
  isnothing(state.scalar_forcing_state) || print(io, ", scalar forcing state ", state.scalar_forcing_state)
  print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", state::ResolvedFields)
  print(io, "ResolvedFields")
  print(io, "\n  velocity_spectral  û  ", state.velocity_spectral)
  print(io, "\n  scalar_spectral    φ̂  ", something(state.scalar_spectral, "nothing (no scalar)"))
  print(io, "\n  velocity_forcing_state  ", something(state.velocity_forcing_state, "nothing"))
  print(io, "\n  scalar_forcing_state    ", something(state.scalar_forcing_state, "nothing"))
end


# Standard normal noise drawn on the HOST, so a seed gives the same field on every backend (decision
# 107, which extends the forcing's rule of decision 90 to every draw). On the CPU the drawn
# array IS the noise field's storage; on a device it is moved into a device field. Wrapping the drawn
# array saves a field-sized copy on the CPU (2026-10-01), and no raw storage is handed out.
function _host_noise(rng, T, domain, ::Val{R}) where {R}
  host = randn(rng, T, field_physical_shape(domain.grid, Val(R))...)
  drawn = R == 0 ? ScalarFieldPhysical(host, domain.grid; layout = domain.layout) :
                   VectorFieldPhysical(host, domain.grid; layout = domain.layout)
  domain.array_family === Array && return drawn
  noise = R == 0 ? new_scalar_field_physical(domain) : new_vector_field_physical(domain)
  adapt!(noise, drawn)
  return noise
end


"""
    random_solenoidal_velocity_spectral!(û, domain, kinetic_energy;
                                         peak_shell = 2.0, rng = default_rng())

Fill `û` (a velocity field in spectral representation) with a random, divergence-free velocity
``\\boldsymbol{u}`` concentrated at large scales, dealiased and rescaled so the kinetic energy
``\\tfrac{1}{2}\\langle\\lvert\\boldsymbol{u}\\rvert^{2}\\rangle`` equals
`kinetic_energy`. The Leray–Helmholtz projection ``\\mathbb{P}`` enforces
``\\nabla\\cdot\\boldsymbol{u} = 0``. Returns `û`.

# Arguments
- `û` — the velocity field in spectral representation to fill.
- `domain` — the [`Domain`](@ref) the field is generated on.
- `kinetic_energy` — the kinetic energy the seeded field is rescaled to.
- `peak_shell = 2.0` — the wavenumber ``\\kappa_{\\mathrm{p}}`` at which the seed's spectrum peaks,
  in units of the fundamental wavenumber ``2\\pi/L``: ``\\kappa_{\\mathrm{p}}`` is `peak_shell` times ``2\\pi/L``.
- `rng = default_rng()` — the random stream.

The velocity is concentrated at large scales by a Gaussian envelope
``\\exp\\bigl(-\\lvert\\boldsymbol{\\kappa}\\rvert^{2}/(2\\kappa_{\\mathrm{p}}^{2})\\bigr)`` on the mode
amplitudes, zeroed at ``\\boldsymbol{\\kappa} = \\boldsymbol{0}`` so the mean mode stays empty. The
shell-summed energy spectrum is then ``\\propto \\kappa^{2}\\exp\\bigl(-\\kappa^{2}/\\kappa_{\\mathrm{p}}^{2}\\bigr)``,
the ``\\kappa^{2}`` being the shell's mode count, and peaks at ``\\kappa_{\\mathrm{p}}``. Keep
``\\kappa_{\\mathrm{p}}`` well below the dealias cutoff: a peak near or above it puts most of the pre-rescale
seed into shells the dealiasing truncation zeroes, and the seeder warns when it reaches the cutoff.

The seed is a starting point for the warm-up, not an initial condition the package vouches for:
the field a run begins measuring is the one its warm-up has brought to stationarity.
"""
function random_solenoidal_velocity_spectral!(û, domain::Domain, kinetic_energy::Real;
                                     peak_shell::Real = DEFAULT_PEAK_SHELL,
                                     rng = Random.default_rng())
  T = _real_type(domain)
  _warn_peak_beyond_cutoff(domain, peak_shell)
  noise = _host_noise(rng, T, domain, Val(1))
  to_spectral!(û, noise, domain.transform_plans)

  envelope = _seed_envelope(domain, peak_shell, T)
  # The truncation rides in the envelope rather than as a second sweep of the field: both are
  # per-mode scalar multipliers, and a scalar commutes through the (per-mode) Leray projection, so
  # composing them (radial∘radial collapses to one symbol) costs one field pass in total.
  convolve!(û, û, convolve(envelope, domain.dealias))
  helmholtz_projection!(û, û, domain.multipliers)

  # The canonical reduction, not a second spelling of it: the copy that stood here had already
  # drifted from the original, promoting a Float32 seed's energy through a Float64 literal.
  current_energy = measure_kinetic_energy(û)
  # Every seeded mode annihilated (an envelope and a dealiasing band with no overlap) leaves nothing
  # to rescale, and returning a zero field silently would hand back a state whose energy is not the
  # one asked for — which the run layer then reports as though it were.
  current_energy > 0 ||
    throw(ArgumentError("the seeded velocity has no energy to rescale: every mode was annihilated " *
                        "by the envelope and the dealiasing band together, so the requested " *
                        "`kinetic_energy` cannot be realized. Keep `peak_shell` above a few " *
                        "tenths of shell 1 and below the dealiasing cutoff, or raise the resolution."))
  multiply!(û, sqrt(T(kinetic_energy) / current_energy), û)
  return û
end


"""
    random_scalar_spectral!(φ̂, domain, scalar_variance; peak_shell = 2.0,
                            rng = default_rng())

Fill `φ̂` (the scalar ``\\varphi`` in spectral representation) with a random, mean-zero scalar
concentrated at large scales, dealiased and rescaled so the variance ``\\langle\\varphi^{2}\\rangle``
equals `scalar_variance`. The mean vanishes by construction: the envelope is zeroed at
``\\boldsymbol{\\kappa}=\\boldsymbol{0}``, and that mode's coefficient *is* the spatial mean
``\\langle\\varphi\\rangle``. Returns `φ̂`.

# Arguments
- `φ̂` — the scalar field in spectral representation to fill.
- `domain` — the [`Domain`](@ref) the field is generated on.
- `scalar_variance` — the variance the seeded field is rescaled to.
- `peak_shell = 2.0` — the wavenumber ``\\kappa_{\\mathrm{p}}`` at which the seed's spectrum peaks,
  in units of the fundamental wavenumber ``2\\pi/L``: ``\\kappa_{\\mathrm{p}}`` is `peak_shell` times ``2\\pi/L``.
- `rng = default_rng()` — the random stream.

The scalar is concentrated at large scales by a Gaussian envelope
``\\exp\\bigl(-\\lvert\\boldsymbol{\\kappa}\\rvert^{2}/(2\\kappa_{\\mathrm{p}}^{2})\\bigr)`` on the mode
amplitudes, zeroed at the origin as above. Its shell-summed variance spectrum
``\\propto \\kappa^{2}\\exp\\bigl(-\\kappa^{2}/\\kappa_{\\mathrm{p}}^{2}\\bigr)`` then peaks at ``\\kappa_{\\mathrm{p}}``.
Keep ``\\kappa_{\\mathrm{p}}`` well below the dealias cutoff: a peak near or above it puts most of the
pre-rescale seed into shells the dealiasing truncation zeroes, and the seeder warns when it reaches
the cutoff.

The seed is a starting point for the warm-up, not an initial condition the package vouches for.
"""
function random_scalar_spectral!(φ̂, domain::Domain, scalar_variance::Real;
                        peak_shell::Real = DEFAULT_PEAK_SHELL,
                        rng = Random.default_rng())
  T = _real_type(domain)
  _warn_peak_beyond_cutoff(domain, peak_shell)
  noise = _host_noise(rng, T, domain, Val(0))
  to_spectral!(φ̂, noise, domain.transform_plans)

  envelope = _seed_envelope(domain, peak_shell, T)                 # zero at κ = 0: ⟨φ⟩ = 0
  convolve!(φ̂, φ̂, convolve(envelope, domain.dealias))   # truncation folded in, as for the velocity

  current_variance = measure_scalar_variance(φ̂)          # ⟨φ²⟩ for a mean-zero field
  current_variance > 0 ||
    throw(ArgumentError("the seeded scalar has no variance to rescale: every mode was annihilated " *
                        "by the envelope and the dealiasing band together, so the requested " *
                        "`scalar_variance` cannot be realized. Keep `peak_shell` above a few " *
                        "tenths of shell 1 and below the dealiasing cutoff, or raise the resolution."))
  multiply!(φ̂, sqrt(T(scalar_variance) / current_variance), φ̂)
  return φ̂
end



# ————————————————————————————————————————————————————————————————————————————————————————————————


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Particles — the Lagrangian particles a run carries, as state and as a place to measure. Tracers are
# positions in the periodic box; any physical field can be sampled at them through the package's
# grid→point interpolation (a selectable `GBGPeriodicFields` spline scheme; `LalescuSpline(6)` by default in a run,
# `CatmullRom` the narrower one), and a `ParticleTrail` keeps the last few
# samples of one quantity with their times, so that its time derivative along the trajectories can
# be taken. Accumulating statistics over the samples is the caller's analysis, not this package's.
#
# What advances the positions in time is not here: the schemes and the step live in
# `ParticlePropagator`, which loads after the observables cache it reads. This module loads before
# the cache, because the cache holds a trail of the velocity at the particles.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    Tracers(domain; number_of_particles, interpolation_scheme, unwrapped = false,
            rng = default_rng())
    Tracers(domain; positions, interpolation_scheme, unwrapped = false)

Build a set of Lagrangian tracers on `domain`'s backend and element type.

Give exactly one of the two. The `number_of_particles` form seeds that many tracers uniformly
at random in the periodic box. The `positions` form supplies the tracer positions as a [`GBGPeriodicFields`](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/)
`PointSet`, copied to `domain`'s
backend and element type. Supplying both, or neither, raises an `ArgumentError`, and so does a raw
array in place of the `PointSet`: coordinates cross into the package only through the
`GBGPeriodicFields` point types.

The `interpolation_scheme` is the `GBGPeriodicFields` scheme used to evaluate the velocity — and any
sampled field — at the tracer positions.
`CatmullRom`, the narrow
``C^1`` scheme, is a ready-made value passed bare; a run defaults to the ``C^2`` `LalescuSpline(6)`. `LalescuSpline`
and `LagrangeSpline`
offer higher smoothness or interpolation order at a wider stencil — useful for derivative-sensitive
readouts such as acceleration statistics. Each takes its stencil width in grid points per axis
(`CatmullRom` is `LalescuSpline(4)`), and `LalescuSpline` also takes its order of continuity as the
`smoothness` keyword.

# Arguments

- `domain` — the [`Domain`](@ref) whose backend, element type and box the set is built on.
- `number_of_particles` — seed this many tracers uniformly at random in the box.
- `positions` — or copy this `PointSet` in instead; give exactly one of the two.
- `interpolation_scheme` — the scheme used to evaluate a field at the tracer positions.
- `unwrapped = false` — set to `true` to also track the winding-preserving unwrapped positions
  [`unwrapped_positions`](@ref) serves; the wrapped positions stay the dynamical state either way.
- `rng` — the random stream seeding the positions (used with `number_of_particles`, ignored with
  `positions`); defaults to `Random.default_rng()`.

# Examples

A direct numerical simulation carries its droplets, ice particles and empty tracers as one set,
`sim.state.particles.tracers`; [`advance!`](@ref GBGCloudPhysics.SimulationRun.advance!) moves
them with the fields and stores the velocity at the particles at the end of every step, so both
reads below are current between steps:

```julia
sim = Simulation(DNS(), system; domain, N_tracers = 100)
advance!(sim)

tracers = sim.state.particles.tracers
X = point_positions(tracers.positions)               # one row per particle
v = velocity_at_particles_trail(sim.cache)[0].value  # the newest velocity sample

out = new_scalar_point_values(tracers)               # allocate once, reuse every step
interpolate_at_particles!(out, scalar_physical(sim.cache), tracers)
```

Building a set directly places tracers deliberately rather than at random:

```julia
tracers = Tracers(domain; positions = PointSet([0.1 0.2 0.3; 1.0 1.0 1.0]),
                  interpolation_scheme = CatmullRom)
```

Read the particle state straight off the struct's fields — the positions are
`PointSet`s, and raw arrays and
counts come from `GBGPeriodicFields`'
`point_positions` and
`npoints`, never from accessors of
this package. Passing `unwrapped = true` additionally tracks the winding-preserving
unwrapped positions `unwrapped_positions` serves — the wrapped positions stay the dynamical
state either way. The velocities at the tracers are not tracer state: the particle form
of [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) writes them into the run's
[observables cache](@ref GBGCloudPhysics.Cache.ObservablesCache) at the end of each iteration, and
[`velocity_at_particles_trail`](@ref GBGCloudPhysics.Cache.velocity_at_particles_trail) reads them there.

# Fields
- `positions` — the tracer positions, as the
  `PointSet` every operation takes:
  the one storage, always wrapped — the dynamical state. `GBGPeriodicFields`' `point_positions`
  serves its `(M, 3)` matrix view, with ``M`` the tracer count.
- `interpolation_scheme` — the scheme used to evaluate a field at the tracer positions.
- `unwrapped_positions` — the opt-in unwrapped positions (`unwrapped = true`) as a `PointSet`, advanced
  at every particle step by the same displacement as `positions`, never reduced to the box; `nothing`
  when untracked. Read it through `unwrapped_positions`.
"""
struct Tracers{PSX, S, UP}
  positions::PSX      # PointSet — the (always wrapped) dynamical state; the ONE storage
  interpolation_scheme::S
  unwrapped_positions::UP      # PointSet (the opt-in unwrapped positions, winding kept), or nothing
end


# The two forms (given `positions`, or a `number_of_particles` to seed) are ONE method, not two.
# They are told apart by which keyword is supplied, since Julia dispatches on positional arguments
# only. Hence the explicit either/or check, which also gives a better error than a missing-keyword
# one would.
function Tracers(domain::Domain; interpolation_scheme, positions = nothing,
                 number_of_particles = nothing, unwrapped::Bool = false,
                 rng = Random.default_rng())
  count(!isnothing, (positions, number_of_particles)) == 1 ||
    throw(ArgumentError("give exactly one of `positions` (a `PointSet` of tracer positions) or " *
                        "`number_of_particles` (a count to seed at random)"))
  T = _real_type(domain)
  if isnothing(positions)
    M = Int(number_of_particles)
    pos = domain.array_family{T}(undef, M, 3)
    # Drawn on the host so one seed gives the same positions on every backend (decision 107), and
    # scaled in place: on the CPU the kept array IS host memory and takes the draw directly; on a
    # device one host array is drawn into and moved.
    host = domain.array_family === Array ? pos : Array{T}(undef, M, 3)
    rand!(rng, host)
    # Uniform in the box, each coordinate scaled by its own side: the box may be a cuboid.
    host .*= reshape(collect(T.(domain.grid.domain_size)), 1, 3)
    host === pos || copyto!(pos, host)
  else
    positions isa PointSet ||
      throw(ArgumentError("`positions` must be a `GBGPeriodicFields` `PointSet` (wrap an (M, 3) " *
                          "array with `PointSet(array)`); got a $(typeof(positions)). Raw arrays " *
                          "cross into the package only through the `GBGPeriodicFields` point types."))
    supplied = point_positions(positions)
    pos = domain.array_family{T}(undef, size(supplied)...)    # the domain's backend + element type
    copyto!(pos, supplied)
  end
  # The unwrapped record starts equal to the wrapped positions and thereafter receives the same
  # displacements WITHOUT the periodic reduction (the grid-free `displace!` — PF's universal-cover
  # lift), so the two can never disagree on a step, only on the winding the wrap discards.
  return Tracers(PointSet(pos), interpolation_scheme,
                 unwrapped ? PointSet(copy(pos)) : nothing)
end


"""
    ParticleTraversal(domain, tracers; automatic = true)

Build the memory-locality order in which a field is gathered at the tracers: a
`PointTraversalOrder`
over the tracer set `tracers` on the grid of `domain` (a [`Domain`](@ref)), with the working storage
that lets it be rebuilt in place. Tracers seeded at random, or mixed by the flow, visit the
grid in no order at all, so each interpolation stencil is a cache miss; visiting them
tile-by-tile turns the gather into a sweep, and `GBGPeriodicFields`' `interpolate!` accepts such an
order through its `traversal` keyword. The order only reorders the visits — it changes no value,
so a run with and without it produces to the last bit-identical trajectories and samples.

A run builds one for you: the `ordered_interpolation` keyword of its
[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) decides whether, and the run
rebuilds it before each advance.
A caller's own gather takes it through the `traversal` keyword of
[`interpolate_at_particles!`](@ref); on a run, that is `sim.buffers.traversal`.

# Arguments

- `domain` — the `Domain` whose grid the tiles are laid over.
- `tracers` — the [`Tracers`](@ref) whose positions are ordered; the order is sized to their count
  and built from their current positions.
- `automatic = true` — whether a run rebuilds the order every iteration (`true`) or leaves the
  rebuilding to the caller, through [`rebuild_traversal!`](@ref) (`false`). A rebuild costs a small
  fraction of the gather it accelerates, so every iteration is the default; a stale order is never
  wrong, only progressively less useful as the flow mixes the tracers away from it.

!!! note "One order serves every gather of the step"
    `GBGPeriodicFields` accepts any same-length order for a point set of the same count, so the one
    order built from the tracer positions is also passed to the gather at the predicted positions
    a predictor–corrector step makes; those sit a step's displacement from the tracers, well inside the
    tiles the order groups.

# Fields
- `order` — the `PointTraversalOrder`: one `Int32` index per tracer, a permutation of the visits.
- `working storage` — the
  `PointTraversalOrderScratch`
  the in-place rebuild sorts in: the per-tracer tile keys and the per-tile counts and offsets.
- `automatic` — whether a run rebuilds the order every iteration.
"""
struct ParticleTraversal{O, S}
  order::O           # PointTraversalOrder — the Int32 permutation the gathers visit the tracers in
  scratch::S         # PointTraversalOrderScratch — the counting-sort working storage of the in-place rebuild
  automatic::Bool    # a run rebuilds every iteration (true), or the caller does through rebuild_traversal!
end


# Built through the in-place rebuild with the working storage the run keeps: the allocating
# `point_traversal_order` would make a second, temporary sorting working storage beside it. The identity
# permutation is the starting order the rebuild overwrites.
function ParticleTraversal(domain::Domain, tracers::Tracers; automatic::Bool = true)
  coordinates = point_positions(tracers.positions)
  scratch = PointTraversalOrderScratch(domain.grid, tracers.positions)
  identity = similar(coordinates, Int32, size(coordinates, 1))
  identity .= Int32(1):Int32(length(identity))
  order = point_traversal_order!(PointTraversalOrder(identity), domain.grid, tracers.positions, scratch)
  return ParticleTraversal(order, scratch, automatic)
end


"""
    rebuild_traversal!(traversal, domain, tracers) -> traversal

Rebuild the tracer traversal order from the current tracer positions, in place.

# Arguments
- `traversal` — the [`ParticleTraversal`](@ref) to rebuild.
- `domain` — the [`Domain`](@ref) whose grid the order is taken on.
- `tracers` — the tracer set whose positions are ordered.

Call it from a loop written by hand, at whatever cadence you choose; a run rebuilds its own
traversal before every advance, so there the call is never needed. The rebuild allocates nothing
at the tracer scale.
"""
function rebuild_traversal! end

# The order a gather hands to the field library: the `traversal` keyword takes the `ParticleTraversal`
# itself, or `nothing` for a gather in tracer order.
_order(::Nothing) = nothing
_order(traversal::ParticleTraversal) = traversal.order


function rebuild_traversal!(traversal::ParticleTraversal, domain::Domain, tracers::Tracers)
  point_traversal_order!(traversal.order, domain.grid, tracers.positions, traversal.scratch)
  return traversal
end


"""
    interpolate_at_particles!(out, field, tracers; traversal = nothing) -> out

Sample a physical field at the current tracer positions. This is how a field is gathered along the
trajectories; what is then accumulated over those values is the caller's own analysis.

# Arguments
- `out` — the point-value buffer written: a
  `VectorPointValues` for the
  velocity, a `ScalarPointValues`
  for the scalar ``\\varphi``.
- `field` — the field in physical representation.
- `tracers` — the tracer set, whose positions and interpolation scheme are used.
- `traversal = nothing` — a [`ParticleTraversal`](@ref), to gather in its memory-locality order
  (on a run, `sim.buffers.traversal`); `nothing` gathers in tracer order, with identical values.
"""
function interpolate_at_particles!(out, field, tracers::Tracers; traversal = nothing)
  interpolate!(out, field, tracers.positions, tracers.interpolation_scheme; traversal = _order(traversal))
  return out
end


"""
    unwrapped_positions(tracers)

Return the *unwrapped* positions of the tracer set `tracers`, as a
`PointSet` — the trajectory with its
winding kept, each coordinate the literal sum of every displacement since seeding, never reduced to
the periodic box. These are the positions a mean-square-displacement or dispersion diagnostic
needs: those are functions of the displacement ``\\boldsymbol{X}(t) - \\boldsymbol{X}(0)``, with
``\\boldsymbol{X}`` a tracer's position, which box-wrapped
positions cannot supply across a crossing. Accumulating such statistics over them — on the raw
per-tracer array `GBGPeriodicFields`'
`point_positions` extracts —
is the caller's analysis.

The unwrapped positions exist only when the tracer set was built with `unwrapped = true`; reading
an untracked set throws an `ArgumentError` (which is why this throwing read exists while the plain
state is read straight off the struct's fields). The wrapped positions remain the dynamical state either
way — the dynamics always advance wrapped, since a coordinate that grows with winding loses
absolute floating-point resolution, while the unwrapped positions only ever feed differences,
whose *relative* accuracy the growth does not touch.
"""
function unwrapped_positions(tracers::Tracers)
  tracers.unwrapped_positions === nothing &&
    throw(ArgumentError("this tracer set carries no unwrapped positions: build it with " *
                        "`unwrapped = true` (a `Tracers` keyword, forwarded by `Simulation`) " *
                        "to track winding alongside the wrapped positions"))
  return tracers.unwrapped_positions
end


"""
    new_vector_point_values(tracers)

Allocate a `VectorPointValues` of
shape `(M, 3)`, with `M` the number of tracers in `tracers`, as the `out` of
[`interpolate_at_particles!`](@ref) when sampling the velocity at the tracers.
"""
new_vector_point_values(tracers::Tracers) = VectorPointValues(similar(point_positions(tracers.positions)))

"""
    new_scalar_point_values(tracers)

Allocate a `ScalarPointValues` of
length ``M``, the number of tracers in the set `tracers`, for use as the `out` of
[`interpolate_at_particles!`](@ref) when sampling the scalar ``\\varphi`` at the particle positions.
"""
new_scalar_point_values(tracers::Tracers) =
  ScalarPointValues(similar(point_positions(tracers.positions),
                            eltype(point_positions(tracers.positions)),
                            npoints(tracers.positions)))


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The trail: a fixed number of cached values used as a ring. Nothing is ever copied from cached value to cached value — a
# new sample is written into the cached value after the newest, which is the oldest once the ring is full.
# A cached value is readable exactly while it lies in the index range `1 - filled : 0`; a cached value outside it
# (never filled, or handed out to be written) is reachable by no public call.

"""
    ParticleTrail(allocator, tracers, capacity)

Build a trail of the last few samples of one quantity at the particles, each kept with its
simulation time: the record a time derivative along the trajectories is computed from
([`time_derivative!`](@ref)). A *sample* is the quantity's value at every particle together with its
time. The trail keeps at most `capacity` of them, and adding one to a full trail drops the oldest:
it serves derivatives, and a long history is the caller's to keep, more sparsely.

# Arguments
- `allocator` — a function of `tracers` that returns one fresh point-values object:
  [`new_scalar_point_values`](@ref) or [`new_vector_point_values`](@ref). It is called `capacity`
  times, so the trail owns all of its storage and adding a sample allocates nothing.
- `tracers` — the [`Tracers`](@ref) the values are sized to.
- `capacity` — the largest number of samples kept, at least 1.

A sample is read by its offset in steps from the newest: `trail[0]` is the newest, `trail[-1]` the
one before it, and each is a named pair, `trail[-1].time` and `trail[-1].value`. A positive
index, or one further back than the samples present, is an `ArgumentError`. `length(trail)` is the
number of samples present, and iteration runs from the oldest to the newest. A value is the
trail's own storage, to be read and never written.

A sample is added with `push!`, which hands the storage to a function to fill — here a
[`do` block](https://docs.julialang.org/en/v1/manual/functions/#Do-Block-Syntax-for-Function-Arguments) —
and labels it with the time `t`, which must be later than the newest sample's. If the function
throws, no sample is added, and a full trail has by then given up its oldest:

```julia
push!(trail, t) do value
    interpolate_at_particles!(value, field, tracers)
end
```

The trail a run keeps for the velocity, read through
[`velocity_at_particles_trail`](@ref GBGCloudPhysics.Cache.velocity_at_particles_trail),
is filled by the run alone and refuses `push!`.

# Examples
The scalar along the trajectories and its rate of change, sampled once per iteration:

```julia
tracers = sim.state.particles.tracers
trail = ParticleTrail(new_scalar_point_values, tracers, 3)
rate = new_scalar_point_values(tracers)
run!(sim) do s
    push!(trail, current_time(s)) do value
        interpolate_at_particles!(value, scalar_physical(s.cache), tracers)
    end
    length(trail) == 3 && time_derivative!(rate, trail)
    current_step(s) < 100
end
```

# Fields
These are the trail's internals; read a trail through its indexing, never through them.

- `values`, `times` — the cached values of the ring, one point-values object each, and the time of the
  sample in each.

- `newest`, `filled` — the cached value of the newest sample, and how many cached values hold one.

- `cache_owned` — whether the trail is a run's own, which `push!` refuses.

- `nodes`, `weights` — host working storage of `time_derivative!`.
"""
mutable struct ParticleTrail{V <: AbstractPointValues}
  const values::Vector{V}           # `capacity` point-value objects, the ring's cached values
  const times::Vector{Float64}      # the time of the sample in each cached value
  newest::Int                       # the cached value of the newest sample; 0 while the trail is empty
  filled::Int                       # how many cached values hold a sample, 0 … capacity
  const cache_owned::Bool           # the run's own trail: only the particle deposit adds to it
  # Host working storage of `time_derivative!`: the nodes and the differentiation weights, sized once.
  const nodes::Vector{Float64}
  const weights::Matrix{Float64}
end

function _new_trail(allocator, tracers::Tracers, capacity::Integer, cache_owned::Bool)
  capacity >= 1 ||
    throw(ArgumentError("`capacity` must be at least 1, got $capacity: a trail holds at least " *
                        "its newest sample"))
  first_slot = allocator(tracers)
  first_slot isa AbstractPointValues ||
    throw(ArgumentError("`allocator(tracers)` must return a `GBGPeriodicFields` point-values " *
                        "object — pass `new_scalar_point_values` or `new_vector_point_values`; " *
                        "it returned a $(typeof(first_slot))"))
  values = typeof(first_slot)[first_slot]
  for _ in 2:capacity
    push!(values, allocator(tracers))
  end
  return ParticleTrail(values, zeros(Float64, capacity), 0, 0, cache_owned,
                       zeros(Float64, capacity), zeros(Float64, capacity, capacity))
end

ParticleTrail(allocator, tracers::Tracers, capacity::Integer) =
  _new_trail(allocator, tracers, capacity, false)

# The capacity a particle integration scheme needs of the run's velocity trail. The generic is here,
# where the trail is, so that the cache can size its trail from the scheme; the schemes add their
# methods in `ParticlePropagator`.
function trail_capacity end

_capacity(trail::ParticleTrail) = length(trail.values)

# The cached value `offset` steps from the newest: `offset <= 0` for a stored sample (the caller has checked
# it against the trail's fill), `offset = 1` for the cached value the next sample is written into.
_slot(trail::ParticleTrail, offset::Integer) = mod1(trail.newest + offset, _capacity(trail))

# The storage the next sample is written into. On a full trail the oldest sample is retired first,
# so a cached value being written is already outside the readable range — and stays there if the writing
# fails. Asking twice returns the same cached value: the second call finds the trail no longer full.
function _next_slot!(trail::ParticleTrail)
  trail.filled == _capacity(trail) && (trail.filled -= 1)
  return trail.values[_slot(trail, 1)]
end

function _check_time(trail::ParticleTrail, t::Real)
  isfinite(t) || throw(ArgumentError("a sample's time must be finite, got $t"))
  trail.filled == 0 || t > trail.times[trail.newest] ||
    throw(ArgumentError("a sample's time must be later than the newest sample's, " *
                        "$(trail.times[trail.newest]); got $t"))
  return Float64(t)
end

# Make the cached value `_next_slot!` handed out the newest sample, at time `t`.
function _commit!(trail::ParticleTrail, t::Float64)
  slot = _slot(trail, 1)
  trail.times[slot] = t
  trail.newest = slot
  trail.filled += 1
  return trail
end

function _push!(fill_value!, trail::ParticleTrail, t::Real)
  time = _check_time(trail, t)
  fill_value!(_next_slot!(trail))
  return _commit!(trail, time)
end

_empty!(trail::ParticleTrail) = (trail.newest = 0; trail.filled = 0; trail)

function Base.push!(fill_value!::Function, trail::ParticleTrail, t::Real)
  trail.cache_owned &&
    throw(ArgumentError("this trail belongs to a run's observables cache, and the particle " *
                        "deposit closing each iteration is its only writer; keep a trail of " *
                        "your own with `ParticleTrail(allocator, tracers, capacity)`"))
  return _push!(fill_value!, trail, t)
end

# The two calls a reader of Base's `push!(collection, item)` would try. The trail hands out its own
# storage to be filled, so that adding a sample copies nothing; there is no form taking the values.
Base.push!(::ParticleTrail, ::Real) =
  throw(ArgumentError("a sample is added by filling the trail's own storage: " *
                      "`push!(trail, t) do value … end`"))
Base.push!(::ParticleTrail, ::AbstractPointValues, ::Real) =
  throw(ArgumentError("a sample is added by filling the trail's own storage, so nothing is " *
                      "copied: `push!(trail, t) do value … end`, writing into `value`"))

Base.length(trail::ParticleTrail) = trail.filled
Base.isempty(trail::ParticleTrail) = trail.filled == 0
Base.firstindex(trail::ParticleTrail) = 1 - trail.filled
Base.lastindex(::ParticleTrail) = 0
Base.keys(trail::ParticleTrail) = firstindex(trail):0
Base.eltype(::Type{ParticleTrail{V}}) where {V} = @NamedTuple{time::Float64, value::V}

function Base.getindex(trail::ParticleTrail, offset::Integer)
  offset <= 0 ||
    throw(ArgumentError("a trail is indexed by the offset in steps from its newest sample: " *
                        "`trail[0]` is the newest and `trail[-1]` the one before it; got $offset"))
  offset >= 1 - trail.filled ||
    throw(ArgumentError(offset >= 1 - _capacity(trail) ?
      "the trail holds only $(trail.filled) sample(s) so far, so it has no `trail[$offset]`" :
      "the trail's capacity is $(_capacity(trail)), so it never has a `trail[$offset]`"))
  slot = _slot(trail, offset)
  return (time = trail.times[slot], value = trail.values[slot])
end

Base.iterate(trail::ParticleTrail, offset::Int = firstindex(trail)) =
  offset > 0 ? nothing : (trail[offset], offset + 1)


# The weights of the derivatives of order 0 … `order` at zero of the polynomial through values at
# the first `n` of `nodes`: `weights[j, m + 1]` multiplies the value at node `j` in the derivative
# of order `m`. Fornberg's recursion (1988), his relations (3.8) and (3.9) with the evaluation point
# at zero; the nodes may be unevenly spaced, and the cost is O(n² · order) host arithmetic.
function _derivative_weights!(weights::Matrix{Float64}, nodes::Vector{Float64}, n::Int, order::Int)
  fill!(weights, 0.0)
  weights[1, 1] = 1.0
  product = 1.0
  previous_node = nodes[1]
  for i in 2:n
    highest = min(i - 1, order)
    new_product = 1.0
    last_node = previous_node
    previous_node = nodes[i]
    for j in 1:i-1
      distance = nodes[i] - nodes[j]
      new_product *= distance
      if j == i - 1
        for m in highest:-1:1
          weights[i, m + 1] = product * (m * weights[i - 1, m] - last_node * weights[i - 1, m + 1]) / new_product
        end
        weights[i, 1] = -product * last_node * weights[i - 1, 1] / new_product
      end
      for m in highest:-1:1
        weights[j, m + 1] = (nodes[i] * weights[j, m + 1] - m * weights[j, m]) / distance
      end
      weights[j, 1] = nodes[i] * weights[j, 1] / distance
    end
    product = new_product
  end
  return weights
end

# `out ← Σ coefficient · values` over the terms, or `out ← out + Σ …` when `continued`: one checked
# point-value broadcast, so the sum is a single pass on the CPU and a single kernel on a device.
function _assign_combination!(out::AbstractPointValues, terms::Tuple, continued::Bool)
  products = map(term -> Base.Broadcast.broadcasted(*, term[1], term[2]), terms)
  total = length(products) == 1 ? products[1] : Base.Broadcast.broadcasted(+, products...)
  Base.Broadcast.materialize!(out, continued ? Base.Broadcast.broadcasted(+, out, total) : total)
  return out
end

# How many samples one pass combines; a longer trail takes further passes, each continuing the sum.
const _TERMS_PER_PASS = 8


"""
    time_derivative!(out, trail; order = 1) -> out

Differentiate in time the quantity a [`ParticleTrail`](@ref) holds, at the time of its newest
sample: writing ``f(t)`` for the quantity at one particle along its trajectory, ``\\mathrm{d}^{m}f/\\mathrm{d}t^{m}``
at ``t_n``, with ``m`` the order. For the run's velocity trail and ``m = 1`` this is the Lagrangian
acceleration.

Use this in-place form when `out` is already allocated; the allocating [`time_derivative`](@ref)
returns a fresh result instead.

It differentiates the polynomial through the samples present, at their actual times. With ``d``
samples spaced ``\\Delta t`` apart the error is of order ``\\Delta t^{d - m}`` for a quantity
smooth in time; where particles cross cell faces, the interpolation scheme can lower it.

# Arguments
- `out` — the point-values object written, of the same kind as the trail's values and not one of them.
- `trail` — the `ParticleTrail` to differentiate; it must hold at least `order + 1` samples, or
  the call is an `ArgumentError`.
- `order = 1` — the order ``m`` of the derivative; `0` copies the newest value.

The weights come from the samples' times by the recursion of Fornberg (1988); nothing is allocated
at the particles' scale.

# References
- Fornberg, B. (1988). [*Generation of finite difference formulas on arbitrarily spaced grids*](https://doi.org/10.1090/S0025-5718-1988-0935077-0). *Math. Comp.* 51(184), 699–706.
"""
function time_derivative!(out::AbstractPointValues, trail::ParticleTrail; order::Integer = 1)
  order >= 0 || throw(ArgumentError("`order` must be non-negative, got $order"))
  n = trail.filled
  n >= order + 1 ||
    throw(ArgumentError("a derivative of order $order needs at least $(order + 1) samples, and " *
                        "the trail holds $n"))
  any(value -> value === out, trail.values) &&
    throw(ArgumentError("`out` is one of the trail's own values; a derivative is written into " *
                        "storage the caller owns"))
  newest = trail[0]
  # A broadcast would spread a scalar per particle over the three components of a vector `out`
  # without complaint, so the kind is checked here; the count is the broadcast's own check.
  (point_value_tensor_order(out) == point_value_tensor_order(newest.value) &&
   eltype(out) == eltype(newest.value)) ||
    throw(ArgumentError("`out` must be point values of the trail's own kind, " *
                        "$(nameof(typeof(newest.value))){$(eltype(newest.value))}; got " *
                        "$(nameof(typeof(out))){$(eltype(out))}"))
  if order == 0
    Base.Broadcast.materialize!(out, Base.Broadcast.broadcasted(identity, newest.value))
    return out
  end
  for j in 1:n
    trail.nodes[j] = trail[1 - j].time - newest.time     # relative to the newest: 0, then negative
  end
  _derivative_weights!(trail.weights, trail.nodes, n, Int(order))
  T = eltype(out)
  for first in 1:_TERMS_PER_PASS:n
    last = min(first + _TERMS_PER_PASS - 1, n)
    terms = ntuple(i -> (T(trail.weights[first + i - 1, order + 1]), trail[2 - first - i].value),
                   last - first + 1)
    _assign_combination!(out, terms, first > 1)
  end
  return out
end


"""
    time_derivative(trail; order = 1)

Differentiate in time the quantity a [`ParticleTrail`](@ref) holds, at the time of its newest
sample, into a newly allocated point-values object: the allocating form of
[`time_derivative!`](@ref), whose docstring states what is computed and how accurately.

# Arguments
- `trail` — the `ParticleTrail` to differentiate; one that holds no sample is an `ArgumentError`.
- `order = 1` — the order of the derivative; `0` returns a copy of the newest value.
"""
function time_derivative(trail::ParticleTrail; order::Integer = 1)
  isempty(trail) &&
    throw(ArgumentError("the trail holds no sample yet, so it has no derivative of any order"))
  return time_derivative!(similar_point_values(trail.values[1]), trail; order)
end



# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section). A tracer set
# is its positions through the field library's `show` (count, element type, storage — what a run
# refuses a tracer set on), its interpolation scheme, and the unwrapped record, which the unwrapped
# read refuses on — through its own display when kept, `no unwrapped positions` when not.

function Base.show(io::IO, tracers::Tracers)
  print(io, "Tracers(", tracers.positions, ", ", tracers.interpolation_scheme)
  isnothing(tracers.unwrapped_positions) ? print(io, ", no unwrapped positions") :
    print(io, ", unwrapped_positions ", tracers.unwrapped_positions)
  print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", tracers::Tracers)
  row(name, value) = print(io, "\n  ", rpad(name, 22), value)
  print(io, "Tracers")
  row("positions", tracers.positions)
  row("interpolation_scheme", tracers.interpolation_scheme)
  row("unwrapped_positions", something(tracers.unwrapped_positions, "nothing (no unwrapped positions)"))
end

# A trail is its values' kind and count through the field library's display of one cached value, the
# capacity a scheme matches it on, how many samples it holds, and the newest one's time.
function Base.show(io::IO, trail::ParticleTrail)
  print(io, "ParticleTrail(", trail.values[1], ", capacity ", _capacity(trail), ", ")
  trail.filled == 0 ? print(io, "no samples") :
    print(io, trail.filled, trail.filled == 1 ? " sample" : " samples", ", newest at time ",
          trail.times[trail.newest])
  print(io, ")")
end

Base.show(io::IO, traversal::ParticleTraversal) =
  print(io, "ParticleTraversal(", traversal.order, traversal.automatic ? ", automatic" : ", manual", ")")



# ————————————————————————————————————————————————————————————————————————————————————————————————


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# The cloud's direct numerical simulation: the particles of a DNS and its state.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    CloudParticles(tracers, radii, droplets, ice, empty, multiplicity_w, multiplicity_i)

The particles of a DNS, as one set: the droplets, the ice particles and the empty tracers share
one [`Tracers`](@ref GBGCloudPhysics.State.Tracers) — one array of positions, one
interpolation scheme, one advection — and one array of radii, indexed by population through the
ranges `droplets`, `ice` and `empty` (a tracer's radius is zero and never grows). Each
computational droplet stands for `multiplicity_w` physical ones — the number concentration times
the box volume over the number sampled — and each ice particle for `multiplicity_i`; the
multiplicities weight the condensation scattered to the field, so a subsampled population
depletes the supersaturation as the whole population would.

# Fields
- `tracers`: the positions of every particle, with the interpolation scheme.
- `radii`: the radius [m] of every particle, a `ScalarPointValues`; zero for a tracer.
- `droplets`, `ice`, `empty`: the index ranges of the three populations.
- `multiplicity_w`, `multiplicity_i`: physical particles per computational one.
"""
struct CloudParticles{TR, R, T}
  tracers        :: TR
  radii          :: R
  droplets       :: UnitRange{Int}
  ice            :: UnitRange{Int}
  empty          :: UnitRange{Int}
  multiplicity_w :: T
  multiplicity_i :: T
end

npoints_total(particles::CloudParticles) = npoints(particles.tracers.positions)


"""
    DNSState(fields, particles)

The state a DNS advances: the velocity and supersaturation in spectral representation
([`ResolvedFields`](@ref GBGCloudPhysics.State.ResolvedFields), its scalar the
supersaturation ``s_\\text{w}``) and the [`CloudParticles`](@ref) — positions and radii. The
velocity and the supersaturation in physical representation are recovered into the run's cache at
the end of every step, never held here.
"""
struct DNSState{F, P}
  fields    :: F
  particles :: P
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Building the particles and the fields from a scenario: the lowering of the initial data
# (positions uniform in the box at the requested sample sizes, the radii the populations give,
# the mean supersaturation of the air with fluctuations of the stated spread).

# The number of computational particles of a population: the physical number n·V, or the sample
# size asked for. The multiplicity is what makes the two the same population for the field.
function _population_count(n, volume, N, name)
  physical = n * volume
  if N === nothing
    physical ≥ 1 || return 0
    return round(Int, physical)
  end
  N isa Integer && N ≥ 1 || throw(ArgumentError("`$name` must be a whole number of at least 1, or omitted for the physical number n·V, got $N"))
  return Int(N)
end

"""
    CloudParticles(system, domain; N_w = nothing, N_i = nothing, N_tracers = 0,
                   interpolation_scheme = CatmullRom, rng = Random.default_rng())

The particles of a DNS of `system` on `domain`, seeded uniformly at random in the box: the
droplets and ice particles with the radii their [`CondensedPhase`](@ref GBGCloudPhysics.Systems.CondensedPhase)
gives (one radius for every particle, or the radii themselves), and `N_tracers` empty tracers. The
numbers `N_w`, `N_i` default to the physical ones — the concentration times the box's volume,
rounded — and a smaller sample carries the corresponding multiplicity; a population that gives
its radii one by one fixes its own number.
"""
function CloudParticles(system::CloudSystem, domain::Domain; N_w = nothing, N_i = nothing, N_tracers::Integer = 0,
                        interpolation_scheme = CatmullRom, rng::AbstractRNG = default_rng())
  T = _real_type(domain)
  box = periodic_box(system)
  volume = prod(T.(box.sides))
  droplets, ice = system.phases.droplets, system.phases.ice
  r_w = initial_radii(droplets, T; count = droplets.r isa AbstractVector ? N_w : _population_count(droplets.n, volume, N_w, "N_w"))
  r_i = initial_radii(ice,      T; count = ice.r isa AbstractVector ? N_i : _population_count(ice.n, volume, N_i, "N_i"))
  N_tracers ≥ 0 || throw(ArgumentError("`N_tracers` must be non-negative, got $N_tracers"))
  M_w, M_i = length(r_w), length(r_i)
  M = M_w + M_i + Int(N_tracers)
  M ≥ 1 || throw(ArgumentError("the DNS carries no particles at all: the box holds fewer than one droplet and one ice particle, and no tracers were asked for"))
  tracers = Tracers(domain; number_of_particles = M, interpolation_scheme, rng)
  radii = fill!(domain.array_family{T}(undef, M), zero(T))
  copyto!(view(radii, 1:M_w), r_w)
  copyto!(view(radii, M_w + 1:M_w + M_i), r_i)
  multiplicity(n, count) = count == 0 ? zero(T) : T(n) * volume / count
  return CloudParticles(tracers, ScalarPointValues(radii), 1:M_w, M_w + 1:M_w + M_i, M_w + M_i + 1:M,
                        multiplicity(droplets.n, M_w), multiplicity(ice.n, M_i))
end

# The mean cubed radius of a population, for the records and the oracles: a method of the
# observable on the DNS particles.
function mean_cubed_radius(particles::CloudParticles, population::Symbol)
  range = population === :droplets ? particles.droplets : population === :ice ? particles.ice :
          throw(ArgumentError("population must be :droplets or :ice, got $population"))
  r = point_values(particles.radii)
  isempty(range) && return zero(eltype(r))
  return mean(x -> x^3, view(r, range))
end

end # module State
