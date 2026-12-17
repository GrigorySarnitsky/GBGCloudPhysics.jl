"""
    State

The evolving state a model advances. There are two representations: [`ParcelState`](@ref), the
parcel means, and [`LangevinState`](@ref), the particle ensemble of the Langevin models,
assembled from one [`PhaseSample`](@ref) per condensed phase together with the optional sample of
the air, the empty tracers. The radii are held in the variable the physics is written in — the radius
``r`` [m] itself, not some numerically convenient function of it. Each state also holds the mean
supersaturation over water, the height the parcel has risen and the updraft; the mean is never
stepped, but completed after every step by the closed form of the supersaturation budget at the
new radii and height
([`mean_water_supersaturation`](@ref GBGCloudPhysics.Observables.mean_water_supersaturation)).

- [`ParcelState`](@ref) — the parcel: the mean supersaturation, two radii, the height, the updraft.
- [`LangevinState`](@ref) — the particle ensemble of a Langevin model.
- [`PhaseSample`](@ref) — one phase's sample: radii and supersaturation fluctuations, or for the
  air's empty tracers (nonstationary Langevin model) the fluctuations alone.

A direct numerical simulation advances resolved fields and the particles carried through them:
- [`DNSState`](@ref) — the fields, the forcings' states and the three sets of particles together.
- [`ResolvedFields`](@ref) — the velocity and a passive scalar in spectral representation, and any
  forcing's evolving state, for a resolved flow without particles advanced by hand.
- [`random_solenoidal_velocity_spectral!`](@ref), [`random_scalar_spectral!`](@ref) — the random
  initial conditions (a divergence-free velocity, a mean-zero scalar) that seed it.
- [`PhaseParticles`](@ref) — one set of particles: the droplets, the ice particles or the empty
  tracers, their positions (a `PointSet`), their radii, and opt-in unwrapped positions read by
  [`unwrapped_positions`](@ref).
- [`interpolate_at_particles!`](@ref) — read a field at the particle positions;
  [`new_vector_point_values`](@ref) and [`new_scalar_point_values`](@ref) allocate the arrays it fills.
- [`ParticleTrail`](@ref) — the last few samples of one quantity at the particles, each with its
  time; [`time_derivative!`](@ref) and [`time_derivative`](@ref) differentiate it in time along the
  trajectories. The run keeps one for the velocity at each set, read through
  [`velocity_at_droplets_trail`](@ref GBGCloudPhysics.Cache.velocity_at_droplets_trail) and its siblings.
- [`ParticleTraversal`](@ref) — the memory-locality order the gathers visit the particles in, which
  changes no value; [`rebuild_traversal!`](@ref) refreshes it from the current positions.
"""
module State

using GBGPeriodicFields
using Random
using Random: AbstractRNG, default_rng
using Statistics: mean

using ..SimulationDomain: FixedDomain, max_retained_wavenumber, new_vector_field_spectral, new_vector_field_physical,
                          new_scalar_field_spectral, new_scalar_field_physical, _real_type
import ..Observables: mean_cubed_radius
using ..Observables: kinetic_energy as measure_kinetic_energy, scalar_variance as measure_scalar_variance

export ParcelState, PhaseSample, LangevinState, GasPhase, CondensedPhase, Tracers,
       ResolvedFields, random_solenoidal_velocity_spectral!, random_scalar_spectral!,
       PhaseParticles, ParticleTraversal, rebuild_traversal!, interpolate_at_particles!,
       unwrapped_positions, new_vector_point_values, new_scalar_point_values,
       ParticleTrail, time_derivative!, time_derivative,
       DNSState, write_state, read_state

# The state stores the radius; an integration scheme is free to advance whatever function of it its
# own arithmetic prefers (`Propagator` works in r², in which diffusional growth is non-stiff).
"""
    ParcelState(s_w, r_w, r_i, h, n_w, n_i, u_vert)

The parcel-model state: the mean supersaturation over water ``s_\\text{w}``, the parcel-mean
droplet and ice radii ``r_\\text{w}``, ``r_\\text{i}`` [m], the height ``h`` [m] the parcel has
risen since the run's start, the number concentrations ``n_\\text{w}``, ``n_\\text{i}`` [m⁻³] of
the two phases, and the updraft ``u_\\text{vert}`` [m/s] lifting it. A step advances the state in
place.

The radius itself is what is stored — the quantity every observable and every growth law is
already written in. A radius reaches exactly zero when its particles evaporate completely, and
stays there. The supersaturation is never stepped: after every step it is the closed form of the
supersaturation budget at the new radii and height. The concentrations do not change during a run.
`copyto!(destination, source)` copies the evolving fields of one state into another with the same
concentrations.
"""
mutable struct ParcelState{T}
  s_w       :: T
  r_w       :: T
  r_i       :: T
  h         :: T
  const n_w :: T
  const n_i :: T
  u_vert    :: T
end

function Base.copyto!(destination::ParcelState, source::ParcelState)
  destination.n_w == source.n_w && destination.n_i == source.n_i ||
    throw(ArgumentError("the two parcel states hold different concentrations"))
  destination.s_w, destination.r_w, destination.r_i = source.s_w, source.r_w, source.r_i
  destination.h, destination.u_vert = source.h, source.u_vert
  return destination
end

"""
    PhaseSample(r, fluct_s_w, n)

A sample of one phase, its particles held as one array of per-particle radii `r` (``r`` [m]) and
one array of the supersaturation fluctuation `fluct_s_w` (``s_\\text{w}'``) each particle sees
along its trajectory, both of the sample's length, and the number concentration `n` [m⁻³] of the
phase the sample stands for, which does not change during a run. The air's sample — the empty
tracers of the nonstationary Langevin model, Lagrangian particles without a condensed phase that
sample the distribution of the supersaturation fluctuations — has `r = nothing` and
`n = nothing`.
"""
struct PhaseSample{R, S, C}
  r         :: R
  fluct_s_w :: S
  n         :: C
end

"""
    LangevinState(droplets, ice, tracers, mean_s_w, h, u_vert)

The state of a Langevin model: the [`PhaseSample`](@ref)s of the `droplets` and of the `ice`, the
air's sample `tracers` (a `PhaseSample` with `r = n = nothing`) — or `nothing` for the stationary
model, which carries no tracers — the mean supersaturation over water ``\\langle s_\\text{w} \\rangle`` `mean_s_w`, the
height ``h`` [m] the parcel has risen since the run's start, and the updraft ``u_\\text{vert}``
[m/s] lifting it. A step advances the samples' arrays in place and writes the mean and the height;
the samples themselves are never replaced. An absent field has type `Nothing`, so a tracer-free run
costs nothing at runtime.

The mean supersaturation is never stepped: after every step it is the closed form of the
supersaturation budget at the new radii and height.
"""
mutable struct LangevinState{Tr, W, I, T}   # the tracers' type first: LangevinState{Nothing} is the stationary model's
  const droplets :: W
  const ice      :: I
  const tracers  :: Tr
  mean_s_w       :: T
  h              :: T
  u_vert         :: T
end

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# State — the DNS realization of the Mori–Zwanzig State role: `ResolvedFields` (the evolving spectral
# velocity and scalar — the single source of truth; the physical fields are recovered from it, never
# held in the state) and the random initial conditions that seed a run. The physical representations
# are recovered where they are consumed — through the source-preserving four-argument form of PF's `to_physical!`
# (the state is never consumed; PF decision 64) and, for the vorticity, `Observables.vorticity_physical!`
# — and land in `Cache` (`ObservablesCache`); the per-step scratch lives with the scheme
# (`LangevinBuffers` in `Propagator`). Everything is sized to a `FixedDomain` from `SimulationDomain`.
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

The positional form wraps existing fields without copying them.

# Arguments
- `domain` — the [`FixedDomain`](@ref) to build the fields on, in the first form.
- `scalar = false` — `true` to carry a passive scalar.
- `velocity_spectral`, `scalar_spectral` — existing fields in spectral representation, in the second
  form, wrapped as they are; `scalar_spectral` is `nothing` for a run without a scalar.
- `velocity_forcing_state`, `scalar_forcing_state` — the forcing states, in the second form. The first form, and the second without them,
  leave them empty.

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

ResolvedFields(domain::FixedDomain; scalar::Bool = false) =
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
- `domain` — the [`FixedDomain`](@ref) the field is generated on.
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
function random_solenoidal_velocity_spectral!(û, domain::FixedDomain, kinetic_energy::Real;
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
- `domain` — the [`FixedDomain`](@ref) the field is generated on.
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
function random_scalar_spectral!(φ̂, domain::FixedDomain, scalar_variance::Real;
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
# Particles — the Lagrangian particles a run carries, as state and as a place to measure. Each set
# (droplets, ice, empty tracers) is positions in the periodic box with, for the condensed phases,
# radii; any physical field can be sampled at them through the package's grid→point interpolation (a
# selectable `GBGPeriodicFields` spline scheme, `CatmullRom` by default in a run), and a `ParticleTrail` keeps the last few
# samples of one quantity with their times, so that its time derivative along the trajectories can
# be taken. Accumulating statistics over the samples is the caller's analysis, not this package's.
#
# What advances the positions in time is not here: the schemes and the step live in `Propagator`,
# which loads after the observables cache it reads. This module loads before the cache, because the
# cache holds a trail of the velocity at each set of particles.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

"""
    PhaseParticles(positions, r, n; unwrapped = false)
    PhaseParticles(positions, r, n, unwrapped_positions)

The computational particles of one phase in a direct numerical simulation: their positions in
the periodic box and, for droplets and ice, their radii and the number concentration of the phase
they stand for. The empty tracers — the air's instruments, which neither grow nor condense — are
the same type with `r = nothing` and `n = nothing`.

# Arguments
- `positions` — the particle positions, a [`GBGPeriodicFields`](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/)
  `PointSet`: always wrapped into the box, the dynamical state. `point_positions` serves its
  `(N, 3)` matrix, with ``N`` the number of particles.
- `r` — the radius ``r`` [m] of every particle, a vector of length ``N`` on the positions' backend,
  or `nothing` for the empty tracers.
- `n` — the number concentration [m⁻³] of the phase, the mean over the box, or `nothing` for the
  empty tracers. Each computational particle stands for ``n V / N`` physical ones, ``V`` the box's
  volume.
- `unwrapped = false` — whether to keep the unwrapped positions as well (below).

# Fields
- `positions`, `r`, `n` — as above.
- `unwrapped_positions` — the opt-in unwrapped positions, a `PointSet` advanced at every particle
  step by the same displacement as `positions` and never reduced to the box; `nothing` when not
  kept. Read it through [`unwrapped_positions`](@ref).

A run builds its particles from a [`CondensedPhase`](@ref) or [`Tracers`](@ref) description
through `PhaseParticles(domain, phase; unwrapped, rng)`: at the positions given, or uniformly at
random in the box, with the radii and the concentration the description gives.
"""
struct PhaseParticles{P, R, C, U}
  positions           :: P      # PointSet — the (always wrapped) dynamical state
  r                   :: R      # the radii [m], or nothing for the empty tracers
  n                   :: C      # the concentration [m⁻³], or nothing for the empty tracers
  unwrapped_positions :: U      # PointSet (winding kept), or nothing
end

# The unwrapped record starts equal to the wrapped positions and thereafter receives the same
# displacements without the periodic reduction (the grid-free `displace!`), so the two can never
# disagree on a step, only on the winding the wrap discards.
function PhaseParticles(positions::PointSet, r, n; unwrapped::Bool = false)
  r === nothing || length(r) == npoints(positions) ||
    throw(ArgumentError("`r` holds $(length(r)) radii for $(npoints(positions)) positions: give one radius per particle"))
  (r === nothing) == (n === nothing) ||
    throw(ArgumentError("give the radii and the concentration together, or neither (empty tracers); got " *
                        (r === nothing ? "a concentration without radii" : "radii without a concentration")))
  n === nothing || (isfinite(n) && n ≥ 0) ||
    throw(ArgumentError("`n` must be a non-negative, finite concentration [m⁻³], got $n"))
  return PhaseParticles(positions, r, n, unwrapped ? PointSet(copy(point_positions(positions))) : nothing)
end

# The number of particles of a set, zero for an absent one.
_count(::Nothing) = 0
_count(particles::PhaseParticles) = npoints(particles.positions)


"""
    ParticleTraversal(domain, particles; automatic = true)

Build the memory-locality order in which a field is gathered at a set of particles: a
`PointTraversalOrder`
over the [`PhaseParticles`](@ref) `particles` on the grid of `domain` (a [`FixedDomain`](@ref)), with the working storage
that lets it be rebuilt in place. Particles seeded at random, or mixed by the flow, visit the
grid in no order at all, so each interpolation stencil is a cache miss; visiting them
tile-by-tile turns the gather into a sweep, and `GBGPeriodicFields`' `interpolate!` accepts such an
order through its `traversal` keyword. The order only reorders the visits — it changes no value,
so a run with and without it produces to the last bit-identical trajectories and samples.

A run builds one for you, one for each set of particles, as the `traversal_mode` of its
[`DNS`](@ref GBGCloudPhysics.Generator.DNS) model says: under `:automatic` it builds the order from
the particles' positions at the start and rebuilds it each time they move, so the order is always
that of the current positions, and a run continued from a state visits its particles in the same
order as the run that reached it.
A caller's own gather takes it through the `traversal` keyword of
[`interpolate_at_particles!`](@ref); on a run, those are `sim.traversals.droplets`,
`.ice` and `.tracers`.

# Arguments

- `domain` — the `FixedDomain` whose grid the tiles are laid over.
- `particles` — the [`PhaseParticles`](@ref) whose positions are ordered; the order is sized to
  their count and built from their current positions.
- `automatic = true` — whether a run rebuilds the order every iteration (`true`) or leaves the
  rebuilding to the caller, through [`rebuild_traversal!`](@ref) (`false`). A rebuild costs a small
  fraction of the gather it accelerates, so every iteration is the default; a stale order is never
  wrong, only progressively less useful as the flow mixes the particles away from it.

!!! note "One order serves every gather of the step"
    `GBGPeriodicFields` accepts any same-length order for a point set of the same count, so the one
    order built from a set's positions is also passed to the gather at the predicted positions
    a predictor–corrector step makes; those sit a step's displacement from the particles, well inside the
    tiles the order groups.

# Fields
- `order` — the `PointTraversalOrder`: one `Int32` index per particle, a permutation of the visits.
- `working storage` — the
  `PointTraversalOrderScratch`
  the in-place rebuild sorts in: the per-particle tile keys and the per-tile counts and offsets.
- `automatic` — whether a run rebuilds the order every iteration.
"""
struct ParticleTraversal{O, S}
  order::O           # PointTraversalOrder — the Int32 permutation the gathers visit the particles in
  scratch::S         # PointTraversalOrderScratch — the counting-sort working storage of the in-place rebuild
  automatic::Bool    # a run rebuilds every iteration (true), or the caller does through rebuild_traversal!
end


# Built through the in-place rebuild with the working storage the run keeps: the allocating
# `point_traversal_order` would make a second, temporary sorting working storage beside it. The identity
# permutation is the starting order the rebuild overwrites.
function ParticleTraversal(domain::FixedDomain, particles::PhaseParticles; automatic::Bool = true)
  coordinates = point_positions(particles.positions)
  scratch = PointTraversalOrderScratch(domain.grid, particles.positions)
  identity = similar(coordinates, Int32, size(coordinates, 1))
  identity .= Int32(1):Int32(length(identity))
  order = point_traversal_order!(PointTraversalOrder(identity), domain.grid, particles.positions, scratch)
  return ParticleTraversal(order, scratch, automatic)
end


"""
    rebuild_traversal!(traversal, domain, particles) -> traversal

Rebuild a traversal order from the current positions of `particles`, in place.

# Arguments
- `traversal` — the [`ParticleTraversal`](@ref) to rebuild.
- `domain` — the [`FixedDomain`](@ref) whose grid the order is taken on.
- `particles` — the [`PhaseParticles`](@ref) whose positions are ordered.

Call it from a loop written by hand, at whatever cadence you choose; a run under `traversal_mode = :automatic`
rebuilds its own each time the particles move, so there the call is never needed. The rebuild allocates nothing
at the particle scale.
"""
function rebuild_traversal! end

# The order a gather hands to the field library: the `traversal` keyword takes the `ParticleTraversal`
# itself, or `nothing` for a gather in particle order.
_order(::Nothing) = nothing
_order(traversal::ParticleTraversal) = traversal.order


function rebuild_traversal!(traversal::ParticleTraversal, domain::FixedDomain, particles::PhaseParticles)
  point_traversal_order!(traversal.order, domain.grid, particles.positions, traversal.scratch)
  return traversal
end


"""
    interpolate_at_particles!(out, field, particles, interpolation_scheme;
                              traversal = nothing) -> out

Sample a physical field at the current positions of a set of particles. This is how a field is gathered along the
trajectories; what is then accumulated over those values is the caller's own analysis.

# Arguments
- `out` — the point-value buffer written: a
  `VectorPointValues` for the
  velocity, a `ScalarPointValues`
  for the scalar ``\\varphi``.
- `field` — the field in physical representation.
- `particles` — the [`PhaseParticles`](@ref) whose positions are used.
- `interpolation_scheme` — the `GBGPeriodicFields` grid-to-point scheme: `CatmullRom`, the narrow
  ``C^1`` scheme a run uses by default, or a wider `LalescuSpline` or `LagrangeSpline`, of higher
  smoothness or order, useful for derivative-sensitive readouts such as acceleration statistics.
- `traversal = nothing` — a [`ParticleTraversal`](@ref) built over `particles`, to gather in its
  memory-locality order; `nothing` gathers in particle order, with identical values.
"""
function interpolate_at_particles!(out, field, particles::PhaseParticles, interpolation_scheme; traversal = nothing)
  interpolate!(out, field, particles.positions, interpolation_scheme; traversal = _order(traversal))
  return out
end


"""
    unwrapped_positions(particles)

Return the *unwrapped* positions of the [`PhaseParticles`](@ref) `particles`, as a
`PointSet` — the trajectory with its
winding kept, each coordinate the literal sum of every displacement since seeding, never reduced to
the periodic box. These are the positions a mean-square-displacement or dispersion diagnostic
needs: those are functions of the displacement ``\\boldsymbol{X}(t) - \\boldsymbol{X}(0)``, with
``\\boldsymbol{X}`` a particle's position, which box-wrapped
positions cannot supply across a crossing. Accumulating such statistics over them — on the raw
per-particle array `GBGPeriodicFields`'
`point_positions` extracts —
is the caller's analysis.

The unwrapped positions exist only when the set was built with `unwrapped = true`; reading
an untracked set throws an `ArgumentError` (which is why this throwing read exists while the plain
state is read straight off the struct's fields). The wrapped positions remain the dynamical state either
way — the dynamics always advance wrapped, since a coordinate that grows with winding loses
absolute floating-point resolution, while the unwrapped positions only ever feed differences,
whose *relative* accuracy the growth does not touch.
"""
function unwrapped_positions(particles::PhaseParticles)
  particles.unwrapped_positions === nothing &&
    throw(ArgumentError("this particle set carries no unwrapped positions: build it with " *
                        "`unwrapped = true` to track winding alongside the wrapped positions"))
  return particles.unwrapped_positions
end


"""
    new_vector_point_values(particles)

Allocate a `VectorPointValues` of
shape `(N, 3)`, with `N` the number of particles in the [`PhaseParticles`](@ref) `particles`, as
the `out` of [`interpolate_at_particles!`](@ref) when sampling the velocity at them.
"""
new_vector_point_values(particles::PhaseParticles) = VectorPointValues(similar(point_positions(particles.positions)))

"""
    new_scalar_point_values(particles)

Allocate a `ScalarPointValues` of
length ``N``, the number of particles in the [`PhaseParticles`](@ref) `particles`, for use as the `out` of
[`interpolate_at_particles!`](@ref) when sampling the scalar ``\\varphi`` at the particle positions.
"""
new_scalar_point_values(particles::PhaseParticles) =
  ScalarPointValues(similar(point_positions(particles.positions),
                            eltype(point_positions(particles.positions)),
                            npoints(particles.positions)))


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The trail: a fixed number of cached values used as a ring. Nothing is ever copied from cached value to cached value — a
# new sample is written into the cached value after the newest, which is the oldest once the ring is full.
# A cached value is readable exactly while it lies in the index range `1 - filled : 0`; a cached value outside it
# (never filled, or handed out to be written) is reachable by no public call.

"""
    ParticleTrail(allocator, particles, capacity)

Build a trail of the last few samples of one quantity at the particles, each kept with its
simulation time: the record a time derivative along the trajectories is computed from
([`time_derivative!`](@ref)). A *sample* is the quantity's value at every particle together with its
time. The trail keeps at most `capacity` of them, and adding one to a full trail drops the oldest:
it serves derivatives, and a long history is the caller's to keep, more sparsely.

# Arguments
- `allocator` — a function of `particles` that returns one fresh point-values object:
  [`new_scalar_point_values`](@ref) or [`new_vector_point_values`](@ref). It is called `capacity`
  times, so the trail owns all of its storage and adding a sample allocates nothing.
- `particles` — the [`PhaseParticles`](@ref) the values are sized to.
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
    interpolate_at_particles!(value, field, particles, CatmullRom)
end
```

The trails a run keeps for the velocity at each set of particles, read through
[`velocity_at_droplets_trail`](@ref GBGCloudPhysics.Cache.velocity_at_droplets_trail) and its two
siblings, are filled by the run alone and refuse `push!`.

# Examples
The scalar along the trajectories and its rate of change, sampled once per iteration:

```julia
tracers = sim.state.tracers
scheme = sim.generator.interpolation_scheme
trail = ParticleTrail(new_scalar_point_values, tracers, 3)
rate = new_scalar_point_values(tracers)
run!(sim) do s
    push!(trail, current_time(s)) do value
        interpolate_at_particles!(value, scalar_physical(s.cache), tracers, scheme)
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

function _new_trail(allocator, particles::PhaseParticles, capacity::Integer, cache_owned::Bool)
  capacity >= 1 ||
    throw(ArgumentError("`capacity` must be at least 1, got $capacity: a trail holds at least " *
                        "its newest sample"))
  first_slot = allocator(particles)
  first_slot isa AbstractPointValues ||
    throw(ArgumentError("`allocator(particles)` must return a `GBGPeriodicFields` point-values " *
                        "object — pass `new_scalar_point_values` or `new_vector_point_values`; " *
                        "it returned a $(typeof(first_slot))"))
  values = typeof(first_slot)[first_slot]
  for _ in 2:capacity
    push!(values, allocator(particles))
  end
  return ParticleTrail(values, zeros(Float64, capacity), 0, 0, cache_owned,
                       zeros(Float64, capacity), zeros(Float64, capacity, capacity))
end

ParticleTrail(allocator, particles::PhaseParticles, capacity::Integer) =
  _new_trail(allocator, particles, capacity, false)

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
                        "your own with `ParticleTrail(allocator, particles, capacity)`"))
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
# Display (the convention is stated once, at `SimulationDomain`'s display section). A particle set
# is its positions through the field library's `show` (count, element type, storage), whether it
# carries radii, and the unwrapped record, which the unwrapped read refuses on — through its own
# display when kept, `no unwrapped positions` when not.

function Base.show(io::IO, particles::PhaseParticles)
  print(io, "PhaseParticles(", particles.positions, particles.r === nothing ? ", no radii" : ", radii")
  isnothing(particles.unwrapped_positions) ? print(io, ", no unwrapped positions") :
    print(io, ", unwrapped_positions ", particles.unwrapped_positions)
  print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", particles::PhaseParticles)
  row(name, value) = print(io, "\n  ", rpad(name, 22), value)
  print(io, "PhaseParticles")
  row("positions", particles.positions)
  row("r", particles.r === nothing ? "nothing (empty tracers)" : summary(particles.r))
  row("unwrapped_positions", something(particles.unwrapped_positions, "nothing (no unwrapped positions)"))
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
    DNSState(velocity_spectral, scalar_spectral,
             velocity_forcing_state, scalar_forcing_state,
             droplets, ice, tracers, mean_s_w, h, u_vert)

The state a DNS advances: the velocity ``\\hat{\\boldsymbol{u}}`` and the fluctuation of the
supersaturation over water ``\\hat{s}_\\text{w}'`` in spectral representation, the evolving state
of each forcing, the three sets of particles, the mean supersaturation over water
``\\langle s_\\text{w} \\rangle``, the height ``h`` [m] the box has risen since the run's start,
and the updraft ``u_\\text{vert}`` [m/s] lifting it. The supersaturation at a point is the mean
plus the fluctuation there; the fluctuation's mean (its zero mode) is zero. The velocity and the
fluctuation in physical representation are recovered into the run's cache at the end of every
step, never held here. A step advances the fields and the radii in place and writes the mean and
the height.

The mean supersaturation is never stepped: after every step it is the closed form of the
supersaturation budget at the new radii and height.

# Fields
- `velocity_spectral`, `scalar_spectral` — the two fields in spectral representation, the second
  the fluctuation of the supersaturation over water.
- `velocity_forcing_state`, `scalar_forcing_state` — the state a forcing carries from step to
  step, or `nothing` for a forcing without one.
- `droplets`, `ice` — the droplets and the ice particles, each a [`PhaseParticles`](@ref) with
  radii, or `nothing` when the box holds none.
- `tracers` — the empty tracers, a [`PhaseParticles`](@ref) with `r = nothing`, or `nothing`
  when the run carries none.
- `mean_s_w`, `h`, `u_vert` — the mean supersaturation over water, the height [m] and the updraft
  [m/s].
"""
mutable struct DNSState{UH, PH, VF, SF, W, I, TR, T}
  const velocity_spectral      :: UH
  const scalar_spectral        :: PH
  const velocity_forcing_state :: VF
  const scalar_forcing_state   :: SF
  const droplets               :: W
  const ice                    :: I
  const tracers                :: TR
  mean_s_w                     :: T
  h                            :: T
  u_vert                       :: T
end


#####################################################
#                  The descriptions                 #
#####################################################

# A run is started from descriptions of what there is, one per constituent, each either the
# statistics to draw from or the data itself; they hold plain numbers and arrays, and the state's
# records built from them are the run's storage, in its element type. They live here because the
# states' seeding constructors below take them.

"""
    GasPhase(; s_w, u_vert = 0, h = 0, var_s_w = nothing, fluct_s_w = nothing,
             number_of_tracers = nothing)

The air at the start of a run: its mean supersaturation over water `s_w`, its updraft velocity
`u_vert` [m/s], the height `h` [m] it starts at, counted from the reference state at which the
coefficients are evaluated, and — on the models that resolve them — its supersaturation
fluctuations about the mean. `s_w` is an initial value that evolves, distinct from the reference
`s_w_0` of [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions) the equations are
linearized about.

The arguments are:
- `s_w` — the initial mean supersaturation over water; finite.
- `u_vert` — the updraft velocity [m/s]; finite, `0` for none.
- `h` — the starting height [m]; finite.
- `var_s_w` — the variance ``\\sigma_{s_\\text{w}}^2`` the fluctuations are drawn at: on the
  nonstationary Langevin model the initial spread of the air's sample; positive. The stationary
  model, whose variance is the model's, accepts it only equal to the model's.
- `fluct_s_w` — the fluctuations themselves, instead of `var_s_w`: on the nonstationary Langevin
  model a vector, the air's sample, which is how a start that is not Gaussian is given; on a
  direct numerical simulation a `ScalarFieldPhysical` on the model's grid. Its mean must be zero
  to round-off, the mean being `s_w`.
- `number_of_tracers` — the size of the air's sample on the nonstationary Langevin model, at least
  2: how many empty tracers sample the fluctuations. Left out when `fluct_s_w` gives the sample.

At most one of `var_s_w` and `fluct_s_w` is given. A model refuses what it cannot hold: the parcel
model refuses both and `number_of_tracers`, the stationary model `fluct_s_w` and
`number_of_tracers`, a direct numerical simulation `var_s_w` and `number_of_tracers`.

# Examples
```julia
GasPhase(s_w = 0.0)                               # saturated over water, still
GasPhase(s_w = -0.01, u_vert = 1.0)               # 1 % subsaturated, rising at 1 m/s

# the air's sample on the nonstationary Langevin model: 1000 tracers at a 2 % spread
GasPhase(s_w = 0.0, var_s_w = 0.02^2, number_of_tracers = 1000)
```
"""
struct GasPhase{V, F, N}
  s_w               :: Float64
  u_vert            :: Float64
  h                 :: Float64
  var_s_w           :: V
  fluct_s_w         :: F
  number_of_tracers :: N
end
function GasPhase(; s_w, u_vert = 0, h = 0, var_s_w = nothing, fluct_s_w = nothing, number_of_tracers = nothing)
  isfinite(s_w) || throw(ArgumentError("`s_w` must be finite, got $s_w"))
  isfinite(u_vert) || throw(ArgumentError("`u_vert` must be a finite velocity [m/s], got $u_vert"))
  isfinite(h) || throw(ArgumentError("`h` must be a finite height [m], got $h"))
  var_s_w === nothing || (isfinite(var_s_w) && var_s_w > 0) ||
    throw(ArgumentError("`var_s_w` must be a positive, finite variance, got $var_s_w"))
  var_s_w === nothing || fluct_s_w === nothing ||
    throw(ArgumentError("give the air's fluctuations once: `var_s_w` to draw them, or `fluct_s_w` itself"))
  number_of_tracers === nothing || (number_of_tracers isa Integer && number_of_tracers ≥ 2) ||
    throw(ArgumentError("`number_of_tracers` must be a whole number of at least 2 (a variance needs two), got $number_of_tracers"))
  if fluct_s_w isa AbstractVector
    length(fluct_s_w) ≥ 2 || throw(ArgumentError("the air's sample `fluct_s_w` must hold at least 2 values (a variance needs two)"))
    all(isfinite, fluct_s_w) || throw(ArgumentError("the air's sample `fluct_s_w` must hold finite values"))
    _zero_mean(fluct_s_w) ||
      throw(ArgumentError("the air's sample `fluct_s_w` has the mean $(mean(fluct_s_w)), not zero: the mean is the air's `s_w`, " *
                          "and `fluct_s_w` the fluctuation about it; give `s_w = s_w + mean(fluct_s_w)` and the sample less its mean"))
    number_of_tracers === nothing || number_of_tracers == length(fluct_s_w) ||
      throw(ArgumentError("`number_of_tracers` = $number_of_tracers disagrees with the $(length(fluct_s_w)) values of `fluct_s_w`; give one or the other"))
    number_of_tracers = length(fluct_s_w)
  end
  return GasPhase(Float64(s_w), Float64(u_vert), Float64(h), var_s_w === nothing ? nothing : Float64(var_s_w),
                  fluct_s_w, number_of_tracers === nothing ? nothing : Int(number_of_tracers))
end

# A sample's mean is zero to round-off: within a few ulps of its mean magnitude per halving of the
# pairwise sum.
_zero_mean(x::AbstractVector) = abs(mean(x)) ≤ 64 * eps(float(eltype(x))) * mean(abs, x)

"""
    CondensedPhase(; n, r, fluct_s_w = nothing, positions = nothing,
                   number_of_particles = nothing)

A population of droplets or of ice at the start of a run: its number concentration `n` [m⁻³] and
its radii `r` [m], given as one radius every particle has or as the radii themselves, one per
particle, equally weighted. The models that follow individual particles also take where in the
air each particle sits: a direct numerical simulation its `positions`, a Langevin model the
supersaturation fluctuation `fluct_s_w` it starts in; left out, a particle is placed at random.

The arguments are:
- `n` — the number concentration [m⁻³]; positive and finite.
- `r` — one radius [m] for every particle, or a vector of radii; non-negative and finite, a
  radius of `0` a particle that starts evaporated.
- `fluct_s_w` — the supersaturation fluctuation each particle starts in, a vector, on the
  Langevin models; paired with a vector of radii particle by particle.
- `positions` — the particles' positions, a `PointSet` in the box, on a direct numerical
  simulation; `nothing` for uniform in the box.
- `number_of_particles` — how many particles the run represents the phase by; equal to the
  number of the radii, fluctuations or positions given. Left out, it is the number of particles in
  the box on a direct numerical simulation (``n V`` rounded), and refused on a Langevin model
  given one radius, which has no volume to count in.

A model refuses what it cannot hold: the parcel model a vector of radii (one radius in their
place would keep the water and change the sink), `fluct_s_w` and `positions`; the Langevin models
`positions`; a direct numerical simulation `fluct_s_w`.

# Examples
```julia
CondensedPhase(n = 20e6, r = 5e-6)                # 20 cm⁻³ of 5 μm
CondensedPhase(n = 20e6, r = 5e-6, number_of_particles = 1000)   # sampled 1000 times
CondensedPhase(n = 20e6, r = 4e-6 .+ 2e-6 .* rand(1000))         # the radii themselves
```
"""
struct CondensedPhase{R, F, P, N}
  n                   :: Float64
  r                   :: R
  fluct_s_w           :: F
  positions           :: P
  number_of_particles :: N
end
function CondensedPhase(; n, r, fluct_s_w = nothing, positions = nothing, number_of_particles = nothing)
  isfinite(n) && n > 0 || throw(ArgumentError("`n` must be a positive, finite concentration [m⁻³], got $n; an absent phase is `nothing`"))
  if r isa AbstractVector
    isempty(r) && throw(ArgumentError("`r` given as the radii themselves must hold at least one"))
    all(x -> isfinite(x) && x ≥ 0, r) || throw(ArgumentError("`r` must hold non-negative, finite radii [m]"))
  else
    isfinite(r) && r ≥ 0 || throw(ArgumentError("`r` must be a non-negative, finite radius [m], got $r (a phase that starts at zero starts evaporated)"))
  end
  fluct_s_w === nothing || (fluct_s_w isa AbstractVector && !isempty(fluct_s_w) && all(isfinite, fluct_s_w)) ||
    throw(ArgumentError("`fluct_s_w` must be a vector of finite fluctuations, one per particle"))
  positions === nothing || positions isa PointSet ||
    throw(ArgumentError("`positions` must be a `PointSet`, got a $(typeof(positions))"))
  counts = Tuple{String, Int}[]
  r isa AbstractVector && push!(counts, ("radii `r`", length(r)))
  fluct_s_w === nothing || push!(counts, ("fluctuations `fluct_s_w`", length(fluct_s_w)))
  positions === nothing || push!(counts, ("positions", npoints(positions)))
  number_of_particles === nothing || (number_of_particles isa Integer && number_of_particles ≥ 1) ||
    throw(ArgumentError("`number_of_particles` must be a whole number of at least 1, got $number_of_particles"))
  number_of_particles === nothing || push!(counts, ("`number_of_particles`", Int(number_of_particles)))
  all(c -> c[2] == counts[1][2], counts) ||
    throw(ArgumentError("the phase states different numbers of particles: " *
                        join(("$(c[2]) by the $(c[1])" for c in counts), ", ") * "; give them one per particle"))
  count = isempty(counts) ? nothing : counts[1][2]
  return CondensedPhase(Float64(n), r isa AbstractVector ? Vector{Float64}(r) : Float64(r),
                        fluct_s_w === nothing ? nothing : Vector{Float64}(fluct_s_w), positions, count)
end

"""
    Tracers(; positions = nothing, number_of_particles = nothing)

The empty tracers of a direct numerical simulation, the air's instruments: Lagrangian particles
without a condensed phase that the flow carries and that measure the velocity and the
supersaturation along their paths without changing them. Exactly one of the two is given: their
`positions`, a `PointSet` in the box, or their number, `number_of_particles`, to draw them
uniformly in the box.

# Examples
```julia
Tracers(number_of_particles = 1000)
```
"""
struct Tracers{P}
  positions           :: P
  number_of_particles :: Int
end
function Tracers(; positions = nothing, number_of_particles = nothing)
  (positions === nothing) == (number_of_particles === nothing) &&
    throw(ArgumentError("give the tracers' `positions` or their `number_of_particles`, exactly one of the two"))
  positions === nothing || positions isa PointSet ||
    throw(ArgumentError("`positions` must be a `PointSet`, got a $(typeof(positions))"))
  number_of_particles === nothing || (number_of_particles isa Integer && number_of_particles ≥ 1) ||
    throw(ArgumentError("`number_of_particles` must be a whole number of at least 1, got $number_of_particles"))
  return Tracers(positions, positions === nothing ? Int(number_of_particles) : npoints(positions))
end

# ————————————————————————————————————————————————————————————————————————————————————————————————
# The seeding constructors: a description lowered to the state's record of it, in the run's type.

# The radii of a phase's sample: the radii given, or the one radius copied `count` times.
function _sample_radii(phase::CondensedPhase, count, ::Type{T}, who) where {T}
  phase.r isa AbstractVector && return Vector{T}(phase.r)
  count === nothing &&
    throw(ArgumentError("the phase gives one radius for every particle, and $who has no volume to count them in: " *
                        "give its `number_of_particles`"))
  return fill(T(phase.r), count)
end

"""
    PhaseSample(phase::CondensedPhase; var_s_w = nothing, fluct_s_w = nothing, rng,
                element_type = Float64)
    PhaseSample(air::GasPhase; rng, element_type = Float64)

A Langevin model's sample of a phase, built from its description. For a
[`CondensedPhase`](@ref): its radius copied `number_of_particles` times, or its radii themselves,
and each particle's fluctuation — the phase's own `fluct_s_w` when it states them; else drawn
Gaussian at the variance `var_s_w`; else picked from the air's sample `fluct_s_w`, each particle
one entry, independently and with equal probability. Exactly one of the two keywords is given.
For the [`GasPhase`](@ref): the air's sample of the nonstationary model, `r` and `n` `nothing`:
`number_of_tracers` values drawn at the air's `var_s_w` with their sample mean removed, or the
air's given `fluct_s_w` itself.
"""
function PhaseSample(phase::CondensedPhase; var_s_w = nothing, fluct_s_w = nothing, rng::AbstractRNG,
                     element_type::Type{T} = Float64) where {T}
  (var_s_w === nothing) == (fluct_s_w === nothing) &&
    throw(ArgumentError("give the fluctuations the particles are drawn from: `var_s_w` or the air's sample `fluct_s_w`, exactly one"))
  phase.positions === nothing ||
    throw(ArgumentError("a Langevin model follows no positions: give the phase without `positions`"))
  r = _sample_radii(phase, phase.number_of_particles, T, "a Langevin model")
  N = length(r)
  fluct = phase.fluct_s_w !== nothing ? Vector{T}(phase.fluct_s_w) :
          var_s_w !== nothing ? T(sqrt(Float64(var_s_w))) * randn(rng, T, N) :
          T.(fluct_s_w[rand(rng, 1:length(fluct_s_w), N)])
  return PhaseSample(r, fluct, T(phase.n))
end

function PhaseSample(air::GasPhase; rng::AbstractRNG, element_type::Type{T} = Float64) where {T}
  air.fluct_s_w !== nothing && return PhaseSample(nothing, Vector{T}(air.fluct_s_w), nothing)
  (air.var_s_w === nothing || air.number_of_tracers === nothing) &&
    throw(ArgumentError("the air's sample is drawn at its `var_s_w` with `number_of_tracers` values, or given as `fluct_s_w`: " *
                        "give `var_s_w` and `number_of_tracers`, or `fluct_s_w`"))
  fluct = T(sqrt(air.var_s_w)) * randn(rng, T, air.number_of_tracers)
  return PhaseSample(nothing, fluct .- mean(fluct), nothing)
end

"""
    PhaseParticles(domain, phase; unwrapped = false, rng)

A direct numerical simulation's particles of one phase on `domain`, built from its description, a
[`CondensedPhase`](@ref) or the [`Tracers`](@ref): their positions as given, or drawn uniformly in
the box from `rng`; for a condensed phase its radius copied over the particles, or its radii
themselves, and its concentration. The number of particles is the description's, or for a
condensed phase that states none the number in the box, ``n V`` rounded. `unwrapped` keeps the
unwrapped positions as well.
"""
function PhaseParticles(domain::FixedDomain, phase::Union{CondensedPhase, Tracers}; unwrapped::Bool = false,
                        rng::AbstractRNG)
  T = _real_type(domain)
  if phase isa CondensedPhase
    phase.fluct_s_w === nothing ||
      throw(ArgumentError("a direct numerical simulation resolves the supersaturation at the particles' positions: " *
                          "give the phase without `fluct_s_w`"))
    count = phase.number_of_particles
    if count === nothing
      physical = phase.n * prod(Float64.(domain.grid.domain_size))
      count = round(Int, physical)
      count ≥ 1 ||
        throw(ArgumentError("the box holds n V = $physical particles of this phase, fewer than one: " *
                            "give its `number_of_particles`, or a larger box"))
    end
    r = _sample_radii(phase, count, T, "")
  else
    count = phase.number_of_particles
    r = nothing
  end
  positions = phase.positions === nothing ? _uniform_positions(domain, count, rng) :
              PointSet(copyto!(domain.array_family{T}(undef, count, 3), point_positions(phase.positions)))
  radii = r === nothing ? nothing : copyto!(domain.array_family{T}(undef, length(r)), r)
  return PhaseParticles(positions, radii, phase isa CondensedPhase ? T(phase.n) : nothing; unwrapped)
end

# Positions uniform in the box, drawn on the host so one seed gives the same positions on every
# backend.
function _uniform_positions(domain::FixedDomain, count::Integer, rng::AbstractRNG)
  T = _real_type(domain)
  host = Array{T}(undef, count, 3)
  rand!(rng, host)
  host .*= T(domain.grid.domain_size[1])
  return PointSet(copyto!(domain.array_family{T}(undef, count, 3), host))
end

# The mean cubed radius of a set of droplets or ice particles, for the records and the oracles: a
# method of the observable on the DNS particles.
mean_cubed_radius(particles::PhaseParticles) = mean(x -> x^3, particles.r)

# ————————————————————————————————————————————————————————————————————————————————————————————————
# The HDF5 pair: generics here, methods in the package's HDF5 extension (HT's arrangement).

"""
    write_state(parent, name, state)

Write `state` — a [`ParcelState`](@ref), a [`LangevinState`](@ref) or a [`DNSState`](@ref) — under
`parent` (an open HDF5 file or group) as one HDF5 group named `name`: every number and array the
state holds, in its own element type, each absent phase, absent tracers and an absent
supersaturation field left out. A direct numerical simulation's fields are written in spectral
representation, its particle sets by their positions (and unwrapped positions, when tracked), radii
and concentrations, and the forcings' evolving states with them. Available once the `HDF5` package
is loaded; opening and closing the file is the caller's.

Returns the created group. Read it back with [`read_state`](@ref).
"""
function write_state end

"""
    read_state(parent, name)
    read_state(parent, name, domain)

Rebuild the state that [`write_state`](@ref) wrote under `parent` as the group `name`: a
[`ParcelState`](@ref) or a [`LangevinState`](@ref) from the first form, a [`DNSState`](@ref) from
the second, its fields and particles allocated on the storage backend of `domain` (a
[`FixedDomain`](@ref GBGCloudPhysics.SimulationDomain.FixedDomain)), which must agree with the file
in grid and element type. A group that `write_state` did not write, a state the form does not
read, or a domain that disagrees is refused with an `ArgumentError`. A state read back continues a
run as any state does, through `Simulation(model; conditions, state)`; a run restored whole is
[`read_simulation`](@ref GBGCloudPhysics.SimulationRun.read_simulation)'s. Available once the
`HDF5` package is loaded.
"""
function read_state end

end # module State
