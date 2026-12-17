# State — the DNS realization of the Mori–Zwanzig State role: `ResolvedFields` (the evolving spectral
# velocity and scalar — the single source of truth; the physical fields are recovered from it, never
# held in the state) and the random initial conditions that seed a run. The physical representations
# are recovered where they are consumed — through the source-preserving four-argument form of PF's `to_physical!`
# (the state is never consumed; PF decision 64) and, for the vorticity, `Observables.vorticity_physical!`
# — and land in `Cache` (`ObservablesCache`); the per-step scratch lives with the scheme
# (`IntegratorBuffers` in `Propagator`). Everything is sized to a `Domain` from `SimulationDomain`.

"""
    FieldState

This module holds the evolving state a run advances, and seeds it:
- [`ResolvedFields`](@ref) — the evolving velocity and scalar in spectral representation, and any
  forcing's evolving state. This is the single source of truth: the physical fields are recovered from
  it and never held in the state.
- [`random_solenoidal_velocity_spectral!`](@ref) and [`random_scalar_spectral!`](@ref) — the random
  initial conditions (a divergence-free velocity, a mean-zero scalar) that seed it.

All of them are sized to a [`Domain`](@ref).

The recoveries do not disturb the state. An inverse transform consumes the coefficients it runs from,
which is a property of the FFT backends rather than a choice, so a naive recovery would destroy the
state it read. Recovery therefore goes through the four-argument
`to_physical!`, whose extra
argument is a working field the transform consumes in the state's place; the vorticity comes from
[`vorticity_physical!`](@ref GBGCloudPhysics.FieldObservables.vorticity_physical!) instead. The
recovered values are deposited into the
[`ObservablesCache`](@ref GBGCloudPhysics.FieldCache.ObservablesCache).
"""
module FieldState

using GBGPeriodicFields
using Random
using ..FieldObservables: kinetic_energy as measure_kinetic_energy,
                     scalar_variance as measure_scalar_variance
using ..FieldDomain: Domain, max_retained_wavenumber, new_vector_field_spectral, new_vector_field_physical,
                          new_scalar_field_spectral, new_scalar_field_physical, _real_type

export ResolvedFields, random_solenoidal_velocity_spectral!, random_scalar_spectral!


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
[`ObservablesCache`](@ref GBGCloudPhysics.FieldCache.ObservablesCache).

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
  [`initial_forcing_state`](@ref GBGCloudPhysics.FieldForcing.initial_forcing_state) creates
  it and its [`prepare_forcing!`](@ref GBGCloudPhysics.FieldForcing.prepare_forcing!) advances it
  once per step; it is `nothing` for a forcing without one, which is every forcing but
  [`StochasticOU`](@ref GBGCloudPhysics.FieldForcing.StochasticOU), whose state is a
  [`StochasticOUState`](@ref GBGCloudPhysics.FieldForcing.StochasticOUState). A stochastic forcing's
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

end # module FieldState
