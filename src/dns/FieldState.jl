# State — the DNS realization of the Mori–Zwanzig State role: `ResolvedFields` (the evolving spectral
# velocity and scalar — the single source of truth; the physical fields are recovered from it, never
# held in the state) and the random initial conditions that seed a run. The physical representations
# are recovered where they are consumed — through the source-preserving four-argument form of PF's `to_physical!`
# (the state is never consumed; PF decision 64) and, for the vorticity, `Observables.vorticity_physical!`
# — and land in `Cache` (`ObservablesCache`); the per-step scratch lives with the scheme
# (`IntegratorBuffers` in `Propagator`). Everything is sized to a `Domain` from `SimulationDomain`.

"""
    FieldState

The evolving state a run advances, and how it is seeded:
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


# The seeded spectrum peaks at κ_p/√2; a peak at or beyond the retained band's edge puts most of
# the pre-rescale seed into shells the dealias mask holds empty — the energy rescale then inflates
# what little survives, and the run starts from a field nothing like the envelope's shape. The
# forcing-band warning's sibling (owner-ruled 2026-08-24).
function _warn_envelope_beyond_cutoff(domain, envelope_wavenumber)
  κ_max = max_retained_wavenumber(domain)
  peak = envelope_wavenumber / sqrt(2)
  peak >= κ_max &&
    @warn "the seed's spectrum peak κ_p/√2 = $peak sits at or beyond the dealias cutoff " *
          "$κ_max: most of the drawn field lies in masked shells, and the energy rescale will " *
          "amplify the retained residue. Lower `envelope_wavenumber` well below the cutoff."
  return nothing
end


"""
    ResolvedFields(domain; scalar = false)
    ResolvedFields(velocity_spectral, scalar_spectral,
                   modeled = (velocity_forcing = nothing, scalar_forcing = nothing))

The record of what a run advances: the evolving fields in spectral representation — the single
source of truth — and the evolving state of any forcing that carries one. The velocity, vorticity, and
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
- `modeled` — the forcing states, in the second form. The first form, and the second without it,
  leave it empty; a `Simulation` fills it from its forcings, starting any forcing state the record does not already carry.

# Fields
- `velocity_spectral` — the velocity in spectral representation, ``\\hat{\\boldsymbol{u}}``.
- `scalar_spectral` — the scalar in spectral representation, ``\\hat\\varphi``, or `nothing` when the
  run carries no passive scalar.
- `modeled` — each forcing's evolving state:
  `(velocity_forcing = …, scalar_forcing = …)`. A forcing's
  [`initial_forcing_state`](@ref GBGCloudPhysics.FieldForcing.initial_forcing_state) creates the
  entry and its [`prepare_forcing!`](@ref GBGCloudPhysics.FieldForcing.prepare_forcing!) advances it
  once per step; it is `nothing` for a forcing without one, which is every strategy but
  [`StochasticOU`](@ref GBGCloudPhysics.FieldForcing.StochasticOU), whose entry is a
  [`StochasticOUState`](@ref GBGCloudPhysics.FieldForcing.StochasticOUState). A stochastic forcing's
  process lives here rather than in the forcing, so this record is the whole evolving state of the
  run: saving it saves everything that advances.
"""
struct ResolvedFields{UH, PH, MD<:NamedTuple{(:velocity_forcing, :scalar_forcing)}}
  velocity_spectral::UH          # û (spectral) — the resolved velocity, the single source of truth
  scalar_spectral::PH            # φ̂ (spectral), or nothing when the run carries no scalar
  modeled::MD                    # each forcing's evolving state (decision 23(c)), or nothing per field
end

const NO_FORCING_STATE = (velocity_forcing = nothing, scalar_forcing = nothing)

# The seeders' default envelope wavenumber κ_p, which `Simulation` forwards as its own default, so
# the two cannot drift apart: in the 2π box it puts the seed spectrum's peak, at κ_p/√2, on the
# largest scales.
const DEFAULT_ENVELOPE_WAVENUMBER = 2.0

ResolvedFields(velocity_spectral, scalar_spectral) =
  ResolvedFields(velocity_spectral, scalar_spectral, NO_FORCING_STATE)

ResolvedFields(domain::Domain; scalar::Bool = false) =
  ResolvedFields(new_vector_field_spectral(domain), scalar ? new_scalar_field_spectral(domain) : nothing)

# Display (the convention is stated once, at `SimulationDomain`'s display section). The two
# representations-of-record, each through the field library's own `show` — grid, element type,
# storage — which is exactly what a run checks a state against; the scalar's absence is said aloud,
# and a forcing state appears only when one is carried.
function Base.show(io::IO, state::ResolvedFields)
  print(io, "ResolvedFields(û ", state.velocity_spectral)
  isnothing(state.scalar_spectral) ? print(io, ", no scalar") : print(io, ", φ̂ ", state.scalar_spectral)
  isnothing(state.modeled.velocity_forcing) || print(io, ", velocity forcing state ", state.modeled.velocity_forcing)
  isnothing(state.modeled.scalar_forcing) || print(io, ", scalar forcing state ", state.modeled.scalar_forcing)
  print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", state::ResolvedFields)
  print(io, "ResolvedFields")
  print(io, "\n  velocity_spectral  û  ", state.velocity_spectral)
  print(io, "\n  scalar_spectral    φ̂  ", something(state.scalar_spectral, "nothing (no scalar)"))
  print(io, "\n  modeled            velocity forcing ", something(state.modeled.velocity_forcing, "nothing"),
        ", scalar forcing ", something(state.modeled.scalar_forcing, "nothing"))
end


# Standard normal noise drawn on the HOST, so a seed gives the same field on every backend (decision
# 107, which extends the forcing's rule of decision 90 to every draw). On the CPU the drawn
# array IS the noise field's storage; on a device it is moved into a device field. The first form saved
# a field-sized copy on the CPU (2026-10-01) and reaches no raw storage.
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
                                         envelope_wavenumber = 2.0, rng = default_rng())

Fill `û` (a velocity field in spectral representation) with a random, divergence-free velocity
``\\boldsymbol{u}`` concentrated at large scales, dealiased and rescaled so the kinetic energy
``\\tfrac{1}{2}\\langle\\lvert\\boldsymbol{u}\\rvert^{2}\\rangle`` equals the requested
`kinetic_energy`. The Leray–Helmholtz projection ``\\mathbb{P}`` enforces
``\\nabla\\cdot\\boldsymbol{u} = 0``.

# Arguments
- `û` — the velocity field in spectral representation to fill.
- `domain` — the [`Domain`](@ref) the field is generated on.
- `kinetic_energy` — the kinetic energy the seeded field is rescaled to.
- `envelope_wavenumber = 2.0` — the Gaussian envelope's characteristic wavenumber ``\\kappa_p``.
- `rng = default_rng()` — the random stream.

The velocity is concentrated at large scales by a Gaussian envelope
``\\exp\\bigl(-\\lvert\\boldsymbol{\\kappa}\\rvert^{2}/\\kappa_p^{2}\\bigr)`` on the mode
amplitudes, zeroed at ``\\boldsymbol{\\kappa} = \\boldsymbol{0}`` so the mean mode stays empty; its
characteristic wavenumber ``\\kappa_p`` is `envelope_wavenumber`. Because the envelope multiplies the
amplitudes, the shell-summed energy spectrum
``\\propto \\kappa^{2}\\exp\\bigl(-2\\kappa^{2}/\\kappa_p^{2}\\bigr)`` peaks at
``\\kappa_p/\\sqrt{2}``, not at ``\\kappa_p`` itself (the ``\\kappa^{2}`` is the shell's mode count).
Keep ``\\kappa_p`` well below the dealias cutoff: a value near or above it puts most of the
pre-rescale seed into shells the dealiasing truncation zeroes, and the seeder warns when the peak
``\\kappa_p/\\sqrt{2}`` reaches the cutoff.

The seed is a starting point for the warm-up, not an initial condition the package vouches for:
the field a run begins measuring is the one its warm-up has brought to stationarity.

Returns `û`.

!!! note "Seeding a running simulation invalidates the observables cache"
    The cache holds what the last
    [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) — the end-of-step write of the
    observables — left, so a seed written into a live run makes every cached observable wrong. Announce the change with
    [`fields_modified!`](@ref GBGCloudPhysics.FieldCache.fields_modified!), which advances the
    fields epoch — the cache's freshness counter — so cached reads throw rather than serve stale
    values, then restore the cache with `deposit!` before advancing again. The
    interval between the two calls is yours to close.
"""
function random_solenoidal_velocity_spectral!(û, domain::Domain, kinetic_energy::Real;
                                     envelope_wavenumber::Real = DEFAULT_ENVELOPE_WAVENUMBER,
                                     rng = Random.default_rng())
  T = _real_type(domain)
  _warn_envelope_beyond_cutoff(domain, envelope_wavenumber)
  noise = _host_noise(rng, T, domain, Val(1))
  to_spectral!(û, noise, domain.transform_plans)

  # The envelope is a radial symbol of |κ|², built as a lazy kernel (no field of coefficients); the
  # closure captures converted VALUES only — a captured `Type` is not a bitstype and a GPU launch
  # rejects it (PF's radial-kernel contract).
  # The envelope vanishes at κ = 0, which IS the mean removal: the κ = 0 coefficient of a field is
  # its spatial mean, so killing that mode leaves ⟨u⟩ = 0 with no physical-space pass. Without the
  # guard the Gaussian is exp(0) = 1 there and the seed carries a uniform mean flow — measured at
  # 13.5% of the seeded energy — which is not homogeneous isotropic turbulence, inflates u' and the
  # CFL speed, and sweeps every tracer. The scalar twin guards the same way.
  zero_value = zero(T)
  inverse_peak_squared = one(T) / T(envelope_wavenumber)^2
  envelope = radial_kernel(k2 -> ifelse(k2 > zero_value, exp(-inverse_peak_squared * k2), zero_value),
                           domain.multipliers)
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
                        "`kinetic_energy` cannot be realized. Lower `envelope_wavenumber` below " *
                        "the dealiasing cutoff, or raise the resolution."))
  multiply!(û, sqrt(T(kinetic_energy) / current_energy), û)
  return û
end


"""
    random_scalar_spectral!(φ̂, domain, scalar_variance; envelope_wavenumber = 2.0,
                            rng = default_rng())

Fill `φ̂` (the scalar ``\\varphi`` in spectral representation) with a random, mean-zero scalar
concentrated at large scales, dealiased and rescaled so the variance ``\\langle\\varphi^{2}\\rangle``
equals the requested `scalar_variance`. The mean vanishes by construction: the envelope is zeroed at
``\\boldsymbol{\\kappa}=\\boldsymbol{0}``, and that mode's coefficient *is* the spatial mean
``\\langle\\varphi\\rangle``.

# Arguments
- `φ̂` — the scalar field in spectral representation to fill.
- `domain` — the [`Domain`](@ref) the field is generated on.
- `scalar_variance` — the variance the seeded field is rescaled to.
- `envelope_wavenumber = 2.0` — the Gaussian envelope's characteristic wavenumber ``\\kappa_p``.
- `rng = default_rng()` — the random stream.

The scalar is concentrated at large scales by a Gaussian envelope
``\\exp\\bigl(-\\lvert\\boldsymbol{\\kappa}\\rvert^{2}/\\kappa_p^{2}\\bigr)`` on the mode
amplitudes — zeroed, as above, at the origin — whose characteristic wavenumber ``\\kappa_p`` is
`envelope_wavenumber`. Because the envelope multiplies the amplitudes, the shell-summed
scalar-variance spectrum ``\\propto \\kappa^{2}\\exp\\bigl(-2\\kappa^{2}/\\kappa_p^{2}\\bigr)``
peaks at ``\\kappa_p/\\sqrt{2}``, not at ``\\kappa_p`` itself (the ``\\kappa^{2}`` is the shell's
mode count). Keep ``\\kappa_p`` well below the dealias cutoff — a value near or above it puts most
of the pre-rescale seed into shells the dealiasing truncation zeroes, and the seeder warns when the peak
``\\kappa_p/\\sqrt{2}`` reaches the cutoff.

As for the velocity, the seed is a starting point for the warm-up, not an initial condition the
package vouches for.

Returns `φ̂`.

!!! note "Seeding a running simulation invalidates the observables cache"
    The cache holds what the last
    [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) — the end-of-step write of the
    observables — left, so a seed written into a live run makes every cached observable wrong. Announce the change with
    [`fields_modified!`](@ref GBGCloudPhysics.FieldCache.fields_modified!), which advances the
    fields epoch — the cache's freshness counter — so cached reads throw rather than serve stale
    values, then restore the cache with `deposit!` before advancing again. The
    interval between the two calls is yours to close.
"""
function random_scalar_spectral!(φ̂, domain::Domain, scalar_variance::Real;
                        envelope_wavenumber::Real = DEFAULT_ENVELOPE_WAVENUMBER,
                        rng = Random.default_rng())
  T = _real_type(domain)
  _warn_envelope_beyond_cutoff(domain, envelope_wavenumber)
  noise = _host_noise(rng, T, domain, Val(0))
  to_spectral!(φ̂, noise, domain.transform_plans)

  # Radial-symbol envelope, as for the velocity: a lazy kernel, value-only captures.
  # The envelope vanishes at κ = 0, which IS the mean removal: the κ = 0 coefficient of a field is
  # its spatial mean, so killing that mode leaves ⟨φ⟩ = 0 without a physical-space pass or the
  # reduction one would need to measure the mean.
  zero_value = zero(T)
  inverse_peak_squared = one(T) / T(envelope_wavenumber)^2
  envelope = radial_kernel(k2 -> ifelse(k2 > zero_value, exp(-inverse_peak_squared * k2), zero_value),
                           domain.multipliers)
  convolve!(φ̂, φ̂, convolve(envelope, domain.dealias))   # truncation folded in, as for the velocity

  current_variance = measure_scalar_variance(φ̂)          # ⟨φ²⟩ for a mean-zero field
  current_variance > 0 ||
    throw(ArgumentError("the seeded scalar has no variance to rescale: every mode was annihilated " *
                        "by the envelope and the dealiasing band together, so the requested " *
                        "`scalar_variance` cannot be realized. Lower `envelope_wavenumber` below " *
                        "the dealiasing cutoff, or raise the resolution."))
  multiply!(φ̂, sqrt(T(scalar_variance) / current_variance), φ̂)
  return φ̂
end



# ————————————————————————————————————————————————————————————————————————————————————————————————

end # module FieldState
