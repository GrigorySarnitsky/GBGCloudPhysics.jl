"""
    CloudDNS

The direct numerical simulation of a cloud parcel: the resolved turbulent velocity and
supersaturation fields of the `Field*` modules, with the droplets and ice particles carried through
them as Lagrangian particles that grow on the supersaturation they meet and give their
condensation back to the field. The velocity obeys the incompressible Navier–Stokes equations,
forced to a stated kinetic energy; the supersaturation ``s_\\text{w}`` obeys

```math
\\frac{\\mathrm{d} s_\\text{w}}{\\mathrm{d} t}
  = \\varkappa \\nabla^2 s_\\text{w} + A_1 g u_\\text{vert} - A_{2,\\text{w}} C_\\text{w} - A_{2,\\text{i}} C_\\text{i} + \\mathfrak{F}^{(s)},
```

with the condensation rate ``C_\\phi(\\boldsymbol{x}) = \\tfrac{4}{3}\\pi (\\rho_\\phi/\\rho_0) \\sum_\\alpha G(\\boldsymbol{x} - \\boldsymbol{x}_\\alpha)\\, \\mathrm{d}r_\\alpha^3/\\mathrm{d}t``
of each phase scattered from its particles onto the grid by the same stencil that reads the field
at a particle, and each particle's radius growing by the package's growth law at the
supersaturation interpolated to its position. This module defines the model, its state and its
time step; the run is set up in `SimulationRun`.

- [`DNS`](@ref) — the model.
- [`CloudParticles`](@ref) — the droplets, ice particles and empty tracers: one set of positions, and a radius per particle.
- [`DNSState`](@ref) — the fields and the particles together.
- [`DNSGenerator`](@ref) — the right-hand sides: the resolved flow's, the cloud's coefficients, and the coupling's working storage.
- [`DNSBuffers`](@ref) — the per-step storage of the field scheme, the particle scheme and the radii.
- [`supersaturation_at_particles`](@ref) — the supersaturation each particle sees, read after a step.
"""
module CloudDNS

using GBGPeriodicFields
using Random: AbstractRNG, default_rng, rand
using Statistics: mean

using ..Systems: CloudSystem, ForcedTurbulence, SupersaturationFluctuations, periodic_box, initial_radii
using ..Processes: growth_rate
using ..Generator: Conditions, dr²dt, supersaturation_invariant
using ..Propagator: _advance_radius
import ..Propagator: step!, allocate_buffers
import ..Generator: deposit!
using ..FieldDomain: Domain, new_scalar_field_spectral, new_scalar_field_physical, _real_type
using ..FieldState: ResolvedFields
using ..FieldCache: ObservablesCache, velocity_physical, vorticity_physical, scalar_physical, advance_fields_epoch!,
                    take_velocity!, take_vorticity!, take_scalar!
using ..FieldForcing: AbstractForcing, NoForcing, VarianceController
using ..FieldGenerator: FlowConditions, ResolvedGenerator, prepare!, finalize!, velocity_rhs!, scalar_rhs!,
                        velocity_integrating_factor, scalar_integrating_factor
using ..FieldPropagator: IFLowStorageRK3, IFLowStorageRK4, IntegratorBuffers, _tableau, _exponential_update!, _exponential_rotate!
using ..FieldObservables: vorticity_physical!
using ..Particles: Tracers, ParticleIntegratorBuffers, ParticleTraversal, AbstractParticleIntegrator, TrajectoryHeun

export DNS, CloudParticles, DNSState, DNSGenerator, DNSBuffers, supersaturation_at_particles


"""
    DNS()

Direct numerical simulation of the cloud parcel: the turbulent velocity and the supersaturation
field are resolved on the grid of a [`Domain`](@ref GBGCloudPhysics.FieldDomain.Domain) built on
the scenario's [`PeriodicBox`](@ref GBGCloudPhysics.Systems.PeriodicBox), and every droplet and
ice particle is followed through them, growing on the supersaturation it meets and returning its
condensation to the field. Nothing is assumed about the fluctuations: their statistics are an
outcome, measurable from the run. Simulate a [`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem)
with `simulate(DNS(), system; domain, t_stop, dt_save, …)`; the air's turbulence is stated as a
[`ForcedTurbulence`](@ref GBGCloudPhysics.Systems.ForcedTurbulence) (or left absent for still
air), and the particle numbers default to the physical ones, the concentrations times the box's
volume.
"""
struct DNS end


"""
    CloudParticles(tracers, radii, droplets, ice, empty, multiplicity_w, multiplicity_i)

The particles of a DNS, as one set: the droplets, the ice particles and the empty tracers share
one [`Tracers`](@ref GBGCloudPhysics.Particles.Tracers) — one array of positions, one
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
([`ResolvedFields`](@ref GBGCloudPhysics.FieldState.ResolvedFields), its scalar the
supersaturation ``s_\\text{w}``) and the [`CloudParticles`](@ref) — positions and radii. The
velocity and the supersaturation in physical representation are recovered into the run's cache at
the end of every step, never held here.
"""
struct DNSState{F, P}
  fields    :: F
  particles :: P
end


"""
    DNSGenerator(system, domain, resolved, conditions; particles)

The right-hand sides of a DNS on `domain` (a [`Domain`](@ref GBGCloudPhysics.FieldDomain.Domain)):
the resolved flow's ([`ResolvedGenerator`](@ref GBGCloudPhysics.FieldGenerator.ResolvedGenerator),
`resolved` — the Navier–Stokes and scalar-advection terms with their forcings), the cloud's
coefficients ([`Conditions`](@ref GBGCloudPhysics.Generator.Conditions), `conditions` — the
thermodynamic coefficients, the growth laws, the concentrations), the conserved supersaturation
combination `s_w_inv` fixed by the initial state, and the working storage of the coupling: the
supersaturation interpolated to the particles, their growth rates, the condensation each gives
back, and the sink field in both representations. `Simulation` builds one.

# Fields
- `domain`, `resolved`, `conditions`, `s_w_inv` — as above.
- `s_at_particles`, `growth_rates`, `condensation` — one value per particle: the supersaturation it
  sees, its ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s], and the weight it scatters to the sink field.
- `sink_physical`, `sink_spectral` — the field ``A_1 g u_\\text{vert} - A_{2,\\text{w}} C_\\text{w} - A_{2,\\text{i}} C_\\text{i}`` assembled at a stage, in the two representations.
- `cell_volume` — the volume [m³] of one grid cell, which turns a scattered quantity into a density.
"""
struct DNSGenerator{D, RG, C, T, PV, SP, SS}
  domain         :: D
  resolved       :: RG
  conditions     :: C
  s_w_inv        :: T
  s_at_particles :: PV
  growth_rates   :: PV
  condensation   :: PV
  sink_physical  :: SP
  sink_spectral  :: SS
  cell_volume    :: T
end

function DNSGenerator(domain::Domain, resolved::ResolvedGenerator, conditions::Conditions, s_w_inv, particles::CloudParticles)
  T = _real_type(domain)
  M = npoints_total(particles)
  values() = ScalarPointValues(fill!(domain.storage_family{T}(undef, M), zero(T)))
  return DNSGenerator(domain, resolved, conditions, T(s_w_inv), values(), values(), values(),
                      new_scalar_field_physical(domain), new_scalar_field_spectral(domain), T(prod(domain.grid.grid_spacing)))
end


"""
    DNSBuffers(field, particle, traversal, radii_accumulator)

The per-step storage of a DNS: the field scheme's
[`IntegratorBuffers`](@ref GBGCloudPhysics.FieldPropagator.IntegratorBuffers), the particle
scheme's [`ParticleIntegratorBuffers`](@ref GBGCloudPhysics.Particles.ParticleIntegratorBuffers),
the [`ParticleTraversal`](@ref GBGCloudPhysics.Particles.ParticleTraversal) the gathers and
scatters visit the particles in (or `nothing`), and the Runge–Kutta accumulator of the radii —
the radii ride the field scheme's stages, so their accumulator sits beside the fields'.
"""
struct DNSBuffers{FB, PB, TV, RA}
  field             :: FB
  particle          :: PB
  traversal         :: TV
  radii_accumulator :: RA
end

_traversal_order(::Nothing) = nothing
_traversal_order(traversal::ParticleTraversal) = traversal.order


"""
    supersaturation_at_particles(generator)

The supersaturation over water each particle saw at the last evaluation of the right-hand side —
the values the [`DNSGenerator`](@ref) `generator` interpolated to the particle positions at the
final stage of the last step — as a vector indexed like the particles (droplets, ice, then the
empty tracers). Read it between steps; a run's record uses it for the fluctuations along the
particle paths.
"""
supersaturation_at_particles(generator::DNSGenerator) = point_values(generator.s_at_particles)


# The per-particle growth and the condensation each returns, from the supersaturation just
# interpolated. For a droplet the rate is the growth law at s_w; for an ice particle at
# s_i = A_4 (1 + s_w) − 1; a tracer neither grows nor condenses. The scattered weight is
# −A_2 (4/3)π (ρ/ρ_0) · multiplicity · d r³/dt / V_cell with d r³/dt = (3/2) r d r²/dt: summed over
# the stencil with weights adding to one, it deposits the sink density the note's C_φ field carries.
function _growth_and_condensation!(generator::DNSGenerator, particles::CloudParticles)
  p = generator.conditions
  T = typeof(p.A_3_w)
  s = point_values(generator.s_at_particles)
  rates = point_values(generator.growth_rates)
  q = point_values(generator.condensation)
  r = point_values(particles.radii)
  w, i = particles.droplets, particles.ice
  @views begin
    rates[w] .= dr²dt.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, s[w], r[w])
    rates[i] .= dr²dt.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, p.A_4 .* (one(T) .+ s[i]) .- one(T), r[i])
    c_w = -T(2) * p.A_2_w * p.ρ_w / p.ρ_0 * particles.multiplicity_w / generator.cell_volume * T(π)   # π last: `2π` alone is Float64
    c_i = -T(2) * p.A_2_i * p.ρ_i / p.ρ_0 * particles.multiplicity_i / generator.cell_volume * T(π)
    q[w] .= c_w .* r[w] .* rates[w]
    q[i] .= c_i .* r[i] .* rates[i]
  end
  return generator
end


# Assemble the sink field at a stage — the uniform updraft drive plus the condensation scattered
# from every particle — transform it, dealias it, and add it to the scalar's right-hand side.
function _add_condensation_sink!(N̂, generator::DNSGenerator, particles::CloudParticles, traversal)
  p = generator.conditions
  T = typeof(p.A_3_w)
  fill!(field_data(generator.sink_physical), p.A_1 * p.g * p.u_vert)
  anterpolate!(generator.sink_physical, particles.tracers.positions, generator.condensation,
               particles.tracers.interpolation_scheme, one(T), one(T); traversal)
  to_spectral!(generator.sink_spectral, generator.sink_physical, generator.domain.transform_plans)
  convolve!(N̂, generator.sink_spectral, generator.domain.dealias, one(T), one(T))   # N̂ ← N̂ + dealias(sink)
  return N̂
end


"""
    step!(scheme, state, generator, buffers, cache, t, dt)

The DNS form of the package's `step!`: advance the fields and the particle radii of `state` (a
[`DNSState`](@ref)) by one step `dt` [s] under `scheme` — [`IFLowStorageRK3`](@ref GBGCloudPhysics.FieldPropagator.IFLowStorageRK3)
or [`IFLowStorageRK4`](@ref GBGCloudPhysics.FieldPropagator.IFLowStorageRK4) — with the
right-hand sides of `generator` (a [`DNSGenerator`](@ref)), the per-step storage `buffers` (a
[`DNSBuffers`](@ref)) and the run's cache. The velocity and the supersaturation advance as the
resolved flow's schemes advance them, and at every stage the supersaturation is interpolated to
the particles, each radius takes its growth for that stage, and the condensation is scattered
back and enters the supersaturation's right-hand side at the same stage — so the coupling between
particles and field is of the scheme's order, not a step behind. The positions do not move here:
the particles are advected after the step, on the velocity at its two ends. Returns `state`.
"""
function step!(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, state::DNSState, generator::DNSGenerator,
               buffers::DNSBuffers, cache::ObservablesCache, t, dt)
  domain, resolved = generator.domain, generator.resolved
  fields, particles = state.fields, state.particles
  û, φ̂ = fields.velocity_spectral, fields.scalar_spectral
  T = real(eltype(field_data(û)))
  a, b, d = _tableau(scheme, T)
  S = length(a)
  dt_T = T(dt)
  fb = buffers.field
  sb = fb.scalar
  hu, hφ, hr = fb.stage1, sb.stage1, buffers.radii_accumulator
  r = point_values(particles.radii)
  rates = point_values(generator.growth_rates)
  order = _traversal_order(buffers.traversal)
  positions, interpolation = particles.tracers.positions, particles.tracers.interpolation_scheme

  prepare!(resolved, fields, domain, dt)

  for i in 1:S
    if i == 1
      u = velocity_physical(cache)
      ω = vorticity_physical(cache)
      φ = scalar_physical(cache)
      take_vorticity!(cache); take_velocity!(cache); take_scalar!(cache)
    else
      u, ω = take_velocity!(cache), take_vorticity!(cache)
      to_physical!(u, û, domain.transform_plans, fb.nonlinear)
      vorticity_physical!(ω, û, domain, fb.nonlinear)
      φ = take_scalar!(cache)
      to_physical!(φ, φ̂, domain.transform_plans, sb.nonlinear)
    end
    # The particles see the stage's supersaturation: gathered here, before the flux assembly consumes
    # the velocity's array and before the scalar's right-hand side is formed.
    interpolate!(generator.s_at_particles, φ, positions, interpolation; traversal = order)
    _growth_and_condensation!(generator, particles)

    velocity_rhs!(fb.nonlinear, resolved, û, u, ω, domain)
    scalar_rhs!(sb.nonlinear, resolved, û, φ̂, u, φ, domain; displaced_velocity_current = true)
    _add_condensation_sink!(sb.nonlinear, generator, particles, order)

    if i == 1
      multiply!(hu, dt_T, fb.nonlinear)
      multiply!(hφ, dt_T, sb.nonlinear)
      hr .= dt_T .* rates
    else
      combine!(hu, a[i], hu, dt_T, fb.nonlinear)
      combine!(hφ, a[i], hφ, dt_T, sb.nonlinear)
      hr .= a[i] .* hr .+ dt_T .* rates
    end
    ℰ = velocity_integrating_factor(resolved, d[i] * dt)
    _exponential_update!(û, one(T), û, b[i], hu, domain, ℰ)
    i < S && _exponential_rotate!(hu, domain, ℰ)
    ℰφ = scalar_integrating_factor(resolved, d[i] * dt)
    _exponential_update!(φ̂, one(T), φ̂, b[i], hφ, domain, ℰφ)
    i < S && _exponential_rotate!(hφ, domain, ℰφ)
    # The radii advance in r², landing on zero rather than overshooting a complete evaporation.
    r .= _advance_radius.(r, b[i] .* hr)
  end

  finalize!(resolved, fields, domain)
  helmholtz_projection!(û, û, domain.multipliers)
  reality_projection!(û)
  reality_projection!(φ̂)
  advance_fields_epoch!(cache)
  return state
end


"""
    allocate_buffers(scheme, state, cache, domain; particle_scheme, traversal)

The DNS form of the package's `allocate_buffers`: the [`DNSBuffers`](@ref) of a run — the field
scheme's and the particle scheme's per-step storage, the traversal order, and the radii's
Runge–Kutta accumulator — sized to `state` (a [`DNSState`](@ref)) on `domain`.
"""
function allocate_buffers(scheme::Union{IFLowStorageRK3, IFLowStorageRK4}, state::DNSState, cache::ObservablesCache, domain::Domain;
                          particle_scheme::AbstractParticleIntegrator = TrajectoryHeun(), traversal = nothing)
  field = allocate_buffers(scheme, domain; scalar = true)
  particle = allocate_buffers(particle_scheme, state.particles.tracers, cache)
  accumulator = similar(point_values(state.particles.radii))
  fill!(accumulator, zero(eltype(accumulator)))
  return DNSBuffers(field, particle, traversal, accumulator)
end


"""
    deposit!(cache, state, generator, buffers)

The DNS form of the package's `deposit!`: close a step by recovering the velocity, vorticity and
supersaturation of `state` (a [`DNSState`](@ref)) into `cache` in physical representation, with
the fastest flow speed, and then the velocity at every particle — the field deposit of the resolved
flow followed by the particle deposit. Returns `cache`.
"""
function deposit!(cache::ObservablesCache, state::DNSState, generator::DNSGenerator, buffers::DNSBuffers)
  deposit!(cache, state.fields, generator.domain, buffers.field)
  deposit!(cache, state.particles.tracers, velocity_physical(cache); traversal = _traversal_order(buffers.traversal))
  return cache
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
  radii = fill!(domain.storage_family{T}(undef, M), zero(T))
  copyto!(view(radii, 1:M_w), r_w)
  copyto!(view(radii, M_w + 1:M_w + M_i), r_i)
  multiplicity(n, count) = count == 0 ? zero(T) : T(n) * volume / count
  return CloudParticles(tracers, ScalarPointValues(radii), 1:M_w, M_w + 1:M_w + M_i, M_w + M_i + 1:M,
                        multiplicity(droplets.n, M_w), multiplicity(ice.n, M_i))
end

# The conserved supersaturation combination of the whole box: the mean supersaturation plus the
# condensed water and ice as the mean-field parcel counts them, the population means of r³ weighted
# by the concentrations the scenario states.
function _invariant(conditions::Conditions, s_w_0, particles::CloudParticles)
  r = point_values(particles.radii)
  T = typeof(conditions.A_3_w)
  r_w_cubed = isempty(particles.droplets) ? zero(T) : T(mean(x -> x^3, view(r, particles.droplets)))
  r_i_cubed = isempty(particles.ice)      ? zero(T) : T(mean(x -> x^3, view(r, particles.ice)))
  return supersaturation_invariant(conditions, T(s_w_0), r_w_cubed, r_i_cubed)
end

# The mean cubed radius of a population, for the records and the oracles.
function mean_cubed_radius(particles::CloudParticles, population::Symbol)
  range = population === :droplets ? particles.droplets : population === :ice ? particles.ice :
          throw(ArgumentError("population must be :droplets or :ice, got $population"))
  r = point_values(particles.radii)
  isempty(range) && return zero(eltype(r))
  return mean(x -> x^3, view(r, range))
end

end # module CloudDNS
