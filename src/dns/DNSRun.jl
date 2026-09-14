# The DNS's run layer, included inside `SimulationRun`: the initial state lowered from the scenario,
# the `Simulation` method that assembles the run on a `Domain`, `advance!` under the advective CFL
# step, the record, `simulate`, and the bridge back to the Langevin models — the fluctuation
# statistics measured from a record.

using GBGPeriodicFields: field_data, point_values, point_positions, npoints, PointSet, ScalarPointValues, CatmullRom,
                         interpolate!, to_spectral!
using Statistics: var, cor
using ..Systems: ForcedTurbulence, periodic_box, forced_turbulence
import ..Systems: SupersaturationFluctuations
using ..Generator: Conditions
using ..FieldDomain: Domain, _real_type, new_scalar_field_physical
using ..FieldState: ResolvedFields, random_solenoidal_velocity_spectral!, random_scalar_spectral!
using ..FieldCache: ObservablesCache, velocity_physical, scalar_physical, velocity_at_particles, check_deposits as check_field_deposits,
                    fields_modified!, particles_modified!
using ..FieldForcing: NoForcing, VarianceController
using ..FieldGenerator: FlowConditions, ResolvedGenerator
using ..FieldPropagator: IFLowStorageRK3, IFLowStorageRK4, recommended_cfl
using ..FieldObservables: max_speed, kinetic_energy, dissipation, scalar_variance
using ..Observables: liquid_water_content, ice_water_content, ice_fraction
using ..Particles: Tracers, TrajectoryHeun, AbstractParticleIntegrator, ParticleTraversal, rebuild_traversal!, advect!, restart! as restart_particles!,
                   history_depth
using ..CloudDNS: DNS, CloudParticles, DNSState, DNSGenerator, DNSBuffers, supersaturation_at_particles,
                  _invariant, _traversal_order, mean_cubed_radius as particles_mean_cubed_radius
import GBGPeriodicFields: mean as field_mean


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The initial state: the scenario lowered to the fields and the particles.

# The uniform mean of a scalar field in spectral representation is its κ = 0 coefficient over the
# number of grid points (the forward transform is unnormalized): added through a view, so the
# write holds on a device array too.
function _add_uniform!(φ̂, value)
  data = field_data(φ̂)
  view(data, 1:1, 1:1, 1:1) .+= value * prod(φ̂.grid.grid_size)
  return φ̂
end

function initial_state(model::DNS, system::CloudSystem; domain::Domain, precision::Type = _real_type(domain),
                       N_w = nothing, N_i = nothing, N_tracers = 0, rng::AbstractRNG = default_rng(),
                       interpolation_scheme = CatmullRom, envelope_wavenumber = nothing, velocity = nothing)
  T = _real_type(domain)
  precision === T ||
    throw(ArgumentError("the run's `precision` ($precision) and the domain's ($T) disagree: the DNS runs in the domain's, so leave `precision` at its default"))
  box = periodic_box(system)
  all(T.(box.sides) .≈ T.(domain.grid.domain_size)) ||
    throw(ArgumentError("the domain's box $(domain.grid.domain_size) is not the scenario's $(box.sides): build the domain on `system.box`"))
  turbulence = forced_turbulence(system)
  fields = ResolvedFields(domain; scalar = true)
  κ_p = envelope_wavenumber === nothing ? 2 * 2π / minimum(box.sides) : envelope_wavenumber
  if velocity !== nothing
    velocity.grid == domain.grid ||
      throw(ArgumentError("the given `velocity` lives on a different grid than the domain"))
    copyto!(field_data(fields.velocity_spectral), field_data(velocity))
  elseif turbulence !== nothing
    random_solenoidal_velocity_spectral!(fields.velocity_spectral, domain; kinetic_energy = turbulence.kinetic_energy,
                                         envelope_wavenumber = κ_p, rng)
  end                                             # still air: the velocity stays zero
  σ = turbulence === nothing ? zero(T) : T(turbulence.σ_s_w)
  σ > 0 && random_scalar_spectral!(fields.scalar_spectral, domain; scalar_variance = σ^2, envelope_wavenumber = κ_p, rng)
  _add_uniform!(fields.scalar_spectral, T(system.phases.air.s_w))
  particles = CloudParticles(system, domain; N_w, N_i, N_tracers, interpolation_scheme, rng)
  return DNSState(fields, particles)
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The run.

# The step control of a DNS: the advective-CFL coefficient, the caller's ceiling, and the particle
# scheme the run advects with after each field step.
struct CFLStep{S}
  cfl             :: Float64
  max_dt          :: Float64
  particle_scheme :: S
end

# The forcings the scenario's turbulence prescribes: the velocity held at k, the supersaturation
# fluctuations held at σ² when asked for, both by feedback controllers on the lowest shells. The
# scalar controller takes the flow's own settling time, which a scalar variance cannot supply.
_forcings(turbulence::Nothing, domain) = (NoForcing(), NoForcing())
function _forcings(turbulence::ForcedTurbulence, domain)
  velocity = VarianceController(domain; target = turbulence.kinetic_energy, gain = turbulence.gain)
  scalar = turbulence.σ_s_w > 0 ?
    VarianceController(domain; target = turbulence.σ_s_w^2, gain = turbulence.gain, turnover_time = velocity.turnover_time) :
    NoForcing()
  return velocity, scalar
end

function Simulation(model::DNS, system::CloudSystem; domain::Domain, precision::Type = _real_type(domain),
                    scheme::AbstractIntegrator = IFLowStorageRK3(), cfl::Real = recommended_cfl(scheme, domain), max_dt::Real = Inf,
                    particle_scheme::AbstractParticleIntegrator = TrajectoryHeun(), ordered_interpolation::Bool = true,
                    N_w = nothing, N_i = nothing, N_tracers = 0, interpolation_scheme = CatmullRom,
                    envelope_wavenumber = nothing, velocity = nothing, rng::AbstractRNG = default_rng())
  scheme isa Union{IFLowStorageRK3, IFLowStorageRK4} ||
    throw(ArgumentError("a DNS advances with `IFLowStorageRK3()` (the default) or `IFLowStorageRK4()`, got $(typeof(scheme))"))
  isfinite(cfl) && cfl > 0 || throw(ArgumentError("`cfl` must be a positive, finite number, got $cfl"))
  max_dt > 0 || throw(ArgumentError("`max_dt` must be positive, got $max_dt"))
  state = initial_state(model, system; domain, precision, N_w, N_i, N_tracers, rng, interpolation_scheme, envelope_wavenumber, velocity)
  T = _real_type(domain)
  conditions = Conditions(system; precision = T)
  velocity_forcing, scalar_forcing = _forcings(forced_turbulence(system), domain)
  flow = FlowConditions(; viscosity = conditions.ν, diffusivity = conditions.ϰ, velocity_forcing, scalar_forcing)
  resolved = ResolvedGenerator(domain, flow; scalar = true)
  generator = DNSGenerator(domain, resolved, conditions, _invariant(conditions, system.phases.air.s_w, state.particles), state.particles)
  cache = ObservablesCache(domain; scalar = true, number_of_particles = npoints(state.particles.tracers.positions),
                           history_depth = history_depth(particle_scheme))
  traversal = ordered_interpolation ? ParticleTraversal(domain, state.particles.tracers) : nothing
  buffers = allocate_buffers(scheme, state, cache, domain; particle_scheme, traversal)
  deposit!(cache, state, generator, buffers)                        # the seeding deposit
  sim = Simulation(model, state, generator, cache, buffers, scheme, CFLStep(Float64(cfl), Float64(max_dt), particle_scheme),
                   rng, NaN, Clock(0.0, 0))
  sim.dt = cfl_timestep(sim)
  return sim
end

# The advective-CFL step Δt = C·Δ/max|u|, bounded by the longest mode's diffusive-decay time and the
# caller's ceiling (as the resolved flow's run layer chooses it), and by the fastest growth in the
# cloud: no droplet or ice particle may change its squared radius by more than half in one step,
# which keeps the explicit growth stages inside the law's own scale.
function cfl_timestep(sim::Simulation{<:DNS})
  domain = sim.generator.domain
  Δ = Float64(domain.grid.grid_spacing[1])
  speed = max_speed(sim.cache)
  isfinite(speed) || error("non-finite velocity at step $(sim.clock.step): the run appears to have blown up")
  advective = speed > 0 ? sim.controller.cfl * Δ / speed : Inf
  conditions = sim.generator.conditions
  κ_min = 2π / Float64(maximum(domain.grid.domain_size))
  resolution = 1 / (max(Float64(conditions.ν), Float64(conditions.ϰ)) * κ_min^2)
  r = point_values(sim.state.particles.radii)
  rates = point_values(sim.generator.growth_rates)
  growth = Inf
  @inbounds for k in eachindex(r)
    (r[k] > 0 && rates[k] != 0) || continue
    growth = min(growth, Float64(r[k]^2 / (2 * abs(rates[k]))))
  end
  return min(advective, resolution, growth, sim.controller.max_dt)
end

function advance!(sim::Simulation{<:DNS}; dt = nothing, t_stop = Inf)
  Δt = dt === nothing ? sim.dt : Float64(dt)
  Δt = min(Δt, Float64(t_stop) - sim.clock.time)
  isfinite(Δt) && Δt > 0 || throw(ArgumentError("the timestep must be positive and finite, got $Δt" *
                                                (dt === nothing ? " (the run stands at t_stop = $t_stop, or the adaptive step degenerated)" : "")))
  velocity_at_particles(sim.cache)                                   # the checked read: v₁ of the push is current
  step!(sim.scheme, sim.state, sim.generator, sim.buffers, sim.cache, sim.clock.time, Δt)
  domain = sim.generator.domain
  particles = sim.state.particles
  deposit!(sim.cache, sim.state.fields, domain, sim.buffers.field)  # the fields' closing deposit
  traversal = sim.buffers.traversal
  (traversal !== nothing && traversal.automatic) && rebuild_traversal!(traversal, domain, particles.tracers)
  order = _traversal_order(traversal)
  advect!(sim.controller.particle_scheme, particles.tracers, velocity_physical(sim.cache), domain, sim.buffers.particle, Δt; traversal = order)
  deposit!(sim.cache, particles.tracers, velocity_physical(sim.cache); traversal = order)
  check_field_deposits(sim.cache)
  isfinite(max_speed(sim.cache)) || error("non-finite velocity at step $(sim.clock.step + 1): the run appears to have blown up")
  isfinite(scalar_variance(sim.state.fields.scalar_spectral)) || error("non-finite supersaturation at step $(sim.clock.step + 1): the run appears to have blown up")
  all(isfinite, point_values(particles.radii)) || error("non-finite radius at step $(sim.clock.step + 1)")
  sim.clock.time += Δt
  sim.clock.step += 1
  sim.dt = cfl_timestep(sim)
  return sim
end

function deposit!(sim::Simulation{<:DNS})
  deposit!(sim.cache, sim.state, sim.generator, sim.buffers)
  check_field_deposits(sim.cache)
  return sim
end

function state_modified!(sim::Simulation{<:DNS})
  fields_modified!(sim.cache)
  particles_modified!(sim.cache)
  restart_particles!(sim.controller.particle_scheme, sim.buffers.particle)
  deposit!(sim)
  sim.dt = cfl_timestep(sim)
  return sim
end

glaciated(sim::Simulation{<:DNS}) = all(≤(0), view(point_values(sim.state.particles.radii), sim.state.particles.droplets))


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The record.

"""
    DNSRecord(sim; t_stop, dt_save, particles = false)

Records a DNS run, and is its result afterwards. As the callback of [`run!`](@ref) it stores a
snapshot at the first instant at or past every multiple of `dt_save` [s] — the step is adaptive,
so the instants are not exact multiples; the run lands exactly on `t_stop`, where the record
stops it. A snapshot holds the time `t`, the mean supersaturations over water and ice `mean_s_w`,
`mean_s_i` (the field's means), the mean cubed radii `mean_r_w_cubed`, `mean_r_i_cubed` [m³] of
the droplets and of the ice with the liquid and ice water contents `LWC`, `IWC` [kg/m³] and the
`ice_fraction` they give, the turbulent kinetic energy `kinetic_energy` [m²/s²] and dissipation
rate `dissipation` [m²/s³], the variance `s_w_variance` of the supersaturation field, and one
column of `s_w_tracers`, the supersaturation each empty tracer sees; with `particles = true` also
a column each of the radii `r_w`, `r_i` [m] and of the supersaturations `s_w_w`, `s_w_i` at the
droplets and the ice.

Afterwards read the series, or call the record at a time, `record(t)`, for the series linearly
interpolated between the two snapshots bracketing `t`.

The arguments are:
- `sim` — the DNS [`Simulation`](@ref) to record.
- `t_stop`, `dt_save` — the recording's length and cadence [s].
- `particles` — whether to store every droplet's and ice particle's radius and supersaturation at each snapshot.

# Fields
- `t` — the snapshots' instants [s]; every other series is in the run's precision.
- `mean_s_w`, `mean_s_i`, `mean_r_w_cubed`, `mean_r_i_cubed`, `LWC`, `IWC`, `ice_fraction`,
  `kinetic_energy`, `dissipation`, `s_w_variance` — one entry per snapshot.
- `s_w_tracers`, `r_w`, `r_i`, `s_w_w`, `s_w_i` — one vector per snapshot (the last four empty unless `particles = true`).
- `generator` — the run's [`DNSGenerator`](@ref GBGCloudPhysics.CloudDNS.DNSGenerator).
"""
mutable struct DNSRecord{T, G}
  const generator      :: G
  const dt_save        :: Float64
  const t_stop         :: Float64
  const particles      :: Bool
  next                 :: Float64
  const t              :: Vector{Float64}
  const mean_s_w       :: Vector{T}
  const mean_s_i       :: Vector{T}
  const mean_r_w_cubed :: Vector{T}
  const mean_r_i_cubed :: Vector{T}
  const LWC            :: Vector{T}
  const IWC            :: Vector{T}
  const ice_fraction   :: Vector{T}
  const kinetic_energy :: Vector{T}
  const dissipation    :: Vector{T}
  const s_w_variance   :: Vector{T}
  const s_w_tracers    :: Vector{Vector{T}}
  const r_w            :: Vector{Vector{T}}
  const r_i            :: Vector{Vector{T}}
  const s_w_w          :: Vector{Vector{T}}
  const s_w_i          :: Vector{Vector{T}}
end

function DNSRecord(sim::Simulation{<:DNS}; t_stop, dt_save, particles::Bool = false)
  isfinite(t_stop) && t_stop > 0 || throw(ArgumentError("`t_stop` must be a positive, finite time [s], got $t_stop"))
  isfinite(dt_save) && dt_save > 0 || throw(ArgumentError("`dt_save` must be a positive, finite time [s], got $dt_save"))
  T = eltype(point_values(sim.state.particles.radii))
  return DNSRecord(sim.generator, Float64(dt_save), Float64(t_stop), particles, 0.0, Float64[],
                   T[], T[], T[], T[], T[], T[], T[], T[], T[], T[],
                   Vector{T}[], Vector{T}[], Vector{T}[], Vector{T}[], Vector{T}[])
end

# The supersaturation every particle sees at the recorded instant, gathered from the deposited field
# at the current positions (the generator's own values are those of the last stage, at the
# positions before the push).
function _gather_supersaturation!(sim::Simulation{<:DNS})
  particles = sim.state.particles
  interpolate!(sim.generator.s_at_particles, scalar_physical(sim.cache), particles.tracers.positions,
               particles.tracers.interpolation_scheme; traversal = _traversal_order(sim.buffers.traversal))
  return point_values(sim.generator.s_at_particles)
end

function (record::DNSRecord{T})(sim::Simulation{<:DNS}) where {T}
  t = current_time(sim)
  if t ≥ record.next
    record.next = (floor(t / record.dt_save) + 1) * record.dt_save
    p = sim.generator.conditions
    particles = sim.state.particles
    s = _gather_supersaturation!(sim)
    s_w = T(field_mean(scalar_physical(sim.cache)))
    push!(record.t, t)
    push!(record.mean_s_w, s_w); push!(record.mean_s_i, mean_s_i(s_w, p))
    r_w_cubed = T(particles_mean_cubed_radius(particles, :droplets))
    r_i_cubed = T(particles_mean_cubed_radius(particles, :ice))
    push!(record.mean_r_w_cubed, r_w_cubed); push!(record.mean_r_i_cubed, r_i_cubed)
    push!(record.LWC, liquid_water_content(r_w_cubed, p)); push!(record.IWC, ice_water_content(r_i_cubed, p))
    push!(record.ice_fraction, ice_fraction(r_w_cubed, r_i_cubed, p))
    push!(record.kinetic_energy, T(kinetic_energy(sim.state.fields.velocity_spectral)))
    push!(record.dissipation, T(dissipation(sim.state.fields.velocity_spectral, sim.generator.domain, p.ν)))
    push!(record.s_w_variance, T(scalar_variance(sim.state.fields.scalar_spectral) - s_w^2))
    push!(record.s_w_tracers, Vector{T}(view(s, particles.empty)))
    if record.particles
      r = point_values(particles.radii)
      push!(record.r_w, Vector{T}(view(r, particles.droplets))); push!(record.r_i, Vector{T}(view(r, particles.ice)))
      push!(record.s_w_w, Vector{T}(view(s, particles.droplets))); push!(record.s_w_i, Vector{T}(view(s, particles.ice)))
    end
  end
  return t < record.t_stop
end

function (record::DNSRecord{T})(t::Real) where {T}
  k, θ = _bracket(record.t, t)
  θ = T(θ)
  lerp(v) = (1 - θ) * v[k] + θ * v[k + 1]
  p = record.generator.conditions
  r_w_cubed, r_i_cubed = lerp(record.mean_r_w_cubed), lerp(record.mean_r_i_cubed)
  return (mean_s_w = lerp(record.mean_s_w), mean_s_i = lerp(record.mean_s_i),
          mean_r_w_cubed = r_w_cubed, mean_r_i_cubed = r_i_cubed,
          LWC = liquid_water_content(r_w_cubed, p), IWC = ice_water_content(r_i_cubed, p),
          ice_fraction = ice_fraction(r_w_cubed, r_i_cubed, p),
          kinetic_energy = lerp(record.kinetic_energy), dissipation = lerp(record.dissipation),
          s_w_variance = lerp(record.s_w_variance))
end

function Base.show(io::IO, record::DNSRecord)
  n = length(record.t)
  n == 0 && return print(io, "DNSRecord: nothing recorded yet")
  print(io, "DNSRecord: ", n, " snapshots from t = ", first(record.t), " to ", last(record.t), " s")
end


"""
    simulate(::DNS, system; domain, t_stop, dt_save, particles = false, kwargs...)

The DNS form of [`simulate`](@ref): assemble the run on `domain` (a
[`Domain`](@ref GBGCloudPhysics.FieldDomain.Domain) built on the scenario's box), drive it to
`t_stop` [s] under a [`DNSRecord`](@ref) storing a snapshot every `dt_save` [s], and return the
record. Every other keyword is forwarded to [`Simulation`](@ref): `scheme`, `cfl`, `max_dt`, the
sample sizes `N_w`, `N_i`, `N_tracers`, `interpolation_scheme`, `particle_scheme`, `velocity`, `rng`.
"""
function simulate(model::DNS, system::CloudSystem; domain::Domain, t_stop, dt_save, particles::Bool = false, kwargs...)
  sim = Simulation(model, system; domain, kwargs...)
  record = DNSRecord(sim; t_stop, dt_save, particles)
  run!(record, sim; t_stop)
  return record
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The bridge to the Langevin models: the fluctuation statistics a DNS record yields.

"""
    SupersaturationFluctuations(record::DNSRecord; t_start = 0)

The statistics of the supersaturation fluctuations measured from a DNS record, as a Langevin model
consumes them: ``\\sigma_{s_\\text{w}}`` from the variance of the supersaturation field averaged
over the snapshots from `t_start` on, and ``\\tau_{s_\\text{w}}`` from the Lagrangian
autocorrelation of the supersaturation along the empty tracers' paths — the correlation between
snapshots a lag apart, averaged over pairs, integrated over the lag up to its first zero crossing
(the record's cadence bounds the resolution of the integral). The variance-dissipation time is not
measured and is left at `Inf`. The record must carry tracers and at least three snapshots past
`t_start`.
"""
function SupersaturationFluctuations(record::DNSRecord; t_start = 0)
  keep = findall(≥(t_start), record.t)
  length(keep) ≥ 3 || throw(ArgumentError("the record holds $(length(keep)) snapshots from t_start = $t_start on; the statistics need at least 3"))
  all(!isempty, record.s_w_tracers) || throw(ArgumentError("the record carries no empty tracers, whose paths the autocorrelation is measured along; run with `N_tracers`"))
  σ² = sum(record.s_w_variance[keep]) / length(keep)
  σ² > 0 || throw(ArgumentError("the supersaturation field carries no variance over the record; there are no fluctuations to characterize"))
  fluctuations = [record.s_w_tracers[j] .- sum(record.s_w_tracers[j]) / length(record.s_w_tracers[j]) for j in keep]
  times = record.t[keep]
  n = length(keep)
  # The autocorrelation ρ at each lag (in snapshots), against the mean lag time, integrated by the
  # trapezoid rule from (0, 1) up to the first zero crossing.
  τ = 0.0
  lag_time, ρ = 0.0, 1.0
  for lag in 1:n-1
    ρ_next = sum(cor(fluctuations[j], fluctuations[j + lag]) for j in 1:n-lag) / (n - lag)
    lag_time_next = sum(times[j + lag] - times[j] for j in 1:n-lag) / (n - lag)
    if ρ_next ≤ 0
      τ += (lag_time_next - lag_time) * ρ / 2            # linearly to the crossing
      break
    end
    τ += (lag_time_next - lag_time) * (ρ + ρ_next) / 2
    lag_time, ρ = lag_time_next, ρ_next
  end
  τ > 0 || throw(ArgumentError("the measured autocorrelation time is not positive; the record is too short or too coarse for the fluctuations' decorrelation"))
  return SupersaturationFluctuations(σ_s_w = sqrt(σ²), τ_s_w = τ)
end
