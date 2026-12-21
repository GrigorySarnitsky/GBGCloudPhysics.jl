# Standalone: `julia --project=. -e 'include("test/allocations.jl")'` with GBGCodingTools on the load
# path (the test environment's); the suite includes it.
module TestAllocations

# The allocation audit (RULE.TEST.ALLOC_ZERO): every in-place operation the package exports, and every
# generic of another module it extends, is shown not to allocate, on the CPU, where a materialized
# temporary is visible. The package declares the audit to GBGCodingTools: `@alloc_below` and the
# completeness check at the foot are the tool's engines, `GBGCodingTools.TestHarness`. Each row warms
# its call once, then asserts that one call allocates fewer bytes than its bound; the completeness
# check derives the required set from the export list, so a new in-place operation fails until it has
# a row here or a stated exemption.
#
# BOUNDS. The parcel and the Langevin models are held to the true zero, a bound of one byte: their
# steps are run by the million (the parcel) or for hours (the Langevin models), and none of their
# operations has a reason to allocate, with one stated exception: the kernel closure of the
# nonstationary model (`ConditionalRatesKDE`), each of whose estimates is held to `KDE_ESTIMATE_BYTES`
# (see there). The DNS operations are held to `field_threshold`, which admits
# a sixteenth of one vector field of small temporaries and FFTW's per-thread task state for each plan
# execution, so any field-sized temporary fails; an operation is priced at its plan executions. The
# seeders draw a whole noise field on the host by design, and are bounded at that field.
#
# This audit sits beside the package's own checks in parcelmodel.jl (a whole glaciation run),
# propagator.jl and dns_fields.jl, which bound a run's iteration; this file bounds each operation alone.

using GBGCloudPhysics
using GBGCloudPhysics.Generator: rhs!, growth_rhs!, fluctuation_sink!, growth_and_conditional_rates!,
                                 prepare!, finalize!, velocity_rhs!, supersaturation_rhs!,
                                 particle_growth_rates!, advance_supersaturation_depletion!
using GBGCloudPhysics.Propagator: step!, deposit!, advect!, allocate_buffers
using GBGCloudPhysics.Forcing: add_forcing_source!, prepare_forcing!, project_forcing!, initial_forcing_state
using GBGCloudPhysics.State: random_solenoidal_velocity_spectral!, random_scalar_spectral!, rebuild_traversal!,
                             interpolate_at_particles!, time_derivative!, new_vector_point_values, ParticleTrail
using GBGCloudPhysics.SimulationDomain: new_vector_field_spectral, new_vector_field_physical,
                                        new_scalar_field_spectral, new_scalar_field_physical, truncate_to_band!
using GBGCloudPhysics.Observables: vorticity_physical!
using GBGCloudPhysics.Cache: velocity_physical
using GBGPeriodicFields: field_data, point_values
import GBGPeriodicFields
using Random
using Test
import GBGCodingTools
using GBGCodingTools.TestHarness: @alloc_below, field_threshold

const CP = GBGCloudPhysics
const OWNED_MODULES = [CP.Thermodynamics, CP.Processes, CP.SimulationDomain, CP.Observables, CP.State, CP.Cache,
                       CP.Forcing, CP.Generator, CP.Propagator, CP.SimulationRun]

const TRUE_ZERO = 1                   # bytes: a bound of one byte holds only where nothing is allocated

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# A callback that lets `run!` take exactly one iteration: `true` at the instant it reads first, `false`
# after the iteration. Named, since `@alloc_below` evaluates its call twice.
const CALLBACK_CALLS = Ref(0)
one_iteration(sim) = isodd(CALLBACK_CALLS[] += 1)


# ---------------------------------------------------------------- the parcel

const PARCEL = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0),
                          droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6))
advance!(PARCEL)

@testset "allocation audit: the parcel" begin
  sim = PARCEL
  @alloc_below TRUE_ZERO advance!(sim)
  @alloc_below TRUE_ZERO run!(one_iteration, sim)
  # A trial step from the state, then the state restored from the step's own start: the step leaves
  # the cache's epoch alone, so the repeated call starts from the same deposited rates.
  @alloc_below TRUE_ZERO step!(RosenbrockW34(), sim.state, sim.generator, sim.buffers, sim.cache, 0.1)
  @alloc_below TRUE_ZERO copyto!(sim.state, sim.buffers.start)
  @alloc_below TRUE_ZERO deposit!(sim.cache, sim.state, sim.generator)
end


# ---------------------------------------------------------------- the Langevin models

const M = 1000                        # particles in each set
cloud() = (droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = M),
           ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = M))
# The kernel closure's estimate allocates, and the audit holds it to its measured size instead of zero.
# Measured on 2026-12-21 at M = 1000 with GBGStreamingStatistics 0.1.1: 368 376 to 371 560 bytes per
# estimate, in about 3000 small allocations: fresh histograms and grid tables each estimate (the
# fluctuation box moves with the ensemble), the readouts of GBGStreamingStatistics returning new arrays,
# and their local fits small arrays at every query point. Their cost, measured the same day on 0.1.0
# (7.7 kB more per estimate): garbage collection 0–0.4 % of a step, allocating and writing the same bytes
# 0.04 ms of the estimate's 1.78 ms; removing them needs in-place readouts that the statistics package
# does not offer, for a few per cent of the step. The bound lies above the largest estimate measured and
# below the smallest plus one more particle array (8 kB at M = 1000).
const KDE_ESTIMATE_BYTES = 374_000
# A row's bound: the true zero, or on the kernel closure its number of closure estimates at that bound.
kernel_closure(model) = model isa NonstationaryLangevin && model.closure isa ConditionalRatesKDE
budget(model, estimates) = kernel_closure(model) && estimates > 0 ? estimates * KDE_ESTIMATE_BYTES : TRUE_ZERO

const LANGEVIN = [
  "StationaryLangevin, IFHeun" => (StationaryLangevin(; var_s_w = 4e-4, τ_s_w = 60.0, dt = 0.05),
                                   GasPhase(; s_w = 0.0, var_s_w = 4e-4)),
  "StationaryLangevin, IFEuler" => (StationaryLangevin(; var_s_w = 4e-4, τ_s_w = 60.0, dt = 0.05, integration_scheme = IFEuler()),
                                    GasPhase(; s_w = 0.0, var_s_w = 4e-4)),
  "NonstationaryLangevin, ConditionalRatesLinear, IFHeun" =>
    (NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 30.0, closure = ConditionalRatesLinear(), dt = 0.05),
     GasPhase(; s_w = 0.0, var_s_w = 4e-4, number_of_tracers = M)),
  "NonstationaryLangevin, ConditionalRatesKDE, IFHeun" =>
    (NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 30.0, closure = ConditionalRatesKDE(), dt = 0.05),
     GasPhase(; s_w = 0.0, var_s_w = 4e-4, number_of_tracers = M)),
  "NonstationaryLangevin, ConditionalRatesKDE, IFEuler" =>
    (NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 30.0, closure = ConditionalRatesKDE(), dt = 0.05,
                           integration_scheme = IFEuler()),
     GasPhase(; s_w = 0.0, var_s_w = 4e-4, number_of_tracers = M)),
]

# `step!` leaves the cache stale until the closing deposit; the argument closes the previous call's
# iteration first, outside the count.
deposited(sim) = (deposit!(sim.cache, sim.state, sim.generator); sim.cache)

# The arrays a right-hand side is written into, shaped as the IFHeun step shapes them: a growth rate
# and a sink per condensed phase, the sink alone for the tracers.
function rhs_arrays(state)
  rates(set) = set === nothing ? nothing : PhaseSample(similar(set.r), similar(set.fluct_s_w), nothing)
  (droplets = rates(state.droplets), ice = rates(state.ice),
   tracers = state.tracers === nothing ? nothing : PhaseSample(nothing, similar(state.tracers.fluct_s_w), nothing))
end
# The cache's own growth and rate arrays, as the deposit hands them to the generator.
growth_arrays(cache) = (droplets = cache.droplet_growth_rate, ice = cache.ice_growth_rate)
rate_arrays(cache) = cache.conditional_condensation_rate_at_tracers === nothing ? nothing :
  (condensation = (droplets = cache.conditional_condensation_rate_at_droplets, ice = cache.conditional_condensation_rate_at_ice,
                   tracers = cache.conditional_condensation_rate_at_tracers),
   deposition = (droplets = cache.conditional_deposition_rate_at_droplets, ice = cache.conditional_deposition_rate_at_ice,
                 tracers = cache.conditional_deposition_rate_at_tracers))

for (name, (model, air)) in LANGEVIN
  @testset "allocation audit: $name" begin
    sim = Simulation(model; conditions, air, cloud()..., rng = Xoshiro(1))
    x, generator, cache, buffers = sim.state, sim.generator, sim.cache, sim.buffers
    scheme = model.integration_scheme
    # The closure estimates a call makes: the step one at its predictor on IFHeun, none on IFEuler;
    # the closing deposit one; an iteration both.
    in_step = scheme isa IFHeun ? 1 : 0
    @alloc_below budget(model, in_step + 1) advance!(sim)
    @alloc_below budget(model, in_step + 1) run!(one_iteration, sim)
    rng = Xoshiro(2)
    @alloc_below budget(model, in_step) step!(scheme, x, generator, buffers, deposited(sim), 0.0, 0.05; rng)
    @alloc_below budget(model, 1) deposit!(cache, x, generator)
    d = rhs_arrays(x)
    @alloc_below budget(model, 1) rhs!(d, generator, x)
    s_w = x.mean_s_w
    s_i = mean_ice_supersaturation(s_w, conditions.A_4)
    @alloc_below TRUE_ZERO growth_rhs!(d, generator, x, s_w, s_i)
    @alloc_below budget(model, 1) growth_and_conditional_rates!(growth_arrays(cache), rate_arrays(cache), generator, x)
    rates = rate_arrays(cache)
    if rates !== nothing
      @alloc_below TRUE_ZERO fluctuation_sink!(d, generator, rates.condensation, rates.deposition)
    else
      @alloc_below TRUE_ZERO fluctuation_sink!(d, generator, nothing, nothing)
    end
    deposit!(cache, x, generator)                       # the run left between iterations
  end
end


# ---------------------------------------------------------------- the DNS

# A forced cloud with droplets, ice and tracers on a small CPU grid, so that every operation reaches
# its hot path: the 16³ box of 2 cm of dns.jl, the velocity held by a controller and the supersaturation
# fluctuation by another.
const DOMAIN = FixedDomain(; grid_points_per_axis = 16, side_length = 0.02, dealiasing = TwoThirds(),
                           element_type = Float64, array_family = Array)
const DNS_MODEL = DNS(DOMAIN; velocity_forcing = VarianceController(), k = 4e-3,
                      supersaturation_forcing = VarianceController(), var_s_w = 0.02^2)
const DNS_SIM = Simulation(DNS_MODEL; conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6),
                          ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 4),
                          tracers = Tracers(; number_of_particles = 8), rng = Xoshiro(1))
for _ in 1:4; advance!(DNS_SIM); end                  # the trails filled, the shortened first steps over

const VECTOR_BYTES = sizeof(field_data(new_vector_field_physical(DOMAIN)))
const SCALAR_BYTES = sizeof(field_data(new_scalar_field_physical(DOMAIN)))
# Plan executions of one coupled IFLowStorageRK3 step, each transforming one component, counted from
# the step's body: at stages 2 and 3 the velocity and vorticity recovered (6) and the fluctuation (1);
# at every stage the Lamb vector (3), the flux (3) and the scattered water (1) back; then the closing
# deposit's velocity, vorticity and fluctuation (7). It sets only the per-thread allowance.
const STEP_TRANSFORMS = 2 * (6 + 1) + 3 * (3 + 3 + 1) + 7
bound(; transforms = 1) = field_threshold(VECTOR_BYTES; components = transforms)

# The counters of the cache set by hand, as an iteration stands before the operation a row calls on
# its own: they touch no array, so they add nothing to what is measured.
function paired!(cache)                               # between iterations: the positions sampled
  cache.particles_epoch = cache.fields_epoch
  cache.velocity_at_particles_epoch = cache.particles_epoch
  return cache
end
function ready_for_particle_step!(cache)              # the fields one step past the positions
  cache.particles_epoch = cache.fields_epoch - 1
  cache.velocity_at_particles_epoch = cache.particles_epoch
  return cache
end
function ready_for_particle_deposit!(cache)           # the positions caught up, not yet sampled
  cache.particles_epoch = cache.fields_epoch
  cache.velocity_at_particles_epoch = cache.particles_epoch - 1
  return cache
end
const LATER = Ref(1.0e6)                               # a time later than any sample's
later() = (LATER[] += 1.0)
# A step closed: the fields' deposit, and the counters as they stand between iterations.
deposited_cache(sim) = (deposit!(sim.cache, sim.state, sim.domain, sim.buffers.field); paired!(sim.cache))

@testset "allocation audit: the DNS" begin
  sim = DNS_SIM
  state, generator, buffers, cache, domain = sim.state, sim.generator, sim.buffers, sim.cache, sim.domain
  traversals = sim.traversals
  û, ŝ = state.velocity_spectral, state.fluct_s_w_spectral

  @testset "the run" begin
    @alloc_below bound(transforms = STEP_TRANSFORMS) advance!(sim)
    @alloc_below bound(transforms = STEP_TRANSFORMS) run!(one_iteration, sim)
    @alloc_below bound(transforms = STEP_TRANSFORMS) step!(IFLowStorageRK3(), state, generator, buffers,
                                                           deposited_cache(sim), 1e-4;
                                                           droplet_traversal = traversals.droplets,
                                                           ice_traversal = traversals.ice)
    deposited_cache(sim)
    @alloc_below bound(transforms = 7) deposit!(cache, state, domain, buffers.field)
    @alloc_below bound() deposit!(ready_for_particle_deposit!(cache), state, generator, later();
                                  droplet_traversal = traversals.droplets, ice_traversal = traversals.ice,
                                  tracer_traversal = traversals.tracers)
    @alloc_below bound(transforms = 7) deposit!(ready_for_particle_deposit!(cache), state, generator, buffers, later();
                                                droplet_traversal = traversals.droplets, ice_traversal = traversals.ice,
                                                tracer_traversal = traversals.tracers)
    @alloc_below bound() advect!(generator.model.particle_integration_scheme, state, domain,
                                 ready_for_particle_step!(cache), 1e-4)
    paired!(cache)
  end

  @testset "the generator" begin
    N̂, N̂_s = new_vector_field_spectral(domain), new_scalar_field_spectral(domain)
    u, ω, s = new_vector_field_physical(domain), new_vector_field_physical(domain), new_scalar_field_physical(domain)
    @alloc_below bound() prepare!(generator, state, domain, 1e-4)
    @alloc_below bound() finalize!(generator, state, domain)
    @alloc_below bound(transforms = 3) velocity_rhs!(N̂, generator, û, u, ω, domain)
    @alloc_below bound(transforms = 3) supersaturation_rhs!(N̂_s, generator, û, ŝ, u, s, domain)
    @alloc_below bound(transforms = 3) vorticity_physical!(ω, û, domain, N̂)
    @alloc_below bound() truncate_to_band!(N̂, domain)
    bw, bi = buffers.droplets, buffers.ice
    order(traversal) = traversal === nothing ? nothing : traversal.order   # the scatter takes the order, as the step hands it
    @alloc_below bound() particle_growth_rates!(bw.growth_rate, bi.growth_rate, generator;
                                                droplet_s_w = bw.s_w, ice_s_w = bi.s_w,
                                                droplet_r² = bw.squared_radii, ice_r² = bi.squared_radii)
    @alloc_below bound(transforms = 1) advance_supersaturation_depletion!(buffers.supersaturation_depletion_spectral,
      generator, domain, 1e-4;
      droplet_r²_before = bw.previous_squared_radii, droplet_r²_after = bw.squared_radii,
      ice_r²_before = bi.previous_squared_radii, ice_r²_after = bi.squared_radii,
      droplet_positions = state.droplets.positions, ice_positions = state.ice.positions,
      droplet_weights = bw.growth_rate, ice_weights = bi.growth_rate,
      droplet_traversal = order(traversals.droplets), ice_traversal = order(traversals.ice),
      physical_working = s, spectral_working = N̂_s)
  end

  @testset "the functions a step calls on a forcing" begin
    N̂ = new_vector_field_spectral(domain)
    controller = VarianceController(domain; target = 4e-3)
    power = ConstantPower(domain; injection_rate = 1e-3)
    rescaling = VarianceRescaling(domain; target = 4e-3, over = :total)
    ou = StochasticOU(domain; forcing_variance = 1e-3, correlation_time = 0.5, seed = 1)
    ou_state = initial_forcing_state(ou, û, domain)
    @alloc_below bound() add_forcing_source!(controller, nothing, N̂, û, domain, 1.5e-5)
    @alloc_below bound() add_forcing_source!(power, nothing, N̂, û, domain, 1.5e-5)
    @alloc_below bound() add_forcing_source!(ou, ou_state, N̂, û, domain, 1.5e-5)
    @alloc_below bound() add_forcing_source!(NoForcing(), nothing, N̂, û, domain, 1.5e-5)
    @alloc_below bound(transforms = 2) prepare_forcing!(ou, ou_state, û, domain, 1e-4)
    @alloc_below bound() prepare_forcing!(NoForcing(), nothing, û, domain, 1e-4)
    @alloc_below bound() project_forcing!(rescaling, û, domain)
    @alloc_below bound() project_forcing!(NoForcing(), û, domain)
  end

  @testset "the particles" begin
    paired!(cache)
    samples = new_vector_point_values(state.tracers)
    u = velocity_physical(cache)
    scheme = generator.interpolation_scheme
    @alloc_below bound() interpolate_at_particles!(samples, u, state.tracers, scheme)
    trail = ParticleTrail(new_vector_point_values, state.tracers, 3)
    for t in (0.0, 0.1, 0.25)
      push!(value -> fill!(point_values(value), t), trail, t)
    end
    @alloc_below bound() time_derivative!(samples, trail)
    fill_velocity! = value -> interpolate_at_particles!(value, u, state.tracers, scheme)
    @alloc_below bound() push!(fill_velocity!, trail, later())
    traversals.tracers === nothing || @alloc_below bound() rebuild_traversal!(traversals.tracers, domain, state.tracers)
  end

  @testset "the seeders: one noise field, drawn on the host" begin
    seed = Xoshiro(3)
    v̂, φ̂ = new_vector_field_spectral(domain), new_scalar_field_spectral(domain)
    @alloc_below VECTOR_BYTES + bound(transforms = 3) random_solenoidal_velocity_spectral!(v̂, domain, 4e-3; rng = seed)
    @alloc_below SCALAR_BYTES + bound(transforms = 1) random_scalar_spectral!(φ̂, domain, 4e-4; rng = seed)
  end
end

# Completeness, derived from the export list rather than remembered.
GBGCodingTools.TestHarness.allocation_completeness(CP, OWNED_MODULES)

end # module TestAllocations
