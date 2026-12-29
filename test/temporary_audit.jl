# What each public operation allocates beyond what it keeps, and how that grows with the grid and with
# the number of particles.
#
# Every function the package exports and every concrete type is a row, so that a new export fails until
# it has one; the in-place operations, whose names end in `!`, are allocations.jl's. A row's call is
# measured, and the arrays its result holds, apart from those it was handed, are subtracted: what is
# left is garbage. It is measured on three grids and at two numbers of particles. A row whose garbage
# grows as the grid's points, or by half a byte or more for each particle, must be listed below with
# its amount and its reason; a listed row that has stopped doing so fails too.
#
# Standalone: `julia --project=. -e 'include("test/temporary_audit.jl")'`, with HDF5 on the load path.
module TestTemporaryAudit

using GBGCloudPhysics
using HDF5
using Random
using Test

const CP = GBGCloudPhysics
const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# ---------------------------------------------------------------- the measurement

include("held_arrays.jl")

# No collection runs during the measured call: the finalizers it would run, and their compilation, are
# not the call's own work, and `@timed` would count what they allocate.
function garbage(call, shared)
  call()                                                # compiled
  GC.enable(false)
  measured = try
    @timed call()
  finally
    GC.enable(true)
  end
  measured.compile_time > 0 && error("the measured call compiles; warm it up")
  return measured.bytes - sum(sizeof, reached(measured.value, shared); init = 0)
end

# ---------------------------------------------------------------- what the rows are called on

condensed(M) = (droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = M),
                ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = M))
model(domain) = DNS(domain; velocity_forcing = VarianceController(), k = 4e-3, supersaturation_forcing = VarianceController(), var_s_w = 4e-4)
start(domain, M; dns = model(domain), more...) =
  Simulation(dns; conditions, air = GasPhase(; s_w = 0.01), condensed(M)..., tracers = Tracers(; number_of_particles = M), rng = Xoshiro(1), more...)
nonstationary(M, closure) = Simulation(NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure, dt = 0.05); conditions,
                                       air = GasPhase(; s_w = 0.0, var_s_w = 4e-4, number_of_tracers = M), condensed(M)..., rng = Xoshiro(1))
stationary(M) = Simulation(StationaryLangevin(; var_s_w = 4e-4, τ_s_w = 60.0, dt = 0.05); conditions, air = GasPhase(; s_w = 0.0),
                           condensed(M)..., rng = Xoshiro(1))
parcel() = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6),
                      ice = CondensedPhase(; n = 0.1e6, r = 1e-6))

function context(N, M)
  domain = FixedDomain(; grid_points_per_axis = N, side_length = 0.02, dealiasing = TwoThirds(), element_type = Float64, array_family = Array)
  sim = start(domain, M)
  langevin, kernel, linear, p = stationary(M), nonstationary(M, ConditionalRatesKDE()), nonstationary(M, ConditionalRatesLinear()), parcel()
  ou = StochasticOU(domain; forcing_variance = 0.1, correlation_time = 0.5, seed = 1)
  path = tempname() * ".h5"
  h5open(path, "w") do file
    write_simulation(file, "run", sim)
  end
  unwrapped = PhaseParticles(domain, condensed(M).droplets; unwrapped = true, rng = Xoshiro(1))
  return (; N, M, domain, sim, unwrapped, x = sim.state, û = sim.state.velocity_spectral, ŝ = sim.state.fluct_s_w_spectral, cache = sim.cache, generator = sim.generator,
          langevin, kernel, linear, p, ou, path, estimate = estimate_closure(kernel.generator, kernel.state, 0.0, 0.0))
end

written(f) = (path = tempname(); h5open(f, path, "w"); rm(path); nothing)
from_file(c, f) = h5open(f, c.path, "r")

# name => context -> (the call, the objects whose arrays its result may share)
const ROWS = Dict{Symbol, Function}(
  # ---- numbers from numbers
  :accommodation_factor => c -> (() -> accommodation_factor(AccommodationCorrection(2e-6), 5e-6), ()),
  :equilibrium_supersaturation => c -> (() -> equilibrium_supersaturation(KöhlerKelvin(0.6, 1e-7, 1.2e-9), 5e-6), ()),
  :growth_rate => c -> (() -> growth_rate(DiffusionalGrowth(), 1e-10, 0.01, 5e-6), ()),
  :thermodynamic_parameters => c -> (() -> thermodynamic_parameters(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0), ()),
  :mean_ice_supersaturation => c -> (() -> mean_ice_supersaturation(0.0, 1.1), ()),
  :supersaturation_invariant => c -> (() -> supersaturation_invariant(0.0, 1e-3, 1e-4, 0.0, conditions), ()),
  :ice_fraction => c -> (() -> ice_fraction(1e-3, 1e-4), ()),
  :water_content => c -> (() -> water_content(1e-3, 1.0), ()),
  :kolmogorov_length => c -> (() -> kolmogorov_length(0.1, 0.01), ()),
  :kolmogorov_time => c -> (() -> kolmogorov_time(0.1, 0.01), ()),
  :kolmogorov_velocity => c -> (() -> kolmogorov_velocity(0.1, 0.01), ()),
  :taylor_length => c -> (() -> taylor_length(1.5, 0.1, 0.01), ()),
  :reynolds_taylor => c -> (() -> reynolds_taylor(1.5, 0.1, 0.01), ()),
  :reynolds_box => c -> (() -> reynolds_box(1.0, 0.1, 0.01), ()),
  :kinetic_energy_in_box_units => c -> (() -> kinetic_energy_in_box_units(ConstantPower(); reynolds_box = 1000.0), ()),
  :band_energy_fraction => c -> (() -> band_energy_fraction(ConstantPower(); reynolds_box = 1000.0), ()),
  :order => c -> (() -> order(IFLowStorageRK3()), ()),
  # ---- the observables of a flow and of a cloud
  :kinetic_energy => c -> (() -> kinetic_energy(c.û), (c.sim,)),
  :dissipation => c -> (() -> dissipation(c.û, c.domain, 1e-5), (c.sim,)),
  :kinetic_energy_and_dissipation => c -> (() -> kinetic_energy_and_dissipation(c.û, c.domain, 1e-5), (c.sim,)),
  :kinetic_energy_and_dissipation_below_scale => c -> (() -> kinetic_energy_and_dissipation_below_scale(c.û, c.domain, 1e-5), (c.sim,)),
  :scalar_variance => c -> (() -> scalar_variance(c.ŝ), (c.sim,)),
  :scalar_dissipation => c -> (() -> scalar_dissipation(c.ŝ, c.domain, 1e-5), (c.sim,)),
  :scalar_variance_and_dissipation => c -> (() -> scalar_variance_and_dissipation(c.ŝ, c.domain, 1e-5), (c.sim,)),
  :energy_spectrum => c -> (() -> energy_spectrum(c.û, c.domain), (c.sim,)),
  :integral_length => c -> (() -> integral_length(c.û, c.domain), (c.sim,)),
  :derivative_skewness => c -> (() -> derivative_skewness(c.û, c.domain), (c.sim,)),
  :max_speed => c -> (() -> max_speed(velocity_physical(c.cache)), (c.sim,)),
  :liquid_water_mixing_ratio => c -> (() -> liquid_water_mixing_ratio(20e6, c.x.droplets.r, conditions), (c.sim,)),
  :ice_water_mixing_ratio => c -> (() -> ice_water_mixing_ratio(0.1e6, c.x.ice.r, conditions), (c.sim,)),
  :mean_water_supersaturation => c -> (() -> mean_water_supersaturation(c.generator, c.x), (c.sim,)),
  # ---- the domain, the forcing and the step
  :max_resolved_wavenumber => c -> (() -> max_resolved_wavenumber(c.domain), (c.domain,)),
  :max_retained_wavenumber => c -> (() -> max_retained_wavenumber(c.domain), (c.domain,)),
  :recommended_cfl => c -> (() -> recommended_cfl(IFLowStorageRK3(), c.domain), (c.domain,)),
  :velocity_integrating_factor => c -> (() -> velocity_integrating_factor(c.generator, 0.01), (c.sim,)),
  :supersaturation_integrating_factor => c -> (() -> supersaturation_integrating_factor(c.generator, 0.01), (c.sim,)),
  :predicted_stationary_state => c -> (() -> predicted_stationary_state(c.domain; velocity_forcing = ConstantPower(), k = 4e-3, ν = 1e-5), (c.domain,)),
  :steady_linear_rate => c -> (() -> steady_linear_rate(Linear(c.domain; rate = 0.1), c.domain), (c.domain,)),
  :initial_forcing_state => c -> (() -> initial_forcing_state(c.ou, c.û, c.domain), (c.sim, c.ou)),
  # ---- the right-hand sides and the closures
  :growth_rates => c -> (() -> growth_rates(c.langevin.cache), (c.langevin,)),
  :growth_jacobian => c -> (() -> growth_jacobian(c.p.generator, c.p.state), ()),
  :stage_growth_rates => c -> (() -> stage_growth_rates(c.p.generator, c.p.state, c.p.state), ()),
  :relaxation_rate => c -> (() -> relaxation_rate(c.linear.generator), (c.linear,)),
  :noise_amplitude => c -> (() -> noise_amplitude(c.linear.generator, 1e-4), (c.linear,)),
  :noise_correction => c -> (() -> noise_correction(c.linear.generator, c.linear.state, (droplets = nothing, ice = nothing, tracers = c.linear.state.tracers.fluct_s_w), 0.0, 0.05), (c.linear,)),
  :fluctuation_transition => c -> (() -> fluctuation_transition(c.linear.generator, c.linear.state, 0.0, 0.05), (c.linear,)),
  :estimate_closure => c -> (() -> estimate_closure(c.kernel.generator, c.kernel.state, 0.0, 0.0), (c.kernel,)),
  Symbol("estimate_closure/linear") => c -> (() -> estimate_closure(c.linear.generator, c.linear.state, 0.0, 0.0), (c.linear,)),
  :conditional_condensation_rate => c -> (() -> conditional_condensation_rate(c.estimate, 0.01), ()),
  :conditional_deposition_rate => c -> (() -> conditional_deposition_rate(c.estimate, 0.01), ()),
  :error_norm => c -> (() -> error_norm((1e-12, 1e-12), c.p.state, c.p.state, 1e-12, 1e-6), ()),
  :crosses => c -> (() -> crosses(c.p.state, (droplets = -1.0, ice = 1.0)), ()),
  :initial_step => c -> (() -> initial_step(c.p.generator, c.p.state, c.p.cache; abstol = 1e-12, reltol = 1e-6), ()),
  # ---- what a cache and a run are read by
  :velocity_physical => c -> (() -> velocity_physical(c.cache), (c.sim,)),
  :vorticity_physical => c -> (() -> vorticity_physical(c.cache), (c.sim,)),
  :water_supersaturation_fluctuation_physical => c -> (() -> water_supersaturation_fluctuation_physical(c.cache), (c.sim,)),
  :velocity_at_droplets_trail => c -> (() -> velocity_at_droplets_trail(c.cache), (c.sim,)),
  :velocity_at_ice_trail => c -> (() -> velocity_at_ice_trail(c.cache), (c.sim,)),
  :velocity_at_tracers_trail => c -> (() -> velocity_at_tracers_trail(c.cache), (c.sim,)),
  :water_supersaturation_at_droplets_trail => c -> (() -> water_supersaturation_at_droplets_trail(c.cache), (c.sim,)),
  :water_supersaturation_at_ice_trail => c -> (() -> water_supersaturation_at_ice_trail(c.cache), (c.sim,)),
  :conditional_condensation_rate_at_droplets => c -> (() -> conditional_condensation_rate_at_droplets(c.linear.cache), (c.linear,)),
  :conditional_condensation_rate_at_ice => c -> (() -> conditional_condensation_rate_at_ice(c.linear.cache), (c.linear,)),
  :conditional_condensation_rate_at_tracers => c -> (() -> conditional_condensation_rate_at_tracers(c.linear.cache), (c.linear,)),
  :conditional_deposition_rate_at_droplets => c -> (() -> conditional_deposition_rate_at_droplets(c.linear.cache), (c.linear,)),
  :conditional_deposition_rate_at_ice => c -> (() -> conditional_deposition_rate_at_ice(c.linear.cache), (c.linear,)),
  :conditional_deposition_rate_at_tracers => c -> (() -> conditional_deposition_rate_at_tracers(c.linear.cache), (c.linear,)),
  :time_derivative => c -> (() -> time_derivative(velocity_at_droplets_trail(c.cache); order = 0), (c.sim,)),
  :unwrapped_positions => c -> (() -> unwrapped_positions(c.unwrapped), (c.unwrapped,)),
  :current_step => c -> (() -> current_step(c.sim), ()),
  :current_time => c -> (() -> current_time(c.sim), ()),
  :every_steps => c -> (() -> every_steps(3), ()),
  :every_time => c -> (() -> every_time(0.1), ()),
  # ---- storage
  :new_scalar_field_physical => c -> (() -> new_scalar_field_physical(c.domain), (c.domain,)),
  :new_scalar_field_spectral => c -> (() -> new_scalar_field_spectral(c.domain), (c.domain,)),
  :new_vector_field_physical => c -> (() -> new_vector_field_physical(c.domain), (c.domain,)),
  :new_vector_field_spectral => c -> (() -> new_vector_field_spectral(c.domain), (c.domain,)),
  :new_tensor_field_physical => c -> (() -> new_tensor_field_physical(c.domain), (c.domain,)),
  :new_tensor_field_spectral => c -> (() -> new_tensor_field_spectral(c.domain), (c.domain,)),
  :new_scalar_point_values => c -> (() -> new_scalar_point_values(c.x.droplets), (c.sim,)),
  :new_vector_point_values => c -> (() -> new_vector_point_values(c.x.droplets), (c.sim,)),
  :allocate_buffers => c -> (() -> allocate_buffers(IFLowStorageRK3(), c.x, c.domain), (c.sim,)),
  # ---- the types
  :FixedDomain => c -> (() -> FixedDomain(; grid_points_per_axis = c.N, side_length = 0.02, dealiasing = TwoThirds(), element_type = Float64, array_family = Array), ()),
  :Simulation => c -> (() -> start(c.domain, c.M), (c.domain,)),
  Symbol("Simulation/a state continued") => c -> (() -> Simulation(model(c.domain); conditions, state = c.x), (c.sim,)),
  Symbol("Simulation/random forcing") => c -> (() -> start(c.domain, c.M; dns = DNS(c.domain; velocity_forcing = StochasticOU(; correlation_time = 0.1, seed = 1),
      k = 4e-3, supersaturation_forcing = NoForcing())), (c.domain,)),
  Symbol("Simulation/stationary Langevin") => c -> (() -> stationary(c.M), ()),
  Symbol("Simulation/nonstationary Langevin, kernel") => c -> (() -> nonstationary(c.M, ConditionalRatesKDE()), ()),
  Symbol("Simulation/nonstationary Langevin, linear") => c -> (() -> nonstationary(c.M, ConditionalRatesLinear()), ()),
  Symbol("Simulation/parcel") => c -> (parcel, ()),
  :DNS => c -> (() -> model(c.domain), (c.domain,)),
  :DNSState => c -> (() -> DNSState(c.û, c.ŝ, nothing, nothing, c.x.droplets, c.x.ice, c.x.tracers, 0.0, 0.0, 0.0), (c.sim,)),
  :DNSCache => c -> (() -> DNSCache(c.domain; fluct_s_w = true, droplets = c.x.droplets, ice = c.x.ice, tracers = c.x.tracers,
                                    particle_integration_scheme = AB(3)), (c.sim,)),
  :DNSGenerator => c -> (() -> DNSGenerator(conditions, c.generator.model, c.domain, c.x.droplets, c.x.ice, 0.0), (c.sim,)),
  :DNSBuffers => c -> (() -> allocate_buffers(IFLowStorageRK3(), c.x, c.domain), (c.sim,)),
  :FieldIntegratorBuffers => c -> (() -> allocate_buffers(IFLowStorageRK3(), c.domain; scalar = true), (c.domain,)),
  :PhaseBuffers => c -> (() -> PhaseBuffers(c.x.droplets), (c.sim,)),
  :PhaseParticles => c -> (() -> PhaseParticles(c.domain, condensed(c.M).droplets; rng = Xoshiro(1)), (c.domain,)),
  :ParticleTrail => c -> (() -> ParticleTrail(new_vector_point_values, c.x.droplets, 3), (c.sim,)),
  :ParticleTraversal => c -> (() -> ParticleTraversal(c.domain, c.x.droplets), (c.sim,)),
  :PhaseSample => c -> (() -> PhaseSample(condensed(c.M).droplets; var_s_w = 1e-4, rng = Xoshiro(1)), ()),
  :LangevinState => c -> (() -> LangevinState(c.linear.state.droplets, c.linear.state.ice, c.linear.state.tracers, 0.0, 0.0, 0.0), (c.linear,)),
  :LangevinCache => c -> (() -> LangevinCache(c.linear.state), (c.linear,)),
  :LangevinGenerator => c -> (() -> LangevinGenerator(conditions, c.linear.generator.model, 0.0), ()),
  :LangevinBuffers => c -> (() -> allocate_buffers(IFHeun(), c.linear.state), (c.linear,)),
  :KDEConditionalRates => c -> (() -> estimate_closure(c.kernel.generator, c.kernel.state, 0.0, 0.0), (c.kernel,)),
  :LinearConditionalRates => c -> (() -> estimate_closure(c.linear.generator, c.linear.state, 0.0, 0.0), (c.linear,)),
  :ParcelState => c -> (() -> ParcelState(0.0, 5e-6, 1e-6, 0.0, 1.0, 1.0, 0.0), ()),
  :ParcelCache => c -> (() -> ParcelCache(c.p.state), ()),
  :ParcelBuffers => c -> (() -> allocate_buffers(RosenbrockW34(), c.p.state), ()),
  :ParcelGenerator => c -> (() -> ParcelGenerator(conditions, ParcelModel(), 0.0), ()),
  :Conditions => c -> (() -> Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0), ()),
  :GasPhase => c -> (() -> GasPhase(; s_w = 0.0), ()),
  :CondensedPhase => c -> (() -> CondensedPhase(; n = 20e6, r = 5e-6), ()),
  :Tracers => c -> (() -> Tracers(; number_of_particles = c.M), ()),
  :ParcelModel => c -> (() -> ParcelModel(), ()),
  :StationaryLangevin => c -> (() -> StationaryLangevin(; var_s_w = 4e-4, τ_s_w = 60.0, dt = 0.05), ()),
  :NonstationaryLangevin => c -> (() -> NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = ConditionalRatesLinear(), dt = 0.05), ()),
  :StochasticOU => c -> (() -> StochasticOU(c.domain; forcing_variance = 0.1, correlation_time = 0.5, seed = 1), (c.domain,)),
  :StochasticOUState => c -> (() -> initial_forcing_state(c.ou, c.û, c.domain), (c.sim, c.ou)),
  :Linear => c -> (() -> Linear(c.domain; rate = 0.1), (c.domain,)),
  :ConstantPower => c -> (() -> ConstantPower(c.domain; injection_rate = 0.1), (c.domain,)),
  :VarianceController => c -> (() -> VarianceController(c.domain; target = 1.5), (c.domain,)),
  :VarianceRescaling => c -> (() -> VarianceRescaling(c.domain; target = 1.5, over = :total), (c.domain,)),
  :DeferredForcing => c -> (() -> ConstantPower(), ()),
  # ---- records of a few numbers
  (name => (c -> (make, ())) for (name, make) in (
    :AB => () -> AB(3), :AccommodationCorrection => () -> AccommodationCorrection(2e-6), :CFLStep => () -> CFLStep(0.5, Inf),
    :ConditionalRatesKDE => () -> ConditionalRatesKDE(), :ConditionalRatesLinear => () -> ConditionalRatesLinear(), :DiffusionalGrowth => () -> DiffusionalGrowth(),
    :FixedStep => () -> FixedStep(0.1), :GlaciationCriterion => () -> GlaciationCriterion(; ice_fraction = 0.9), :HouLi => () -> HouLi(), :IFEuler => () -> IFEuler(),
    :IFHeun => () -> IFHeun(), :IFLowStorageRK3 => () -> IFLowStorageRK3(), :IFLowStorageRK4 => () -> IFLowStorageRK4(), :KöhlerKelvin => () -> KöhlerKelvin(0.6, 1e-7, 1.2e-9),
    :NoForcing => () -> NoForcing(), :PhaseShift => () -> PhaseShift(), :RosenbrockW34 => () -> RosenbrockW34(), :StepController => () -> StepController(1e-6, 1e-12),
    :TwoThirds => () -> TwoThirds()))...,
  # ---- the checkpoint
  :write_simulation => c -> (() -> written(f -> write_simulation(f, "s", c.sim)), (c.sim,)),
  :read_simulation => c -> (() -> from_file(c, f -> read_simulation(f, "run")), ()),
  :write_domain => c -> (() -> written(f -> write_domain(f, "d", c.domain)), (c.domain,)),
  :read_domain => c -> (() -> from_file(c, f -> read_domain(f, "run/model/domain")), ()),
  :write_state => c -> (() -> written(f -> write_state(f, "s", c.x)), (c.sim,)),
  :read_state => c -> (() -> from_file(c, f -> read_state(f, "run/state", c.domain)), (c.domain,)),
  :write_forcing => c -> (() -> written(f -> write_forcing(f, "f", c.generator.model.velocity_forcing)), (c.sim,)),
  :read_forcing => c -> (() -> from_file(c, f -> read_forcing(f, "run/model/velocity_forcing", c.domain)), (c.domain,)),
)

# A call whose own state must be made afresh is no row: the event location moves the state it is given.
const EXEMPT = Dict(:land_on_crossing => "takes and moves a parcel's state, three numbers; parcelmodel.jl bounds a whole run's allocation")

# ---------------------------------------------------------------- the rows that grow, and why

const PLANNING = "planning a transform needs arrays to plan on: two of the grid from GBGPeriodicFields, one inside FFTW's inverse planner"
const NOISE = "a forced velocity is seeded from a noise vector on the grid, three reals a point, and a forced supersaturation from a noise field, one"
const STRAIN = "the velocity's gradient is formed whole, nine components in spectral and nine in physical representation, for one mean"
# Garbage in reals per grid point, on the finest grid.
const PER_POINT = Dict(
  :FixedDomain => (3.07, PLANNING), :read_domain => (3.07, PLANNING), :read_simulation => (3.16, PLANNING),
  :Simulation => (4.08, NOISE), Symbol("Simulation/random forcing") => (3.09, NOISE),
  :derivative_skewness => (18.28, STRAIN))

const DRAWN = "drawn on the host, so that one seed gives one start on every backend, then copied to the run's own arrays"
const SCALED = "a Gaussian draw is scaled to its variance, and the air's sample centred on zero, into new arrays"
const RATES = "each phase's condensation rates, one number per particle, are formed for the estimate's histograms, at every stage of a step"
const MARKS = "a set's order is checked to visit every particle once"
const COPIES = "a set is read from the file, or copied for it, and then converted to the run's own arrays"
# Garbage in bytes per particle of every set at once: M droplets, M ice particles, M tracers.
const PER_PARTICLE = Dict(
  :PhaseParticles => (32, DRAWN), :PhaseSample => (8, SCALED), :Simulation => (91, DRAWN * "; " * MARKS), Symbol("Simulation/random forcing") => (91, DRAWN * "; " * MARKS),
  :ParticleTraversal => (1, MARKS), Symbol("Simulation/a state continued") => (3, MARKS),
  Symbol("Simulation/stationary Langevin") => (16, SCALED), Symbol("Simulation/nonstationary Langevin, linear") => (32, SCALED),
  Symbol("Simulation/nonstationary Langevin, kernel") => (48, SCALED * "; " * RATES),
  :estimate_closure => (16, RATES), :KDEConditionalRates => (16, RATES),
  :read_simulation => (91, COPIES), :read_state => (88, COPIES), :write_simulation => (16, COPIES), :write_state => (16, COPIES))

grows_with_the_grid(u) = u[3] >= 0.05 && u[2] < 2 * u[3]
const PARTICLES = (1000, 9000)

@testset "the rows are the exported functions and types" begin
  required = Set(n for n in names(CP) if n !== :GBGCloudPhysics && !endswith(String(n), "!") && !haskey(EXEMPT, n) &&
                 (x = getfield(CP, n); x isa Function || (x isa Type && !isabstracttype(x))))
  exported(row) = Symbol(first(split(String(row), "/")))
  @test isempty(setdiff(required, keys(ROWS)))
  @test isempty(setdiff(Set(exported.(keys(ROWS))), required))
end

@testset "garbage: what grows with the grid or the particles is listed" begin
  contexts = (context(16, PARTICLES[1]), context(32, PARTICLES[1]), context(64, PARTICLES[1]), context(16, PARTICLES[2]))
  for (name, row) in ROWS
    bytes = map(c -> garbage(row(c)...), contexts)
    @test all(>=(0), bytes)                                   # nothing kept is counted that was not allocated
    points = ntuple(i -> bytes[i] / (8 * contexts[i].N^3), 3)
    particle = (bytes[4] - bytes[1]) / (PARTICLES[2] - PARTICLES[1])
    listed = grows_with_the_grid(points) == haskey(PER_POINT, name) && (particle >= 0.5) == haskey(PER_PARTICLE, name)
    listed || @info "garbage the lists do not state" name points particle
    @test listed
    haskey(PER_POINT, name) && @test points[3] ≈ PER_POINT[name][1] atol = 0.15
    haskey(PER_PARTICLE, name) && @test particle ≈ PER_PARTICLE[name][1] atol = 0.5
  end
  foreach(c -> rm(c.path), contexts)
end

@testset "the measurement sees an array thrown away, and only that" begin
  wasted(N, M) = garbage(() -> (a = zeros(N, N, N); b = zeros(M, 3); (; total = sum(a) + sum(b))), ())
  points = ntuple(i -> wasted((16, 32, 64)[i], 1000) / (8 * (16, 32, 64)[i]^3), 3)
  @test grows_with_the_grid(points)
  @test (wasted(16, 9000) - wasted(16, 1000)) / 8000 ≈ 24 atol = 0.5
  @test garbage(() -> zeros(1000), ()) < 200                                 # kept, so not garbage
  handed = zeros(1000)
  @test garbage(() -> (; handed), (handed,)) < 200
end

mutable struct Finalized end
const LEFT = Ref{Vector{Float64}}()
allocate_a_megabyte(_) = (LEFT[] = zeros(2^17); nothing)
drop_one() = (finalizer(allocate_a_megabyte, Finalized()); nothing)

@testset "the measurement leaves out what a finalizer allocates, and refuses a call that compiles" begin
  @test garbage(() -> (foreach(_ -> drop_one(), 1:5); GC.gc(); nothing), ()) < 1000
  @test_throws "the measured call compiles" garbage(() -> (Base.invokelatest(Core.eval(@__MODULE__, :(x -> x + $(rand()))), 1.0); nothing), ())
  @test GC.enable(true)                                 # it was on: `enable` returns the state before
end

end # module TestTemporaryAudit
