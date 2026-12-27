# The HDF5 checkpoint: a run written by `write_simulation` and restored by `read_simulation` continues
# the uninterrupted run to the last bit on the CPU (one thread, the transforms planned by ESTIMATE),
# on every model; the state, domain and forcing pairs read back what they wrote; a group the reader
# did not write is refused.
module CheckpointTests

using Test, Random, HDF5
using GBGCloudPhysics
using GBGPeriodicFields: field_data, point_positions, LagrangeSpline

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

function restored(sim)
  path = tempname() * ".h5"
  h5open(path, "w") do file
    write_simulation(file, "run", sim)
  end
  restored = h5open(file -> read_simulation(file, "run"), path)
  rm(path)
  return restored
end

steps!(sim, n) = (for _ in 1:n; advance!(sim); end; sim)

# Everything a 0-D or DNS state holds, as plain values, for a comparison to the bit (`===` on the
# numbers, `==` on the arrays; NaN is not expected in a state).
plain(x::Nothing) = nothing
plain(x::Number) = x
plain(x::AbstractArray) = Array(x)
plain(x::ParcelState) = map(k -> getfield(x, k), fieldnames(ParcelState))
plain(x::PhaseSample) = (plain(x.r), plain(x.fluct_s_w), x.n)
plain(x::LangevinState) = (plain(x.droplets), plain(x.ice), plain(x.tracers), x.mean_s_w, x.h, x.u_vert)
plain(x::PhaseParticles) = (point_positions(x.positions), plain(x.r), x.n,
                            x.unwrapped_positions === nothing ? nothing : point_positions(x.unwrapped_positions))
plain(x::StochasticOUState) = (Array(field_data(x.process)), x.draws)
plain(x::DNSState) = (Array(field_data(x.velocity_spectral)),
                      x.fluct_s_w_spectral === nothing ? nothing : Array(field_data(x.fluct_s_w_spectral)),
                      plain(x.velocity_forcing_state), plain(x.supersaturation_forcing_state),
                      plain(x.droplets), plain(x.ice), plain(x.tracers), x.mean_s_w, x.h, x.u_vert)

same(a, b) = isequal(a, b) && typeof(a) == typeof(b)
rng_words(sim) = sim.rng === nothing ? nothing : (sim.rng.s0, sim.rng.s1, sim.rng.s2, sim.rng.s3, sim.rng.s4)

# Write `sim` after `before` steps, then run it and its restored copy `after` steps more: the two agree
# to the bit in the state, the clock, the stream and the invariant.
function continues_exactly(sim; before, after)
  steps!(sim, before)
  copy = restored(sim)
  @test same(plain(copy.state), plain(sim.state))
  @test current_time(copy) === current_time(sim) && current_step(copy) == current_step(sim)
  @test copy.generator.s_w_inv === sim.generator.s_w_inv
  steps!(sim, after)
  steps!(copy, after)
  @test same(plain(copy.state), plain(sim.state))
  @test current_time(copy) === current_time(sim) && current_step(copy) == current_step(sim)
  @test rng_words(copy) == rng_words(sim)
  return copy
end

struct NotAnArray end

const droplets = CondensedPhase(; n = 100e6, r = 5e-6, number_of_particles = 200)
const ice = CondensedPhase(; n = 0.2e6, r = 2e-6, number_of_particles = 50)

@testset "Checkpoint" begin

  @testset "the parcel continues to the bit, glaciation time included" begin
    composed = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0,
                          droplet_growth = DiffusionalGrowth(equilibrium_supersaturation = KöhlerKelvin(0.6, 1.0e-7, 1.2e-9),
                                                             accommodation_factor = AccommodationCorrection(2.0e-6)),
                          λ_2_i = 0.5)
    for c in (conditions, composed), T in (Float64, Float32)
      sim = Simulation(ParcelModel(; element_type = T); conditions = c, air = GasPhase(; s_w = 0.0, u_vert = 0.3),
                       droplets, ice)
      copy = continues_exactly(sim; before = 40, after = 20)
      @test copy.generator.conditions.droplet_growth == c.droplet_growth
      @test copy.step_policy.dt === sim.step_policy.dt && copy.step_policy.qold === sim.step_policy.qold
      glaciated = GlaciationCriterion(; ice_fraction = 1)
      run!(s -> !glaciated(s), sim)
      run!(s -> !glaciated(s), copy)
      @test current_step(copy) == current_step(sim) && current_time(copy) === current_time(sim)
    end
  end

  @testset "the Langevin models continue to the bit, the random stream included" begin
    air = GasPhase(; s_w = 0.005, u_vert = 0.2, var_s_w = 1e-5, number_of_tracers = 300)
    models = (StationaryLangevin(; var_s_w = 1e-5, τ_s_w = 2.0, dt = 0.05),
              StationaryLangevin(; var_s_w = 1e-5, τ_s_w = 2.0, dt = 0.05, integration_scheme = IFEuler(), element_type = Float32),
              NonstationaryLangevin(; τ_s_w = 2.0, τ_ε_s_w = 5.0, closure = ConditionalRatesLinear(), dt = 0.05),
              NonstationaryLangevin(; τ_s_w = 2.0, τ_ε_s_w = 5.0, closure = ConditionalRatesKDE(; bins = 64, query_points = 16),
                                    dt = 0.05))
    for model in models
      stated = model isa StationaryLangevin ? GasPhase(; s_w = 0.005, u_vert = 0.2) : air
      sim = Simulation(model; conditions, air = stated, droplets, ice, rng = Xoshiro(11))
      copy = continues_exactly(sim; before = 15, after = 15)
      @test typeof(copy.generator.model) == typeof(sim.generator.model)
    end
  end

  @testset "a direct numerical simulation continues to the bit: fields, particles, trails, forcing states" begin
    domain = FixedDomain(; grid_points_per_axis = 16, side_length = 0.02, dealiasing = TwoThirds(), element_type = Float64,
                         array_family = Array)
    r = 5e-6 .* (1 .+ 0.3 .* rand(Xoshiro(1), 160))
    cloud = (air = GasPhase(; s_w = 0.01, u_vert = 0.5), droplets = CondensedPhase(; n = 20e6, r),
             ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 4), tracers = Tracers(; number_of_particles = 30))
    forced = DNS(domain; velocity_forcing = VarianceController(), k = 4e-3, supersaturation_forcing = VarianceController(),
                 var_s_w = 4e-4, unwrapped = true)
    stochastic = DNS(domain; velocity_forcing = StochasticOU(; correlation_time = 0.1), ε = 1e-3,
                     supersaturation_forcing = NoForcing(), particle_integration_scheme = AB(2), interpolation_scheme = LagrangeSpline(4),
                     traversal_mode = :none)
    still = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), max_dt = 0.02,
                field_integration_scheme = IFLowStorageRK4())
    # Mid start-up (the trails filling, the steps shortened) and with the trails full.
    for (model, before) in ((forced, 2), (forced, 8), (stochastic, 6), (still, 5))
      sim = Simulation(model; conditions, cloud..., rng = Xoshiro(2))
      copy = continues_exactly(sim; before, after = 6)
      @test copy.generator.model.velocity_forcing isa GBGCloudPhysics.Forcing.AbstractForcing   # built
    end
  end

  @testset "a run of the velocity alone restores, and its model adds the cloud as the stated one does" begin
    domain = FixedDomain(; grid_points_per_axis = 16, side_length = 0.02, dealiasing = TwoThirds(), element_type = Float64,
                         array_family = Array)
    dns = DNS(domain; velocity_forcing = VarianceController(), k = 4e-3, supersaturation_forcing = VarianceController(),
              var_s_w = 4e-4)
    warm = Simulation(dns; conditions, rng = Xoshiro(5))
    copy = continues_exactly(warm; before = 3, after = 3)
    @test copy.generator.model.supersaturation_forcing isa GBGCloudPhysics.Forcing.DeferredForcing   # kept as named
    cloud = (air = GasPhase(; s_w = 0.01), droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 64))
    a = Simulation(dns; conditions, state = warm.state, cloud..., rng = Xoshiro(6))
    b = Simulation(copy.generator.model; conditions, state = copy.state, cloud..., rng = Xoshiro(6))
    steps!(a, 4)
    steps!(b, 4)
    @test same(plain(a.state), plain(b.state))
  end

  @testset "the state, domain and forcing pairs read back what they wrote" begin
    domain = FixedDomain(; grid_points_per_axis = 8, side_length = 0.01, dealiasing = HouLi(), element_type = Float32,
                         array_family = Array)
    dns = DNS(domain; velocity_forcing = StochasticOU(; correlation_time = 0.1, seed = 4), ε = 1e-3,
              supersaturation_forcing = VarianceController(), var_s_w = 1e-4)
    sim = Simulation(dns; conditions, air = GasPhase(; s_w = 0.01), droplets = CondensedPhase(; n = 20e6, r = 5e-6),
                     rng = Xoshiro(3))
    parcel = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0), droplets, ice)
    path = tempname() * ".h5"
    h5open(path, "w") do file
      file["domain"] = domain                                                 # calls write_domain, the states' write_state
      file["parcel_state"] = parcel.state
      file["dns_state"] = sim.state
      write_forcing(file, "forcing", sim.generator.model.velocity_forcing)
      write_forcing(file, "deferred", VarianceRescaling(; over = :band, highest_shell = Inf))
    end
    h5open(path, "r") do file
      d = read_domain(file, "domain")
      @test d.grid == domain.grid && d.dealiasing == domain.dealiasing
      @test same(plain(read_state(file, "parcel_state")), plain(parcel.state))
      @test same(plain(read_state(file, "dns_state", domain)), plain(sim.state))
      f = read_forcing(file, "forcing", domain)
      @test f isa StochasticOU && f.seed == 4 && f.correlation_time == sim.generator.model.velocity_forcing.correlation_time
      deferred = read_forcing(file, "deferred", domain)
      @test deferred.parameters === VarianceRescaling(; over = :band, highest_shell = Inf).parameters
      @test_throws ArgumentError read_state(file, "dns_state")                 # a DNS state is read onto a domain
      @test_throws ArgumentError read_simulation(file, "parcel_state")         # not a run
      @test_throws ArgumentError read_domain(file, "missing")
    end
    rm(path)
    path = tempname() * ".h5"
    h5open(file -> write_simulation(file, "run", parcel), path, "w")
    @test_throws ArgumentError h5open(file -> read_simulation(file, "run"; array_family = NotAnArray), path)
    rm(path)
  end
end

end # module CheckpointTests
