# Standalone: `julia --project=. -e 'include("test/simulation_run.jl")'` runs this file alone; the suite includes it.
module TestSimulationRun

using GBGCloudPhysics
using GBGCloudPhysics.Cache: growth_rates, conditional_rates, mean_cubed_radius
using GBGCloudPhysics.Propagator: order, allocate_buffers, step!, IFEuler
using GBGCloudPhysics.Generator: LangevinGenerator, ConditionalRatesLinear, empty_closure
using GBGCloudPhysics.State: LangevinState, PhaseSample
using GBGCloudPhysics.Observables: mean_s_w, mean_s_i, mean_cubed_radius
using Random
using Statistics
using Test

# The run layer: a Simulation per model, advance! as one iteration, run! as the observation-first
# loop (n iterations, n + 1 observations, stopping the callback's decision), GlaciationCriterion on
# every model, and simulate as the shorthand that reproduces a hand-run loop.

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const air = GasPhase(; s_w = 0.0)
cloud(N_w = nothing, N_i = N_w) = (droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = N_w),
                                   ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = N_i))
const parcel_cloud = (; conditions, air, cloud()...)
slm(; σ_s_w = 0.02, dt = 0.05) = StationaryLangevin(; var_s_w = σ_s_w^2, τ_s_w = 60.0, dt)
const nslm = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = ConditionalRatesLinear(), dt = 0.05)
sampled(N) = GasPhase(; s_w = 0.0, var_s_w = 0.02^2, number_of_tracers = N)

@testset "SimulationRun" begin
  @testset "the loop is observation-first and stopping is the callback's" begin
    sim = Simulation(ParcelModel(); parcel_cloud...)
    @test current_time(sim) == 0.0 && current_step(sim) == 0
    @test growth_rates(sim.cache).ice > 0                          # the seeding deposit is readable
    observed = Int[]
    run!(sim) do s
      push!(observed, current_step(s))
      current_step(s) < 5
    end
    @test observed == 0:5                                          # 5 iterations, 6 observations
    @test current_step(sim) == 5
    @test_throws ArgumentError run!(s -> 1, sim)                   # a callback must return a Bool
  end

  @testset "every_steps and every_time fire at the start and then at their cadence" begin
    sim = Simulation(slm(); conditions, air, cloud(100)..., rng = Xoshiro(1))
    by_steps, by_time = every_steps(3), every_time(0.12)
    steps, times = Int[], Float64[]
    run!(sim) do s
      by_steps(s) && push!(steps, current_step(s))
      by_time(s) && push!(times, current_time(s))
      current_step(s) < 10
    end
    @test steps == [0, 3, 6, 9]
    @test times ≈ [0.0, 0.15, 0.25, 0.4, 0.5]        # the first instants at or past 0, 0.12, 0.24, 0.36, 0.48
    @test_throws ArgumentError every_steps(0)
    @test_throws ArgumentError every_time(0.0)
    @test_throws ArgumentError every_time(Inf)
  end

  @testset "advance! lands on t_stop and honours a hand-fixed step" begin
    sim = Simulation(ParcelModel(); parcel_cloud...)
    advance!(sim; dt = 0.01)
    @test current_time(sim) ≈ 0.01                                 # a hand-fixed step is taken as given
    run!(sim; t_stop = 0.015) do s; current_time(s) < 0.015; end
    @test current_time(sim) == 0.015                               # t_stop clips the step: landed exactly
    @test_throws ArgumentError advance!(sim; t_stop = 0.015)       # standing at t_stop: no step to take
    run!(sim; t_stop = 1.0) do s; current_time(s) < 1.0; end
    @test current_time(sim) == 1.0
  end

  @testset "GlaciationCriterion stops every model on its own state" begin
    glaciated = GlaciationCriterion(; ice_fraction = 1)
    parcel = run!(s -> !glaciated(s), Simulation(ParcelModel(); parcel_cloud...))
    @test parcel.state.r_w == 0                                    # evaporated completely, exactly
    @test 100 < current_time(parcel) < 200
    # A deterministic ensemble (σ = 0) glaciates together, at the parcel's time; a stochastic one
    # keeps droplets that see positive fluctuations alive far longer, which is the physics.
    ensemble = Simulation(slm(σ_s_w = 0.0); conditions, air, cloud(50)...)
    run!(s -> !glaciated(s) && current_time(s) < 400, ensemble)
    @test all(==(0), ensemble.state.droplets.r)
    @test current_time(ensemble) ≈ current_time(parcel) atol = 0.1
    # The threshold below 1 fires earlier, when the ice holds that fraction of the water.
    early = run!(s -> !GlaciationCriterion(; ice_fraction = 0.9)(s), Simulation(ParcelModel(); parcel_cloud...))
    @test 0 < current_time(early) < current_time(parcel) && early.state.r_w > 0
    q_w = liquid_water_mixing_ratio(early.state.n_w, early.state.r_w, conditions)
    q_i = ice_water_mixing_ratio(early.state.n_i, early.state.r_i, conditions)
    @test ice_fraction(q_w, q_i) ≥ 0.9
    # Complete evaporation with no ice left also ends the run: the ice sublimes first in air
    # subsaturated over ice, then the droplets evaporate.
    dry = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = -0.3), droplets = CondensedPhase(; n = 20e6, r = 5e-6),
                     ice = CondensedPhase(; n = 0.1e6, r = 0.5e-6))
    run!(s -> !glaciated(s), dry)
    @test dry.state.r_w == 0 && dry.state.r_i == 0
    @test_throws ArgumentError GlaciationCriterion(; ice_fraction = 0)
    @test_throws ArgumentError GlaciationCriterion(; ice_fraction = 1.01)
    @test_throws ArgumentError run!(glaciated, Simulation(ParcelModel(); parcel_cloud...))   # it says true when glaciated
  end

  @testset "a callback reads the cache between iterations" begin
    Random.seed!(1)
    sim = Simulation(nslm; conditions, air = sampled(200), cloud(100)...)
    s_w, r_w3 = Float64[], Float64[]
    run!(sim) do s
      push!(s_w, mean_s_w(s.cache)); push!(r_w3, mean_cubed_radius(s.cache, :droplets))
      conditional_rates(s.cache)                                   # readable at every observation
      current_step(s) < 10
    end
    @test length(s_w) == 11 && all(isfinite, r_w3)               # 10 iterations, 11 observations
    @test s_w[end] == mean_s_w(sim.cache)                          # the last observation is the current deposit
    @test abs(s_w[1]) < 1e-6                                       # the parcel starts saturated over water
  end

  @testset "simulate reproduces a hand-run loop" begin
    ps = simulate(ParcelModel(); parcel_cloud...)
    glaciated = GlaciationCriterion(; ice_fraction = 1)
    sim = run!(s -> !glaciated(s), Simulation(ParcelModel(); parcel_cloud...))
    @test current_time(sim) == ps.t[end] && current_step(sim) + 1 == length(ps.t)
    @test sim.state.r_i == ps.r_i[end]
    Random.seed!(42)
    a = simulate(slm(); conditions, air, cloud(100)..., t_stop = 1.0, dt_save = 0.5)
    Random.seed!(42)
    hand = Simulation(slm(); conditions, air, cloud(100)...)
    run!(hand) do s; current_step(s) < 20; end
    @test hand.state.droplets.r == a.r_w[:, end]                 # bitwise: the same draws, the same steps
    @test a.t ≈ [0.0, 0.5, 1.0]                                     # the clock as it ran, not a nominal j·dt_save
  end

  @testset "a time budget composes with a criterion: lands on it and stops" begin
    glaciated = GlaciationCriterion(; ice_fraction = 1)
    sim = run!(s -> !glaciated(s), Simulation(ParcelModel(); parcel_cloud...); t_stop = 50.0)
    @test current_time(sim) == 50.0                                # not glaciated, not an error: the budget ended the run
    @test sim.state.r_w > 0
  end

  @testset "a non-finite state is an error, raised after the closing deposit" begin
    ens = Simulation(slm(); conditions, air, cloud(20)...)
    ens.state.droplets.fluct_s_w[1] = NaN
    @test_throws ErrorException advance!(ens)
    @test isnan(ens.state.droplets.fluct_s_w[1])                    # the state stands where it blew up
    @test_throws ArgumentError slm(dt = Inf)
    @test_throws ArgumentError advance!(ens; dt = NaN)
  end

  @testset "every constructor validates; nothing below it guesses" begin
    @test_throws ArgumentError Conditions(; p_0 = -1.0, T_0 = 258.15, s_w_0 = 0.0)
    @test_throws ArgumentError Conditions(; p_0 = 700e2, T_0 = 0.0, s_w_0 = 0.0)
    @test_throws ArgumentError CondensedPhase(; n = -1.0, r = 1e-6)
    @test_throws ArgumentError CondensedPhase(; n = 1e6, r = -1e-6)
    @test_throws ArgumentError GasPhase(; s_w = NaN)
    @test_throws ArgumentError StationaryLangevin(; var_s_w = -1e-4, τ_s_w = 60.0, dt = 0.05)
    @test_throws ArgumentError NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 0.0, closure = ConditionalRatesLinear(), dt = 0.05)
    @test_throws ArgumentError NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = 1, dt = 0.05)
    @test_throws ArgumentError CondensedPhase(; n = 1e6, r = 1e-6, number_of_particles = 1.5)
    @test_throws ArgumentError GasPhase(; s_w = 0.0, var_s_w = 1e-4, number_of_tracers = 1)
    @test_throws ArgumentError Simulation(nslm; conditions, air = GasPhase(; s_w = 0.0, var_s_w = 1e-4), cloud(1)...)   # no tracers given
    @test_throws ArgumentError StationaryLangevin(; var_s_w = 1e-4, τ_s_w = 60.0, dt = 0.05, integration_scheme = RosenbrockW34())
    @test_throws ArgumentError ParcelModel(; reltol = 0.0)
    @test_throws ArgumentError ParcelModel(; abstol = -1e-12)
    @test_throws MethodError GasPhase(; s_w = 0.0, var_sw = 1e-4)  # an unknown keyword is refused by the language
    @test_throws UndefKeywordError StationaryLangevin(; var_s_w = 1e-4, τ_s_w = 60.0)   # and a missing one
    @test_throws MethodError Simulation(slm(); conditions, air, cloud(4)..., N_w = 8)   # the sample size is the phase's now
    @test order(RosenbrockW34()) == 3                                # the scheme declares its order
    ens = Simulation(slm(); conditions, air, cloud(4)...)
    @test_throws ArgumentError step!(IFHeun(), ens.state, ens.generator, allocate_buffers(IFEuler(), ens.state), ens.cache, 0.0, 0.05;
                                     rng = ens.rng)                  # Euler's registers under Heun
    nst = Simulation(nslm; conditions, air = sampled(8), cloud(4)...)
    @test_throws ArgumentError deposit!(ens.cache, nst.state, nst.generator)   # a tracer state into a cache with no drift slots
    # The run owns its random stream: a `Xoshiro`, given or seeded from one draw of the default stream.
    @test ens.rng isa Xoshiro
    given = Xoshiro(5)
    @test Simulation(slm(); conditions, air, cloud(4)..., rng = given).rng === given
    @test_throws ArgumentError Simulation(slm(); conditions, air, cloud(4)..., rng = MersenneTwister(5))
    @test Simulation(ParcelModel(); parcel_cloud...).rng === nothing              # the parcel draws nothing
  end

  @testset "simulate reproduces a hand-run loop on the nonstationary model too" begin
    Random.seed!(43)
    a = simulate(nslm; conditions, air = sampled(80), cloud(40)..., t_stop = 1.0, dt_save = 0.5)
    Random.seed!(43)
    hand = Simulation(nslm; conditions, air = sampled(80), cloud(40)...)
    run!(hand) do s; current_step(s) < 20; end
    @test hand.state.droplets.r == a.r_w[:, end] && hand.state.tracers.fluct_s_w == a.fluct_s_w[:, end]   # bitwise
  end

  @testset "a continued Langevin run adopts the state, and its tracers must match the model" begin
    a = Simulation(nslm; conditions, air = sampled(16), cloud(8)..., rng = Xoshiro(1))
    run!(s -> current_step(s) < 3, a)
    b = Simulation(nslm; conditions, state = a.state, rng = Xoshiro(2))
    @test b.state === a.state && current_time(b) == 0.0
    @test_throws ArgumentError Simulation(slm(); conditions, state = a.state)            # tracers on the stationary model
    s = Simulation(slm(); conditions, air, cloud(8)...)
    @test_throws ArgumentError Simulation(nslm; conditions, state = s.state)              # none on the nonstationary one
    @test_throws ArgumentError Simulation(slm(); conditions, state = s.state, air)        # the state alone
  end

  @testset "a Langevin model runs with a phase absent" begin
    w, i = cloud(16).droplets, cloud(16).ice
    kde = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = ConditionalRatesKDE(), dt = 0.05)
    for model in (slm(), nslm, kde), scheme in (IFHeun(), IFEuler()), (droplets, ice) in ((w, nothing), (nothing, i), (nothing, nothing))
      m = model isa StationaryLangevin ? StationaryLangevin(; var_s_w = model.var_s_w, τ_s_w = 60.0, dt = 0.05, integration_scheme = scheme) :
          NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = model.closure, dt = 0.05, integration_scheme = scheme)
      a = model isa StationaryLangevin ? GasPhase(; s_w = 0.001, u_vert = 0.5) : GasPhase(; s_w = 0.001, u_vert = 0.5, var_s_w = 0.02^2, number_of_tracers = 16)
      sim = Simulation(m; conditions, air = a, droplets, ice, rng = Xoshiro(1))
      record = LangevinRecord(sim; t_stop = 2.0, dt_save = 0.5)
      run!(record, sim)
      p = sim.generator.conditions
      # The absent phase has no particles, holds no water, and is not read.
      @test size(record.r_w, 1) == (droplets === nothing ? 0 : 16) && size(record.r_i, 1) == (ice === nothing ? 0 : 16)
      droplets === nothing && @test all(iszero, record.LWC) && growth_rates(sim.cache).droplets === nothing
      ice === nothing && @test all(iszero, record.IWC) && growth_rates(sim.cache).ice === nothing
      ice === nothing && @test_throws ArgumentError mean_cubed_radius(sim.cache, :ice)
      # The supersaturation budget closes on the phases present.
      @test all(isapprox.(record.mean_s_w .+ p.A_2_w .* record.LWC ./ p.ρ_0 .+ p.A_2_i .* record.IWC ./ p.ρ_0,
                          sim.generator.s_w_inv .+ p.A_1 * p.g .* record.h; rtol = 0, atol = 1e-15))
      @test record(1.25).mean_s_w ≈ (record.mean_s_w[3] + record.mean_s_w[4]) / 2 rtol = 1e-3
    end
    # With no droplets there is no glaciation to reach: the test would hold from the start, and is refused.
    sim = Simulation(slm(); conditions, air, ice = i)
    @test_throws ArgumentError GlaciationCriterion(; ice_fraction = 1)(sim)
    # At a negligible variance, the stationary model with the ice absent is the parcel with the droplets alone.
    a, droplets = GasPhase(; s_w = 0.001, u_vert = 0.5), CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 4)
    parcel = simulate(ParcelModel(); conditions, air = a, droplets, stop = nothing, t_stop = 20.0)
    langevin = simulate(slm(; σ_s_w = 1e-15); conditions, air = a, droplets, t_stop = 20.0, dt_save = 1.0)
    @test langevin.r_w[1, end] ≈ parcel.r_w[end] rtol = 1e-6
    @test langevin.mean_s_w[end] ≈ parcel.mean_s_w[end] rtol = 1e-5
  end
end

end # module TestSimulationRun
