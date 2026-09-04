using GBGCloudPhysics
using GBGCloudPhysics.Cache: growth_rates, conditional_rates
using GBGCloudPhysics.Observables: mean_s_w, mean_s_i, mean_cubed_radius
using Random
using Statistics
using Test

# The run layer: a Simulation per rung, advance! as one iteration, run! as the observation-first
# loop (n iterations, n + 1 observations, stopping the callback's decision), GlaciationCriterion on
# every rung, and simulate as sugar that reproduces a hand-run loop.

const system = CloudSystem(
  reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air             = GasPhase(s_w = 0.0),
  droplets        = CondensedPhase(n = 20e6,  r = 5e-6),
  ice             = CondensedPhase(n = 0.1e6, r = 1e-6))

@testset "SimulationRun" begin
  @testset "the loop is observation-first and stopping is the callback's" begin
    sim = Simulation(ParcelModel(), system)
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

  @testset "advance! lands on t_stop and honours a hand-fixed step" begin
    sim = Simulation(ParcelModel(), system)
    advance!(sim; dt = 0.01)
    @test current_time(sim) ≈ 0.01                                 # a hand-fixed step is taken as given
    run!(sim; t_stop = 0.015) do s; current_time(s) < 0.015; end
    @test current_time(sim) == 0.015                               # t_stop clips the step: landed exactly
    @test_throws ArgumentError advance!(sim; t_stop = 0.015)       # standing at t_stop: no step to take
    run!(sim; t_stop = 1.0) do s; current_time(s) < 1.0; end
    @test current_time(sim) == 1.0
  end

  @testset "GlaciationCriterion stops every rung on its own state" begin
    parcel = run!(GlaciationCriterion(), Simulation(ParcelModel(), system))
    @test parcel.state.ln_r_w ≤ parcel.generator.conditions.ln_r_min
    @test 100 < current_time(parcel) < 200
    # A deterministic ensemble (σ = 0) glaciates together, at the parcel's time; a stochastic one
    # keeps droplets that see positive fluctuations alive far longer, which is the physics.
    ensemble = Simulation(StationaryLangevin(N_w = 50, N_i = 50, σ_s_w = 0.0, τ_s_w = 60.0), system; dt = 0.05)
    run!(GlaciationCriterion(; t_max = 400.0), ensemble)
    @test all(≤(ensemble.generator.conditions.ln_r_min), ensemble.state.droplets.ln_r)
    @test current_time(ensemble) ≈ current_time(parcel) atol = 0.1
    budget = run!(GlaciationCriterion(; t_max = 1.0), Simulation(ParcelModel(), system))
    @test current_time(budget) ≥ 1.0                               # gave up at t_max
  end

  @testset "a callback reads the cache between iterations" begin
    Random.seed!(1)
    sim = Simulation(NonstationaryLangevin(N_w = 100, N_i = 100, N = 200, σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0),
                     system; dt = 0.05, fast_condensation_model = true)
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
    ps = simulate(ParcelModel(), system; stop_condition = :glaciation)
    sim = run!(GlaciationCriterion(), Simulation(ParcelModel(), system))
    @test current_time(sim) == ps.t[end] && current_step(sim) + 1 == length(ps.t)
    @test exp(sim.state.ln_r_i) == ps.r_i[end]
    Random.seed!(42)
    a = simulate(StationaryLangevin(N_w = 100, N_i = 100, σ_s_w = 0.02, τ_s_w = 60.0), system; t_max = 1.0, dt_save = 0.5, dt = 0.05)
    Random.seed!(42)
    hand = Simulation(StationaryLangevin(N_w = 100, N_i = 100, σ_s_w = 0.02, τ_s_w = 60.0), system; dt = 0.05)
    run!(hand) do s; current_step(s) < 20; end
    @test exp.(hand.state.droplets.ln_r) == a.r_w[:, end]        # bitwise: the same draws, the same steps
    @test a.t == [0.0, 0.5, 1.0]
  end
end
