# Standalone: `julia --project=. -e 'include("test/simulation_run.jl")'` runs this file alone; the suite includes it.
module TestSimulationRun

using GBGCloudPhysics
using GBGCloudPhysics.Cache: growth_rates, conditional_rates, mean_cubed_radius
using GBGCloudPhysics.Propagator: order, allocate_buffers, step!, ExponentialEuler
using GBGCloudPhysics.Generator: LangevinGenerator, StationaryFluctuations, ConditionalRatesLinear, empty_closure
using GBGCloudPhysics.State: StochasticModelState, PhaseSamples, TracerSamples
using GBGCloudPhysics.Observables: mean_s_w, mean_s_i, mean_cubed_radius
using Random
using Statistics
using Test

# The run layer: a Simulation per rung, advance! as one iteration, run! as the observation-first
# loop (n iterations, n + 1 observations, stopping the callback's decision), GlaciationCriterion on
# every rung, and simulate as sugar that reproduces a hand-run loop.

scenario(; σ_s_w = 0.02, turbulent = true) = CloudSystem(
  reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air                           = GasPhase(s_w = 0.0),
  droplets                      = CondensedPhase(n = 20e6,  r = 5e-6),
  ice                           = CondensedPhase(n = 0.1e6, r = 1e-6),
  turbulence                    = turbulent ? SupersaturationFluctuations(; σ_s_w, τ_s_w = 60.0, τ_ε_s_w = 60.0) : nothing)
const system = scenario()
const still  = scenario(σ_s_w = 0.0)           # the fluctuations switched off
const quiet  = scenario(turbulent = false)     # no turbulence stated at all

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
    @test parcel.state.r_w == 0                                    # evaporated completely, exactly
    @test 100 < current_time(parcel) < 200
    # A deterministic ensemble (σ = 0) glaciates together, at the parcel's time; a stochastic one
    # keeps droplets that see positive fluctuations alive far longer, which is the physics.
    ensemble = Simulation(StationaryLangevin(), still; N_w = 50, N_i = 50, dt = 0.05)
    run!(GlaciationCriterion(; t_max = 400.0), ensemble)
    @test all(==(0), ensemble.state.droplets.r)
    @test current_time(ensemble) ≈ current_time(parcel) atol = 0.1
    budget = @test_logs (:warn, r"gave up at t_max") run!(GlaciationCriterion(; t_max = 1.0), Simulation(ParcelModel(), system))
    @test current_time(budget) ≥ 1.0                               # gave up at t_max, and said so
  end

  @testset "a callback reads the cache between iterations" begin
    Random.seed!(1)
    sim = Simulation(NonstationaryLangevin(closure = ConditionalRatesLinear()), system;
                     N_w = 100, N_i = 100, N_tracers = 200, dt = 0.05)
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
    ps = simulate(ParcelModel(), system)
    sim = run!(GlaciationCriterion(), Simulation(ParcelModel(), system))
    @test current_time(sim) == ps.t[end] && current_step(sim) + 1 == length(ps.t)
    @test sim.state.r_i == ps.r_i[end]
    Random.seed!(42)
    a = simulate(StationaryLangevin(), system; N_w = 100, N_i = 100, t_stop = 1.0, dt_save = 0.5, dt = 0.05)
    Random.seed!(42)
    hand = Simulation(StationaryLangevin(), system; N_w = 100, N_i = 100, dt = 0.05)
    run!(hand) do s; current_step(s) < 20; end
    @test hand.state.droplets.r == a.r_w[:, end]                 # bitwise: the same draws, the same steps
    @test a.t ≈ [0.0, 0.5, 1.0]                                     # the clock as it ran, not a nominal j·dt_save
  end

  @testset "a time budget composes with a criterion: lands on it and stops" begin
    sim = run!(GlaciationCriterion(), Simulation(ParcelModel(), system); t_stop = 50.0)
    @test current_time(sim) == 50.0                                # not glaciated, not an error: the budget ended the run
    @test sim.state.r_w > 0
  end

  @testset "the run-level deposit! and state_modified! forms" begin
    sim = run!(Simulation(ParcelModel(), system); t_stop = 10.0) do s; current_time(s) < 10.0; end
    dt_before = sim.dt
    sim.state = GBGCloudPhysics.State.ParcelState(3e-6, sim.state.r_i)   # a radius written by hand — the cache cannot know
    stale = growth_rates(sim.cache).droplets                         # it still serves the old deposit
    state_modified!(sim)
    @test growth_rates(sim.cache).droplets != stale                  # re-deposited at the current time, from the new state
    @test mean_s_w(sim.cache) == mean_s_w(sim.state, current_time(sim), sim.generator.conditions, sim.generator.s_w_inv)
    @test sim.dt != dt_before                                        # and a fresh first step proposed
    run!(sim; t_stop = 20.0) do s; current_time(s) < 20.0; end
    @test current_time(sim) == 20.0
    ens = Simulation(StationaryLangevin(), system; N_w = 20, N_i = 20, dt = 0.05)
    ens.state.droplets.r .*= 2
    @test deposit!(state_modified!(ens)) === ens
    @test mean_cubed_radius(ens.cache, :droplets) ≈ mean(ens.state.droplets.r .^ 3)
  end

  @testset "a non-finite state is an error, raised after the closing deposit" begin
    ens = Simulation(StationaryLangevin(), system; N_w = 20, N_i = 20, dt = 0.05)
    ens.state.droplets.fluct_s_w[1] = NaN; state_modified!(ens)
    @test_throws ErrorException advance!(ens)
    @test isnan(ens.state.droplets.fluct_s_w[1])                    # the state stands where it blew up
    @test_throws ArgumentError Simulation(StationaryLangevin(), system; N_w = 2, N_i = 2, dt = Inf)
    @test_throws ArgumentError advance!(ens; dt = NaN)
  end

  @testset "the front door validates; nothing below it guesses" begin
    @test_throws ArgumentError ReferenceThermodynamicState(p_0 = -1.0, T_0 = 258.15)
    @test_throws ArgumentError ReferenceThermodynamicState(p_0 = 700e2, T_0 = 0.0)
    @test_throws ArgumentError CondensedPhase(n = -1.0, r = 1e-6)
    @test_throws ArgumentError CondensedPhase(n = 1e6, r = -1e-6)
    @test_throws ArgumentError GasPhase(s_w = NaN)
    @test_throws ArgumentError SupersaturationFluctuations(σ_s_w = -0.02, τ_s_w = 60.0)
    @test_throws ArgumentError SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 0.0)
    @test_throws ArgumentError CloudSystem(reference_thermodynamic_state = system.reference_thermodynamic_state,
                                           droplets = system.phases.droplets, ice = system.phases.ice, turbulence = 0.02)
    @test_throws ArgumentError Simulation(StationaryLangevin(), system; N_w = 0, N_i = 1, dt = 0.05)
    @test_throws ArgumentError Simulation(StationaryLangevin(), system; N_w = 1.5, N_i = 1, dt = 0.05)
    @test_throws ArgumentError Simulation(NonstationaryLangevin(), system; N_w = 1, N_i = 1, N_tracers = 1, dt = 0.05)
    @test_throws ArgumentError Simulation(NonstationaryLangevin(), system; N_w = 1, N_i = 1, dt = 0.05)   # no tracers given
    @test_throws ArgumentError Simulation(StationaryLangevin(), quiet; N_w = 1, N_i = 1, dt = 0.05)      # no turbulence stated
    @test_throws ArgumentError NonstationaryLangevin(closure = StationaryFluctuations())
    @test_throws ArgumentError Simulation(ParcelModel(), system; reltol = 0.0)
    @test_throws ArgumentError Simulation(ParcelModel(), system; abstol = -1e-12)
    @test_throws MethodError SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0, τ_sw = 60.0)   # an unknown keyword is refused by the language
    @test_throws UndefKeywordError SupersaturationFluctuations(σ_s_w = 0.02)          # and a missing one
    @test_throws MethodError Simulation(StationaryLangevin(), system; N_w = 4, N_i = 4, N = 8, dt = 0.05)   # the old name of `N_tracers`
    @test order(RosenbrockW34()) == 3                                # the scheme declares its order
    ens = Simulation(StationaryLangevin(), system; N_w = 4, N_i = 4, dt = 0.05)
    @test_throws ArgumentError step!(ExponentialHeun(), ens.state, ens.generator, allocate_buffers(ExponentialEuler(), ens.state), ens.cache, 0.0, 0.05)   # Euler's registers under Heun
    nst = Simulation(NonstationaryLangevin(closure = ConditionalRatesLinear()), system; N_w = 4, N_i = 4, N_tracers = 8, dt = 0.05)
    @test_throws ArgumentError deposit!(ens.cache, nst.state, nst.generator, 0.0)   # a tracer state into a cache with no drift slots
  end

  @testset "simulate reproduces a hand-run loop on the nonstationary rung too" begin
    Random.seed!(43)
    model = NonstationaryLangevin(closure = ConditionalRatesLinear())
    a = simulate(model, system; N_w = 40, N_i = 40, N_tracers = 80, t_stop = 1.0, dt_save = 0.5, dt = 0.05)
    Random.seed!(43)
    hand = Simulation(model, system; N_w = 40, N_i = 40, N_tracers = 80, dt = 0.05)
    run!(hand) do s; current_step(s) < 20; end
    @test hand.state.droplets.r == a.r_w[:, end] && hand.state.tracers.fluct_s_w == a.fluct_s_w[:, end]   # bitwise
  end
end

end # module TestSimulationRun
