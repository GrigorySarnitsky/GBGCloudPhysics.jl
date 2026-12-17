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
# every model, the cadence tests every_steps and every_time.

# A parcel run taken to exactly `T` [s]: the steps the controller proposes while they fall short of
# it, then one step by hand onto it.
function advance_to!(sim, T)
  while current_time(sim) + sim.step_policy.dt < T
    advance!(sim)
  end
  current_time(sim) < T && advance!(sim; dt = T - current_time(sim))
  return sim
end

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

  @testset "advance! honours a hand-fixed step; a run stops at its time or one step past it" begin
    sim = Simulation(ParcelModel(); parcel_cloud...)
    advance!(sim; dt = 0.01)
    @test current_time(sim) == 0.01                                # a hand-fixed step is taken as given
    @test_throws ArgumentError advance!(sim; dt = 0.0)
    previous = Ref(0.0)
    run!(sim) do s
      current_time(s) < 1.0 || return false
      previous[] = current_time(s)
      return true
    end
    @test previous[] < 1.0 ≤ current_time(sim)                     # stopped by the callback at the first instant past 1 s
    @test_throws MethodError advance!(sim; t_stop = 2.0)           # no time budget on a step
    @test current_time(advance_to!(sim, 2.0)) == 2.0               # a step by hand lands on an instant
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

  @testset "Random.seed! before a run reproduces it" begin
    for (model, gas, N) in ((slm(), air, 100), (nslm, sampled(80), 40))
      seeded() = (Random.seed!(42); run!(s -> current_step(s) < 20, Simulation(model; conditions, air = gas, cloud(N)...)))
      a, b = seeded(), seeded()
      @test a.state.droplets.r == b.state.droplets.r && a.state.droplets.fluct_s_w == b.state.droplets.fluct_s_w   # bitwise
      @test current_time(a) == 1.0                                 # the fixed step's clock: 20 · 0.05
    end
  end

  @testset "a time budget composes with a criterion in the callback" begin
    glaciated = GlaciationCriterion(; ice_fraction = 1)
    sim = run!(s -> !glaciated(s) && current_time(s) < 50.0, Simulation(ParcelModel(); parcel_cloud...))
    @test 50.0 ≤ current_time(sim) < 51.0                          # not glaciated, not an error: the budget ended the run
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
      p = sim.generator.conditions
      q(f, ::Nothing) = 0.0
      q(f, phase) = f(phase.n, phase.r, p)
      residuals = Float64[]                                    # the budget at every instant, on the phases present
      run!(sim) do s
        x = s.state
        push!(residuals, mean_s_w(s.cache) + p.A_2_w * q(liquid_water_mixing_ratio, x.droplets) + p.A_2_i * q(ice_water_mixing_ratio, x.ice) -
                         sim.generator.s_w_inv - p.A_1 * p.g * x.h)
        return current_step(s) < 40
      end
      # The absent phase has no particles and is not read.
      @test (droplets === nothing) == (sim.state.droplets === nothing) && (ice === nothing) == (sim.state.ice === nothing)
      droplets === nothing && @test growth_rates(sim.cache).droplets === nothing
      ice === nothing && @test growth_rates(sim.cache).ice === nothing
      ice === nothing && @test_throws ArgumentError mean_cubed_radius(sim.cache, :ice)
      @test length(residuals) == 41 && all(r -> abs(r) ≤ 1e-15, residuals)
    end
    # With no droplets there is no glaciation to reach: the test would hold from the start, and is refused.
    sim = Simulation(slm(); conditions, air, ice = i)
    @test_throws ArgumentError GlaciationCriterion(; ice_fraction = 1)(sim)
    # At a negligible variance, the stationary model with the ice absent is the parcel with the droplets alone.
    a, droplets = GasPhase(; s_w = 0.001, u_vert = 0.5), CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 4)
    parcel = advance_to!(Simulation(ParcelModel(); conditions, air = a, droplets), 20.0)
    langevin = run!(s -> current_step(s) < 400, Simulation(slm(; σ_s_w = 1e-15); conditions, air = a, droplets))
    @test current_time(langevin) == 20.0
    @test langevin.state.droplets.r[1] ≈ parcel.state.r_w rtol = 1e-6
    @test mean_s_w(langevin.cache) ≈ mean_s_w(parcel.cache) rtol = 1e-5
  end
end

end # module TestSimulationRun
