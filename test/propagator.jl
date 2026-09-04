using GBGCloudPhysics
using GBGCloudPhysics.State: PhaseSamples, TracerSamples, EnsembleState
using GBGCloudPhysics.Generator: LangevinGenerator, StationaryFluctuations, ConditionalRatesLinear, ConditionalRatesKDE,
                                 KDEConditionalRates, LinearConditionalRates
using GBGCloudPhysics.Cache: EnsembleCache, deposit!, check_deposits, growth_rates, fluctuation_drift,
                             conditional_rates, tracer_variance, state_modified!
using GBGCloudPhysics.Observables: mean_s_w, mean_s_i, mean_cubed_radius
using GBGCloudPhysics.Propagator: AbstractIntegrator, IntegratorBuffers, allocate_buffers, step!
using Random
using Statistics
using Test

# Propagator and cache tests. The decisive checks: the exact Ornstein–Uhlenbeck relaxation holds at
# ANY step (a fixed-step explicit scheme would not), the explicit part converges at the scheme's
# order (Cauchy self-convergence in the deterministic σ = 0 limit — pathwise ratios are meaningless
# under noise), the registers are per scheme, and the cache refuses stale and mid-iteration reads.

const σ, τ = 0.02, 60.0
const system = CloudSystem(
  reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air             = GasPhase(s_w = 0.0),
  droplets        = CondensedPhase(n = 20e6,  r = 5e-6),
  ice             = CondensedPhase(n = 0.1e6, r = 1e-6))

# A hand-assembled stationary run: the state, generator, cache and registers a `simulate` builds.
function assemble(scheme; N = 1000, σ_s_w = σ, rng = MersenneTwister(1))
  r_w = fill(system.phases.droplets.r, N); r_i = fill(system.phases.ice.r, N)
  state = EnsembleState(PhaseSamples(log.(r_w), σ_s_w * randn(rng, N)), PhaseSamples(log.(r_i), σ_s_w * randn(rng, N)), nothing)
  generator = LangevinGenerator(system, StationaryFluctuations(), r_w, r_i; σ_s_w, τ_s_w = τ)
  cache = EnsembleCache(state, generator, 0.0)
  return state, generator, cache, allocate_buffers(scheme, state)
end

struct NoSuchScheme <: AbstractIntegrator end

@testset "Propagator" begin
  @testset "registers are per scheme, with no fallback" begin
    state, _, _, heun = assemble(ExponentialHeun())
    @test heun.predictor isa EnsembleState && heun.noise === nothing
    @test size(heun.predictor.droplets.ln_r) == size(state.droplets.ln_r)
    euler = allocate_buffers(ExponentialEuler(), state)
    @test euler.predictor === nothing && euler.noise.tracers === nothing && length(euler.noise.droplets) == 1000
    @test_throws MethodError allocate_buffers(NoSuchScheme(), state)
  end

  @testset "the relaxation is exact at any step" begin
    # One step of length 2τ on a stationary ensemble must leave the variance at σ² — the exact
    # Ornstein–Uhlenbeck transition; an explicit fixed-step scheme would blow up here.
    state, generator, cache, buffers = assemble(ExponentialHeun(); N = 20000)
    v = [var(state.droplets.fluct_s_w)]
    for n in 0:4
      step!(ExponentialHeun(), state, generator, buffers, cache, 2τ * n, 2τ; rng = MersenneTwister(n))
      deposit!(cache, state, generator, 2τ * (n + 1))
      push!(v, var(state.droplets.fluct_s_w))
    end
    @test all(0.95 .< v ./ σ^2 .< 1.05)                       # sampling noise √(2/N) ≈ 1 %
    @test abs(mean(state.droplets.fluct_s_w)) < 4σ / sqrt(20000)
  end

  @testset "temporal order of the explicit part (σ = 0, Cauchy ratios)" begin
    function integrate(scheme, dt)
      sol = simulate(StationaryLangevin(N_w = 2, N_i = 2, σ_s_w = 0.0, τ_s_w = τ), system;
                     t_max = 40.0, dt_save = 40.0, dt, scheme)
      return vcat(sol.r_w[:, end], sol.r_i[:, end])
    end
    # dt = 0.02/0.01/0.005 is inside the asymptotic regime (the initial ice growth rate is ~7 s⁻¹,
    # so a triple starting at dt = 0.4 measures the pre-asymptotic transient, not the order).
    function ratio(scheme)
      u1, u2, u4 = integrate(scheme, 0.02), integrate(scheme, 0.01), integrate(scheme, 0.005)
      return sqrt(sum(abs2, u1 - u2)) / sqrt(sum(abs2, u2 - u4))
    end
    heun, euler = ratio(ExponentialHeun()), ratio(ExponentialEuler())
    @test 3.0 < heun < 6.0        # second order ⇒ ≈ 4
    @test 1.5 < euler < 3.0       # first order ⇒ ≈ 2
    @test heun > euler
  end

  @testset "the cache refuses stale, taken, and never-deposited reads" begin
    state, generator, cache, buffers = assemble(ExponentialHeun(); N = 50)
    @test mean_s_w(cache) ≈ mean_s_w(state, 0.0, generator.conditions)
    @test mean_cubed_radius(cache, :droplets) ≈ mean_cubed_radius(state.droplets.ln_r)
    @test growth_rates(cache).droplets isa AbstractVector
    @test_throws ArgumentError tracer_variance(cache)          # the stationary rung has none
    @test_throws ArgumentError fluctuation_drift(cache)
    @test_throws ArgumentError conditional_rates(cache)
    step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05)
    @test_throws ErrorException mean_s_w(cache)                # stale until the closing deposit
    @test_throws ErrorException growth_rates(cache)
    @test_throws ErrorException check_deposits(cache)
    deposit!(cache, state, generator, 0.05)
    @test check_deposits(cache) === cache
    @test mean_s_w(cache) ≈ mean_s_w(state, 0.05, generator.conditions)
    state.droplets.ln_r .+= 0.1                                # an out-of-band mutation …
    state_modified!(cache)                                     # … announced
    @test_throws ErrorException mean_s_w(cache)
    deposit!(cache, state, generator, 0.05)
    @test mean_s_w(cache) ≈ mean_s_w(state, 0.05, generator.conditions)
  end

  @testset "the nonstationary cache carries the closure and the sink" begin
    N = 200
    rng = MersenneTwister(2)
    r_w = fill(system.phases.droplets.r, N); r_i = fill(system.phases.ice.r, N)
    tracers = σ * randn(rng, 2N); tracers .-= mean(tracers)
    state = EnsembleState(PhaseSamples(log.(r_w), σ * randn(rng, N)), PhaseSamples(log.(r_i), σ * randn(rng, N)), TracerSamples(tracers))
    for (closure, estimate) in ((ConditionalRatesLinear(), LinearConditionalRates), (ConditionalRatesKDE(), KDEConditionalRates))
      generator = LangevinGenerator(system, closure, r_w, r_i; σ_s_w = σ, τ_s_w = τ, τ_ε_s_w = τ)
      cache = EnsembleCache(state, generator, 0.0)
      @test conditional_rates(cache) isa estimate
      @test tracer_variance(cache) ≈ var(tracers)
      drift = fluctuation_drift(cache)
      @test length(drift.tracers) == 2N && all(isfinite, drift.droplets)
      buffers = allocate_buffers(ExponentialHeun(), state)
      step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05; rng)
      @test_throws ErrorException conditional_rates(cache)     # rebuilt at the predictor, then stale
      deposit!(cache, state, generator, 0.05)
      @test conditional_rates(cache) isa estimate
    end
  end

  @testset "a stationary step allocates nothing at the ensemble's scale" begin
    state, generator, cache, buffers = assemble(ExponentialHeun(); N = 4000)
    rng = MersenneTwister(5)
    step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05; rng); deposit!(cache, state, generator, 0.05)
    bytes = @allocated step!(ExponentialHeun(), state, generator, buffers, cache, 0.05, 0.05; rng)
    @test bytes < 4000 * sizeof(Float64)                       # less than one ensemble array
  end
end
