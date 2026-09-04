using GBGCloudPhysics
using GBGCloudPhysics.State: ParcelState, PhaseSamples, TracerSamples, EnsembleState
using GBGCloudPhysics.Generator: ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesLinear, ConditionalRatesKDE,
                                 KDEConditionalRates, LinearConditionalRates, growth_jacobian
using GBGCloudPhysics.Cache: EnsembleCache, ParcelCache, deposit!, check_deposits, advance_epoch!, growth_rates, fluctuation_drift,
                             conditional_rates, tracer_variance, state_modified!
using GBGCloudPhysics.Observables: mean_s_w, mean_s_i, mean_cubed_radius
using GBGCloudPhysics.Propagator: AbstractIntegrator, IntegratorBuffers, allocate_buffers, step!, step,
                                  StepController, error_norm, initial_step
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

  # The parcel scheme: a hand-run fixed-step loop (the controller off) must converge at third
  # order; the Jacobian must match a finite difference of the growth; the cache must throw between
  # a step and its deposit; the controller must shorten a rejected step and grow an easy one.
  @testset "RosenbrockW34 is third order and its Jacobian is exact" begin
    generator = ParcelGenerator(system)
    function integrate(dt, t_end = 40.0)
      x = ParcelState(log(5e-6), log(1e-6))
      cache = ParcelCache(x, generator, 0.0)
      buffers = allocate_buffers(RosenbrockW34(), x)
      t = 0.0
      for _ in 1:round(Int, t_end / dt)
        x, _ = step(RosenbrockW34(), x, generator, buffers, cache, t, dt)
        t += dt; advance_epoch!(cache); deposit!(cache, x, generator, t)
      end
      return [x.ln_r_w, x.ln_r_i]
    end
    u1, u2, u4 = integrate(0.05), integrate(0.025), integrate(0.0125)   # the asymptotic regime (measured 8.07)
    @test 5.0 < sqrt(sum(abs2, u1 - u2)) / sqrt(sum(abs2, u2 - u4)) < 12.0   # third order ⇒ ≈ 8
    # the Jacobian against central differences of the growth rates
    x = ParcelState(log(4e-6), log(3e-6)); t = 7.0
    p = generator.conditions
    f(y) = (s_w = mean_s_w(y, t, p); GBGCloudPhysics.Generator.growth_rates(generator, y, s_w, mean_s_i(s_w, p)))
    J = growth_jacobian(generator, x, mean_s_w(x, t, p), mean_s_i(mean_s_w(x, t, p), p))
    h = 1e-6
    fd_w = (f(ParcelState(x.ln_r_w + h, x.ln_r_i)), f(ParcelState(x.ln_r_w - h, x.ln_r_i)))
    fd_i = (f(ParcelState(x.ln_r_w, x.ln_r_i + h)), f(ParcelState(x.ln_r_w, x.ln_r_i - h)))
    @test J.ww ≈ (fd_w[1].droplets - fd_w[2].droplets) / 2h rtol = 1e-6
    @test J.iw ≈ (fd_w[1].ice      - fd_w[2].ice)      / 2h rtol = 1e-6
    @test J.wi ≈ (fd_i[1].droplets - fd_i[2].droplets) / 2h rtol = 1e-6
    @test J.ii ≈ (fd_i[1].ice      - fd_i[2].ice)      / 2h rtol = 1e-6
    @test J.dt_w == 0 && J.dt_i == 0                              # no updraft in this system
  end

  @testset "the parcel cache and step control" begin
    generator = ParcelGenerator(system)
    x = ParcelState(log(5e-6), log(1e-6))
    cache = ParcelCache(x, generator, 0.0)
    buffers = allocate_buffers(RosenbrockW34(), x)
    @test buffers.predictor === nothing && buffers.noise === nothing
    @test growth_rates(cache).ice > 0                              # ice grows at the start
    dt = initial_step(generator, x, cache, 0.0; abstol = 1e-6, reltol = 1e-8)
    @test 0 < dt < 1
    # The Hairer estimate is a starting guess; the controller rejects and shrinks it until a step
    # passes the tolerance (measured: the first attempt sits at err ≈ 33), and the cache stays
    # current at t₀ through every rejection.
    controller = StepController(; reltol = 1e-8, abstol = 1e-6, order = 3)
    y, taken, attempts = x, dt, 0
    while true
      y, error = step(RosenbrockW34(), x, generator, buffers, cache, 0.0, dt)
      err = error_norm(error, x, y, 1e-6, 1e-8)
      q = GBGCloudPhysics.Propagator.step_factor!(controller, err)
      @test growth_rates(cache).ice > 0                            # a rejection leaves the cache readable
      attempts += 1
      if err ≤ 1
        taken = dt
        @test GBGCloudPhysics.Propagator.accept_step!(controller, err, dt, q) > 0
        break
      end
      dt = GBGCloudPhysics.Propagator.reject_step!(controller, dt)
      @test dt < taken; taken = dt                                 # a failed step shrinks
      attempts < 20 || error("no step accepted in 20 attempts")
    end
    @test 1 < attempts < 20
    advance_epoch!(cache)
    @test_throws ErrorException growth_rates(cache)                # stale until the deposit
    @test_throws ErrorException growth_jacobian(cache)
    deposit!(cache, y, generator, taken)
    @test check_deposits(cache) === cache
    q_easy = GBGCloudPhysics.Propagator.step_factor!(controller, 1e-3)
    @test GBGCloudPhysics.Propagator.accept_step!(controller, 1e-3, 1.0, q_easy) > 1.0   # an easy step grows
  end

  @testset "a stationary step allocates nothing at the ensemble's scale" begin
    state, generator, cache, buffers = assemble(ExponentialHeun(); N = 4000)
    rng = MersenneTwister(5)
    step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05; rng); deposit!(cache, state, generator, 0.05)
    bytes = @allocated step!(ExponentialHeun(), state, generator, buffers, cache, 0.05, 0.05; rng)
    @test bytes < 4000 * sizeof(Float64)                       # less than one ensemble array
  end
end
