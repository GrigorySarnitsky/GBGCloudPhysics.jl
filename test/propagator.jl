# Standalone: `julia --project=. -e 'include("test/propagator.jl")'` runs this file alone; the suite includes it.
module TestPropagator

using GBGCloudPhysics
using GBGCloudPhysics.State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState
using GBGCloudPhysics.Generator: ParcelGenerator, StationaryFluctuations, ConditionalRatesLinear, ConditionalRatesKDE,
                                 KDEConditionalRates, LinearConditionalRates, growth_jacobian, deposit!, empty_closure
using GBGCloudPhysics.Cache: StochasticModelCache, ParcelCache, check_deposits, advance_epoch!, growth_rates, fluctuation_drift,
                             conditional_rates, tracer_variance
using GBGCloudPhysics.Observables: mean_s_w, mean_s_i, mean_cubed_radius, mean_water_supersaturation
using GBGCloudPhysics.Propagator: AbstractIntegrator, IntegratorBuffers, ParcelBuffers, allocate_buffers, step!,
                                  StepController, error_norm, initial_step, crosses, land_on_crossing
using Random
using Statistics
using Test

# Propagator and cache tests. The decisive checks: the exact Ornstein–Uhlenbeck relaxation holds at
# ANY step (a fixed-step explicit scheme would not), the explicit part converges at the scheme's
# order (Cauchy self-convergence in the deterministic σ = 0 limit — pathwise ratios are meaningless
# under noise), the registers are per scheme, and the cache refuses stale and mid-iteration reads.

const σ, τ = 0.02, 60.0
# The scenario, its turbulence stated as the cloud's own (τ_ε_s_w for the nonstationary closures);
# `still` is the same cloud with the fluctuations switched off, `quiet` one that states no turbulence.
scenario(; σ_s_w = σ, τ_s_w = τ, τ_ε_s_w = τ, n_w = 20e6, n_i = 0.1e6, s_w = 0.0, turbulent = true) = CloudSystem(
  reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air                           = GasPhase(; s_w, turbulence = turbulent ? SupersaturationFluctuations(; σ_s_w, τ_s_w, τ_ε_s_w) : nothing),
  droplets                      = CondensedPhase(n = n_w, r = 5e-6),
  ice                           = CondensedPhase(n = n_i, r = 1e-6))
const system = scenario()

# The parcel's generator as a run builds it, and a parcel state at given radii and height, its mean
# supersaturation completed by the closed form as every step completes it.
parcel_generator(system) = Simulation(ParcelModel(), system).generator
function parcel_state(generator, r_w, r_i; h = 0.0, n_w = 20e6, n_i = 0.1e6, u_vert = 0.0)
  x = ParcelState(0.0, r_w, r_i, h, n_w, n_i, u_vert)
  x.s_w = mean_water_supersaturation(generator, x)
  return x
end
const still  = scenario(σ_s_w = 0.0)
const quiet  = scenario(turbulent = false)

# The Langevin generator a run builds from a state — which completes the state's mean by the closed
# form, as a run does.
langevin_generator(system, closure, state) = GBGCloudPhysics.SimulationRun._langevin_generator(system, closure, state)

# A hand-assembled stationary run: the state, generator, cache and registers a `simulate` builds.
function assemble(scheme; N = 1000, rng = MersenneTwister(1))
  r_w = fill(system.phases.droplets.r, N); r_i = fill(system.phases.ice.r, N)
  state = StochasticModelState(PhaseSamples(r_w, σ * randn(rng, N), 20e6), PhaseSamples(r_i, σ * randn(rng, N), 0.1e6), nothing,
                               0.0, 0.0, 0.0)
  generator = langevin_generator(system, StationaryFluctuations(), state)
  cache = deposit!(StochasticModelCache(state), state, generator)               # the run's seeding deposit
  return state, generator, cache, allocate_buffers(scheme, state)
end

struct NoSuchScheme <: AbstractIntegrator end

@testset "Propagator" begin
  # The cache is dated storage below the generator (decision 24): it is included before `Generator`
  # and names nothing of it, so the include order itself makes a cache that computes unwritable.
  @testset "the cache sits below the generator and does not compute" begin
    order = [m for m in (:State, :Observables, :Cache, :Generator, :Propagator)]
    included = filter(n -> n in order, names(GBGCloudPhysics; all = true))
    @test findfirst(==(:Cache), order) < findfirst(==(:Generator), order)
    @test !isdefined(GBGCloudPhysics.Cache, :LangevinGenerator) && !isdefined(GBGCloudPhysics.Cache, :estimate_closure)
    @test !isdefined(GBGCloudPhysics.Cache, :deposit!)          # the closing verb lives with the producer
    @test isdefined(GBGCloudPhysics.Generator, :deposit!)
  end

  # The scheme consumes the physics only through whole-right-hand-side verbs (decision 25): it does
  # not import the observables, never reconstructs a mean supersaturation, and derives nothing about
  # the fluctuations' transition — the generator hands it (state, t) → everything.
  @testset "the scheme assembles no physics" begin
    P = GBGCloudPhysics.Propagator
    @test !isdefined(P, :mean_s_w) && !isdefined(P, :mean_s_i)
    @test !isdefined(P, :estimate_closure) && !isdefined(P, :growth_rhs!) && !isdefined(P, :fluctuation_sink!)
    @test !isdefined(P, :relaxation_rate) && !isdefined(P, :noise_amplitude)
    @test isdefined(P, :rhs!) && isdefined(P, :fluctuation_transition) && isdefined(P, :stage_growth_rates)
    # rhs! returns the reconstruction the observables would make, and fills the registers the
    # part-verbs would fill.
    state, generator, cache, _ = assemble(ExponentialHeun(); N = 50)
    d = (droplets = PhaseSamples(similar(state.droplets.r), nothing, nothing), ice = PhaseSamples(similar(state.ice.r), nothing, nothing),
         tracers = nothing)
    r = GBGCloudPhysics.Generator.rhs!(d, generator, state)
    @test r.mean_s_w == state.mean_s_w == mean_water_supersaturation(generator, state) && r.closure === nothing
    @test d.droplets.r == growth_rates(cache).droplets && d.ice.r == growth_rates(cache).ice
    τ = GBGCloudPhysics.Generator.fluctuation_transition(generator, state, 0.0, 0.5)
    @test τ.decay ≈ exp(-0.5 / 60.0) && τ.noise ≈ 0.02 * sqrt(1 - τ.decay^2)   # the exact OU transition, σ = 0.02, τ = 60
  end

  # The conditions are one typed, validated struct — the analogue of HT's FlowConditions — built
  # from the scenario alone: the fact a run fixes from its initial state (the invariant) is the
  # generator's own named field (decision 32), and the turbulence, which is the air's, is the
  # Langevin generator's own field, read off the system (decision 40) — nothing NaN-padded.
  @testset "the conditions are a typed struct of the scenario; the invariant and the turbulence are the generator's" begin
    C = GBGCloudPhysics.Generator.Conditions
    lower = GBGCloudPhysics.Generator._conditions
    p = lower(system)
    @test p isa C && !hasproperty(p, :σ_s_w) && !hasproperty(p, :τ_s_w) && !hasproperty(p, :τ_ε_s_w)
    @test lower(quiet) == p                                                      # the turbulence is no condition
    @test !hasproperty(p, :s_w_inv)                                              # nor is the invariant
    @test !hasproperty(p, :n_w) && !hasproperty(p, :n_i)                         # nor are the concentrations: the state's
    # The positional constructor: every number Float64, the multipliers stored, never folded in.
    q = C(700e2, 258.15, 0.0, DiffusionalGrowth(), DiffusionalGrowth(), 2, 3, 4, 5)
    @test (q.λ_3_w, q.λ_3_i, q.λ_2_w, q.λ_2_i) === (2.0, 3.0, 4.0, 5.0) && q.A_2_w === p.A_2_w
    @test !hasproperty(q, :u_vert)                                               # the updraft is the state's
    # The user's function and the package's evaluation cannot drift apart: every coefficient the two
    # share is equal, at reference states in Float64, whatever the multipliers (none is folded in).
    for (p_0, T_0, s_w_0) in ((700e2, 258.15, 0.0), (900e2, 270.0, -0.05), (500e2, 240.0, 0.02))
      tp = thermodynamic_parameters(; p_0, T_0, s_w_0)
      c = C(p_0, T_0, s_w_0, DiffusionalGrowth(), DiffusionalGrowth(), 2, 3, 4, 5)
      @test all(name -> getfield(c, name) === getfield(tp, name), intersect(fieldnames(typeof(c)), keys(tp)))
      @test length(intersect(fieldnames(typeof(c)), keys(tp))) == 15
    end
    @test_throws UndefKeywordError thermodynamic_parameters(p_0 = 700e2, T_0 = 258.15)
    @test_throws ArgumentError C(700e2, 258.15, 0.0, DiffusionalGrowth(), DiffusionalGrowth(), 1, 1, -1, 1)
    @test_throws ArgumentError C(700e2, 258.15, NaN, DiffusionalGrowth(), DiffusionalGrowth(), 1, 1, 1, 1)
    @test_throws ArgumentError C(-1.0, 258.15, 0.0, DiffusionalGrowth(), DiffusionalGrowth(), 1, 1, 1, 1)
    g = parcel_generator(system)
    @test g.conditions isa C && g.s_w_inv isa Float64 && !hasproperty(g, :turbulence) && !hasproperty(g, :r_w_initial)
    @test parcel_generator(quiet).s_w_inv == g.s_w_inv                            # the parcel ignores the turbulence
    lg = Simulation(StationaryLangevin(), system; N_w = 4, N_i = 4, dt = 0.05).generator
    @test lg.turbulence == system.phases.air.turbulence && lg.turbulence.τ_ε_s_w == τ
    @test GBGCloudPhysics.Generator.relaxation_rate(lg) == -1 / τ               # the stationary closure reads no τ_ε
    @test_throws ArgumentError Simulation(StationaryLangevin(), quiet; N_w = 4, N_i = 4, dt = 0.05)   # no turbulence stated
    @test_throws ArgumentError SupersaturationFluctuations(σ_s_w = -0.02, τ_s_w = 60.0)
    @test_throws ArgumentError SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 0.0)
    @test_throws ArgumentError SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = -1.0)
    @test SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0).τ_ε_s_w == Inf   # undissipated by default
  end

  @testset "registers are per scheme, with no fallback" begin
    state, _, _, heun = assemble(ExponentialHeun())
    @test heun.predictor isa StochasticModelState && heun.noise === nothing && length(heun.rhs.droplets) == 1000
    @test size(heun.predictor.droplets.r) == size(state.droplets.r)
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
      deposit!(cache, state, generator)
      push!(v, var(state.droplets.fluct_s_w))
    end
    @test all(0.95 .< v ./ σ^2 .< 1.05)                       # sampling noise √(2/N) ≈ 1 %
    @test abs(mean(state.droplets.fluct_s_w)) < 4σ / sqrt(20000)
  end

  # The growth channel's counterpart to the exact relaxation above: the schemes advance r², in which
  # the bare law's rate does not depend on the radius, so at constant supersaturation the growth is
  # exact for ANY step — the property the state's move out of log-space bought (decision 22). With
  # n_w = n_i = 0 there is no supersaturation sink and no updraft, so ⟨s_w⟩ is exactly constant.
  @testset "the growth is exact at any step (r² law, σ = 0)" begin
    free = scenario(s_w = 0.01, n_w = 0.0, n_i = 0.0, σ_s_w = 0.0)
    for scheme in (ExponentialHeun(), ExponentialEuler()), dt in (0.05, 5.0, 50.0)
      Random.seed!(3)
      a = simulate(StationaryLangevin(), free; N_w = 4, N_i = 4,
                   t_stop = 100.0, dt_save = 100.0, dt, scheme)
      q = a.generator.conditions
      s_w = a.generator.s_w_inv; s_i = q.A_4 * (s_w + 1) - 1
      @test all(≈(sqrt((5e-6)^2 + 2 * q.A_3_w * s_w * 100.0); rtol = 1e-13), a.r_w[:, end])
      @test all(≈(sqrt((1e-6)^2 + 2 * q.A_3_i * s_i * 100.0); rtol = 1e-13), a.r_i[:, end])
    end
  end

  # A step that would carry a droplet past complete evaporation must land ON zero, not overshoot:
  # in r² the crossing is transversal and the arithmetic says so in one comparison. Under the
  # retired log-radius formulation this same run left droplets at r ~ 1e-49 m even at dt = 0.01,
  # and produced NaN at dt = 1 (decision 22); the cutoff radius that guarded that formulation is
  # gone with it (decision 23) — an evaporated droplet is at exactly zero, and stays there.
  @testset "an evaporating droplet lands on zero at any step" begin
    for dt in (0.01, 0.1, 1.0, 5.0)
      Random.seed!(4)
      a = simulate(StationaryLangevin(), system; N_w = 200, N_i = 20,
                   t_stop = 350.0, dt_save = 350.0, dt)
      @test all(isfinite, a.r_w[:, end])
      @test minimum(a.r_w[:, end]) ≥ 0                        # never negative
      @test any(==(0), a.r_w[:, end])                         # and droplets do reach zero exactly
      @test all(isfinite, a.mean_s_w) && all(isfinite, a.r_i[:, end])   # the run stays regular through it
    end
  end

  # The nonstationary transition carries the variance exactly: iterating the scheme's own
  # (; decay, noise) as a mean-field recursion v → decay² v + noise² reproduces σ² e^{−2T/τ_ε} to
  # rounding at ANY step, where the frozen continuous-time amplitude drifted by 2T·dt/(τ τ_ε) —
  # first order, measured at ratio 2.0 per halving (decision 29).
  @testset "the fluctuation transition is exact in the mean-field variance at any step" begin
    σ, τ, τε, T = 0.02, 60.0, 60.0, 60.0
    empty = scenario(n_w = 0.0, n_i = 0.0, σ_s_w = σ, τ_s_w = τ, τ_ε_s_w = τε)
    sim = Simulation(NonstationaryLangevin(closure = ConditionalRatesLinear()), empty;
                     N_w = 2, N_i = 2, N_tracers = 4, dt = 0.05)
    gen, x = sim.generator, sim.state
    base = copy(x.tracers.fluct_s_w)
    for dt in (0.8, 0.05)
      v = σ^2
      for _ in 1:round(Int, T / dt)
        x.tracers.fluct_s_w .= base .* sqrt(v / var(base))                  # the tracers carrying the variance v
        tr = GBGCloudPhysics.Generator.fluctuation_transition(gen, x, 0.0, dt)
        v = tr.decay^2 * v + tr.noise^2
      end
      @test v ≈ σ^2 * exp(-2T / τε) rtol = 1e-12
    end
    # and the frozen amplitude's first-order drift, for the record
    frozen(v, dt) = (λ = GBGCloudPhysics.Generator.relaxation_rate(gen); d = exp(λ * dt); (d = d, n2 = 2v / τ * (d^2 - 1) / (2λ)))
    drift(dt) = (v = σ^2; for _ in 1:round(Int, T / dt); f = frozen(v, dt); v = f.d^2 * v + f.n2; end; v / (σ^2 * exp(-2T / τε)) - 1)
    @test drift(0.4) ≈ 2T * 0.4 / (τ * τε) rtol = 0.02
    @test drift(0.4) / drift(0.2) ≈ 2 rtol = 0.02
  end

  @testset "temporal order of the explicit part (σ = 0, Cauchy ratios)" begin
    function integrate(scheme, dt)
      sol = simulate(StationaryLangevin(), still; N_w = 2, N_i = 2,
                     t_stop = 40.0, dt_save = 40.0, dt, scheme)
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
    @test mean_s_w(cache) == state.mean_s_w == mean_water_supersaturation(generator, state)
    @test mean_cubed_radius(cache, :droplets) ≈ mean_cubed_radius(state.droplets.r)
    @test growth_rates(cache).droplets isa AbstractVector
    @test_throws ArgumentError tracer_variance(cache)          # the stationary rung has none
    @test_throws ArgumentError fluctuation_drift(cache)
    @test_throws ArgumentError conditional_rates(cache)
    @test_throws UndefKeywordError step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05)   # the stream is required
    step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05; rng = MersenneTwister(1))
    @test_throws ErrorException mean_s_w(cache)                # stale until the closing deposit
    @test_throws ErrorException growth_rates(cache)
    @test_throws ErrorException check_deposits(cache)
    deposit!(cache, state, generator)
    @test check_deposits(cache) === cache
    @test mean_s_w(cache) == state.mean_s_w == mean_water_supersaturation(generator, state)
    @test state.h == 0.05 * state.u_vert
  end

  @testset "the nonstationary cache carries the closure and the sink" begin
    N = 200
    rng = MersenneTwister(2)
    r_w = fill(system.phases.droplets.r, N); r_i = fill(system.phases.ice.r, N)
    tracers = σ * randn(rng, 2N); tracers .-= mean(tracers)
    state = StochasticModelState(PhaseSamples(r_w, σ * randn(rng, N), 20e6), PhaseSamples(r_i, σ * randn(rng, N), 0.1e6), TracerSamples(tracers),
                                 0.0, 0.0, 0.0)
    for (closure, estimate) in ((ConditionalRatesLinear(), LinearConditionalRates), (ConditionalRatesKDE(), KDEConditionalRates))
      generator = langevin_generator(system, closure, state)
      cache = StochasticModelCache(state; closure = empty_closure(generator, state))
      @test_throws ErrorException conditional_rates(cache)     # a fresh cache is unseeded: never deposited
      @test_throws ErrorException mean_s_w(cache)
      deposit!(cache, state, generator)                         # the run's seeding deposit
      @test conditional_rates(cache) isa estimate
      @test tracer_variance(cache) ≈ var(tracers)
      drift = fluctuation_drift(cache)
      @test length(drift.tracers) == 2N && all(isfinite, drift.droplets)
      buffers = allocate_buffers(ExponentialHeun(), state)
      step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05; rng)
      @test_throws ErrorException conditional_rates(cache)     # rebuilt at the predictor, then stale
      deposit!(cache, state, generator)
      @test conditional_rates(cache) isa estimate
    end
  end

  # The parcel scheme: a hand-run fixed-step loop (the controller off) must converge at third
  # order; the Jacobian must match a finite difference of the growth; the cache must throw between
  # a step and its deposit; the controller must shorten a rejected step and grow an easy one.
  @testset "RosenbrockW34 is third order and its Jacobian is exact" begin
    generator = parcel_generator(system)
    function integrate(dt, t_end = 40.0)
      x = parcel_state(generator, 5e-6, 1e-6)
      cache = deposit!(ParcelCache(x), x, generator)
      buffers = allocate_buffers(RosenbrockW34(), x)
      for _ in 1:round(Int, t_end / dt)
        step!(RosenbrockW34(), x, generator, buffers, cache, dt)
        advance_epoch!(cache); deposit!(cache, x, generator)
      end
      return [x.r_w, x.r_i]
    end
    u1, u2, u4 = integrate(0.05), integrate(0.025), integrate(0.0125)
    @test 5.0 < sqrt(sum(abs2, u1 - u2)) / sqrt(sum(abs2, u2 - u4)) < 12.0   # third order ⇒ ≈ 8
    # The Jacobian is taken with respect to the scheme's working variable r², so the finite
    # difference is of `growth_rates` (d(r²)/dt) in r² — perturbed relatively, r² being ~1e-11 m².
    x = parcel_state(generator, 4e-6, 3e-6; h = 7.0)
    p = generator.conditions
    f(y_w, y_i, h = x.h) = GBGCloudPhysics.Generator.growth_rates(generator, parcel_state(generator, sqrt(y_w), sqrt(y_i); h))
    J = growth_jacobian(generator, x)
    y_w, y_i = x.r_w^2, x.r_i^2
    h_w, h_i = 1e-6 * y_w, 1e-6 * y_i
    fd_w = (f(y_w + h_w, y_i), f(y_w - h_w, y_i))
    fd_i = (f(y_w, y_i + h_i), f(y_w, y_i - h_i))
    @test J.ww ≈ (fd_w[1].droplets - fd_w[2].droplets) / 2h_w rtol = 1e-5
    @test J.iw ≈ (fd_w[1].ice      - fd_w[2].ice)      / 2h_w rtol = 1e-5
    @test J.wi ≈ (fd_i[1].droplets - fd_i[2].droplets) / 2h_i rtol = 1e-5
    @test J.ii ≈ (fd_i[1].ice      - fd_i[2].ice)      / 2h_i rtol = 1e-5
    # The height column, ∂f/∂h = ∂f/∂s · A_1 g: lifting the parcel raises the supersaturation.
    δh = 1e-3
    fd_h = (f(y_w, y_i, x.h + δh), f(y_w, y_i, x.h - δh))
    @test J.h_w ≈ (fd_h[1].droplets - fd_h[2].droplets) / 2δh rtol = 1e-6
    @test J.h_i ≈ (fd_h[1].ice      - fd_h[2].ice)      / 2δh rtol = 1e-6
    @test J.h_w > 0 && J.h_i > 0

    # In r² the bare law contributes nothing to the diagonal: what is left is exactly minus the
    # phase relaxation rate, −4π (ρ/ρ_0) A_2 A_3 n r — the analytic statement that the evaporation
    # stiffness of the log-radius formulation was a coordinate artefact (decision 22).
    @test J.ww ≈ -4 * π * p.ρ_w / p.ρ_0 * p.A_2_w * p.A_3_w * x.n_w * x.r_w rtol = 1e-12
    @test abs(J.ww) < 1.0                                         # ~10⁻² s⁻¹: not stiff
  end

  # The event location: with no sink and no forcing the supersaturation is constant, r² is linear
  # in t, and a droplet of radius r₀ vanishes at exactly t* = r₀² / (2 A_3 |s|). A step past that
  # must report the crossing through its raw r² (negative), and the landing must find t* — its
  # first chord IS the closed form here, so the iteration finishes at once (decision 26).
  @testset "the crossing is located on the closed form, to 1e-12" begin
    free = CloudSystem(reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
                       air = GasPhase(s_w = -0.02), droplets = CondensedPhase(n = 0.0, r = 2e-6), ice = CondensedPhase(n = 0.0, r = 1e-6))
    generator = parcel_generator(free)
    p = generator.conditions
    t_star = (2e-6)^2 / (2 * p.A_3_w * abs(generator.s_w_inv))
    x = parcel_state(generator, 2e-6, 1e-6; n_w = 0.0, n_i = 0.0)
    cache = deposit!(ParcelCache(x), x, generator)
    buffers = allocate_buffers(RosenbrockW34(), x)
    dt = 2 * t_star
    _, y = step!(RosenbrockW34(), x, generator, buffers, cache, dt)
    @test y.droplets < 0 && x.r_w == 0 && crosses(buffers.start, y)   # the raw r² carries the sign; the state landed on zero
    @test !crosses(x, y)                                              # a vanished phase never re-crosses
    taken = land_on_crossing(RosenbrockW34(), x, generator, buffers, cache, dt, y)
    @test taken ≈ t_star rtol = 1e-12
    @test x.r_w == 0 && x.r_i > 0 && x.h == 0                         # still air: the parcel does not rise
    @test t_star ≈ -(2e-6)^2 / growth_rates(cache).droplets rtol = 1e-14   # the closed form, on the deposited rate
  end

  @testset "the parcel cache and step control" begin
    generator = parcel_generator(system)
    x = parcel_state(generator, 5e-6, 1e-6)
    cache = ParcelCache(x)
    @test_throws ErrorException growth_rates(cache)                 # allocated, not seeded
    @test_throws ErrorException growth_jacobian(cache)
    deposit!(cache, x, generator)                                   # the run's seeding deposit
    buffers = allocate_buffers(RosenbrockW34(), x)
    @test buffers isa ParcelBuffers && buffers.start !== x
    @test growth_rates(cache).ice > 0                              # ice grows at the start
    dt = initial_step(generator, x, cache; abstol = 1e-12, reltol = 1e-6)
    @test 0 < dt < 1
    # In r² the Hairer estimate is now good enough to be accepted on the first attempt — under the
    # retired log-radius formulation it landed at err ≈ 33 and had to be shrunk several times.
    controller = StepController(; reltol = 1e-6, abstol = 1e-12, order = 3)
    start = (x.s_w, x.r_w, x.r_i, x.h)
    e0, _ = step!(RosenbrockW34(), x, generator, buffers, cache, dt)
    @test error_norm(e0, buffers.start, x, 1e-12, 1e-6) ≤ 1
    @test x.h == dt * x.u_vert && x.s_w == mean_water_supersaturation(generator, x)   # completed in closed form
    copyto!(x, buffers.start)                                      # the step undone
    @test (x.s_w, x.r_w, x.r_i, x.h) === start

    # The rejection path, driven from a deliberately oversized step: the controller shrinks it until
    # the embedded error passes, and the cache stays current at t₀ through every rejection.
    taken, attempts = 10.0, 0
    dt = 10.0
    while true
      estimate, _ = step!(RosenbrockW34(), x, generator, buffers, cache, dt)
      err = error_norm(estimate, buffers.start, x, 1e-12, 1e-6)
      q = GBGCloudPhysics.Propagator.step_factor!(controller, err)
      @test growth_rates(cache).ice > 0                            # a rejection leaves the cache readable
      attempts += 1
      if err ≤ 1
        taken = dt
        @test GBGCloudPhysics.Propagator.accept_step!(controller, err, dt, q) > 0
        break
      end
      copyto!(x, buffers.start)                                    # the rejected step undone
      dt = GBGCloudPhysics.Propagator.reject_step!(controller, dt)
      @test dt < taken; taken = dt                                 # a failed step shrinks
      attempts < 20 || error("no step accepted in 20 attempts")
    end
    @test 1 < attempts < 20
    advance_epoch!(cache)
    @test_throws ErrorException growth_rates(cache)                # stale until the deposit
    @test_throws ErrorException growth_jacobian(cache)
    deposit!(cache, x, generator)
    @test check_deposits(cache) === cache
    q_easy = GBGCloudPhysics.Propagator.step_factor!(controller, 1e-3)
    @test GBGCloudPhysics.Propagator.accept_step!(controller, 1e-3, 1.0, q_easy) > 1.0   # an easy step grows
  end

  @testset "a stationary step allocates nothing at the ensemble's scale" begin
    state, generator, cache, buffers = assemble(ExponentialHeun(); N = 4000)
    rng = MersenneTwister(5)
    step!(ExponentialHeun(), state, generator, buffers, cache, 0.0, 0.05; rng); deposit!(cache, state, generator)
    bytes = @allocated step!(ExponentialHeun(), state, generator, buffers, cache, 0.05, 0.05; rng)
    @test bytes < 4000 * sizeof(Float64)                       # less than one ensemble array
  end
end

end # module TestPropagator
