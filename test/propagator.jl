# Standalone: `julia --project=. -e 'include("test/propagator.jl")'` runs this file alone; the suite includes it.
module TestPropagator

using GBGCloudPhysics
using GBGCloudPhysics.State: ParcelState, PhaseSample, LangevinState
using GBGCloudPhysics.Generator: noise_correction, fluctuation_transition, ParcelGenerator, LangevinGenerator, ConditionalRatesLinear, ConditionalRatesKDE,
                                 KDEConditionalRates, LinearConditionalRates, growth_jacobian, estimate_closure,
                                 conditional_condensation_rate, conditional_deposition_rate
using GBGCloudPhysics.Cache: LangevinCache, ParcelCache, check_deposits, advance_epoch!, growth_rates,
                             conditional_condensation_rate_at_droplets, conditional_condensation_rate_at_ice,
                             conditional_condensation_rate_at_tracers, conditional_deposition_rate_at_droplets,
                             conditional_deposition_rate_at_ice, conditional_deposition_rate_at_tracers
using GBGCloudPhysics.Observables: mean_cubed_radius, mean_water_supersaturation, supersaturation_invariant,
                                   liquid_water_mixing_ratio, ice_water_mixing_ratio
using GBGCloudPhysics.Propagator: AbstractIntegrator, LangevinBuffers, ParcelBuffers, allocate_buffers, step!,
                                  StepController, error_norm, initial_step, crosses, land_on_crossing
using Random
using Statistics
using Test

# Propagator and cache tests. The decisive checks: the exact Ornstein–Uhlenbeck relaxation holds at
# ANY step (a fixed-step explicit scheme would not), the explicit part converges at the scheme's
# order (Cauchy self-convergence in the deterministic σ = 0 limit — pathwise ratios are meaningless
# under noise), the registers are per scheme, and the cache refuses stale and mid-iteration reads.

const σ, τ = 0.02, 60.0
# The cloud and the models: the stationary model's variance and time, the nonstationary model's
# times (τ_ε_s_w = τ) with the air's initial spread. A phase of n = 1e-300 is dilute enough that its
# sink, ~10⁻³¹¹, falls below the last bit of s_w: its particles grow at a constant supersaturation.
const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const air = GasPhase(; s_w = 0.0)
cloud(N; n_w = 20e6, n_i = 0.1e6) = (droplets = CondensedPhase(; n = n_w, r = 5e-6, number_of_particles = N),
                                    ice = CondensedPhase(; n = n_i, r = 1e-6, number_of_particles = N))
slm(; σ_s_w = σ, dt = 0.05, integration_scheme = IFHeun()) = StationaryLangevin(; var_s_w = σ_s_w^2, τ_s_w = τ, dt, integration_scheme)
nslm(closure; τ_ε_s_w = τ, dt = 0.05) = NonstationaryLangevin(; τ_s_w = τ, τ_ε_s_w, closure, dt)
sampled(N; σ_s_w = σ) = GasPhase(; s_w = 0.0, var_s_w = σ_s_w^2, number_of_tracers = N)
# A Langevin run of `T / dt` steps of the model's fixed `dt`, stopped by its callback at that count;
# `seen(sim)` is called at every instant on the way.
function run_for!(sim, T; seen = Returns(nothing))
  n = round(Int, T / sim.generator.model.dt)
  return run!(sim) do s
    seen(s)
    return current_step(s) < n
  end
end

# The parcel's generator as a run builds it, and a parcel state at given radii and height, its mean
# supersaturation completed by the closed form as every step completes it.
parcel_generator(; air = air, droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6)) =
  Simulation(ParcelModel(); conditions, air, droplets, ice).generator
function parcel_state(generator, r_w, r_i; h = 0.0, n_w = 20e6, n_i = 0.1e6, u_vert = 0.0)
  x = ParcelState(0.0, r_w, r_i, h, n_w, n_i, u_vert)
  x.s_w = mean_water_supersaturation(generator, x)
  return x
end

# The Langevin generator a run builds from a state — the invariant fixed by the state, whose mean is
# then completed by the closed form, as a run does.
function langevin_generator(model, state)
  s_w_inv = supersaturation_invariant(state.mean_s_w, liquid_water_mixing_ratio(state.droplets.n, state.droplets.r, conditions),
                                      ice_water_mixing_ratio(state.ice.n, state.ice.r, conditions), state.h, conditions)
  generator = LangevinGenerator(conditions, model, s_w_inv)
  state.mean_s_w = mean_water_supersaturation(generator, state)
  return generator
end

# A hand-assembled stationary run: the state, generator, cache and registers a `simulate` builds.
function assemble(scheme; N = 1000, rng = MersenneTwister(1))
  r_w = fill(5e-6, N); r_i = fill(1e-6, N)
  state = LangevinState(PhaseSample(r_w, σ * randn(rng, N), 20e6), PhaseSample(r_i, σ * randn(rng, N), 0.1e6), nothing,
                               0.0, 0.0, 0.0)
  generator = langevin_generator(slm(), state)
  cache = deposit!(LangevinCache(state), state, generator)               # the run's seeding deposit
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
    @test !isdefined(GBGCloudPhysics.Cache, :deposit!)          # the closing verb lives with the schemes, as HT's,
    @test !isdefined(GBGCloudPhysics.Generator, :deposit!)      # one place for every model
    @test parentmodule(deposit!) === GBGCloudPhysics.Propagator
  end

  # The scheme consumes the physics only through whole-right-hand-side verbs (decision 25): it does
  # not import the observables, never reconstructs a mean supersaturation, and derives nothing about
  # the fluctuations' transition — the generator hands it (state, t) → everything.
  @testset "the scheme assembles no physics" begin
    P = GBGCloudPhysics.Propagator
    @test !isdefined(P, :mean_ice_supersaturation) && !isdefined(P, :supersaturation_invariant)
    @test !isdefined(P, :estimate_closure) && !isdefined(P, :growth_rhs!)
    @test isdefined(P, :fluctuation_sink!)      # G_n from the cached rates, a whole-right-hand-side verb
    @test !isdefined(P, :relaxation_rate) && !isdefined(P, :noise_amplitude)
    @test isdefined(P, :rhs!) && isdefined(P, :fluctuation_transition) && isdefined(P, :stage_growth_rates)
    # rhs! returns nothing and fills the arrays the part-verbs would fill.
    state, generator, cache, _ = assemble(IFHeun(); N = 50)
    d = (droplets = PhaseSample(similar(state.droplets.r), nothing, nothing), ice = PhaseSample(similar(state.ice.r), nothing, nothing),
         tracers = nothing)
    @test GBGCloudPhysics.Generator.rhs!(d, generator, state) === nothing
    @test d.droplets.r == growth_rates(cache).droplets && d.ice.r == growth_rates(cache).ice
    τ = GBGCloudPhysics.Generator.fluctuation_transition(generator, state, 0.0, 0.5)
    @test τ.decay ≈ exp(-0.5 / 60.0) && τ.noise ≈ 0.02 * sqrt(1 - τ.decay^2)   # the exact OU transition, σ = 0.02, τ = 60
  end

  # The conditions are one typed, validated struct — the analogue of HT's FlowConditions — built by
  # the user from the reference state, the laws and the multipliers: the fact a run fixes from its
  # initial state (the invariant) is the generator's own named field (decision 32), and the
  # turbulence's parameters are the model's, which the Langevin generator holds — nothing NaN-padded.
  @testset "the conditions are a typed struct; the invariant is the generator's, the turbulence the model's" begin
    C = GBGCloudPhysics.Generator.Conditions
    p = conditions
    @test p isa C && !hasproperty(p, :σ_s_w) && !hasproperty(p, :τ_s_w) && !hasproperty(p, :τ_ε_s_w)
    @test !hasproperty(p, :s_w_inv)                                              # nor is the invariant
    @test !hasproperty(p, :n_w) && !hasproperty(p, :n_i)                         # nor are the concentrations: the state's
    # The positional constructor: every number Float64, the multipliers stored, never folded in.
    q = C(700e2, 258.15, 0.0, DiffusionalGrowth(), DiffusionalGrowth(), 2, 3, 4, 5)
    @test (q.λ_3_w, q.λ_3_i, q.λ_2_w, q.λ_2_i) === (2.0, 3.0, 4.0, 5.0) && q.A_2_w === p.A_2_w
    @test !hasproperty(q, :u_vert)                                               # the updraft is the state's
    @test C(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, λ_3_w = 2, λ_3_i = 3, λ_2_w = 4, λ_2_i = 5) == q   # the keyword form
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
    g = parcel_generator()
    @test g.conditions === conditions && g.s_w_inv isa Float64 && g.model isa ParcelModel && !hasproperty(g, :turbulence)
    lg = Simulation(slm(); conditions, air, cloud(4)...).generator
    @test lg.model.var_s_w == σ^2 && lg.model.τ_s_w == τ
    @test GBGCloudPhysics.Generator.relaxation_rate(lg) == -1 / τ               # the stationary model has no τ_ε
    @test_throws ArgumentError StationaryLangevin(; var_s_w = -1e-4, τ_s_w = 60.0, dt = 0.05)
    @test_throws ArgumentError StationaryLangevin(; var_s_w = 1e-4, τ_s_w = 0.0, dt = 0.05)
    @test_throws ArgumentError NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = -1.0, closure = ConditionalRatesLinear(), dt = 0.05)
    @test nslm(ConditionalRatesLinear(); τ_ε_s_w = Inf).τ_ε_s_w == Inf             # undissipated, stated by the user
  end

  @testset "registers are per scheme, with no fallback" begin
    state, _, _, heun = assemble(IFHeun())
    @test heun.predictor isa LangevinState && length(heun.noise.droplets) == 1000 && length(heun.rhs.droplets) == 1000
    @test size(heun.predictor.droplets.r) == size(state.droplets.r)
    euler = allocate_buffers(IFEuler(), state)
    @test euler.predictor === nothing && euler.noise.tracers === nothing && length(euler.noise.droplets) == 1000
    _, generator, cache, _ = assemble(IFHeun())
    @test_throws ArgumentError step!(IFHeun(), state, generator, euler, cache, 0.0, 0.05; rng = Xoshiro(1))
    @test_throws ArgumentError step!(IFEuler(), state, generator, heun, cache, 0.0, 0.05; rng = Xoshiro(1))
    @test_throws MethodError allocate_buffers(NoSuchScheme(), state)
  end

  @testset "the relaxation is exact at any step" begin
    # One step of length 2τ on a stationary ensemble must leave the variance at σ² — the exact
    # Ornstein–Uhlenbeck transition; an explicit fixed-step scheme would blow up here.
    state, generator, cache, buffers = assemble(IFHeun(); N = 20000)
    v = [var(state.droplets.fluct_s_w)]
    for n in 0:4
      step!(IFHeun(), state, generator, buffers, cache, 2τ * n, 2τ; rng = MersenneTwister(n))
      deposit!(cache, state, generator)
      push!(v, var(state.droplets.fluct_s_w))
    end
    @test all(0.95 .< v ./ σ^2 .< 1.05)                       # sampling noise √(2/N) ≈ 1 %
    @test abs(mean(state.droplets.fluct_s_w)) < 4σ / sqrt(20000)
  end

  # The growth channel's counterpart to the exact relaxation above: the schemes advance r², in which
  # the bare law's rate does not depend on the radius, so at constant supersaturation the growth is
  # exact for ANY step — the property the state's move out of log-space bought (decision 22). With
  # dilute phases there is no supersaturation sink and no updraft, so ⟨s_w⟩ is exactly constant.
  @testset "the growth is exact at any step (r² law, σ = 0)" begin
    for scheme in (IFHeun(), IFEuler()), dt in (0.05, 5.0, 50.0)
      a = run_for!(Simulation(slm(; σ_s_w = 0.0, dt, integration_scheme = scheme); conditions, air = GasPhase(; s_w = 0.01),
                              cloud(4; n_w = 1e-300, n_i = 1e-300)..., rng = Xoshiro(3)), 100.0)
      q = a.generator.conditions
      s_w = a.generator.s_w_inv; s_i = q.A_4 * (s_w + 1) - 1
      @test current_time(a) == 100.0
      @test all(≈(sqrt((5e-6)^2 + 2 * q.A_3_w * s_w * 100.0); rtol = 1e-13), a.state.droplets.r)
      @test all(≈(sqrt((1e-6)^2 + 2 * q.A_3_i * s_i * 100.0); rtol = 1e-13), a.state.ice.r)
    end
  end

  # A step that would carry a droplet past complete evaporation must land ON zero, not overshoot:
  # in r² the crossing is transversal and the arithmetic says so in one comparison. Under the
  # retired log-radius formulation this same run left droplets at r ~ 1e-49 m even at dt = 0.01,
  # and produced NaN at dt = 1 (decision 22); the cutoff radius that guarded that formulation is
  # gone with it (decision 23) — an evaporated droplet is at exactly zero, and stays there.
  @testset "an evaporating droplet lands on zero at any step" begin
    for dt in (0.01, 0.1, 1.0, 5.0)
      finite = true
      a = run_for!(Simulation(slm(; dt); conditions, air, droplets = cloud(200).droplets, ice = cloud(20).ice, rng = Xoshiro(4)),
                   350.0; seen = s -> (finite &= isfinite(s.state.mean_s_w)))
      r_w = a.state.droplets.r
      @test all(isfinite, r_w)
      @test minimum(r_w) ≥ 0                                  # never negative
      @test any(==(0), r_w)                                   # and droplets do reach zero exactly
      @test finite && all(isfinite, a.state.ice.r)            # the run stays regular through it
    end
  end

  # The nonstationary transition carries the variance exactly: iterating the scheme's own
  # (; decay, noise) as a mean-field recursion v → decay² v + noise² reproduces σ² e^{−2T/τ_ε} to
  # rounding at ANY step, where the frozen continuous-time amplitude drifted by 2T·dt/(τ τ_ε) —
  # first order, measured at ratio 2.0 per halving (decision 29).
  @testset "the fluctuation transition is exact in the mean-field variance at any step" begin
    σ, τ, τε, T = 0.02, 60.0, 60.0, 60.0
    sim = Simulation(nslm(ConditionalRatesLinear(); τ_ε_s_w = τε); conditions, air = sampled(4; σ_s_w = σ),
                     cloud(2; n_w = 1e-300, n_i = 1e-300)...)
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
      sim = run_for!(Simulation(slm(; σ_s_w = 0.0, dt, integration_scheme = scheme); conditions, air, cloud(2)...), 40.0)
      return vcat(sim.state.droplets.r, sim.state.ice.r)
    end
    # dt = 0.02/0.01/0.005 is inside the asymptotic regime (the initial ice growth rate is ~7 s⁻¹,
    # so a triple starting at dt = 0.4 measures the pre-asymptotic transient, not the order).
    function ratio(scheme)
      u1, u2, u4 = integrate(scheme, 0.02), integrate(scheme, 0.01), integrate(scheme, 0.005)
      return sqrt(sum(abs2, u1 - u2)) / sqrt(sum(abs2, u2 - u4))
    end
    heun, euler = ratio(IFHeun()), ratio(IFEuler())
    @test 3.0 < heun < 6.0        # second order ⇒ ≈ 4
    @test 1.5 < euler < 3.0       # first order ⇒ ≈ 2
    @test heun > euler
  end

  @testset "the noise correction makes the variance second order under a linear sink" begin
    # A linear sink G = -k s' on 16 tracers: the step's expected variance recursion is closed,
    # E[V(T)]/V₀ = ρ^(T/Δt) with ρ = (α(1 - kΔt + k²Δt²/2))² + (noise²/V)(c - kΔt/2)², against the
    # exact e^(-2(k + 1/τ_ε)T). The verbs give α, noise and c; frozen at c = 1 the recursion is first order.
    τ, τε, k, T = 1.0, 1.0, 0.5, 2.0
    sample = randn(Xoshiro(1), 16); sample .-= mean(sample); sample .*= 0.02 / std(sample)
    tracers_alone(dt; fluct_s_w = sample) =
      Simulation(NonstationaryLangevin(; τ_s_w = τ, τ_ε_s_w = τε, closure = ConditionalRatesLinear(), dt); conditions,
                 air = GasPhase(; s_w = 0.0, fluct_s_w, number_of_tracers = 16))
    function errors(dt)
      sim = tracers_alone(dt)
      x, g = sim.state, sim.generator
      α, noise = fluctuation_transition(g, x, 0.0, dt)
      c = noise_correction(g, x, (droplets = nothing, ice = nothing, tracers = -k .* x.tracers.fluct_s_w), 0.0, dt)
      ρ(c) = (α * (1 - k * dt + (k * dt)^2 / 2))^2 + noise^2 / var(x.tracers.fluct_s_w) * (c - k * dt / 2)^2
      return (corrected = ρ(c)^round(Int, T / dt) / exp(-2 * (k + 1 / τε) * T) - 1,
              frozen = ρ(1.0)^round(Int, T / dt) / exp(-2 * (k + 1 / τε) * T) - 1)
    end
    e = errors.((0.2, 0.1, 0.05, 0.025))
    @test collect(getfield.(e, :corrected)) ≈ [0.1006, 0.0287, 0.0077, 0.0020] rtol = 0.005
    @test all(3.4 < e[i].corrected / e[i + 1].corrected < 4.0 for i in 1:3)     # second order
    @test all(1.9 < e[i].frozen / e[i + 1].frozen < 2.1 for i in 1:3)           # first order without it
    # Without a sink the variance is carried exactly, and c = 1; so it is with no variance.
    sim = tracers_alone(0.1)
    @test noise_correction(sim.generator, sim.state, (droplets = nothing, ice = nothing, tracers = zeros(16)), 0.0, 0.1) ≈ 1 atol = 4eps()
    sim = tracers_alone(0.1; fluct_s_w = zeros(16))
    @test noise_correction(sim.generator, sim.state, (droplets = nothing, ice = nothing, tracers = zeros(16)), 0.0, 0.1) == 1
    # The stationary model has no such correction.
    sim = Simulation(slm(); conditions, air, cloud(4)...)
    @test noise_correction(sim.generator, sim.state, nothing, 0.0, 0.05) == 1
  end

  @testset "an evaporating particle lands in the step it crosses zero" begin
    # Dilute droplets at a frozen supersaturation (σ = 0): a constant rate F < 0, and each droplet's
    # exact crossing t* = r₀²/|F|. Both schemes land it at the end of the step that contains t*: the
    # Heun predictor reaching zero ends the step there (it was revived by the corrector, one step
    # late on average, before decision 49).
    s_w, dt = -0.1, 1.0
    F = 2 * conditions.A_3_w * s_w
    y0 = rand(Xoshiro(1), 500) .* 49.5 .+ 0.5                       # r₀² in units of |F| dt
    for scheme in (IFHeun(), IFEuler())
      model = StationaryLangevin(; var_s_w = 0.0, τ_s_w = 60.0, dt, integration_scheme = scheme)
      sim = Simulation(model; conditions, air = GasPhase(; s_w), droplets = CondensedPhase(; n = 1e-300, r = sqrt.(y0 .* abs(F) * dt)))
      landed = fill(NaN, length(y0))
      run!(sim) do s
        for k in eachindex(landed)
          isnan(landed[k]) && s.state.droplets.r[k] == 0 && (landed[k] = current_time(s))
        end
        any(isnan, landed)
      end
      late = (landed .- y0 .* dt) ./ dt
      @test all(x -> -1e-9 ≤ x < 1 + 1e-9, late)                    # the step containing t*
      @test 0.45 < mean(late) < 0.55                                 # half a step, on average
    end
  end

  @testset "the cache refuses stale, taken, and never-deposited reads" begin
    state, generator, cache, buffers = assemble(IFHeun(); N = 50)
    @test growth_rates(cache).droplets isa AbstractVector
    @test !hasproperty(cache, :mean_s_w) && !hasproperty(cache, :mean_r_w_cubed)   # the state's, never duplicated
    @test_throws ArgumentError conditional_condensation_rate_at_tracers(cache)     # the stationary model has none
    @test_throws ArgumentError conditional_deposition_rate_at_droplets(cache)
    @test_throws UndefKeywordError step!(IFHeun(), state, generator, buffers, cache, 0.0, 0.05)   # the stream is required
    step!(IFHeun(), state, generator, buffers, cache, 0.0, 0.05; rng = MersenneTwister(1))
    @test_throws ErrorException growth_rates(cache)            # stale until the closing deposit
    @test_throws ErrorException check_deposits(cache)
    deposit!(cache, state, generator)
    @test check_deposits(cache) === cache
    @test state.mean_s_w == mean_water_supersaturation(generator, state)
    @test state.h == 0.05 * state.u_vert
  end

  @testset "the nonstationary cache carries the conditional rates at every particle" begin
    N = 200
    rng = MersenneTwister(2)
    r_w = fill(5e-6, N); r_i = fill(1e-6, N)
    tracers = σ * randn(rng, 2N); tracers .-= mean(tracers)
    state = LangevinState(PhaseSample(r_w, σ * randn(rng, N), 20e6), PhaseSample(r_i, σ * randn(rng, N), 0.1e6), PhaseSample(nothing, tracers, nothing),
                                 0.0, 0.0, 0.0)
    for (closure, estimate) in ((ConditionalRatesLinear(), LinearConditionalRates), (ConditionalRatesKDE(), KDEConditionalRates))
      generator = langevin_generator(nslm(closure), state)
      cache = LangevinCache(state)
      @test_throws ErrorException conditional_condensation_rate_at_tracers(cache)   # a fresh cache is unseeded: never deposited
      deposit!(cache, state, generator)                         # the run's seeding deposit
      # The rates stored are the estimate's at every particle's own fluctuation, unweighted.
      closure = estimate_closure(generator, state, state.mean_s_w, mean_ice_supersaturation(state.mean_s_w, conditions.A_4))
      @test closure isa estimate
      for (set, condensation, deposition) in ((state.droplets, conditional_condensation_rate_at_droplets, conditional_deposition_rate_at_droplets),
                                              (state.ice, conditional_condensation_rate_at_ice, conditional_deposition_rate_at_ice),
                                              (state.tracers, conditional_condensation_rate_at_tracers, conditional_deposition_rate_at_tracers))
        @test condensation(cache) == conditional_condensation_rate.(Ref(closure), set.fluct_s_w)
        @test deposition(cache) == conditional_deposition_rate.(Ref(closure), set.fluct_s_w)
        @test length(condensation(cache)) == length(set.fluct_s_w)
      end
      # G_n, the sink the step forms from them: −λ_2 A_2 weighted, the tracers' mean removed.
      a_w, a_i = conditions.λ_2_w * conditions.A_2_w, conditions.λ_2_i * conditions.A_2_i
      d = (droplets = PhaseSample(nothing, similar(tracers, N), nothing), ice = PhaseSample(nothing, similar(tracers, N), nothing),
           tracers = PhaseSample(nothing, similar(tracers), nothing))
      condensation = (droplets = conditional_condensation_rate_at_droplets(cache), ice = conditional_condensation_rate_at_ice(cache),
                      tracers = conditional_condensation_rate_at_tracers(cache))
      deposition = (droplets = conditional_deposition_rate_at_droplets(cache), ice = conditional_deposition_rate_at_ice(cache),
                    tracers = conditional_deposition_rate_at_tracers(cache))
      fluctuation_sink!(d, generator, condensation, deposition)
      @test d.droplets.fluct_s_w == .-(a_w .* condensation.droplets .+ a_i .* deposition.droplets)
      @test abs(mean(d.tracers.fluct_s_w)) < 1e-12 * maximum(abs, d.tracers.fluct_s_w)
      buffers = allocate_buffers(IFHeun(), state)
      step!(IFHeun(), state, generator, buffers, cache, 0.0, 0.05; rng)
      @test_throws ErrorException conditional_condensation_rate_at_droplets(cache)  # stale until the closing deposit
      deposit!(cache, state, generator)
      @test length(conditional_deposition_rate_at_tracers(cache)) == 2N
    end
  end

  # The parcel scheme: a hand-run fixed-step loop (the controller off) must converge at third
  # order; the Jacobian must match a finite difference of the growth; the cache must throw between
  # a step and its deposit; the controller must shorten a rejected step and grow an easy one.
  @testset "RosenbrockW34 is third order and its Jacobian is exact" begin
    generator = parcel_generator()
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
    generator = parcel_generator(; air = GasPhase(; s_w = -0.02), droplets = nothing, ice = nothing)   # no water: s_w ≡ −0.02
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
    generator = parcel_generator()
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
    controller = StepController(1e-6, 1e-12)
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
      q = GBGCloudPhysics.Propagator.step_factor!(controller, err, 3)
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
    q_easy = GBGCloudPhysics.Propagator.step_factor!(controller, 1e-3, 3)
    @test GBGCloudPhysics.Propagator.accept_step!(controller, 1e-3, 1.0, q_easy) > 1.0   # an easy step grows
  end

  @testset "the closures' conditional rates for particles of one radius, in closed form" begin
    # At one radius the bare law's condensation rate is linear in the fluctuation,
    # C = 2π (ρ/ρ_0) n r · 2 A_3 (⟨s⟩ + s'), so with particles spread as the tracers are
    # ⟨C_w' | s'⟩ = 4π (ρ_w/ρ_0) n_w r_w A_3,w s', and with s_i' = A_4 s_w' the same for the ice, times A_4.
    p, N = conditions, 20_000
    sample = randn(Xoshiro(7), N); sample .-= mean(sample)
    sample .*= σ / std(sample)
    K_w = 4π * p.ρ_w / p.ρ_0 * 20e6 * 5e-6 * p.A_3_w
    K_i = 4π * p.ρ_i / p.ρ_0 * 0.1e6 * 1e-6 * p.A_3_i * p.A_4
    for closure in (ConditionalRatesLinear(), ConditionalRatesKDE())
      sim = Simulation(nslm(closure); conditions, air = GasPhase(; s_w = 0.01, fluct_s_w = sample, number_of_tracers = N),
                       droplets = CondensedPhase(; n = 20e6, r = 5e-6, fluct_s_w = sample),
                       ice = CondensedPhase(; n = 0.1e6, r = 1e-6, fluct_s_w = sample))
      estimate = estimate_closure(sim.generator, sim.state, sim.state.mean_s_w, mean_ice_supersaturation(sim.state.mean_s_w, p.A_4))
      # The regression divides the covariance by N and the variance by N − 1, a part in N; the
      # kernel's is a smoothed estimate.
      rtol = closure isa ConditionalRatesLinear ? 1.1 / N : 0.02
      for s in (-1.5σ, -σ, σ, 1.5σ)
        @test conditional_condensation_rate(estimate, s) ≈ K_w * s rtol = rtol
        @test conditional_deposition_rate(estimate, s) ≈ K_i * s rtol = rtol
      end
    end
  end

  @testset "the relaxation rate and the noise amplitude hold the variance's balance" begin
    # d⟨s'²⟩/dt = 2λ⟨s'²⟩ + b²: zero at σ² on the stationary model, −2⟨s'²⟩/τ_ε on the nonstationary one.
    G = GBGCloudPhysics.Generator
    stationary = Simulation(slm(); conditions, air, cloud(4)...).generator
    @test G.relaxation_rate(stationary) == -1 / τ && G.noise_amplitude(stationary, 1.0) ≈ sqrt(2 * σ^2 / τ)
    τ_ε, v = 25.0, 3e-4
    nonstationary = Simulation(nslm(ConditionalRatesLinear(); τ_ε_s_w = τ_ε); conditions, air = sampled(4), cloud(4)...).generator
    @test G.relaxation_rate(nonstationary) ≈ -(1 / τ + 1 / τ_ε)
    @test 2 * G.relaxation_rate(nonstationary) * v + G.noise_amplitude(nonstationary, v)^2 ≈ -2 * v / τ_ε
  end

  @testset "the invariant and the error norm, written out" begin
    p = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, λ_2_w = 2, λ_2_i = 3)
    s, q_w, q_i, h = 0.03, 1e-3, 2e-4, 12.0
    invariant = s + 2 * p.A_2_w * q_w + 3 * p.A_2_i * q_i - p.A_1 * 9.81 * h
    @test supersaturation_invariant(s, q_w, q_i, h, p) ≈ invariant rtol = 1e-3       # g to three digits
    @test supersaturation_invariant(s, q_w, q_i, 0.0, p) ≈ s + 2 * p.A_2_w * q_w + 3 * p.A_2_i * q_i rtol = 1e-14
    @test mean_water_supersaturation(supersaturation_invariant(s, q_w, q_i, h, p), q_w, q_i, h, p) ≈ s rtol = 1e-12
    # The same vapour over the two saturation pressures: 1 + s_i = A_4 (1 + s_w).
    @test GBGCloudPhysics.Observables.mean_ice_supersaturation(0.05, 1.2) ≈ 0.26 rtol = 1e-14
    q = GBGCloudPhysics.Thermodynamics.q_v(0.05, 700e2, 258.15)
    @test GBGCloudPhysics.Observables.mean_ice_supersaturation(0.05, p.A_4) ≈ GBGCloudPhysics.Thermodynamics.s_i(q, 700e2, 258.15) rtol = 1e-12
    # √(½ Σ (e/(abstol + max|r| reltol))²): 3 and 4 tolerances give √(25/2).
    a, b = ParcelState(0.0, 4e-6, 1e-6, 0.0, 1.0, 1.0, 0.0), ParcelState(0.0, 5e-6, 0.5e-6, 0.0, 1.0, 1.0, 0.0)
    errors = (3 * (1e-12 + 5e-6 * 1e-6), 4 * (1e-12 + 1e-6 * 1e-6))
    @test error_norm(errors, a, b, 1e-12, 1e-6) ≈ sqrt(25 / 2) rtol = 1e-12
  end

  @testset "a stationary step allocates nothing at the ensemble's scale" begin
    state, generator, cache, buffers = assemble(IFHeun(); N = 4000)
    rng = MersenneTwister(5)
    step!(IFHeun(), state, generator, buffers, cache, 0.0, 0.05; rng); deposit!(cache, state, generator)
    bytes = @allocated step!(IFHeun(), state, generator, buffers, cache, 0.05, 0.05; rng)
    @test bytes < 4000 * sizeof(Float64)                       # less than one ensemble array
  end
end

end # module TestPropagator
