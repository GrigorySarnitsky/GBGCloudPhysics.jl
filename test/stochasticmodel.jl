# Standalone: `julia --project=. -e 'include("test/stochasticmodel.jl")'` runs this file alone; the suite includes it.
module TestStochasticmodel

using GBGCloudPhysics
using GBGCloudPhysics.Cache: mean_s_w
using Test

using Random
using Statistics

# The SDE models are seed-reproducible (the ensemble sampling and the noise draw from the run's own
# stream, seeded by default from one draw of the global RNG), so a Random.seed! before each run gives
# deterministic output. What pins the
# values is the oracles further down — the OU statistics, the σ → 0 reduction to the parcel, the
# retired solvers' ensemble statistics, the tracer-variance decay — and the regression witnesses in
# test/regressions/; shapes, positivity and seed reproducibility are checked here.

# Snapshots of a Langevin run every `dt_save` [s] up to `t_stop` [s], collected by the callback of
# `run!` and stopped by it at the step count: the times, the mean supersaturation, and one column
# per snapshot of the radii and of the fluctuations at the droplets and at the tracers (if any).
function snapshots(sim; t_stop, dt_save)
  dt = sim.generator.model.dt
  save, n = every_steps(round(Int, dt_save / dt)), round(Int, t_stop / dt)
  t, s_w = Float64[], Float64[]
  r_w, r_i, fluct_s_w_w, fluct_s_w = Vector{Float64}[], Vector{Float64}[], Vector{Float64}[], Vector{Float64}[]
  run!(sim) do s
    if save(s)
      x = s.state
      push!(t, current_time(s)); push!(s_w, mean_s_w(s.cache))
      push!(r_w, copy(x.droplets.r)); push!(r_i, copy(x.ice.r)); push!(fluct_s_w_w, copy(x.droplets.fluct_s_w))
      x.tracers === nothing || push!(fluct_s_w, copy(x.tracers.fluct_s_w))
    end
    return current_step(s) < n
  end
  return (; t, mean_s_w = s_w, r_w = reduce(hcat, r_w), r_i = reduce(hcat, r_i), fluct_s_w_w = reduce(hcat, fluct_s_w_w),
          fluct_s_w = isempty(fluct_s_w) ? nothing : reduce(hcat, fluct_s_w))
end

# A parcel run taken to exactly `T` [s]: the steps the controller proposes while they fall short of
# it, then one step by hand onto it.
function advance_to!(sim, T)
  while current_time(sim) + sim.step_policy.dt < T
    advance!(sim)
  end
  current_time(sim) < T && advance!(sim; dt = T - current_time(sim))
  return sim
end

@testset "StochasticModel" begin
  # One cloud; the turbulence is the models' (the stationary model's variance and time, the
  # nonstationary model's times) and the air's initial spread on the nonstationary model. The
  # variants below switch the fluctuations off, dilute the cloud until its particles drain nothing,
  # or leave the variance undissipated. A phase of n = 1e-300 sinks ~10⁻³¹¹, below the last bit.
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  air = GasPhase(; s_w = 0.0)
  cloud(N_w, N_i; n_w = 20e6, n_i = 0.1e6) = (droplets = CondensedPhase(; n = n_w, r = 5e-6, number_of_particles = N_w),
                                             ice = CondensedPhase(; n = n_i, r = 1e-6, number_of_particles = N_i))
  slm(; σ_s_w = 0.02, τ_s_w = 60.0) = StationaryLangevin(; var_s_w = σ_s_w^2, τ_s_w, dt = 0.05)
  nslm(; fast = false, τ_ε_s_w = 60.0, dt = 0.05) =
    NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w, closure = fast ? ConditionalRatesLinear() : ConditionalRatesKDE(), dt)
  sampled(N; σ_s_w = 0.02) = GasPhase(; s_w = 0.0, var_s_w = σ_s_w^2, number_of_tracers = N)

  @testset "Stationary Langevin (SLM)" begin
    function run_slm(seed)
      Random.seed!(seed)
      snapshots(Simulation(slm(); conditions, air, cloud(1000, 1000)...); t_stop = 50.0, dt_save = 10.0)
    end

    a = run_slm(42)
    @test size(a.r_w) == (1000, 6)
    @test all(a.r_w .≥ 0) && all(a.r_i .> 0)                          # a droplet may have evaporated to exactly zero
    @test a.mean_s_w[1] ≈ 0.0 atol = 1e-8
    @test run_slm(42).r_w == a.r_w                                    # seed reproducibility
  end

  @testset "Nonstationary Langevin (nSLM)" begin
    function run_nslm(seed; fast = false)
      Random.seed!(seed)
      snapshots(Simulation(nslm(; fast); conditions, air = sampled(1000), cloud(500, 500)...); t_stop = 20.0, dt_save = 10.0)
    end

    a = run_nslm(7)
    @test size(a.r_w) == (500, 3)
    @test size(a.fluct_s_w) == (1000, 3)                             # empty-tracer ensemble
    @test all(a.r_w .≥ 0) && all(a.r_i .> 0)
    @test run_nslm(7).r_w == a.r_w                                   # seed reproducibility
    af = run_nslm(7; fast = true)
    @test size(af.r_w) == size(a.r_w) && af.r_w != a.r_w                # the linear closure: the same shapes, another run
  end

  # ---------------------------------------------------------------------------------------------
  # Environment-robust oracles for the fluctuation channel. These pin the *physics* of the
  # Langevin models independently of the solver and the RNG stream, so they survive a change of
  # time-stepping scheme where a value pin could not; the tolerances are set by the sampling
  # noise of the ensemble (√(2/N) for a variance, 1/√N for a correlation), not by the solver.

  # The SLM fluctuation s_w' along each particle is an Ornstein–Uhlenbeck process independent of
  # the radii: stationary variance σ², zero mean, correlation ⟨s'(t) s'(t + Δ)⟩ / σ² = exp(−Δ/τ).
  @testset "SLM fluctuations are a stationary OU process (analytic oracle)" begin
    σ, τ, N = 0.02, 60.0, 2000
    Random.seed!(11)
    a = snapshots(Simulation(slm(σ_s_w = σ, τ_s_w = τ); conditions, air, cloud(N, 10)...); t_stop = 240.0, dt_save = 10.0)
    v = [var(a.fluct_s_w_w[:, k]) for k in eachindex(a.t)]
    @test all(0.85 .< v ./ σ^2 .< 1.15)                     # every save: ⟨s'²⟩ = σ² to sampling noise
    @test mean(v[a.t .>= τ]) ≈ σ^2 rtol = 0.05               # pooled stationary variance
    at(t) = findfirst(≈(t), a.t)
    corr(t1, t2) = cor(a.fluct_s_w_w[:, at(t1)], a.fluct_s_w_w[:, at(t2)])
    @test corr(60.0, 120.0) ≈ exp(-1) atol = 0.06            # lag τ
    @test corr(60.0, 180.0) ≈ exp(-2) atol = 0.06            # lag 2τ
    @test abs(mean(a.fluct_s_w_w[:, end])) < 4σ / sqrt(N)    # zero mean, within 4 standard errors
  end

  # With the fluctuations switched off (σ = 0) every particle sees the parcel mean, so the SLM
  # ensemble means must reproduce the parcel model's trajectory — the cross-model reduction of
  # docs/ARCHITECTURE.md §10. The tolerance is the SDE scheme's time-discretization error at
  # dt = 0.05 (measured ~1e-5 for r_w, ~2e-4 for the fast-growing ice at early times).
  @testset "σ → 0: the SLM reduces to the parcel model (cross-model oracle)" begin
    Random.seed!(12)
    b = snapshots(Simulation(slm(σ_s_w = 0.0); conditions, air, cloud(4, 4)...); t_stop = 60.0, dt_save = 10.0)
    @test all(iszero, b.fluct_s_w_w)
    parcel = (droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6))
    ps = Simulation(ParcelModel(); conditions, air, parcel...)
    for (k, t) in enumerate(b.t)
      advance_to!(ps, t)                                              # the parcel taken onto each snapshot's instant
      @test mean(b.r_w[:, k]) ≈ ps.state.r_w rtol = 1e-3
      @test mean(b.r_i[:, k]) ≈ ps.state.r_i rtol = 1e-3
      @test b.mean_s_w[k] ≈ mean_s_w(ps.cache) atol = 1e-5
    end
  end

  # The transitional oracle of the solver retirement (docs/ARCHITECTURE.md decision 15, stage 2):
  # ensemble means of the retired SciML integrations — SRA2 (SLM) and SRIW1 (nSLM), fixed dt = 0.05,
  # captured 2026-09-04 at N_w = N_i = 20000 (SLM) and N_w = N_i = 2000, N = 4000 (nSLM), with the
  # standard errors of those means — must be reproduced by the package's own schemes to within the
  # combined sampling noise. A z-score is |Δmean| / √(SE_ref² + SE_new²); the bound is 4.
  @testset "the schemes reproduce the retired SciML solvers' ensemble statistics" begin
    se(x) = std(x) / sqrt(length(x))
    z(x, ref, se_ref) = abs(mean(x) - ref) / sqrt(se(x)^2 + se_ref^2)
    Random.seed!(201)
    a = snapshots(Simulation(slm(); conditions, air, cloud(20000, 20000)...); t_stop = 50.0, dt_save = 10.0)
    reference = ((10.0, 4.7481625020e-06, 1.06e-08, 9.7992256230e-06, 4.87e-09),
                 (30.0, 4.0425308239e-06, 2.25e-08, 1.6785570617e-05, 8.12e-09),
                 (50.0, 3.6127582599e-06, 2.68e-08, 2.1462496266e-05, 1.01e-08))
    for (t, r_w, se_w, r_i, se_i) in reference
      k = findfirst(≈(t), a.t)
      @test z(a.r_w[:, k], r_w, se_w) < 4
      @test z(a.r_i[:, k], r_i, se_i) < 4
    end
    for (fast, r_w, se_w, r_i, se_i) in ((false, 4.5700318360e-06, 4.17e-08, 1.3815861559e-05, 1.33e-08),
                                         (true,  4.5944898934e-06, 4.19e-08, 1.3829449585e-05, 1.35e-08))
      Random.seed!(202)
      b = snapshots(Simulation(nslm(; fast); conditions, air = sampled(4000), cloud(2000, 2000)...); t_stop = 20.0, dt_save = 10.0)
      @test z(b.r_w[:, end], r_w, se_w) < 4
      @test z(b.r_i[:, end], r_i, se_i) < 4
    end
  end

  # Without condensed water (n_w = n_i = 1e-300) the nSLM's conditional-rate sink vanishes and the
  # tracer variance obeys d⟨s'²⟩/dt = −2⟨s'²⟩/τ_ε exactly (the variance equation in the
  # `NonstationaryLangevin` docstring): ⟨s'²⟩(t) = σ² exp(−2t/τ_ε). The noise amplitude is read off
  # the finite ensemble, so the variance is itself a stochastic process with relative fluctuation
  # ~√(2/N) per τ — hence N = 4000 and a 10 % tolerance. Both closures vanish identically here, so
  # the full and the fast run coincide bitwise on the same seed.
  @testset "nSLM tracer variance decays as σ² e^{-2t/τ_ε} without particles (analytic oracle)" begin
    σ, τ_ε = 0.02, 60.0
    run_empty(fast; dt = 0.05) = (Random.seed!(13);
      snapshots(Simulation(nslm(; fast, τ_ε_s_w = τ_ε, dt); conditions, air = sampled(4000; σ_s_w = σ),
                           cloud(10, 10; n_w = 1e-300, n_i = 1e-300)...); t_stop = 60.0, dt_save = 30.0))
    c = run_empty(true)
    for (k, t) in enumerate(c.t)
      @test var(c.fluct_s_w[:, k]) / σ^2 ≈ exp(-2t / τ_ε) rtol = 0.1
    end
    @test run_empty(false).fluct_s_w == c.fluct_s_w
    # The transition carries the variance exactly, so a step twenty times longer is as good here
    # (decision 29; the frozen amplitude would sit 1.7 % high at dt = 0.5 over 60 s).
    big = run_empty(true; dt = 0.5)
    @test var(big.fluct_s_w[:, end]) / σ^2 ≈ exp(-2 * 60.0 / τ_ε) rtol = 0.1
  end

  # τ_ε_s_w = Inf is the same equations with the dissipation term switched off: a forced field,
  # whose variance turbulence never drains. Without particles nothing else drains it either, so the
  # variance is conserved — the σ² e^{-2t/τ_ε} oracle above at its τ_ε → ∞ limit. It is *not* the
  # stationary model: there the variance is held fixed by construction, here it is free to move and
  # simply has nothing moving it.
  @testset "nSLM at τ_ε_s_w = Inf: a forced field conserves the tracer variance (analytic oracle)" begin
    σ = 0.02
    model = nslm(; fast = true, τ_ε_s_w = Inf)
    @test model.τ_ε_s_w == Inf                                               # the constructor accepts it
    forced = (air = sampled(4000; σ_s_w = σ), cloud(10, 10; n_w = 1e-300, n_i = 1e-300)...)
    Random.seed!(13)
    c = snapshots(Simulation(model; conditions, forced...); t_stop = 60.0, dt_save = 30.0)
    for k in eachindex(c.t)
      @test var(c.fluct_s_w[:, k]) / σ^2 ≈ 1 rtol = 0.1             # conserved, not decaying
    end
    @test all(isfinite, c.fluct_s_w)
    # The fluctuations still decorrelate along trajectories at τ_s_w: only the *variance* is undrained.
    sim = Simulation(model; conditions, forced...)
    @test relaxation_rate(sim.generator) ≈ -1 / 60.0                # 1/τ_s_w + 1/∞
    @test all(isfinite, values(fluctuation_transition(sim.generator, sim.state, 0.0, 0.05)))
  end
end

end # module TestStochasticmodel
