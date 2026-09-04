using GBGCloudPhysics
using Test
using Random
using Statistics

# The SDE rungs are seed-reproducible (the solver and the ensemble sampling draw from the global
# RNG), so a Random.seed! before each run gives deterministic output. The golden means below are
# env-pinned regression guards (rtol catches a refactor regression while tolerating tiny
# floating-point drift); shapes, positivity, and seed reproducibility are version-robust.

@testset "StatisticalModel" begin
  system = CloudSystem(
    reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
    air             = GasPhase(s_w = 0.0),
    droplets        = CondensedPhase(n = 20e6,  r = 5e-6),
    ice             = CondensedPhase(n = 0.1e6, r = 1e-6))

  @testset "Stationary Langevin (SLM)" begin
    function run_slm(seed)
      Random.seed!(seed)
      simulate(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0),
        system; t_max = 50.0, dt_save = 10.0, adaptive = false, dt = 0.05)
    end

    a = run_slm(42)
    @test size(a.r_w) == (1000, 6)
    @test all(a.r_w .> 0) && all(a.r_i .> 0)
    @test a.mean_s_w[1] ≈ 0.0 atol = 1e-8
    @test run_slm(42).r_w == a.r_w                                    # seed reproducibility
    @test mean(a.r_w[:, end]) ≈ 3.5933593209547637e-6 rtol = 1e-3 skip = SKIP_GOLDEN  # golden

    @testset "interpolating solution is callable" begin
      mid = a(a.t[end] / 2)
      @test length(mid.r_w) == 1000 && all(mid.r_w .> 0)
      @test haskey(mid, :mean_s_w) && haskey(mid, :mean_s_i)
    end
  end

  @testset "Nonstationary Langevin (nSLM)" begin
    function run_nslm(seed; fast = false)
      Random.seed!(seed)
      simulate(NonstationaryLangevin(N_w = 500, N_i = 500, N = 1000, σ_s_w = 0.02,
        τ_s_w = 60.0, τ_ε_s_w = 60.0), system;
        t_max = 20.0, dt_save = 10.0, adaptive = false, dt = 0.05, fast_condensation_model = fast)
    end

    a = run_nslm(7)
    @test size(a.r_w) == (500, 3)
    @test size(a.fluct_s_w) == (1000, 3)                             # empty-tracer ensemble
    @test all(a.r_w .> 0) && all(a.r_i .> 0)
    @test run_nslm(7).r_w == a.r_w                                   # seed reproducibility
    @test mean(a.r_w[:, end]) ≈ 4.505654436130621e-6  rtol = 1e-3 skip = SKIP_GOLDEN  # golden, full closure
    af = run_nslm(7; fast = true)
    @test mean(af.r_w[:, end]) ≈ 4.4931307060771685e-6 rtol = 1e-3 skip = SKIP_GOLDEN  # golden, fast closure
  end

  # ---------------------------------------------------------------------------------------------
  # Environment-robust oracles for the fluctuation channel. These pin the *physics* of the
  # Langevin rungs independently of the solver and the RNG stream, so they survive a change of
  # time-stepping scheme where the goldens above cannot; the tolerances are set by the sampling
  # noise of the ensemble (√(2/N) for a variance, 1/√N for a correlation), not by the solver.

  # The SLM fluctuation s_w' along each particle is an Ornstein–Uhlenbeck process independent of
  # the radii: stationary variance σ², zero mean, correlation ⟨s'(t) s'(t + Δ)⟩ / σ² = exp(−Δ/τ).
  @testset "SLM fluctuations are a stationary OU process (analytic oracle)" begin
    σ, τ, N = 0.02, 60.0, 2000
    Random.seed!(11)
    a = simulate(StationaryLangevin(N_w = N, N_i = 10, σ_s_w = σ, τ_s_w = τ), system;
                 t_max = 240.0, dt_save = 10.0, adaptive = false, dt = 0.05)
    v = [var(a.fluct_s_w_w[:, k]) for k in eachindex(a.t)]
    @test all(0.85 .< v ./ σ^2 .< 1.15)                     # every save: ⟨s'²⟩ = σ² to sampling noise
    @test mean(v[a.t .>= τ]) ≈ σ^2 rtol = 0.05               # pooled stationary variance
    at(t) = findfirst(==(t), a.t)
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
    b = simulate(StationaryLangevin(N_w = 4, N_i = 4, σ_s_w = 0.0, τ_s_w = 60.0), system;
                 t_max = 60.0, dt_save = 10.0, adaptive = false, dt = 0.05)
    ps = simulate(ParcelModel(), system; stop_condition = :t_max, t_max = 60.0)
    for (k, t) in enumerate(b.t)
      @test mean(b.r_w[:, k]) ≈ ps(t).r_w rtol = 1e-3
      @test mean(b.r_i[:, k]) ≈ ps(t).r_i rtol = 1e-3
      @test b.mean_s_w[k] ≈ ps(t).s_w atol = 1e-5
    end
  end

  # Without condensed particles (n_w = n_i = 0) the nSLM's conditional-rate sink vanishes and the
  # tracer variance obeys d⟨s'²⟩/dt = −2⟨s'²⟩/τ_ε exactly (the variance equation in the
  # `NonstationaryLangevin` docstring): ⟨s'²⟩(t) = σ² exp(−2t/τ_ε). The noise amplitude is read off
  # the finite ensemble, so the variance is itself a stochastic process with relative fluctuation
  # ~√(2/N) per τ — hence N = 4000 and a 10 % tolerance. Both closures vanish identically here, so
  # the full and the fast run coincide bitwise on the same seed.
  @testset "nSLM tracer variance decays as σ² e^{-2t/τ_ε} without particles (analytic oracle)" begin
    σ, τ_ε = 0.02, 60.0
    empty = CloudSystem(
      reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
      air             = GasPhase(s_w = 0.0),
      droplets        = CondensedPhase(n = 0.0, r = 5e-6),
      ice             = CondensedPhase(n = 0.0, r = 1e-6))
    run_empty(fast) = (Random.seed!(13);
      simulate(NonstationaryLangevin(N_w = 10, N_i = 10, N = 4000, σ_s_w = σ, τ_s_w = 60.0, τ_ε_s_w = τ_ε),
               empty; t_max = 60.0, dt_save = 30.0, adaptive = false, dt = 0.05, fast_condensation_model = fast))
    c = run_empty(true)
    for (k, t) in enumerate(c.t)
      @test var(c.fluct_s_w[:, k]) / σ^2 ≈ exp(-2t / τ_ε) rtol = 0.1
    end
    @test run_empty(false).fluct_s_w == c.fluct_s_w
  end
end
