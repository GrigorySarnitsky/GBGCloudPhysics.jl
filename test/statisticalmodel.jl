# Standalone: `julia --project=. -e 'include("test/statisticalmodel.jl")'` runs this file alone; the suite includes it.
module TestStatisticalmodel

using GBGCloudPhysics
using Test

using Random
using Statistics

# The SDE rungs are seed-reproducible (the ensemble sampling and the noise draw from the global
# RNG by default), so a Random.seed! before each run gives deterministic output. What pins the
# values is the oracles further down — the OU statistics, the σ → 0 reduction to the parcel, the
# retired solvers' ensemble statistics, the tracer-variance decay — and the regression witnesses in
# test/regressions/; shapes, positivity and seed reproducibility are checked here.

@testset "StatisticalModel" begin
  system = CloudSystem(
    reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
    air                           = GasPhase(s_w = 0.0),
    droplets                      = CondensedPhase(n = 20e6,  r = 5e-6),
    ice                           = CondensedPhase(n = 0.1e6, r = 1e-6))

  @testset "Stationary Langevin (SLM)" begin
    function run_slm(seed)
      Random.seed!(seed)
      simulate(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0),
        system; t_stop = 50.0, dt_save = 10.0, dt = 0.05)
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
      simulate(NonstationaryLangevin(N_w = 500, N_i = 500, N = 1000, σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0,
        closure = fast ? ConditionalRatesLinear() : ConditionalRatesKDE()), system;
        t_stop = 20.0, dt_save = 10.0, dt = 0.05)
    end

    a = run_nslm(7)
    @test size(a.r_w) == (500, 3)
    @test size(a.fluct_s_w) == (1000, 3)                             # empty-tracer ensemble
    @test all(a.r_w .≥ 0) && all(a.r_i .> 0)
    @test run_nslm(7).r_w == a.r_w                                   # seed reproducibility
    af = run_nslm(7; fast = true)
    @test size(af.r_w) == size(a.r_w) && af.r_w != a.r_w                # the linear closure: the same shapes, another run
    at = a(a.t[2])                                                     # the nSLM interpolant, by value
    @test at.r_w == a.r_w[:, 2] && at.fluct_s_w == a.fluct_s_w[:, 2]
    @test at.mean_s_w ≈ a.mean_s_w[2] rtol = 1e-12
  end

  # ---------------------------------------------------------------------------------------------
  # Environment-robust oracles for the fluctuation channel. These pin the *physics* of the
  # Langevin rungs independently of the solver and the RNG stream, so they survive a change of
  # time-stepping scheme where a value pin could not; the tolerances are set by the sampling
  # noise of the ensemble (√(2/N) for a variance, 1/√N for a correlation), not by the solver.

  # The SLM fluctuation s_w' along each particle is an Ornstein–Uhlenbeck process independent of
  # the radii: stationary variance σ², zero mean, correlation ⟨s'(t) s'(t + Δ)⟩ / σ² = exp(−Δ/τ).
  @testset "SLM fluctuations are a stationary OU process (analytic oracle)" begin
    σ, τ, N = 0.02, 60.0, 2000
    Random.seed!(11)
    a = simulate(StationaryLangevin(N_w = N, N_i = 10, σ_s_w = σ, τ_s_w = τ), system;
                 t_stop = 240.0, dt_save = 10.0, dt = 0.05)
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
    b = simulate(StationaryLangevin(N_w = 4, N_i = 4, σ_s_w = 0.0, τ_s_w = 60.0), system;
                 t_stop = 60.0, dt_save = 10.0, dt = 0.05)
    ps = simulate(ParcelModel(), system; stop = nothing, t_stop = 60.0)
    for (k, t) in enumerate(b.t)
      @test mean(b.r_w[:, k]) ≈ ps(t).r_w rtol = 1e-3
      @test mean(b.r_i[:, k]) ≈ ps(t).r_i rtol = 1e-3
      @test b.mean_s_w[k] ≈ ps(t).mean_s_w atol = 1e-5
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
    a = simulate(StationaryLangevin(N_w = 20000, N_i = 20000, σ_s_w = 0.02, τ_s_w = 60.0), system;
                 t_stop = 50.0, dt_save = 10.0, dt = 0.05)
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
      b = simulate(NonstationaryLangevin(N_w = 2000, N_i = 2000, N = 4000, σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0,
                                         closure = fast ? ConditionalRatesLinear() : ConditionalRatesKDE()),
                   system; t_stop = 20.0, dt_save = 10.0, dt = 0.05)
      @test z(b.r_w[:, end], r_w, se_w) < 4
      @test z(b.r_i[:, end], r_i, se_i) < 4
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
      reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
      air                           = GasPhase(s_w = 0.0),
      droplets                      = CondensedPhase(n = 0.0, r = 5e-6),
      ice                           = CondensedPhase(n = 0.0, r = 1e-6))
    run_empty(fast; dt = 0.05) = (Random.seed!(13);
      simulate(NonstationaryLangevin(N_w = 10, N_i = 10, N = 4000, σ_s_w = σ, τ_s_w = 60.0, τ_ε_s_w = τ_ε,
                                     closure = fast ? ConditionalRatesLinear() : ConditionalRatesKDE()),
               empty; t_stop = 60.0, dt_save = 30.0, dt))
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
    empty = CloudSystem(
      reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
      air                           = GasPhase(s_w = 0.0),
      droplets                      = CondensedPhase(n = 0.0, r = 5e-6),
      ice                           = CondensedPhase(n = 0.0, r = 1e-6))
    forced = NonstationaryLangevin(N_w = 10, N_i = 10, N = 4000, σ_s_w = σ, τ_s_w = 60.0, τ_ε_s_w = Inf,
                                   closure = ConditionalRatesLinear())
    @test forced.τ_ε_s_w == Inf                                     # the constructor accepts it
    Random.seed!(13)
    c = simulate(forced, empty; t_stop = 60.0, dt_save = 30.0, dt = 0.05)
    for k in eachindex(c.t)
      @test var(c.fluct_s_w[:, k]) / σ^2 ≈ 1 rtol = 0.1             # conserved, not decaying
    end
    @test all(isfinite, c.fluct_s_w)
    # The fluctuations still decorrelate along trajectories at τ_s_w: only the *variance* is undrained.
    sim = Simulation(forced, empty; dt = 0.05)
    @test relaxation_rate(sim.generator) ≈ -1 / 60.0                # 1/τ_s_w + 1/∞
    @test all(isfinite, values(fluctuation_transition(sim.generator, σ^2, 0.05)))
  end
end

end # module TestStatisticalmodel
