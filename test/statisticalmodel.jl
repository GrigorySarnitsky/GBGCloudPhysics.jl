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
end
