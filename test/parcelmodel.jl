using GBGCloudPhysics
using Test

@testset "ParcelModel" begin
  system = CloudSystem(
    reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
    air             = GasPhase(s_w = 0.0),
    droplets        = CondensedPhase(n = 20e6, r = 5e-6),
    ice             = CondensedPhase(n = 0.1e6, r = 1e-6))
  ps = simulate(ParcelModel(), system; stop_condition = :glaciation)
  p = ps.parameters

  @testset "glaciation regression (golden master, env-pinned)" begin
    @test ps.t[end]   ≈ 137.7050961739914    rtol = 1e-4 skip = SKIP_GOLDEN
    @test ps.r_i[end] ≈ 3.596557526973163e-5 rtol = 1e-4 skip = SKIP_GOLDEN
    @test ps.s_w[end] ≈ -0.006691735315485338 rtol = 1e-3 skip = SKIP_GOLDEN
  end

  @testset "physical sanity" begin
    @test ps.r_w[end] ≤ 1.1 * p.r_min     # droplet has evaporated to the cutoff at glaciation
    @test ps.r_i[end] > ps.r_i[1]         # ice has grown
    @test all(ps.r_i .> 0)
    @test issorted(ps.t)
  end

  # The Δr² invariant (mean droplet/ice areas) is conserved exactly by the radius ODEs while both
  # phases are present; an independent analytic check, not built into the supersaturation
  # reconstruction.
  @testset "Δr² conservation invariant" begin
    drinv(rw, ri, t) = rw^2 - (p.A_3_w / (p.A_3_i * p.A_4)) * ri^2 +
      2 * p.A_3_w * (p.A_4 - 1) / p.A_4 * t
    vals = [drinv(ps.r_w[k], ps.r_i[k], ps.t[k]) for k in eachindex(ps.t)]
    @test (maximum(vals) - minimum(vals)) / abs(vals[1]) < 1e-3
  end

  # The parcel is run by the million: a glaciation run must stay allocation-light. The old SciML
  # path allocated 1.5 MiB and took 2.4 ms; the package's own scheme 0.26 MiB and 0.41 ms
  # (measured 2026-09-04). A boxed capture in the loop once cost 19 MiB and 28 ms — this guards it.
  @testset "a glaciation run stays allocation-light" begin
    simulate(ParcelModel(), system; stop_condition = :glaciation)          # warm up
    bytes = @allocated simulate(ParcelModel(), system; stop_condition = :glaciation)
    @test bytes < 512 * 1024
  end

  @testset "interpolating solution is callable" begin
    mid = ps(ps.t[end] / 2)
    @test mid.r_w > 0 && mid.r_i > 0
    @test haskey(mid, :s_w) && haskey(mid, :s_i)
  end

  # Warm (no-ice) parcel: exact analytic oracles, no updraft.
  # (1) The supersaturation invariant fixes the equilibrium the droplets relax to:
  #     ⟨s_w⟩ → 0 and ⟨r_w⟩ → R, the equilibrium radius (R³ = s_w_inv / (A_2,w C),
  #     C = (4/3)π (ρ_w/ρ_0) n_w).
  # (2) Full trajectory — the closed-form time t(⟨r_w⟩) reproduces the solver's time at every
  #     point. This is Pinsky et al. (2016, ACP, "Homogeneous mixing", eq. 20), dimensionalised;
  #     the derivation and the correction to our notes are in
  #     inspiration/warm_cloud_solution_corrected.tex.
  @testset "warm cloud: equilibrium + full-trajectory closed form (exact)" begin
    warm = CloudSystem(
      reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
      air             = GasPhase(s_w = 0.01),
      droplets        = CondensedPhase(n = 20e6, r = 5e-6),
      ice             = CondensedPhase(n = 0.0,  r = 1e-6))
    wms = simulate(ParcelModel(), warm; stop_condition = :t_max, t_max = 3000.0)
    q = wms.parameters
    C = (4/3) * π * q.ρ_w / q.ρ_0 * q.n_w
    R = (q.s_w_inv / (q.A_2_w * C))^(1/3)          # equilibrium radius

    @test wms.s_w[end] ≈ 0.0 atol = 1e-8
    @test wms.r_w[end] ≈ R   rtol = 1e-6

    # t − t0 = ζ(⟨r_w⟩) − ζ(⟨r_w⟩(0))
    ζ(r) = R^2 / (6 * q.A_3_w * q.s_w_inv) *
      (log((r^2 + R * r + R^2) / (R - r)^2) - 2 * sqrt(3) * atan((2r + R) / (sqrt(3) * R)))
    ζ0 = ζ(wms.r_w[1])
    for T in (5.0, 20.0, 50.0, 80.0)               # transient, before equilibrium
      @test ζ(wms(T).r_w) - ζ0 ≈ T rtol = 1e-4
    end
  end

  # The Damköhler knobs live on the process edges and reach the compiled coefficients: a process's
  # sink_scale scales the supersaturation sink (A_2 side); rate_scale scales the per-particle growth.
  @testset "Damköhler knobs (rate_scale, sink_scale)" begin
    base = simulate(ParcelModel(), system; stop_condition = :t_max, t_max = 1.0).parameters
    scaled = simulate(ParcelModel(),
      CloudSystem(reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
                  air      = GasPhase(),
                  droplets = CondensedPhase(n = 20e6,  r = 5e-6),
                  ice      = CondensedPhase(n = 0.1e6, r = 1e-6),
                  processes = (Condensation(:air => :droplets, sink_scale = 2.0),
                               Deposition(:air => :ice, sink_scale = 3.0)));
      stop_condition = :t_max, t_max = 1.0).parameters
    @test scaled.A_2_w ≈ 2.0 * base.A_2_w          # Condensation sink_scale scales the A_2_w sink
    @test scaled.A_2_i ≈ 3.0 * base.A_2_i          # Deposition   sink_scale scales the A_2_i sink

    # rate_scale speeds the growth ODE: the rate_scale = 2 droplet outgrows the default at early time
    grow(rate_scale) = simulate(ParcelModel(),
      CloudSystem(reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
                  air      = GasPhase(s_w = 0.01),
                  droplets = CondensedPhase(n = 20e6, r = 5e-6),
                  ice      = CondensedPhase(n = 0.0,  r = 1e-6),
                  processes = (Condensation(:air => :droplets; rate_scale),
                               Deposition(:air => :ice)));
      stop_condition = :t_max, t_max = 0.5)
    @test grow(2.0)(0.05).r_w > grow(1.0)(0.05).r_w
  end
end
