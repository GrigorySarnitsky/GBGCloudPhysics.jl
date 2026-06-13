using GBGCloudPhysics
using Test

@testset "ParcelModel" begin
  pmp = parcel_model_parameters(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, u_vert = 0.0,
    s_w = 0.0, n_w = 20e6, n_i = 0.1e6, r_w = 5e-6, r_i = 1e-6)
  pms = simulate_parcel_model(parameters = pmp, stop_condition = :glaciation)
  p = pms.parameters

  @testset "glaciation regression (golden master, env-pinned)" begin
    @test pms.t[end]   ≈ 137.7050961739914    rtol = 1e-4 skip = SKIP_GOLDEN
    @test pms.r_i[end] ≈ 3.596557526973163e-5 rtol = 1e-4 skip = SKIP_GOLDEN
    @test pms.s_w[end] ≈ -0.006691735315485338 rtol = 1e-3 skip = SKIP_GOLDEN
  end

  @testset "physical sanity" begin
    @test pms.r_w[end] ≤ 1.1 * p.r_min     # droplet has evaporated to the cutoff at glaciation
    @test pms.r_i[end] > pms.r_i[1]        # ice has grown
    @test all(pms.r_i .> 0)
    @test issorted(pms.t)
  end

  # The Δr² invariant (mean droplet/ice areas) is conserved exactly by the radius ODEs
  # while both phases are present; an independent analytic check, not built into the
  # supersaturation reconstruction.
  @testset "Δr² conservation invariant" begin
    drinv(rw, ri, t) = rw^2 - (p.A_3_w / (p.A_3_i * p.A_4)) * ri^2 +
      2 * p.A_3_w * (p.A_4 - 1) / p.A_4 * t
    vals = [drinv(pms.r_w[k], pms.r_i[k], pms.t[k]) for k in eachindex(pms.t)]
    @test (maximum(vals) - minimum(vals)) / abs(vals[1]) < 1e-3
  end

  @testset "interpolating solution is callable" begin
    mid = pms(pms.t[end] / 2)
    @test mid.r_w > 0 && mid.r_i > 0
    @test haskey(mid, :s_w) && haskey(mid, :s_i)
  end

  # Warm (no-ice) parcel: an exact analytic oracle. With no updraft the supersaturation
  # invariant fixes the equilibrium the droplets relax to — ⟨s_w⟩ → 0 and ⟨r_w⟩ → r_w_inf.
  @testset "warm cloud → equilibrium (exact)" begin
    wmp = parcel_model_parameters(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, u_vert = 0.0,
      s_w = 0.01, n_w = 20e6, n_i = 0.0, r_w = 5e-6, r_i = 1e-6)
    wms = simulate_parcel_model(parameters = wmp, stop_condition = :t_max, t_max = 3000.0)
    q = wms.parameters
    r_w_inf = (q.s_w_inv * q.ρ_0 / (q.A_2_w * (4/3) * π * q.ρ_w * q.n_w))^(1/3)
    @test wms.s_w[end] ≈ 0.0     atol = 1e-8
    @test wms.r_w[end] ≈ r_w_inf rtol = 1e-6
  end
end
