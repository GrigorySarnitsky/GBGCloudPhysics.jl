# Standalone: `julia --project=. -e 'include("test/parcelmodel.jl")'` runs this file alone; the suite includes it.
module TestParcelmodel

using GBGCloudPhysics
using Test

@testset "ParcelModel" begin
  system = CloudSystem(
    reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
    air                           = GasPhase(s_w = 0.0),
    droplets                      = CondensedPhase(n = 20e6, r = 5e-6),
    ice                           = CondensedPhase(n = 0.1e6, r = 1e-6))
  ps = simulate(ParcelModel(), system)
  p = ps.generator.conditions

  @testset "physical sanity" begin
    @test ps.r_w[end] == 0                # the droplet has evaporated completely at glaciation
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
  # path allocated 1.5 MiB and took 2.4 ms; the log-radius state with its own scheme 0.26 MiB and
  # 0.41 ms; the radius state stepping in r² 35.9 KiB and 0.067 ms over 343 accepted steps rather
  # than 1838 (decision 22); without the cutoff radius and with the trial stages continued through
  # zero, 35.2 KiB and 0.050 ms over 297 steps (measured 2026-09-05, decision 23). A boxed capture in
  # the loop once cost 19 MiB and 28 ms — this guards that too. What a run allocates is the
  # record's series; the step itself allocates nothing (decision 46, stage 3: the state advanced
  # in place, the record gaining the height column, 60.7 → 67.0 KiB).
  @testset "a glaciation run stays allocation-light" begin
    simulate(ParcelModel(), system)                                        # warm up
    bytes = @allocated simulate(ParcelModel(), system)
    @test bytes < 80 * 1024
    @test length(ps.t) < 400                                               # step count, not just bytes
  end

  @testset "a parcel step allocates nothing" begin
    sim = Simulation(ParcelModel(), system)
    advance!(sim)                                                          # warm up
    bytes = 0
    for _ in 1:400                                                         # through the crossing and past it
      bytes += @allocated advance!(sim)
    end
    @test bytes == 0
  end

  @testset "interpolating solution is callable" begin
    mid = ps(ps.t[end] / 2)
    @test mid.r_w > 0 && mid.r_i > 0
    @test haskey(mid, :mean_s_w) && haskey(mid, :mean_s_i)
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
      reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
      air                           = GasPhase(s_w = 0.01),
      droplets                      = CondensedPhase(n = 20e6, r = 5e-6),
      ice                           = CondensedPhase(n = 0.0,  r = 1e-6))
    wms = simulate(ParcelModel(), warm; stop = nothing, t_stop = 3000.0)
    q = wms.generator.conditions
    C = (4/3) * π * q.ρ_w / q.ρ_0 * 20e6
    R = (wms.generator.s_w_inv / (q.A_2_w * C))^(1/3)        # equilibrium radius

    @test wms.mean_s_w[end] ≈ 0.0 atol = 1e-8
    @test wms.r_w[end] ≈ R   rtol = 1e-6

    # t − t0 = ζ(⟨r_w⟩) − ζ(⟨r_w⟩(0))
    ζ(r) = R^2 / (6 * q.A_3_w * wms.generator.s_w_inv) *
      (log((r^2 + R * r + R^2) / (R - r)^2) - 2 * sqrt(3) * atan((2r + R) / (sqrt(3) * R)))
    ζ0 = ζ(wms.r_w[1])
    for T in (5.0, 20.0, 50.0, 80.0)               # transient, before equilibrium
      @test ζ(wms(T).r_w) - ζ0 ≈ T rtol = 1e-4
    end
  end

  # The r² law, the exact oracle of decision 22. With no condensed-phase number concentration there
  # is no supersaturation sink, and with no updraft no forcing, so ⟨s_w⟩ is exactly constant and the
  # growth law integrates in closed form: r²(t) = r₀² + 2 A_3 s t. The scheme steps in r², so it
  # reproduces this to machine precision at any step the controller picks — as does the solution's
  # Hermite interpolant, which is built in the same variable. This is the sharpest regression net in
  # the suite: it is exact, environment-robust and unit-free.
  @testset "r² law: r² = r₀² + 2 A_3 s t at constant supersaturation (exact oracle)" begin
    free = CloudSystem(
      reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
      air                           = GasPhase(s_w = 0.01),
      droplets                      = CondensedPhase(n = 0.0, r = 5e-6),
      ice                           = CondensedPhase(n = 0.0, r = 1e-6))
    fs = simulate(ParcelModel(), free; stop = nothing, t_stop = 100.0)
    q = fs.generator.conditions
    s_w = fs.generator.s_w_inv                                   # no sink, no forcing ⇒ ⟨s_w⟩ ≡ s_w_inv
    s_i = q.A_4 * (s_w + 1) - 1
    @test all(==(s_w), fs.mean_s_w)                        # constant to the last bit
    exact_w(t) = sqrt((5e-6)^2 + 2 * q.A_3_w * s_w * t)
    exact_i(t) = sqrt((1e-6)^2 + 2 * q.A_3_i * s_i * t)
    for t in (10.0, 50.0, 100.0)                       # through the interpolant
      @test fs(t).r_w ≈ exact_w(t) rtol = 1e-14
      @test fs(t).r_i ≈ exact_i(t) rtol = 1e-14
    end
    @test fs.r_w[end] ≈ exact_w(100.0) rtol = 1e-14    # and at the recorded endpoint
    @test fs.r_i[end] ≈ exact_i(100.0) rtol = 1e-14
    @test length(fs.t) < 20                            # a straight line in r² costs a handful of steps
  end

  # Glaciation as an exact event: with no sink and no forcing a droplet vanishes at t* = r₀²/(2A_3|s|)
  # exactly, and the run must stop there — the crossing located, not step-resolved (decision 26).
  @testset "glaciation time is the closed-form evaporation time (exact oracle)" begin
    free = CloudSystem(reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
                       air = GasPhase(s_w = -0.02), droplets = CondensedPhase(n = 0.0, r = 2e-6), ice = CondensedPhase(n = 0.0, r = 1e-6))
    gs = simulate(ParcelModel(), free)
    q = gs.generator.conditions
    @test gs.t[end] ≈ (2e-6)^2 / (2 * q.A_3_w * abs(gs.generator.s_w_inv)) rtol = 1e-12
    @test gs.r_w[end] == 0 && gs.r_i[end] > gs.r_i[1]
    @test length(gs.t) < 12                                        # a straight line in r², and one located crossing
  end

  # The Damköhler knobs live on the process edges and reach the conditions as the multipliers: a
  # process's sink_scale is λ_2, which multiplies the supersaturation sink (the A_2 side) where it is
  # used, never folded into A_2; rate_scale is λ_3, which scales the per-particle growth.
  @testset "Damköhler knobs (rate_scale, sink_scale)" begin
    base = simulate(ParcelModel(), system; stop = nothing, t_stop = 1.0).generator.conditions
    scaled = simulate(ParcelModel(),
      CloudSystem(reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
                  air      = GasPhase(),
                  droplets = CondensedPhase(n = 20e6,  r = 5e-6),
                  ice      = CondensedPhase(n = 0.1e6, r = 1e-6),
                  processes = (Condensation(:air => :droplets, sink_scale = 2.0),
                               Deposition(:air => :ice, sink_scale = 3.0)));
      stop = nothing, t_stop = 1.0).generator.conditions
    @test scaled.λ_2_w == 2.0 && scaled.λ_2_i == 3.0       # Condensation's and Deposition's sink_scale
    @test scaled.A_2_w === base.A_2_w && scaled.A_2_i === base.A_2_i   # the coefficients stay the thermodynamic ones

    # rate_scale speeds the growth ODE: the rate_scale = 2 droplet outgrows the default at early time
    grow(rate_scale) = simulate(ParcelModel(),
      CloudSystem(reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
                  air      = GasPhase(s_w = 0.01),
                  droplets = CondensedPhase(n = 20e6, r = 5e-6),
                  ice      = CondensedPhase(n = 0.0,  r = 1e-6),
                  processes = (Condensation(:air => :droplets; rate_scale),
                               Deposition(:air => :ice)));
      stop = nothing, t_stop = 0.5)
    @test grow(2.0)(0.05).r_w > grow(1.0)(0.05).r_w
  end
end

end # module TestParcelmodel
