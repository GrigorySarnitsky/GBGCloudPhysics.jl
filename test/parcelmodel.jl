# Standalone: `julia --project=. -e 'include("test/parcelmodel.jl")'` runs this file alone; the suite includes it.
module TestParcelmodel

using GBGCloudPhysics
using GBGCloudPhysics.Cache: mean_s_w
using Test

# The series a parcel run passes through, collected at every accepted instant by the callback of
# `run!`; the run continues while `continues(sim)` holds.
function series(sim; continues)
  t, s_w, r_w, r_i = Float64[], Float64[], Float64[], Float64[]
  run!(sim) do s
    push!(t, current_time(s)); push!(s_w, mean_s_w(s.cache)); push!(r_w, s.state.r_w); push!(r_i, s.state.r_i)
    return continues(s)
  end
  return (; t, mean_s_w = s_w, r_w, r_i, generator = sim.generator)
end
until(T) = s -> current_time(s) < T
const glaciated = GlaciationCriterion(; ice_fraction = 1)
unglaciated(s) = !glaciated(s)

# A run taken to exactly `T` [s]: the steps the controller proposes while they fall short of it, then
# one step by hand onto it.
function advance_to!(sim, T)
  while current_time(sim) + sim.step_policy.dt < T
    advance!(sim)
  end
  current_time(sim) < T && advance!(sim; dt = T - current_time(sim))
  return sim
end

@testset "ParcelModel" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  cloud = (air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6))
  # A phase dilute enough that its supersaturation sink, ~10⁻³¹¹, falls below the last bit of s_w: the
  # particles of the exact oracles below grow at a supersaturation that is constant to the last bit.
  dilute(r) = CondensedPhase(; n = 1e-300, r)
  ps = series(Simulation(ParcelModel(); conditions, cloud...); continues = unglaciated)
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
  # in place, the record gaining the height column, 60.7 → 67.0 KiB). With the records gone (stage 7)
  # a run to glaciation allocates only the building of the run, measured 576 bytes.
  @testset "a glaciation run stays allocation-light" begin
    glaciate() = run!(unglaciated, Simulation(ParcelModel(); conditions, cloud...))
    glaciate()                                                             # warm up
    bytes = @allocated glaciate()
    @test bytes < 4 * 1024
    @test length(ps.t) < 400                                               # step count, not just bytes
  end

  @testset "a parcel step allocates nothing" begin
    sim = Simulation(ParcelModel(); conditions, cloud...)
    advance!(sim)                                                          # warm up
    bytes = 0
    for _ in 1:400                                                         # through the crossing and past it
      bytes += @allocated advance!(sim)
    end
    @test bytes == 0
  end

  # Warm (no-ice) parcel: exact analytic oracles, no updraft.
  # (1) The supersaturation invariant fixes the equilibrium the droplets relax to:
  #     ⟨s_w⟩ → 0 and ⟨r_w⟩ → R, the equilibrium radius (R³ = s_w_inv / (A_2,w C),
  #     C = (4/3)π (ρ_w/ρ_0) n_w).
  # (2) Full trajectory — the closed-form time t(⟨r_w⟩) reproduces the solver's time at every
  #     accepted instant of the transient. This is Pinsky et al. (2016, ACP, "Homogeneous mixing", eq. 20), dimensionalised;
  #     the derivation and the correction to our notes are in
  #     inspiration/warm_cloud_solution_corrected.tex.
  @testset "warm cloud: equilibrium + full-trajectory closed form (exact)" begin
    wms = series(Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.01), droplets = CondensedPhase(; n = 20e6, r = 5e-6));
                 continues = until(3000.0))                               # no ice
    @test wms.r_i == zeros(length(wms.t))                                 # the absent phase stays absent
    q = wms.generator.conditions
    C = (4/3) * π * q.ρ_w / q.ρ_0 * 20e6
    R = (wms.generator.s_w_inv / (q.A_2_w * C))^(1/3)        # equilibrium radius

    @test wms.mean_s_w[end] ≈ 0.0 atol = 1e-8
    @test wms.r_w[end] ≈ R   rtol = 1e-6

    # t − t0 = ζ(⟨r_w⟩) − ζ(⟨r_w⟩(0))
    ζ(r) = R^2 / (6 * q.A_3_w * wms.generator.s_w_inv) *
      (log((r^2 + R * r + R^2) / (R - r)^2) - 2 * sqrt(3) * atan((2r + R) / (sqrt(3) * R)))
    ζ0 = ζ(wms.r_w[1])
    transient = findall(t -> 5.0 ≤ t ≤ 80.0, wms.t)                       # before equilibrium
    @test length(transient) > 3
    for k in transient
      @test ζ(wms.r_w[k]) - ζ0 ≈ wms.t[k] rtol = 1e-4
    end
  end

  # The r² law, the exact oracle of decision 22. With no condensed-phase number concentration there
  # is no supersaturation sink, and with no updraft no forcing, so ⟨s_w⟩ is exactly constant and the
  # growth law integrates in closed form: r²(t) = r₀² + 2 A_3 s t. The scheme steps in r², so it
  # reproduces this to machine precision at any step the controller picks, and at a step given by
  # hand onto a chosen instant. This is the sharpest regression net in
  # the suite: it is exact, environment-robust and unit-free.
  @testset "r² law: r² = r₀² + 2 A_3 s t at constant supersaturation (exact oracle)" begin
    fs = series(Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.01), droplets = dilute(5e-6), ice = dilute(1e-6));
                continues = until(100.0))
    q = fs.generator.conditions
    s_w = fs.generator.s_w_inv                                   # no sink, no forcing ⇒ ⟨s_w⟩ ≡ s_w_inv
    s_i = q.A_4 * (s_w + 1) - 1
    @test all(==(s_w), fs.mean_s_w)                        # constant to the last bit
    exact_w(t) = sqrt((5e-6)^2 + 2 * q.A_3_w * s_w * t)
    exact_i(t) = sqrt((1e-6)^2 + 2 * q.A_3_i * s_i * t)
    for k in eachindex(fs.t)                           # at every accepted instant
      @test fs.r_w[k] ≈ exact_w(fs.t[k]) rtol = 1e-14
      @test fs.r_i[k] ≈ exact_i(fs.t[k]) rtol = 1e-14
    end
    landed = advance_to!(Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.01), droplets = dilute(5e-6),
                                    ice = dilute(1e-6)), 100.0)
    @test current_time(landed) == 100.0                # and at an instant reached by a step given by hand
    @test landed.state.r_w ≈ exact_w(100.0) rtol = 1e-14
    @test landed.state.r_i ≈ exact_i(100.0) rtol = 1e-14
    @test length(fs.t) < 20                            # a straight line in r² costs a handful of steps
  end

  # Glaciation as an exact event: with no sink and no forcing a droplet vanishes at t* = r₀²/(2A_3|s|)
  # exactly, and the run must stop there — the crossing located, not step-resolved (decision 26).
  @testset "glaciation time is the closed-form evaporation time (exact oracle)" begin
    gs = series(Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = -0.02), droplets = dilute(2e-6), ice = dilute(1e-6));
                continues = unglaciated)
    q = gs.generator.conditions
    @test gs.t[end] ≈ (2e-6)^2 / (2 * q.A_3_w * abs(gs.generator.s_w_inv)) rtol = 1e-12
    @test gs.r_w[end] == 0 && gs.r_i[end] > gs.r_i[1]
    @test length(gs.t) < 12                                        # a straight line in r², and one located crossing
  end

  # The multipliers of the conditions: λ_2 multiplies the supersaturation sink (the A_2 side) where
  # it is used, never folded into A_2; λ_3 scales the per-particle growth.
  @testset "the multipliers λ_2 and λ_3" begin
    base = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
    scaled = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, λ_2_w = 2.0, λ_2_i = 3.0)
    @test scaled.λ_2_w == 2.0 && scaled.λ_2_i == 3.0
    @test scaled.A_2_w === base.A_2_w && scaled.A_2_i === base.A_2_i   # the coefficients stay the thermodynamic ones
    @test Simulation(ParcelModel(); conditions = scaled, cloud...).generator.conditions === scaled

    # λ_3 speeds the growth: the λ_3 = 2 droplet outgrows the default at early time
    grow(λ_3_w) = advance_to!(Simulation(ParcelModel(); conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, λ_3_w),
                                         air = GasPhase(; s_w = 0.01), droplets = CondensedPhase(; n = 20e6, r = 5e-6)), 0.05)
    @test grow(2.0).state.r_w > grow(1.0).state.r_w
  end

  @testset "a continued run takes the state as it is" begin
    sim = Simulation(ParcelModel(); conditions, cloud...)
    run!(s -> current_step(s) < 20, sim)
    next = Simulation(ParcelModel(); conditions, state = sim.state)
    @test current_time(next) == 0.0 && next.state === sim.state                       # adopted, the clock at zero
    @test next.generator.s_w_inv ≈ sim.generator.s_w_inv rtol = 1e-14                # the invariant, to round-off
    @test_throws ArgumentError Simulation(ParcelModel(); conditions, state = sim.state, air = cloud.air)
    broken = GBGCloudPhysics.State.ParcelState(0.0, 5e-6, 0.0, 0.0, 0.0, 0.0, 0.0)    # a radius with no concentration
    @test_throws ArgumentError Simulation(ParcelModel(); conditions, state = broken)
    @test_throws ArgumentError Simulation(ParcelModel(; element_type = Float32); conditions, state = sim.state)
    @test_throws ArgumentError ParcelModel(; reltol = 0)
    @test_throws ArgumentError ParcelModel(; integration_scheme = IFHeun())
  end
end

end # module TestParcelmodel
