# Standalone: `julia --project=. -e 'include("test/processes.jl")'` runs this file alone; the suite includes it.
module TestProcesses

using GBGCloudPhysics
using Test

@testset "Processes (constitutive growth law)" begin
  @testset "bare diffusional growth = 2 A_3 s" begin
    g = DiffusionalGrowth()
    A_3, s, r = 3.0e-11, 0.01, 5.0e-6
    @test growth_rate(g, A_3, s, r) ≈ 2 * A_3 * s          # condensation when supersaturated
    @test growth_rate(g, A_3, -0.02, r) ≈ 2 * A_3 * -0.02  # evaporation when subsaturated
    @test growth_rate(g, A_3, 0.0, r) == 0.0               # no growth at saturation
    @test growth_rate(g, A_3, s, 1.0e-6) == growth_rate(g, A_3, s, 9.0e-6)  # bare law is r-independent
  end

  # The condition at r = 0 is the law's (owner, 2026-12-14): a particle that has evaporated stays at
  # zero, and the law's derivatives say so too; the rate for r > 0, continued past zero, is what the
  # parcel's search for complete evaporation evaluates.
  @testset "the law states what a particle at r = 0 does" begin
    P = GBGCloudPhysics.Processes
    A_3, s = 3.0e-11, 0.01
    corrected = DiffusionalGrowth(equilibrium_supersaturation = KöhlerKelvin(0.6, 1.0e-7, 1.2e-9),
                                  accommodation_factor = AccommodationCorrection(2.0e-6))
    for g in (DiffusionalGrowth(), corrected)
      @test growth_rate(g, A_3, s, 0.0) === 0.0 && growth_rate(g, A_3, -s, 0.0) === 0.0
      @test P.∂s_growth_rate(g, A_3, s, 0.0) === 0.0 && P.∂r²_growth_rate(g, A_3, s, 0.0) === 0.0
      @test growth_rate(g, A_3, s, 5.0e-6) === P.continued_growth_rate(g, A_3, s, 5.0e-6)
    end
    @test P.continued_growth_rate(DiffusionalGrowth(), A_3, -s, 0.0) == 2 * A_3 * -s   # continued through zero
    @test growth_rate(DiffusionalGrowth(), 3.0f-11, 0.01f0, 0.0f0) === 0.0f0
  end

  @testset "disabled corrections via `nothing`" begin
    @test equilibrium_supersaturation(nothing, 5e-6) == 0.0
    @test accommodation_factor(nothing, 5e-6) == 1.0
  end

  @testset "Köhler–Kelvin equilibrium supersaturation" begin
    κ, r_dry, r_σ = 0.6, 1.0e-7, 1.2e-9
    e = KöhlerKelvin(κ, r_dry, r_σ)
    s_K(r) = equilibrium_supersaturation(e, r)
    @test s_K(r_dry) ≈ -1.0                                # cannot evaporate below the dry radius
    @test s_K(1e-3) ≈ 0.0 atol = 1e-5                      # vanishes for large droplets
    # large-r limit reduces to the simplified Köhler form  r_σ/r − κ r_dry³/r³
    r = 5.0e-6
    @test s_K(r) ≈ r_σ / r - κ * r_dry^3 / r^3 rtol = 1e-2
    # and the whole formula, (r³ − r_dry³)/(r³ − (1 − κ) r_dry³) exp(r_σ/r) − 1, away from both limits
    for r in (1.2e-7, 2.0e-7, 1.0e-6)
      @test s_K(r) ≈ (r^3 - r_dry^3) / (r^3 - (1 - κ) * r_dry^3) * exp(r_σ / r) - 1 rtol = 1e-10
    end
    # the curve has a positive activation barrier (critical supersaturation) at intermediate r
    @test maximum(s_K, range(2r_dry, 50r_dry, length = 2000)) > 0
  end

  @testset "accommodation correction a_3(r)" begin
    r_A_3 = 2.0e-6
    k = AccommodationCorrection(r_A_3)
    @test accommodation_factor(k, r_A_3) ≈ 0.5                    # a_3 = 1/2 at r = r_A_3
    @test accommodation_factor(k, 6.0e-6) ≈ 0.75                 # r/(r + r_A_3)
    @test accommodation_factor(k, 1e-2) ≈ 1.0 atol = 1e-3        # → 1 for large r
    @test 0 < accommodation_factor(k, 1e-7) < accommodation_factor(k, 1e-5) < 1   # increasing, in (0,1)
  end

  @testset "composition of corrections" begin
    e = KöhlerKelvin(0.6, 1.0e-7, 1.2e-9)
    k = AccommodationCorrection(2.0e-6)
    g = DiffusionalGrowth(equilibrium_supersaturation = e, accommodation_factor = k)
    A_3, s, r = 3.0e-11, 0.01, 5.0e-6
    @test growth_rate(g, A_3, s, r) ≈
      2 * A_3 * accommodation_factor(k, r) * (s - equilibrium_supersaturation(e, r))
  end

  @testset "element-type generic (Float32 / Float64)" begin
    g0 = DiffusionalGrowth()
    @test growth_rate(g0, 3.0e-11, 0.01, 5.0e-6) isa Float64
    @test growth_rate(g0, 3.0f-11, 0.01f0, 5.0f-6) isa Float32
    g = DiffusionalGrowth(equilibrium_supersaturation = KöhlerKelvin(0.6f0, 1.0f-7, 1.2f-9),
                          accommodation_factor = AccommodationCorrection(2.0f-6))
    @test growth_rate(g, 3.0f-11, 0.01f0, 5.0f-6) isa Float32
  end

  @testset "broadcasts over a population" begin
    g = DiffusionalGrowth()
    r = fill(5.0e-6, 4)
    s = [0.01, 0.0, -0.01, 0.02]
    out = growth_rate.(Ref(g), 3.0e-11, s, r)
    @test out == [2 * 3.0e-11 * x for x in s]
    @test length(out) == 4
  end
end

end # module TestProcesses
