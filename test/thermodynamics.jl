# The thermodynamic relations against what they stand for, not against their own formulas.
#
# The coefficients of the supersaturation equation are derivatives of the supersaturation of moist air
# along three processes — a dry-adiabatic lift, condensation, deposition — and the growth coefficients
# are the solution of a particle's heat and vapour balance. Each process is written out here from
# first principles and differentiated numerically. The saturation pressures are held to another
# published fit, and the latent heats to the slope of those pressures.
#
# Standalone: `julia --project=. -e 'include("test/thermodynamics.jl")'`.
module TestThermodynamics

using GBGCloudPhysics
using GBGCloudPhysics.Thermodynamics
using Test

const Th = GBGCloudPhysics.Thermodynamics

derivative(f, x, h) = (f(x + h) - f(x - h)) / 2h               # second order in h

const STATES = ((101325.0, 288.15, 0.0), (700e2, 258.15, 0.01), (500e2, 240.0, -0.1))   # p, T, s_w

@testset "Thermodynamics" begin
  @testset "the saturation pressures agree with the fits of Murphy and Koop (2005)" begin
    # Their equations (7) and (10), valid above 110 K and from 123 K to 332 K; T in K, p in Pa.
    ice(T) = exp(9.550426 - 5723.265 / T + 3.53068 * log(T) - 0.00728332 * T)
    water(T) = exp(54.842763 - 6763.22 / T - 4.210 * log(T) + 0.000367 * T +
                   tanh(0.0415 * (T - 218.8)) * (53.878 - 1331.22 / T - 9.44523 * log(T) + 0.014025 * T))
    for T in 238.15:5:273.15
      @test Th.p_v_w(T) ≈ water(T) rtol = 0.01
      @test Th.p_v_i(T) ≈ ice(T) rtol = 0.01
    end
    @test Th.p_v_w(293.15) ≈ water(293.15) rtol = 0.01
    # One pressure at the melting point, and water's the higher below it.
    @test Th.p_v_w(273.15) == Th.p_v_i(273.15)
    @test all(T -> Th.p_v_w(T) > Th.p_v_i(T), 230.0:5:270)
    @test Th.A_4(258.15) ≈ water(258.15) / ice(258.15) rtol = 0.01
  end

  @testset "the latent heats are the slopes of the saturation pressures (Clausius–Clapeyron)" begin
    for T in (240.0, 258.15, 273.15, 290.0)
      @test Th.L_w(T) ≈ Th.R_v * T^2 * derivative(x -> log(Th.p_v_w(x)), T, 0.01) rtol = 1e-5
      @test Th.L_i(T) ≈ Th.R_v * T^2 * derivative(x -> log(Th.p_v_i(x)), T, 0.01) rtol = 1e-5
    end
    # The tabulated values at 0 °C: 2.501 MJ/kg of evaporation, 2.834 MJ/kg of sublimation.
    @test Th.L_w(273.15) ≈ 2.501e6 rtol = 0.01
    @test Th.L_i(273.15) ≈ 2.834e6 rtol = 0.01
  end

  @testset "the density and the diffusivities at 0 °C and one atmosphere, and their scaling" begin
    p, T = 101325.0, 273.15
    @test Th.ρ_a(p, T) ≈ 1.293 rtol = 1e-3                      # the tabulated density of dry air
    @test Th.ρ_a(2p, 2T) ≈ Th.ρ_a(p, T)
    for (f, value) in ((Th.ν, 1.327e-5), (Th.ϰ_T, 1.869e-5), (Th.ϰ_q_v, 2.178e-5))   # Massman (1998, 1999)
      @test f(p, T) ≈ value
      @test f(p / 2, T) ≈ 2 * value                             # inversely with the pressure
      @test log2(f(p, 2T) / f(p, T)) ≈ 1.81                     # with T^1.81
    end
    @test Th.ϰ(700e2, 258.15)^2 ≈ Th.ϰ_T(700e2, 258.15) * Th.ϰ_q_v(700e2, 258.15)
  end

  @testset "the supersaturations are the vapour's partial pressure over the saturation pressure, less one" begin
    for (p, T, s) in STATES
      q = Th.q_v(s, p, T)
      e = q * p * Th.R_v / Th.R_a                               # the partial pressure of dilute vapour
      @test e ≈ (1 + s) * Th.p_v_w(T)
      @test Th.s_w(q, p, T) ≈ s atol = 1e-14
      @test Th.s_i(q, p, T) ≈ e / Th.p_v_i(T) - 1
    end
  end

  @testset "A_1 is the supersaturation's gain per unit g h of a dry-adiabatic lift" begin
    for (p, T, s) in STATES
      q = Th.q_v(s, p, T)                                       # conserved by the lift
      # dT = −g dh / c_p and dp = −ρ_a g dh
      lifted(gh) = Th.s_w(q, p - Th.ρ_a(p, T) * gh, T - gh / Th.c_p)
      # The latent heat's constant is rounded to six digits, 17.62 × 243.12 K = 4283.774 K to 4283.77 K,
      # so it and the slope of the saturation pressure differ by 1e-6.
      @test Th.A_1(T, s) ≈ derivative(lifted, 0.0, 1.0) rtol = 1e-5
    end
  end

  @testset "A_2 is the supersaturation's loss per unit of condensed mixing ratio, at constant pressure" begin
    for (p, T, s) in STATES
      q = Th.q_v(s, p, T)
      # The vapour lost warms the air by L dq / c_p.
      after(dq, L) = Th.s_w(q - dq, p, T + L * dq / Th.c_p)
      h = 1e-4 * q
      @test Th.A_2_w(p, T, s) ≈ -derivative(dq -> after(dq, Th.L_w(T)), 0.0, h) rtol = 1e-5
      @test Th.A_2_i(p, T, s) ≈ -derivative(dq -> after(dq, Th.L_i(T)), 0.0, h) rtol = 1e-5
    end
  end

  @testset "A_3 solves a particle's steady balance of vapour and heat" begin
    # Vapour diffuses to the particle, ρ_p r dr/dt = ϰ_q (ρ_v − ρ_v,surface), and the heat it releases
    # diffuses away, L ρ_p r dr/dt = ϰ_T ρ_a c_p (T_surface − T). The surface temperature is found by
    # bisection, at a supersaturation small enough for r dr/dt = A_3 s.
    function growth(p, T, s, p_v, L, ρ_p)
      vapour(T_s) = Th.ϰ_q_v(p, T) * ((1 + s) * p_v(T) - p_v(T_s)) / (Th.R_v * T) / ρ_p
      heat(T_s) = Th.ϰ_T(p, T) * Th.ρ_a(p, T) * Th.c_p * (T_s - T) / (L * ρ_p)
      low, high = T, T + 1.0
      for _ in 1:80
        middle = (low + high) / 2
        vapour(middle) > heat(middle) ? (low = middle) : (high = middle)
      end
      return heat((low + high) / 2)
    end
    s = 1e-5
    for (p, T, _) in STATES
      @test Th.A_3_w(p, T) ≈ growth(p, T, s, Th.p_v_w, Th.L_w(T), Th.ρ_w) / s rtol = 1e-4
      @test Th.A_3_i(p, T) ≈ growth(p, T, s, Th.p_v_i, Th.L_i(T), Th.ρ_i) / s rtol = 1e-4
    end
  end
end

end # module TestThermodynamics
