# The stationary state a forced flow is predicted to settle in: the model's two numbers, the kinetic
# energy in box units k̃ = k/(εL)^{2/3} and the forced band's share of it, the state built from them, and
# the strengths a run fills from that state. Each is checked against its formula written out here. From
# GBGHomogeneousTurbulence's tests of the same functions.
#
# Standalone: `julia --project=. -e 'include("test/stationary_model.jl")'`.
module TestStationaryModel

using GBGCloudPhysics
using Random
using Test

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const L = 0.02
const DOMAIN = FixedDomain(; grid_points_per_axis = 16, side_length = L, dealiasing = TwoThirds(), element_type = Float64, array_family = Array)

@testset "the model: k̃ and k_band/k per forcing band" begin
  for (h, k̃) in ((2, 0.72), (4, 0.56), (Inf, 0.47))          # one value per band, whatever the strategy
    for f in (ConstantPower(; highest_shell = h), Linear(; rate = 0.3, highest_shell = h), VarianceController(; highest_shell = h),
              VarianceRescaling(; over = :total, highest_shell = h), VarianceRescaling(DOMAIN; target = 1.0, over = :band, highest_shell = h))
      @test kinetic_energy_in_box_units(f; reynolds_box = 500) == k̃
    end
  end
  # Between two bands it is linear in 1/highest_shell.
  @test kinetic_energy_in_box_units(ConstantPower(; highest_shell = 3); reynolds_box = 500) ≈ 0.56 + (0.72 - 0.56) * (1 / 3 - 1 / 4) / (1 / 2 - 1 / 4)
  # The band's share: what a Kolmogorov spectrum, C_K = 1.5, leaves above the band is not in it.
  for h in (2, 3, 4)
    f = ConstantPower(; highest_shell = h)
    @test band_energy_fraction(f; reynolds_box = 500) ≈ 1 - 1.5 * 1.5 / (kinetic_energy_in_box_units(f; reynolds_box = 500) * (2π * (h + 0.5))^(2 / 3))
  end
  @test band_energy_fraction(ConstantPower(; highest_shell = Inf); reynolds_taylor = 60) == 1
  # No stationary state, a band the model has no value for, no Reynolds number, or two.
  f = ConstantPower()
  @test_throws ArgumentError kinetic_energy_in_box_units(NoForcing(); reynolds_box = 500)
  @test_throws ArgumentError kinetic_energy_in_box_units(ConstantPower(; lowest_shell = 2, highest_shell = 3); reynolds_box = 500)
  @test_throws ArgumentError kinetic_energy_in_box_units(f)
  @test_throws ArgumentError kinetic_energy_in_box_units(f; reynolds_box = 500, reynolds_taylor = 60)
  @test_throws ArgumentError band_energy_fraction(NoForcing(); reynolds_taylor = 60)
end

@testset "the predicted stationary state, written out" begin
  ν = conditions.ν
  for forcing in (ConstantPower(), VarianceController(; highest_shell = 4), Linear(; highest_shell = Inf))
    p = predicted_stationary_state(DOMAIN; velocity_forcing = forcing, k = 4e-3, ν)
    @test p.kinetic_energy == 4e-3 && p.viscosity == ν
    @test p.dissipation ≈ (4e-3 / p.kinetic_energy_in_box_units)^(3 / 2) / L rtol = 1e-10
    η = (ν^3 / p.dissipation)^(1 / 4)
    @test p.κ_max_η ≈ 2 / 3 * 8 * 2π / L * η rtol = 1e-10
    @test p.reynolds_box ≈ (L / η)^(4 / 3) rtol = 1e-10
    @test p.reynolds_taylor ≈ 4e-3 * sqrt(20 / (3 * ν * p.dissipation)) rtol = 1e-10
    @test p.band_kinetic_energy ≈ band_energy_fraction(forcing; reynolds_box = p.reynolds_box) * 4e-3
  end
  # Given ε instead, k follows through k̃; a forcing's own target states the state.
  p = predicted_stationary_state(DOMAIN; velocity_forcing = ConstantPower(), ε = 0.01, ν)
  @test p.kinetic_energy ≈ p.kinetic_energy_in_box_units * (0.01 * L)^(2 / 3) rtol = 1e-12
  @test predicted_stationary_state(DOMAIN; velocity_forcing = ConstantPower(; injection_rate = 0.03), ν).dissipation == 0.03
  @test_throws ArgumentError predicted_stationary_state(DOMAIN; velocity_forcing = ConstantPower(; injection_rate = 0.03), k = 1.0, ν)
  @test_throws ArgumentError predicted_stationary_state(DOMAIN; velocity_forcing = NoForcing(), k = 1.0, ν)
end

@testset "a run fills each strength left out from the prediction" begin
  k = 4e-3
  state(forcing) = predicted_stationary_state(DOMAIN; velocity_forcing = forcing, k, ν = conditions.ν)
  built(forcing) = Simulation(DNS(DOMAIN; velocity_forcing = forcing, k, supersaturation_forcing = NoForcing()); conditions, rng = Xoshiro(1)).generator.model.velocity_forcing
  s = state(Linear())
  @test built(Linear()).rate ≈ s.dissipation / (2 * s.band_kinetic_energy) rtol = 1e-12          # ε = 2 A k_band
  @test built(ConstantPower()).injection_rate ≈ s.dissipation rtol = 1e-12
  @test built(VarianceRescaling(; over = :total)).target ≈ k rtol = 1e-12
  @test built(VarianceRescaling(; over = :band)).target ≈ s.band_kinetic_energy rtol = 1e-12
  controller = built(VarianceController())
  @test controller.target ≈ k rtol = 1e-12
  @test controller.turnover_time ≈ 2 * k / (3 * s.dissipation) rtol = 1e-12
  ou = built(StochasticOU(; correlation_time_in_box_units = 0.3))
  @test ou.correlation_time ≈ 0.3 * cbrt(L^2 / s.dissipation) rtol = 1e-12
  @test ou.forcing_variance ≈ s.dissipation / ou.correlation_time rtol = 1e-12
end

end # module TestStationaryModel
