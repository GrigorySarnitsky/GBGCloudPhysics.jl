# Witness, 2026-12-17: a `ConstantPower` supersaturation forcing with its injection rate stated could
# not be used. Its stated strength is a dissipation rate, not a variance, but the `DNS` model value
# read any stated strength as a variance: `var_s_w` beside it was refused as "given twice", and
# without `var_s_w` the seeding read the missing variance off the forcing and died with a
# `FieldError` (type NamedTuple has no field `kinetic_energy`). Such a forcing states no
# whole-field variance, so `var_s_w` beside it is the level the field is seeded at; without one the
# run is refused by name. Fixed by `Forcing._stated_variance`, read by the model value, the seeding
# and the built model the generator holds.
module WitnessConstantPowerSupersaturationForcing

using Test, Random
using GBGCloudPhysics
using GBGCloudPhysics.Observables: scalar_variance

@testset "a ConstantPower supersaturation forcing seeds at var_s_w and runs" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  domain = FixedDomain(; grid_points_per_axis = 8, side_length = 0.01, dealiasing = TwoThirds(), element_type = Float64,
                       array_family = Array)
  forcing = ConstantPower(; injection_rate = 1e-6)
  dns = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = forcing, var_s_w = 1e-4)
  @test dns.var_s_w == 1e-4
  sim = Simulation(dns; conditions, air = GasPhase(; s_w = 0.01), rng = Xoshiro(1))
  @test scalar_variance(sim.state.fluct_s_w_spectral) ≈ 1e-4 rtol = 1e-12
  @test sim.generator.model.var_s_w == 1e-4                 # kept beside the built forcing: it states no variance
  for _ in 1:3
    advance!(sim)
  end
  @test isfinite(scalar_variance(sim.state.fluct_s_w_spectral))
  # Without `var_s_w` the field has no level to be seeded at: refused by name.
  bare = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = forcing)
  @test_throws ArgumentError Simulation(bare; conditions, air = GasPhase(; s_w = 0.01))
  # A whole-field variance stated by the forcing is still not to be given twice.
  @test_throws ArgumentError DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = VarianceController(; target = 1e-4),
                                 var_s_w = 1e-4)
end

end # module WitnessConstantPowerSupersaturationForcing
