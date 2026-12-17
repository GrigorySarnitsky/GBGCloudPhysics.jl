# Witness: the mean supersaturation an ensemble run reports must be reconstructed from the radii,
# not from the cube of something else.
#
# Found by the IT-fidelity audit of 2026-09-04: after the state became the radius itself
# (decision 22), the Langevin solutions' `sol(t)` still built its state as `PhaseSamples(log.(r_w), …)`,
# so the mean supersaturation between stored instants was reconstructed from ⟨(ln r)³⟩. The suite
# had let it through because the interpolant was tested by shape (`haskey`), not by value. The
# interpolant went with the records (stage 7 of the target architecture); the class it belonged to —
# a reconstruction fed the wrong variable — stays, and so does the invariant, stated without
# prescribing the mechanism:
#
#     the mean supersaturation the run reports is the reconstruction from the radii it holds.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-09-04-ensemble-interpolant-cubes-radii-not-logs.jl")'`.
module Regression_2026_09_04_EnsembleInterpolant

using GBGCloudPhysics
using GBGCloudPhysics.Cache: mean_s_w
using GBGCloudPhysics.Observables: mean_water_supersaturation, liquid_water_mixing_ratio, ice_water_mixing_ratio
using Test
using Random

@testset "the ensemble's mean supersaturation is reconstructed from its radii" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  model = StationaryLangevin(; var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
  sim = Simulation(model; conditions, air = GasPhase(; s_w = 0.0),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 1000),
                   ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 1000), rng = Xoshiro(42))
  run!(s -> current_time(s) < 25.0, sim)
  x, p = sim.state, conditions
  @test length(x.droplets.r) == 1000 && all(x.droplets.r .≥ 0)
  @test abs(mean_s_w(sim.cache)) < 1                                   # a supersaturation, not (ln r)³
  s_w_expected = mean_water_supersaturation(sim.generator.s_w_inv, liquid_water_mixing_ratio(x.droplets.n, x.droplets.r, p),
                                            ice_water_mixing_ratio(x.ice.n, x.ice.r, p), x.h, p)
  @test mean_s_w(sim.cache) ≈ s_w_expected rtol = 1e-12
  @test x.mean_s_w == mean_s_w(sim.cache)
end

end # module
