# Witness: the test of glaciation is refused on a parcel run without droplets.
#
# Found by the sweep of the target against the code (2026-12-18): on the Langevin models and the DNS
# `GlaciationCriterion` refused a run without droplets, as its docstring says, but on the parcel it
# returned `true` at the first observation, the absent phase's mixing ratio being zero, so a run to
# glaciation ended at its start without a word. On the parcel an absent phase is the one with no
# concentration. The invariant:
#
#     on every model, `glaciated(sim)` on a run without droplets is an `ArgumentError`.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-18-parcel-glaciation-refused-without-droplets.jl")'`.
module Regression_2026_12_18_ParcelGlaciationWithoutDroplets

using GBGCloudPhysics
using Random: Xoshiro
using Test

@testset "the test of glaciation is refused without droplets" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  ice_alone = (; conditions, air = GasPhase(; s_w = 0.0), ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 10))
  glaciated = GlaciationCriterion(; ice_fraction = 1)
  @test_throws ArgumentError glaciated(Simulation(ParcelModel(); ice_alone...))
  slm = StationaryLangevin(; var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
  @test_throws ArgumentError glaciated(Simulation(slm; ice_alone..., rng = Xoshiro(1)))
  # A parcel whose droplets have evaporated still holds the phase: there the test holds.
  droplets = CondensedPhase(; n = 20e6, r = 5e-6)
  sim = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0), droplets, ice = CondensedPhase(; n = 0.1e6, r = 1e-6))
  run!(s -> !glaciated(s), sim)
  @test sim.state.r_w == 0 && glaciated(sim)
end

end # module
