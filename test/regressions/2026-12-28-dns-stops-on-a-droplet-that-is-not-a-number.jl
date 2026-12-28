# Witness: a direct numerical simulation stops when a particle's radius is not a number.
#
# Found while reviewing the DNS step (2026-12-28): a stage kept a squared radius only where it was
# greater than zero, which NaN is not, so a droplet or an ice particle whose growth rate was NaN was
# recorded as completely evaporated and the run went on. Fixed in decision 90. The invariant:
#
#     a particle that meets a supersaturation that is not a number stops the run with an error;
#     one that evaporates completely still ends the step at a radius of exactly zero.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-28-dns-stops-on-a-droplet-that-is-not-a-number.jl")'`.
module Regression_2026_12_28_DNSStopsOnNaN

using GBGCloudPhysics
using GBGPeriodicFields: point_values
using Random
using Test

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

run_at(s_w; r = 5e-6) =
  Simulation(DNS(; grid_points_per_axis = 16, side_length = 0.02, velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), max_dt = 0.01);
             conditions, air = GasPhase(; s_w), droplets = CondensedPhase(; n = 20e6, r, number_of_particles = 20),
             ice = CondensedPhase(; n = 0.1e6, r = 5e-6, number_of_particles = 4), rng = Xoshiro(1))

@testset "a radius that is not a number stops the run, a complete evaporation does not" begin
  for trail in (water_supersaturation_at_droplets_trail, water_supersaturation_at_ice_trail)
    sim = run_at(0.0)
    point_values(trail(sim.cache)[0].value)[3] = NaN
    @test_throws ErrorException advance!(sim)                   # was: the particle at radius zero, no error
  end
  sim = run_at(-0.3; r = [1e-8; fill(5e-6, 19)])
  advance!(sim)
  @test sim.state.droplets.r[1] === 0.0 && all(>(0), sim.state.droplets.r[2:end])
end

end # module
