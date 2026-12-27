# Witness: the linear closure's slope is the regression slope at any number of particles.
#
# Found while writing the closed forms of decision 87's tests (2026-12-27): the covariance of the
# condensation rate and the fluctuation was divided by the number of particles N, the tracers' variance
# under it by N − 1, so the slope came out low by one part in N. Fixed in decision 88. The invariant:
#
#     where the droplets carry the tracers' own fluctuations and have one radius, the condensation
#     rate is linear in the fluctuation, and the slope is its coefficient, whatever N is;
#     a single particle, which has no covariance, gives zero.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-28-linear-closure-slope-low-by-one-part-in-n.jl")'`.
module Regression_2026_12_28_LinearClosureSlope

using GBGCloudPhysics
using Test

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const model = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = ConditionalRatesLinear(), dt = 0.05)

slope(sample, tracers) = begin
  sim = Simulation(model; conditions, air = GasPhase(; s_w = 0.01, fluct_s_w = tracers, number_of_tracers = length(tracers)),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6, fluct_s_w = sample, number_of_particles = length(sample)))
  estimate_closure(sim.generator, sim.state, sim.state.mean_s_w, 0.0).slope_w
end

@testset "the linear closure's slope does not depend on the number of particles" begin
  expected = 4π * conditions.ρ_w / conditions.ρ_0 * 20e6 * 5e-6 * conditions.A_3_w
  for sample in ([-0.02, 0.02], [-0.02, 0.0, 0.02], [-0.03, -0.01, 0.01, 0.03])      # was 1/2, 2/3, 3/4 of it
    @test slope(sample, sample) ≈ expected rtol = 1e-12
  end
  @test slope([0.01], [-0.02, 0.02]) == 0
end

end # module
