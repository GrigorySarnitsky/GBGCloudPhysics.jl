# Witness: the DNS's supersaturation forcing must hold the fluctuations' spread whatever the mean.
#
# Found while specifying the target architecture (2026-11, the forced 16³ case of `test/dns.jl` at a
# target spread of 0.02): the DNS carried the mean supersaturation in the field's mean (zero) mode,
# and the variance controller, which restores the whole field's second moment through a kernel equal
# to one at κ = 0, held ⟨s⟩² + ⟨s′²⟩ rather than ⟨s′²⟩. At ⟨s⟩ = 0 the spread held at 0.0199; at
# ⟨s⟩ = 0.05 it never settled (0.02, 0.0178, 0.0273, 0.00131, 0.00615, 0.0225, 0.00944 at
# t = 0, 0.25, …, 1.5 s). The suite's forced test starts at ⟨s⟩ = 0 and could not see it. The fix
# (decision 46, stage 3(c)) moves the mean into the state, in closed form, and leaves the field the
# fluctuation, its mean mode zero. The invariant, stated without prescribing the mechanism:
#
#     a forced DNS at a mean supersaturation of 0.05 holds the spread of the fluctuations at the
#     target, as it does at a mean of zero.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-17-dns-variance-controller-holds-the-fluctuation.jl")'`.
module Regression_2026_12_17_DNSVarianceController

using GBGCloudPhysics
using Random
using Test

@testset "the DNS's variance controller holds the fluctuations at a nonzero mean" begin
  dns = DNS(; grid_points_per_axis = 16, side_length = 0.02, velocity_forcing = VarianceController(), k = 4e-3,
            supersaturation_forcing = VarianceController(), var_s_w = 0.02^2)
  sim = Simulation(dns; conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0), air = GasPhase(; s_w = 0.05),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 4),
                   tracers = Tracers(; number_of_particles = 20), rng = Xoshiro(5))
  sample, variances = every_time(0.25), Float64[]
  run!(sim) do s
    sample(s) && push!(variances, scalar_variance(s.state.fluct_s_w_spectral))
    return current_time(s) < 0.75
  end
  @test length(variances) == 4
  @test sim.state.mean_s_w > 0.04                                            # the mean is far from zero
  @test all(≈(0.02; rtol = 0.05), sqrt.(variances))                          # was 0.0178 and 0.0273 at 0.25 and 0.5 s
end

end # module Regression_2026_12_17_DNSVarianceController
