# Witness: the nonstationary Langevin model's tracers keep a mean fluctuation of zero.
#
# Found while specifying the target architecture (2026-11): the tracers sample the air's
# supersaturation fluctuation s' about the mean the state holds, so their mean ⟨s'⟩ is zero by
# definition; but the conditional sink was applied to them as sampled, and the noise drawn
# uncentred, so ⟨s'⟩ wandered at the closure's sampling error and the noise's finite-sample mean —
# on this test's runs to 1.4e-3 (linear closure) and 1.7e-3 (kernel closure), 7–9 % of the initial
# spread, within 100 s. Fixed in decision 46, stage 5 (decision 48): the tracers' sink and their noise increments
# enter with their sample means removed. The invariant, stated without prescribing the mechanism:
#
#     after every step, |⟨s'⟩| over the tracers is at round-off of the fluctuations' scale.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-17-nslm-tracers-mean-fluctuation-held-at-zero.jl")'`.
module Regression_2026_12_17_TracersMean

using GBGCloudPhysics
using Random, Statistics
using Test

@testset "the nonstationary model's tracers keep ⟨s'⟩ = 0" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  σ = 0.02
  for closure in (ConditionalRatesLinear(), ConditionalRatesKDE()), scheme in (IFHeun(), IFEuler())
    model = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure, dt = 0.05, integration_scheme = scheme)
    sim = Simulation(model; conditions, air = GasPhase(; s_w = 0.0, u_vert = 1.0, var_s_w = σ^2, number_of_tracers = 64),
                     droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 64),
                     ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 64), rng = Xoshiro(3))
    worst = 0.0
    run!(sim) do s
      worst = max(worst, abs(mean(s.state.tracers.fluct_s_w)))
      current_step(s) < 2000                                     # 100 s, the sink active throughout
    end
    @test worst ≤ 64 * eps() * σ                                 # was 1.4e-3 to 1.7e-3 before the fix
  end
end

end # module
