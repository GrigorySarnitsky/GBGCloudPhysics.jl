# Witness: the nonstationary model's conditional sink is built from the law the particles grow by.
#
# Found while specifying the target architecture (2026-11): both closures built the condensation
# rate from the bare law, 4π (ρ/ρ_0) A_3 n r (⟨s⟩ + s'), dropping the rate multiplier λ_3 and any
# composed law (an accommodation or Köhler correction), so the sink on the fluctuations disagreed
# with what the particles themselves took from the vapour — at λ_3 = 2.5 the slope was 1/2.5 of it.
# Fixed in decision 46, stage 5 (decision 51). The invariant, stated without prescribing the mechanism:
#
#     the closures' conditional condensation rate is the particles' own mass rate,
#     2π (ρ/ρ_0) n r (d r²/dt), regressed on (linear) or averaged given (kernel) the fluctuation.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-17-nslm-closures-use-the-particles-own-law.jl")'`.
module Regression_2026_12_17_ClosuresOwnLaw

using GBGCloudPhysics
using GBGCloudPhysics.Generator: estimate_closure, conditional_sink
using GBGCloudPhysics.Cache: growth_rates
using Random, Statistics
using Test

@testset "the closures' conditional rate is the particles' own" begin
  N = 400
  sample = randn(Xoshiro(1), N); sample .-= mean(sample); sample .*= 0.02 / std(sample)
  radii = 5e-6 .* (1 .+ 0.3 .* rand(Xoshiro(2), N))
  for (law, λ_3) in ((DiffusionalGrowth(), 1.0), (DiffusionalGrowth(), 2.5),
                     (DiffusionalGrowth(; accommodation_factor = AccommodationCorrection(2e-6)), 2.5))
    conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, droplet_growth = law, λ_3_w = λ_3)
    for closure in (ConditionalRatesLinear(), ConditionalRatesKDE())
      model = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure, dt = 0.05)
      # The droplets see the tracers' own fluctuations, so the two densities are one.
      sim = Simulation(model; conditions, air = GasPhase(; s_w = 0.01, fluct_s_w = sample, number_of_tracers = N),
                       droplets = CondensedPhase(; n = 20e6, r = radii, fluct_s_w = sample))
      x = sim.state
      C = 2π * conditions.ρ_w / conditions.ρ_0 * x.droplets.n .* x.droplets.r .* growth_rates(sim.cache).droplets
      own = cov(C, x.droplets.fluct_s_w; corrected = false) / var(x.tracers.fluct_s_w)
      estimate = estimate_closure(sim.generator, x, x.mean_s_w, 0.0)
      if closure isa ConditionalRatesLinear
        @test estimate.slope_w ≈ own rtol = 1e-12                    # was own/λ_3 under the bare law
      else
        for s in (-0.02, -0.01, 0.01, 0.02)                          # the bulk, against the regression line
          @test conditional_sink(estimate, s) / (conditions.λ_2_w * conditions.A_2_w) ≈ own * s rtol = 0.02
        end
      end
    end
  end
end

end # module
