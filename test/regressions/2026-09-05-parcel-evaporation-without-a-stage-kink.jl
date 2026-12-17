# Witness: the parcel's step control must not creep to zero as the droplets evaporate.
#
# Found while removing the cutoff radius (decision 23, 2026-09-05): with the growth frozen at
# exactly zero inside the scheme's *trial* stages, a stage that overshot into r² < 0 saw a kinked
# right-hand side, the embedded error estimate blew up, and the controller took 42 accepted steps
# below 10 nm — a run of 317 steps instead of 297 — before landing. The fix continues the growth
# law through zero at the trial stages (`stage_growth_rates`) and clips only the accepted state,
# which lands on exactly zero through the located crossing. The invariant, stated without
# prescribing the mechanism:
#
#     a default glaciation run lands on r_w = 0 exactly, accepts no instant below 10 nm on the
#     way, and its last steps are of the same order as the steps before them.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-09-05-parcel-evaporation-without-a-stage-kink.jl")'`.
module Regression_2026_09_05_ParcelEvaporation

using GBGCloudPhysics
using Test

@testset "the parcel lands on evaporation without a stage kink" begin
  sim = Simulation(ParcelModel(); conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0), air = GasPhase(; s_w = 0.0),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6))
  glaciated = GlaciationCriterion(; ice_fraction = 1)
  ps = (t = Float64[], r_w = Float64[])
  run!(sim) do s
    push!(ps.t, current_time(s)); push!(ps.r_w, s.state.r_w)
    return !glaciated(s)
  end
  @test ps.r_w[end] == 0                                               # the located crossing, exactly
  @test count(r -> 0 < r < 1e-8, ps.r_w) == 0                          # was 42 accepted instants below 10 nm
  steps = diff(ps.t)
  @test minimum(steps[end - 9:end]) > 1e-3                             # the last ten steps do not collapse
  @test length(steps) < 400                                            # 297 at the fix; 1838 before decision 22
end

end # module
