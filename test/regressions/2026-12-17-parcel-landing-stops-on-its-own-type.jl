# Witness: the parcel's landing on complete evaporation stops when its bracket is resolved in the
# state's own type, and says so when it is not.
#
# Found while specifying the target architecture (2026-11): the Illinois iteration that locates the
# crossing stopped on a bracket of 1e-12·dt in the Float64 step length, below what a Float32 state
# resolves — the step converts its length to the state's type, so the trials repeated the same
# step and a landing took up to 29 of them; and after 64 trials it stopped silently wherever it
# stood. Fixed in decision 46, stage 5. The invariants, stated without prescribing the mechanism:
#
#     a Float32 landing takes about as many trials as a Float64 one (8 at most on the 72-run sweep
#     of the fix, 29 before), and a landing that cannot close its bracket throws, naming it.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-17-parcel-landing-stops-on-its-own-type.jl")'`.
module Regression_2026_12_17_ParcelLanding

using GBGCloudPhysics
using GBGCloudPhysics.Propagator: AbstractIntegrator, step!, error_norm, step_factor!, accept_step!, reject_step!,
                                  crosses, land_on_crossing
using GBGCloudPhysics.State: ParcelState
using GBGCloudPhysics.Cache: advance_epoch!
using GBGCloudPhysics.Propagator: deposit!
using Test

# The parcel scheme, its trials counted.
struct Counting <: AbstractIntegrator end
const trials = Ref(0)
GBGCloudPhysics.Propagator.step!(::Counting, x::ParcelState, g, b, c, dt) = (trials[] += 1; step!(RosenbrockW34(), x, g, b, c, dt))

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# The trials of the first landing of a parcel run, the run driven by hand to it.
function first_landing_trials(T; s_w, u_vert, r_w, r_i)
  sim = Simulation(ParcelModel(; element_type = T); conditions, air = GasPhase(; s_w, u_vert),
                   droplets = CondensedPhase(; n = 20e6, r = r_w), ice = CondensedPhase(; n = 0.1e6, r = r_i))
  x, g, b, cache, controller = sim.state, sim.generator, sim.buffers, sim.cache, sim.step_policy
  while true
    dt = controller.dt
    estimate, y = step!(RosenbrockW34(), x, g, b, cache, dt)
    err = error_norm(estimate, b.start, x, controller.abstol, controller.reltol)
    q = step_factor!(controller, err, 3)
    if err ≤ 1
      if crosses(b.start, y)
        trials[] = 0
        land_on_crossing(Counting(), x, g, b, cache, dt, y)
        return trials[]
      end
      advance_epoch!(cache); deposit!(cache, x, g)
      controller.dt = accept_step!(controller, err, dt, q)
    else
      copyto!(x, b.start); controller.dt = reject_step!(controller, dt)
    end
  end
end

@testset "the parcel's landing stops on its own type, and throws when it cannot" begin
  case = (s_w = 0.0, u_vert = 0.5, r_w = 10e-6, r_i = 5e-6)          # 29 trials in Float32 before the fix
  @test first_landing_trials(Float32; case...) ≤ 10
  @test first_landing_trials(Float64; case...) ≤ 10
  # A bracket the iteration cannot close: the crossing's value is not a number of the step.
  sim = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6))
  copyto!(sim.buffers.start, sim.state)
  @test_throws ErrorException land_on_crossing(RosenbrockW34(), sim.state, sim.generator, sim.buffers, sim.cache, 1.0,
                                               (droplets = -Inf, ice = 0.0))
end

end # module
