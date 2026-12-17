# Witness: the parcel's guard against endless rejection must raise its own error.
#
# Found while specifying the target architecture (2026-11): `advance!` bound a local named
# `error` to the step's error estimate, so the guard that ends a run after 10⁴ rejected attempts
# called that tuple and raised a `MethodError` in place of its message. It was hit on a parcel
# continued past glaciation with no stop, whose steps grow until the clock reaches 5.4e307 s and
# no step can be accepted. The in-place parcel loop (decision 46, stage 3) renamed the local; the
# invariant, stated without prescribing the mechanism:
#
#     a parcel run that can accept no step ends with an `ErrorException` saying so.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-17-parcel-rejection-guard-raises-its-message.jl")'`.
module Regression_2026_12_17_ParcelRejectionGuard

using GBGCloudPhysics
using Test

@testset "the parcel's rejection guard raises its own message" begin
  sim = Simulation(ParcelModel(); conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0), air = GasPhase(; s_w = 0.0),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6))
  raised = try
    run!(s -> current_step(s) < 10^4, sim)                     # past glaciation, no stop: the steps grow without bound
    nothing
  catch e
    e
  end
  @test raised isa ErrorException
  @test occursin("no step accepted", sprint(showerror, raised))
  @test current_time(sim) > 1e300                               # the clock at the end of representable time
end

end # module
