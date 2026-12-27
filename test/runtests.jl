using GBGCloudPhysics
using Test

# Oracle, structural and regression tests: the analytic and cross-model oracles pin the physics
# (exact where a closed form exists, statistical where the ensemble's sampling noise sets the
# tolerance), the structural tests the architecture's boundaries, and test/regressions/ holds the
# witnesses of confirmed defects — each the executable form of one bug, asserting the correct
# behaviour it was observed to violate. There are no golden-master values: nothing in the suite
# depends on the resolved environment or the RNG stream beyond seed reproducibility, so the whole
# suite runs everywhere, CI included; benchmark/parcel.jl is the cost ledger. See docs/ARCHITECTURE.md
# §10 for the strategy. Each test file is a module of its own and standalone-runnable.

@testset "GBGCloudPhysics" begin
  include("thermodynamics.jl")
  include("parcelmodel.jl")
  include("stochasticmodel.jl")
  include("propagator.jl")
  include("simulation_run.jl")
  include("processes.jl")
  include("precision.jl")
  include("particle_trail.jl")
  include("observables_analytic.jl")
  include("stationary_model.jl")
  include("dns_fields.jl")
  include("dns.jl")
  include("dns_gpu.jl")
  include("water_content.jl")
  include("initial_data.jl")
  include("checkpoint.jl")
  include("aqua.jl")
  include("unused_code.jl")
  include("allocations.jl")
  include("step_audit.jl")
  include("memory_audit.jl")
  include("temporary_audit.jl")
  include("device_audit.jl")
  include("oracle_registry.jl")
  include("method_parity.jl")
  # The regression witnesses, in order of the defects' discovery; each file is its own module.
  for witness in sort(filter(endswith(".jl"), readdir(joinpath(@__DIR__, "regressions"))))
    include(joinpath("regressions", witness))
  end
end

# The rulebook's code rules and the wiring check, run with the suite.
using GBGCodingTools
GBGCodingTools.Engine.Harness.test(dirname(@__DIR__); checks = (GBGCodingTools.Render.wiring,))
