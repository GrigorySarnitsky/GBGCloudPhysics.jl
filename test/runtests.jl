using GBGCloudPhysics
using Test

# Regression and oracle tests: the analytic oracles pin the physics, the golden masters the
# values, the structural tests the architecture's boundaries. See docs/ARCHITECTURE.md §10 for the
# oracle strategy.

# Golden-master *values* are env-pinned: they depend on the resolved solver versions and,
# for the SDE models, the RNG stream. They run locally as the refactor anchor but are
# skipped in CI (where the environment is re-resolved); CI still checks every
# environment-robust oracle — exact warm-cloud equilibrium, the Δr² conservation invariant,
# shapes, positivity, seed reproducibility, and Aqua.
# Each test file is a module of its own and standalone-runnable; the ones with golden values
# define SKIP_GOLDEN themselves from the same `CI` variable.

@testset "GBGCloudPhysics" begin
  include("parcelmodel.jl")
  include("statisticalmodel.jl")
  include("propagator.jl")
  include("simulation_run.jl")
  include("processes.jl")
  include("element_type.jl")
  include("aqua.jl")
end
