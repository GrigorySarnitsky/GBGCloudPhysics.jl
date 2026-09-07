using GBGCloudPhysics
using Test

# Regression and oracle tests for the pre-refactor models. These pin the current,
# physically-validated behaviour so the architecture refactor can be checked against it.
# See docs/ARCHITECTURE.md §8 for the oracle strategy.

# Golden-master *values* are env-pinned: they depend on the resolved solver versions and,
# for the SDE models, the RNG stream. They run locally as the refactor anchor but are
# skipped in CI (where the environment is re-resolved); CI still checks every
# environment-robust oracle — exact warm-cloud equilibrium, the Δr² conservation invariant,
# shapes, positivity, seed reproducibility, and Aqua.
const SKIP_GOLDEN = haskey(ENV, "CI")

@testset "GBGCloudPhysics" begin
  include("parcelmodel.jl")
  include("statisticalmodel.jl")
  include("propagator.jl")
  include("simulation_run.jl")
  include("processes.jl")
  include("element_type.jl")
  include("aqua.jl")
end
