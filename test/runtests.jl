using GBGCloudPhysics
using Test

# Regression and oracle tests for the pre-refactor models. These pin the current,
# physically-validated behaviour so the architecture refactor can be checked against it.
# See docs/ARCHITECTURE.md §8 for the oracle strategy.

@testset "GBGCloudPhysics" begin
  include("parcelmodel.jl")
  include("statisticalmodel.jl")
  include("aqua.jl")
end
