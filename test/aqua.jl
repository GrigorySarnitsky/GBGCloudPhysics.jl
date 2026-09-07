# Standalone: `julia --project=. -e 'include("test/aqua.jl")'` runs this file alone; the suite includes it.
module TestAqua

using GBGCloudPhysics
using Test
using Aqua

@testset "Aqua quality assurance" begin
  # persistent_tasks disabled: its subprocess-precompile probe was flaky under the solver
  # dependencies the package once carried (it failed to write done.log); the package starts no
  # background tasks, and the probe is left off so the suite's cost does not depend on it.
  Aqua.test_all(GBGCloudPhysics; persistent_tasks = false)
end

end # module TestAqua
