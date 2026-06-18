using GBGCloudPhysics
using Test
using Aqua

@testset "Aqua quality assurance" begin
  # persistent_tasks disabled: its subprocess-precompile probe is flaky under the heavy
  # SciML deps here (it failed to write done.log), not a real issue — our package starts
  # no background tasks.
  Aqua.test_all(GBGCloudPhysics; persistent_tasks = false)
end
