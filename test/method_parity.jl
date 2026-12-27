# The number of methods of every public function, and of every module, is frozen (RULE.TEST.METHOD_PARITY),
# so that a method added or dropped by accident shows, and no two methods are ambiguous. The engine is
# GBGCodingTools' `TestHarness.method_parity`, the numbers are in method_parity_baseline.toml. The engine
# checks the rows it is given; that every public function has its rows is checked here.
#
# Standalone: `julia --project=. -e 'include("test/method_parity.jl")'`, with GBGCodingTools on the
# load path.
module TestMethodParity

using GBGCloudPhysics
using Test
using TOML
import GBGCodingTools

const CP = GBGCloudPhysics
const OWNED_MODULES = [CP.Thermodynamics, CP.Processes, CP.SimulationDomain, CP.Observables, CP.State, CP.Cache,
                       CP.Forcing, CP.Generator, CP.Propagator, CP.SimulationRun]
const BASELINE = TOML.parsefile(joinpath(@__DIR__, "method_parity_baseline.toml"))

GBGCodingTools.TestHarness.method_parity(CP, OWNED_MODULES, BASELINE)

@testset "every public function's methods are counted, module by module" begin
  counted = Set((row["name"], row["module"]) for row in BASELINE["generic"])
  public = Set((string(name), string(nameof(m.module))) for owner in OWNED_MODULES for name in names(owner)
               if getfield(owner, name) isa Function for m in methods(getfield(owner, name)) if m.module in OWNED_MODULES)
  @test isempty(setdiff(public, counted))
  @test isempty(setdiff(counted, public))
end

end # module TestMethodParity
