# API overview

The package is an umbrella module (`GBGCloudPhysics`) that re-exports a set of submodules. The
include order reflects the dependency layering: `Thermodynamics` → `Processes` →
`SimulationDomain` → `Observables` → `State` → `Cache` → `Forcing` → `Generator` → `Propagator` →
`SimulationRun`. Every public name is re-exported except the constants and
relations of `Thermodynamics`, which are reached qualified — `GBGCloudPhysics.Thermodynamics.p_v_w`
— so that short names like [`g`](@ref GBGCloudPhysics.Thermodynamics.g) and [`ν`](@ref GBGCloudPhysics.Thermodynamics.ν) do not enter your namespace; [`thermodynamic_parameters`](@ref GBGCloudPhysics.Thermodynamics.thermodynamic_parameters) is
the exception, re-exported with the rest.

What each module is for is summarised on the [Home page](index.md); the pages below are its
reference.

```@contents
Pages = [
  "api/GBGCloudPhysics.md",
  "api/Thermodynamics.md",
  "api/Processes.md",
  "api/SimulationDomain.md",
  "api/Observables.md",
  "api/State.md",
  "api/Cache.md",
  "api/Forcing.md",
  "api/Generator.md",
  "api/Propagator.md",
  "api/SimulationRun.md",
]
Depth = 2
```
