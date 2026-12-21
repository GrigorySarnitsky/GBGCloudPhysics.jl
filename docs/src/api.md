# API overview

The package is an umbrella module (`GBGCloudPhysics`) that re-exports a set of submodules, each
using only those before it: `Thermodynamics` (moist air) → `Processes` (growth laws) →
`SimulationDomain` (the simulation box) → `Observables` (measurements) → `State` (what evolves) →
`Cache` (stored values) → `Forcing` (turbulence sources) → `Generator` (models and equations) →
`Propagator` (time steppers) → `SimulationRun` (running).

Every public name is re-exported except
the constants and relations of `Thermodynamics`, which are reached qualified — the saturation vapor
pressure over water, `GBGCloudPhysics.Thermodynamics.p_v_w` — so that short names like
[`g`](@ref GBGCloudPhysics.Thermodynamics.g) and [`ν`](@ref GBGCloudPhysics.Thermodynamics.ν) do not enter your namespace; [`thermodynamic_parameters`](@ref GBGCloudPhysics.Thermodynamics.thermodynamic_parameters) is
the exception, re-exported with the rest.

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
