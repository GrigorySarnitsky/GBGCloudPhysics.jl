# API overview

The umbrella module `GBGCloudPhysics` re-exports a set of submodules. The
pages below start from `SimulationRun`, through which a user runs a simulation; the others follow
in dependency order, none using a later one: `Thermodynamics` (moist air) → `Processes` (growth laws) →
`SimulationDomain` (the simulation box) → `Observables` (measurements) → `State` (what evolves) →
`Cache` (stored values) → `Forcing` (turbulence sources) → `Generator` (models and equations) →
`Propagator` (time steppers).

Every public name is re-exported except the constants and relations of `Thermodynamics`, reached
qualified, as `GBGCloudPhysics.Thermodynamics.p_v_w`, so short names like
[`g`](@ref GBGCloudPhysics.Thermodynamics.g) and [`ν`](@ref GBGCloudPhysics.Thermodynamics.ν) do not enter your namespace;
[`thermodynamic_parameters`](@ref GBGCloudPhysics.Thermodynamics.thermodynamic_parameters) is re-exported too.

```@contents
Pages = [
  "api/GBGCloudPhysics.md",
  "api/SimulationRun.md",
  "api/Thermodynamics.md",
  "api/Processes.md",
  "api/SimulationDomain.md",
  "api/Observables.md",
  "api/State.md",
  "api/Cache.md",
  "api/Forcing.md",
  "api/Generator.md",
  "api/Propagator.md",
]
Depth = 2
```
