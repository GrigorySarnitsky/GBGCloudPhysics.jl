# API overview

The package is an umbrella module (`GBGCloudPhysics`) that re-exports a set of submodules. The
include order reflects the dependency layering: `Thermodynamics` → `Processes` → `Systems` →
`State` → `Observables` → `Cache` → `Generator` → `Propagator` → `ParcelModels` →
`StochasticModels` → `SimulationRun`. Every public name is re-exported except the constants and
relations of `Thermodynamics`, which are reached qualified — `GBGCloudPhysics.Thermodynamics.p_v_w`
— so that short names like `g` and `ν` do not enter your namespace; `thermodynamic_parameters` is
the exception, re-exported with the rest.

What each module is for is summarised on the [Home page](index.md); the pages below are its
reference.

```@contents
Pages = [
  "api/GBGCloudPhysics.md",
  "api/Thermodynamics.md",
  "api/Processes.md",
  "api/Systems.md",
  "api/State.md",
  "api/Observables.md",
  "api/Cache.md",
  "api/Generator.md",
  "api/Propagator.md",
  "api/FieldDomain.md",
  "api/FieldObservables.md",
  "api/FieldState.md",
  "api/FieldCache.md",
  "api/FieldForcing.md",
  "api/FieldGenerator.md",
  "api/FieldPropagator.md",
  "api/Particles.md",
  "api/CloudDNS.md",
  "api/ParcelModels.md",
  "api/StochasticModels.md",
  "api/SimulationRun.md",
]
Depth = 2
```
