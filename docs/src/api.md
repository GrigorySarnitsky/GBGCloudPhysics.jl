# API overview

This package is layered bottom-up into the following modules:

- [GBGCloudPhysics](api/GBGCloudPhysics.md): the umbrella module that includes and re-exports everything below.
- [Thermodynamics](api/Thermodynamics.md): physical constants and thermodynamic relations; `thermodynamic_parameters` evaluates them at a reference state.
- [Processes](api/Processes.md): the representation-independent constitutive core — composable per-particle growth laws (`growth_rate`, `DiffusionalGrowth`, and Köhler/Kelvin/kinetic corrections).
- [Systems](api/Systems.md): the declarative layer — `ReferenceState`, `GasPhase`, `CondensedPhase`, `CloudSystem`, and the shared `simulate` verb each model rung extends.
- [ParcelModel](api/ParcelModel.md): the 0-D parcel-model rung (ODE).
- [StatisticalModel](api/StatisticalModel.md): the Stationary and Nonstationary Langevin rungs (SDE).

```@contents
Pages = [
  "api/GBGCloudPhysics.md",
  "api/Thermodynamics.md",
  "api/Processes.md",
  "api/Systems.md",
  "api/ParcelModel.md",
  "api/StatisticalModel.md",
]
Depth = 2
```