# API overview

The package is organised into the following modules:

- [GBGCloudPhysics](api/GBGCloudPhysics.md): the top-level module. It re-exports the public names of all the modules listed here — the models, the states, the observables, the right-hand sides, the caches, the schemes and the step control — except the constants and relations of `Thermodynamics`, which are reached qualified (`Thermodynamics.p_v_w`) so that names like `g` and `ν` do not enter your namespace.
- [Thermodynamics](api/Thermodynamics.md): physical constants and thermodynamic relations; `thermodynamic_parameters` evaluates them at a reference state.
- [Processes](api/Processes.md): the per-particle growth laws — `growth_rate`, `DiffusionalGrowth`, and the Köhler, Kelvin and kinetic corrections — shared by every model.
- [Systems](api/Systems.md): the physical scenario — `ReferenceThermodynamicState`, `GasPhase`, `CondensedPhase`, `CloudSystem`, and the `simulate` function every model extends.
- [State](api/State.md): what each model integrates in time — the parcel's mean radii, or the particle ensemble of the Langevin models.
- [Observables](api/Observables.md): quantities computed from a state — in particular the mean supersaturations, reconstructed from a conserved combination of supersaturation and condensed water.
- [Generator](api/Generator.md): the right-hand side of the equations for one model, together with the thermodynamic coefficients and turbulence parameters computed once from the scenario.
- [Cache](api/Cache.md): the observables computed at the current state and stored there for the time stepping and for your callback to read; a stale read throws.
- [Propagator](api/Propagator.md): the interchangeable time-stepping schemes — `ExponentialHeun` / `ExponentialEuler` for the Langevin models, `RosenbrockW34` with embedded-error step control for the parcel — and their workspaces.
- [ParcelModel](api/ParcelModels.md): the 0-D parcel model (ODE).
- [StatisticalModel](api/StatisticalModels.md): the stationary and nonstationary Langevin models (SDE), which add turbulent supersaturation fluctuations to the parcel.
- [SimulationRun](api/SimulationRun.md): running a simulation — `Simulation`, `advance!`, `run!`, `GlaciationCriterion`, the recorders `ParcelRecorder` / `EnsembleRecorder`, and `simulate`.

```@contents
Pages = [
  "api/GBGCloudPhysics.md",
  "api/Thermodynamics.md",
  "api/Processes.md",
  "api/Systems.md",
  "api/State.md",
  "api/Observables.md",
  "api/Generator.md",
  "api/Cache.md",
  "api/Propagator.md",
  "api/ParcelModels.md",
  "api/StatisticalModels.md",
  "api/SimulationRun.md",
]
Depth = 2
```
