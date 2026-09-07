# API overview

This package is layered bottom-up into the following modules:

- [GBGCloudPhysics](api/GBGCloudPhysics.md): the umbrella module that includes the modules below and re-exports their public names — the model front doors and the whole hand-run protocol (state records, observables, generators and their verbs, caches and their checked reads, schemes, step control, the run layer) — except `Thermodynamics`' constants and relations, which are reached qualified (`Thermodynamics.p_v_w`) so that names like `g` and `ν` do not enter a user's namespace.
- [Thermodynamics](api/Thermodynamics.md): physical constants and thermodynamic relations; `thermodynamic_parameters` evaluates them at a reference state.
- [Processes](api/Processes.md): the representation-independent constitutive core — composable per-particle growth laws (`growth_rate`, `DiffusionalGrowth`, and Köhler/Kelvin/kinetic corrections).
- [Systems](api/Systems.md): the declarative layer — `ReferenceState`, `GasPhase`, `CondensedPhase`, `CloudSystem`, and the shared `simulate` verb each model rung extends.
- [State](api/State.md): the evolving state a rung advances — the parcel means, or the SoA particle ensemble of the Langevin rungs.
- [Observables](api/Observables.md): the measured functions of the state — the mean supersaturations reconstructed from the conserved invariant.
- [Generator](api/Generator.md): a `CloudSystem` compiled for one rung into the right-hand side its time-stepping advances, behind a small verb protocol.
- [Cache](api/Cache.md): the observables cache — the dated slots an iteration deposits its observables into, for the run's components and for a callback to read.
- [Propagator](api/Propagator.md): the interchangeable time-stepping schemes — `ExponentialHeun` / `ExponentialEuler` for the Langevin rungs, `RosenbrockW34` with embedded-error step control for the parcel — and their per-scheme registers.
- [ParcelModel](api/ParcelModels.md): the 0-D parcel-model rung (ODE).
- [StatisticalModel](api/StatisticalModels.md): the Stationary and Nonstationary Langevin rungs (SDE).
- [SimulationRun](api/SimulationRun.md): the run layer — `Simulation`, `advance!`, the observation-first `run!`, `GlaciationCriterion`, the recorders `ParcelRecorder` / `EnsembleRecorder`, and the `simulate` sugar of the rungs.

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