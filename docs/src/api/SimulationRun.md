# SimulationRun

```@docs
GBGCloudPhysics.SimulationRun
```

## The run

```@docs
GBGCloudPhysics.SimulationRun.Simulation
GBGCloudPhysics.SimulationRun.advance!
GBGCloudPhysics.SimulationRun.run!
GBGCloudPhysics.SimulationRun.GlaciationCriterion
GBGCloudPhysics.SimulationRun.every_steps
GBGCloudPhysics.SimulationRun.every_time
GBGCloudPhysics.SimulationRun.current_time
GBGCloudPhysics.SimulationRun.current_step
```

## The direct numerical simulation's design and statistics

```@docs
GBGCloudPhysics.SimulationRun.predicted_stationary_state
```

## Checkpoints

These functions are available once the `HDF5` package is loaded: `using HDF5` beside `using GBGCloudPhysics`.

```@docs
GBGCloudPhysics.SimulationRun.write_simulation
GBGCloudPhysics.SimulationRun.read_simulation
```
