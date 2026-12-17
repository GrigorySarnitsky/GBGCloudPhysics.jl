# State

```@docs
GBGCloudPhysics.State
```

## The descriptions that start a run

```@docs
GBGCloudPhysics.State.GasPhase
GBGCloudPhysics.State.CondensedPhase
GBGCloudPhysics.State.Tracers
```

## The states

```@docs
GBGCloudPhysics.State.ParcelState
GBGCloudPhysics.State.LangevinState
GBGCloudPhysics.State.PhaseSample
```

## The direct numerical simulation: state, fields and particles

```@docs
GBGCloudPhysics.State.DNSState
GBGCloudPhysics.State.ResolvedFields
GBGCloudPhysics.State.random_solenoidal_velocity_spectral!
GBGCloudPhysics.State.random_scalar_spectral!
```

## The particles and what is measured at them

```@docs
GBGCloudPhysics.State.PhaseParticles
GBGCloudPhysics.State.unwrapped_positions
GBGCloudPhysics.State.interpolate_at_particles!
GBGCloudPhysics.State.new_vector_point_values
GBGCloudPhysics.State.new_scalar_point_values
GBGCloudPhysics.State.ParticleTrail
GBGCloudPhysics.State.time_derivative!
GBGCloudPhysics.State.time_derivative
GBGCloudPhysics.State.ParticleTraversal
GBGCloudPhysics.State.rebuild_traversal!
```

## HDF5 files

Available once the `HDF5` package is loaded.

```@docs
GBGCloudPhysics.State.write_state
GBGCloudPhysics.State.read_state
```
