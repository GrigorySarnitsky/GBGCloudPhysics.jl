# State

```@docs
GBGCloudPhysics.State
```

## The states

```@docs
GBGCloudPhysics.State.ParcelState
GBGCloudPhysics.State.StochasticModelState
GBGCloudPhysics.State.PhaseSamples
GBGCloudPhysics.State.TracerSamples
```

## The direct numerical simulation: state, fields and particles

```@docs
GBGCloudPhysics.State.DNSState
GBGCloudPhysics.State.CloudParticles
GBGCloudPhysics.State.ResolvedFields
GBGCloudPhysics.State.random_solenoidal_velocity_spectral!
GBGCloudPhysics.State.random_scalar_spectral!
```

## The particles and what is measured at them

```@docs
GBGCloudPhysics.State.Tracers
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
