# Particles

```@docs
GBGCloudPhysics.Particles
```

## The tracers

```@docs
GBGCloudPhysics.Particles.Tracers
GBGCloudPhysics.Particles.unwrapped_positions
GBGCloudPhysics.Particles.interpolate_at_particles!
GBGCloudPhysics.Particles.new_vector_point_values
GBGCloudPhysics.Particles.new_scalar_point_values
```

## Advancing the trajectories

```@docs
GBGCloudPhysics.Particles.AbstractParticleIntegrator
GBGCloudPhysics.Particles.TrajectoryHeun
GBGCloudPhysics.Particles.AdamsBashforth
GBGCloudPhysics.Particles.ParticleIntegratorBuffers
GBGCloudPhysics.Particles.history_depth
GBGCloudPhysics.Particles.advect!
GBGCloudPhysics.Particles.restart!
```

## The traversal order

```@docs
GBGCloudPhysics.Particles.ParticleTraversal
GBGCloudPhysics.Particles.rebuild_traversal!
```
