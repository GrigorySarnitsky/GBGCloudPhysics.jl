# Propagator

```@docs
GBGCloudPhysics.Propagator
```

## The schemes

```@docs
GBGCloudPhysics.Propagator.AbstractIntegrator
GBGCloudPhysics.Propagator.ExponentialHeun
GBGCloudPhysics.Propagator.ExponentialEuler
GBGCloudPhysics.Propagator.RosenbrockW34
```

## Workspace and stepping

```@docs
GBGCloudPhysics.Propagator.IntegratorBuffers
GBGCloudPhysics.Propagator.allocate_buffers
GBGCloudPhysics.Propagator.step!
GBGCloudPhysics.Propagator.ParcelBuffers
GBGCloudPhysics.Propagator.order
```

## Event location

```@docs
GBGCloudPhysics.Propagator.crosses
GBGCloudPhysics.Propagator.land_on_crossing
```

## Step control

```@docs
GBGCloudPhysics.Propagator.error_norm
GBGCloudPhysics.Propagator.StepController
GBGCloudPhysics.Propagator.initial_step
```

## The direct numerical simulation: the field schemes

```@docs
GBGCloudPhysics.Propagator.IFLowStorageRK3
GBGCloudPhysics.Propagator.IFLowStorageRK4
GBGCloudPhysics.Propagator.IFSSPRK3
GBGCloudPhysics.Propagator.IFHeun
GBGCloudPhysics.Propagator.recommended_cfl
GBGCloudPhysics.Propagator.FieldIntegratorBuffers
GBGCloudPhysics.Propagator.DNSBuffers
```

## The direct numerical simulation: the particle schemes

```@docs
GBGCloudPhysics.Propagator.AbstractParticleIntegrator
GBGCloudPhysics.Propagator.TrajectoryHeun
GBGCloudPhysics.Propagator.ABM
GBGCloudPhysics.Propagator.AB
GBGCloudPhysics.Propagator.advect!
```
