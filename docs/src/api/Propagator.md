# Propagator

```@docs
GBGCloudPhysics.Propagator
```

## The schemes

```@docs
GBGCloudPhysics.Propagator.AbstractIntegrator
GBGCloudPhysics.Propagator.IFHeun
GBGCloudPhysics.Propagator.IFEuler
GBGCloudPhysics.Propagator.RosenbrockW34
```

## Workspace and stepping

```@docs
GBGCloudPhysics.Propagator.LangevinBuffers
GBGCloudPhysics.Propagator.allocate_buffers
GBGCloudPhysics.Propagator.step!
GBGCloudPhysics.Propagator.ParcelBuffers
GBGCloudPhysics.Propagator.order
```

## Closing a step

```@docs
GBGCloudPhysics.Propagator.deposit!
```

## Event location

```@docs
GBGCloudPhysics.Propagator.crosses
GBGCloudPhysics.Propagator.land_on_crossing
```

## Step control

```@docs
GBGCloudPhysics.Propagator.FixedStep
GBGCloudPhysics.Propagator.CFLStep
GBGCloudPhysics.Propagator.error_norm
GBGCloudPhysics.Propagator.StepController
GBGCloudPhysics.Propagator.initial_step
```

## The direct numerical simulation: the field schemes

```@docs
GBGCloudPhysics.Propagator.IFLowStorageRK3
GBGCloudPhysics.Propagator.IFLowStorageRK4
GBGCloudPhysics.Propagator.recommended_cfl
GBGCloudPhysics.Propagator.FieldIntegratorBuffers
GBGCloudPhysics.Propagator.DNSBuffers
GBGCloudPhysics.Propagator.PhaseBuffers
```

## The direct numerical simulation: the particle schemes

```@docs
GBGCloudPhysics.Propagator.AbstractParticleIntegrator
GBGCloudPhysics.Propagator.AB
GBGCloudPhysics.Propagator.advect!
```
