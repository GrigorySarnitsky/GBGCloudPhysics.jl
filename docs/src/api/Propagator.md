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

## Registers and stepping

```@docs
GBGCloudPhysics.Propagator.IntegratorBuffers
GBGCloudPhysics.Propagator.allocate_buffers
GBGCloudPhysics.Propagator.step!
GBGCloudPhysics.Propagator.step
```

## Step control

```@docs
GBGCloudPhysics.Propagator.error_norm
GBGCloudPhysics.Propagator.StepController
GBGCloudPhysics.Propagator.initial_step
```
