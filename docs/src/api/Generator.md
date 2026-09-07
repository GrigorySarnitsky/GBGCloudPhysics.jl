# Generator

```@docs
GBGCloudPhysics.Generator
```

## The conditions and the generators

```@docs
GBGCloudPhysics.Generator.Conditions
GBGCloudPhysics.Generator.ParcelGenerator
GBGCloudPhysics.Generator.LangevinGenerator
```

## The fluctuation closures

```@docs
GBGCloudPhysics.Generator.StationaryFluctuations
GBGCloudPhysics.Generator.ConditionalRatesKDE
GBGCloudPhysics.Generator.ConditionalRatesLinear
```

## The closure estimates

```@docs
GBGCloudPhysics.Generator.KDEConditionalRates
GBGCloudPhysics.Generator.LinearConditionalRates
```

## The right-hand side and its parts

```@docs
GBGCloudPhysics.Generator.rhs!
GBGCloudPhysics.Generator.growth_rates(::GBGCloudPhysics.Generator.ParcelGenerator, ::GBGCloudPhysics.State.ParcelState, ::Any)
GBGCloudPhysics.Generator.stage_growth_rates
GBGCloudPhysics.Generator.growth_jacobian(::GBGCloudPhysics.Generator.ParcelGenerator, ::GBGCloudPhysics.State.ParcelState, ::Any)
GBGCloudPhysics.Generator.fluctuation_transition
GBGCloudPhysics.Generator.growth_rhs!
GBGCloudPhysics.Generator.relaxation_rate
GBGCloudPhysics.Generator.estimate_closure
GBGCloudPhysics.Generator.fluctuation_sink!
GBGCloudPhysics.Generator.conditional_sink
GBGCloudPhysics.Generator.noise_amplitude
```

## Storing the observables

```@docs
GBGCloudPhysics.Generator.deposit!
GBGCloudPhysics.Generator.empty_closure
```
