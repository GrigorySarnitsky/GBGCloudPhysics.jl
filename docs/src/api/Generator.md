# Generator

```@docs
GBGCloudPhysics.Generator
```

## The conditions

```@docs
GBGCloudPhysics.Generator.Conditions
```

## The models

```@docs
GBGCloudPhysics.Generator.ParcelModel
GBGCloudPhysics.Generator.StationaryLangevin
GBGCloudPhysics.Generator.NonstationaryLangevin
GBGCloudPhysics.Generator.DNS
```

## The generators

```@docs
GBGCloudPhysics.Generator.ParcelGenerator
GBGCloudPhysics.Generator.LangevinGenerator
```

## The fluctuation closures

```@docs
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
GBGCloudPhysics.Generator.growth_rates(::GBGCloudPhysics.Generator.ParcelGenerator, ::GBGCloudPhysics.State.ParcelState)
GBGCloudPhysics.Generator.stage_growth_rates
GBGCloudPhysics.Generator.growth_jacobian(::GBGCloudPhysics.Generator.ParcelGenerator, ::GBGCloudPhysics.State.ParcelState)
GBGCloudPhysics.Generator.fluctuation_transition
GBGCloudPhysics.Generator.noise_correction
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

## The direct numerical simulation

```@docs
GBGCloudPhysics.Generator.DNSGenerator
GBGCloudPhysics.Generator.particle_growth_rates!
GBGCloudPhysics.Generator.add_supersaturation_depletion!
GBGCloudPhysics.Generator.add_depletion_linear_term!
```

## The resolved flow: its conditions and right-hand side

```@docs
GBGCloudPhysics.Generator.FlowConditions
GBGCloudPhysics.Generator.ResolvedGenerator
GBGCloudPhysics.Generator.prepare!
GBGCloudPhysics.Generator.velocity_rhs!
GBGCloudPhysics.Generator.scalar_rhs!
GBGCloudPhysics.Generator.velocity_integrating_factor
GBGCloudPhysics.Generator.scalar_integrating_factor
GBGCloudPhysics.Generator.finalize!
```
