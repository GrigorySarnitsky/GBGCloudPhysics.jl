# FieldForcing

```@docs
GBGCloudPhysics.FieldForcing
```

## The strategies

```@docs
GBGCloudPhysics.FieldForcing.AbstractForcing
GBGCloudPhysics.FieldForcing.NoForcing
GBGCloudPhysics.FieldForcing.Linear
GBGCloudPhysics.FieldForcing.ConstantPower
GBGCloudPhysics.FieldForcing.VarianceController
GBGCloudPhysics.FieldForcing.VarianceRescaling
GBGCloudPhysics.FieldForcing.DeferredForcing
```

## The hooks a strategy acts through

```@docs
GBGCloudPhysics.FieldForcing.prepare_forcing!
GBGCloudPhysics.FieldForcing.set_forcing_rate!
GBGCloudPhysics.FieldForcing.uses_steady_linear_rate
GBGCloudPhysics.FieldForcing.add_forcing_source!
GBGCloudPhysics.FieldForcing.project_forcing!
```
