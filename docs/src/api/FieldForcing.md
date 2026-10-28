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
GBGCloudPhysics.FieldForcing.StochasticOU
GBGCloudPhysics.FieldForcing.StochasticOUState
GBGCloudPhysics.FieldForcing.steady_linear_rate
GBGCloudPhysics.FieldForcing.initial_forcing_state
GBGCloudPhysics.FieldForcing.kinetic_energy_in_box_units
GBGCloudPhysics.FieldForcing.band_energy_fraction
GBGCloudPhysics.FieldForcing.add_forcing_source!
GBGCloudPhysics.FieldForcing.project_forcing!
```
