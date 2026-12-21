# Forcing

```@docs
GBGCloudPhysics.Forcing
```

## The strategies

```@docs
GBGCloudPhysics.Forcing.AbstractForcing
GBGCloudPhysics.Forcing.NoForcing
GBGCloudPhysics.Forcing.Linear
GBGCloudPhysics.Forcing.ConstantPower
GBGCloudPhysics.Forcing.VarianceController
GBGCloudPhysics.Forcing.VarianceRescaling
GBGCloudPhysics.Forcing.DeferredForcing
```

## The hooks a strategy acts through

```@docs
GBGCloudPhysics.Forcing.prepare_forcing!
GBGCloudPhysics.Forcing.StochasticOU
GBGCloudPhysics.Forcing.StochasticOUState
GBGCloudPhysics.Forcing.steady_linear_rate
GBGCloudPhysics.Forcing.initial_forcing_state
GBGCloudPhysics.Forcing.kinetic_energy_in_box_units
GBGCloudPhysics.Forcing.band_energy_fraction
GBGCloudPhysics.Forcing.add_forcing_source!
GBGCloudPhysics.Forcing.project_forcing!
```

## HDF5 files

These functions are available once the `HDF5` package is loaded.

```@docs
GBGCloudPhysics.Forcing.write_forcing
GBGCloudPhysics.Forcing.read_forcing
```
