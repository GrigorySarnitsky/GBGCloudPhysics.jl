# SimulationDomain

```@docs
GBGCloudPhysics.SimulationDomain
```

## The domain

```@docs
GBGCloudPhysics.SimulationDomain.FixedDomain
GBGCloudPhysics.SimulationDomain.max_retained_wavenumber
GBGCloudPhysics.SimulationDomain.max_resolved_wavenumber
GBGCloudPhysics.SimulationDomain.truncate_to_band!
```

## Dealiasing strategies

```@docs
GBGCloudPhysics.SimulationDomain.DealiasingStrategy
GBGCloudPhysics.SimulationDomain.TwoThirds
GBGCloudPhysics.SimulationDomain.HouLi
GBGCloudPhysics.SimulationDomain.PhaseShift
```

## Field allocators

```@docs
GBGCloudPhysics.SimulationDomain.new_vector_field_spectral
GBGCloudPhysics.SimulationDomain.new_vector_field_physical
GBGCloudPhysics.SimulationDomain.new_scalar_field_spectral
GBGCloudPhysics.SimulationDomain.new_scalar_field_physical
GBGCloudPhysics.SimulationDomain.new_tensor_field_spectral
GBGCloudPhysics.SimulationDomain.new_tensor_field_physical
```

## HDF5 files

These functions are available once the `HDF5` package is loaded.

```@docs
GBGCloudPhysics.SimulationDomain.write_domain
GBGCloudPhysics.SimulationDomain.read_domain
```
