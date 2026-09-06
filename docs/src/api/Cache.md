# Cache

```@docs
GBGCloudPhysics.Cache
```

## The cache

Allocated by the run and seeded by the run's first `deposit!` — the closing verb lives with the
producer, in [`Generator`](@ref GBGCloudPhysics.Generator.deposit!); the cache never computes.

```@docs
GBGCloudPhysics.Cache.EnsembleCache
GBGCloudPhysics.Cache.ParcelCache
GBGCloudPhysics.Cache.state_modified!
```

## The checked reads

```@docs
GBGCloudPhysics.Cache.growth_rates
GBGCloudPhysics.Cache.growth_rates(::GBGCloudPhysics.Cache.EnsembleCache)
GBGCloudPhysics.Cache.fluctuation_drift
GBGCloudPhysics.Cache.conditional_rates
GBGCloudPhysics.Cache.tracer_variance
GBGCloudPhysics.Cache.growth_jacobian
GBGCloudPhysics.Cache.growth_jacobian(::GBGCloudPhysics.Cache.ParcelCache)
```
