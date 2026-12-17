# Cache

```@docs
GBGCloudPhysics.Cache
```

## The caches

A cache holds the observables computed at the current state. It is allocated when the simulation is
built, and its entries are filled by [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) at the
end of every step; a cache never computes anything itself.

```@docs
GBGCloudPhysics.Cache.LangevinCache
GBGCloudPhysics.Cache.ParcelCache
```

## Reading the stored values

```@docs
GBGCloudPhysics.Cache.mean_s_w(::GBGCloudPhysics.Cache.LangevinCache)
GBGCloudPhysics.Cache.mean_s_i(::GBGCloudPhysics.Cache.LangevinCache)
GBGCloudPhysics.Cache.mean_cubed_radius(::GBGCloudPhysics.Cache.LangevinCache, ::Symbol)
GBGCloudPhysics.Cache.mean_s_w(::GBGCloudPhysics.Cache.ParcelCache)
GBGCloudPhysics.Cache.mean_s_i(::GBGCloudPhysics.Cache.ParcelCache)
GBGCloudPhysics.Cache.growth_rates
GBGCloudPhysics.Cache.growth_rates(::GBGCloudPhysics.Cache.LangevinCache)
GBGCloudPhysics.Cache.fluctuation_drift
GBGCloudPhysics.Cache.conditional_rates
GBGCloudPhysics.Cache.tracer_variance
GBGCloudPhysics.Cache.growth_jacobian
GBGCloudPhysics.Cache.growth_jacobian(::GBGCloudPhysics.Cache.ParcelCache)
```

## The direct numerical simulation's cache

```@docs
GBGCloudPhysics.Cache.ObservablesCache
GBGCloudPhysics.Cache.velocity_physical
GBGCloudPhysics.Cache.vorticity_physical
GBGCloudPhysics.Cache.water_supersaturation_fluctuation_physical
GBGCloudPhysics.Cache.velocity_at_droplets_trail
GBGCloudPhysics.Cache.velocity_at_ice_trail
GBGCloudPhysics.Cache.velocity_at_tracers_trail
GBGCloudPhysics.Cache.water_supersaturation_at_droplets_trail
GBGCloudPhysics.Cache.water_supersaturation_at_ice_trail
```
