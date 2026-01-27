# GBGCloudPhysics.jl

Welcome to `GBGCloudPhysics.jl`, a package for simulating cloud microphysics developed in Gothenburg.

## Installation

This is an unregistered package, so it is not listed in the `General Julia` registry. To install it, run:

```julia
]add https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl
```

or

```julia
using Pkg

Pkg.add(url="https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl")
```

Then you can use it as usual:

```julia
using GBGCloudPhysics
```

## Documentation structure

### General documentation

```@contents
Pages = ["index.md", "development.md"]
```


### API reference

```@contents
Pages = ["api.md", "api/GBGCloudPhysics.md", "api/Thermodynamics.md", "api/ParcelModel.md", "api/StatisticalModel.md"]
```