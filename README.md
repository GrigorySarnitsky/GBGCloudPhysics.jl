# GBGCloudPhysics.jl

Julia package for simulating cloud microphysics developed in Gothenburg.

## Installation

This is an unregistered package, meaning that it is not listed in the `General` Julia registry and to install it you run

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

Have fun!

## Documentation

Documentation is built with [Documenter.jl](https://github.com/JuliaDocs/Documenter.jl)
and published automatically to the `gh-pages` branch via GitHub Actions. To build
the docs locally, run

```julia
julia --project=docs docs/make.jl
```
