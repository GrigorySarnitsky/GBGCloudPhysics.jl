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
and published automatically to the `gh-pages` branch via GitHub Actions. When
pages are published successfully, the site is served from GitHub Pages at
`https://grigorysarnitsky.github.io/GBGCloudPhysics.jl/`.

To build the docs locally, run

```julia
julia --project=docs docs/make.jl
```

To publish the site from GitHub Actions, ensure the workflow can push to the
`gh-pages` branch (for Documenter, the `DOCUMENTER_KEY` deploy key is usually
required) and that GitHub Pages in the repository settings is configured to
serve from that branch (the "Deploy from a branch" option with source
`gh-pages`). If the live site is missing, confirm that a recent workflow run
completed successfully and that the `gh-pages` branch contains the generated
`index.html` and assets.
