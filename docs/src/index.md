# GBGCloudPhysics.jl

Welcome to the documentation for **GBGCloudPhysics.jl**, a package for
simulating cloud microphysics developed in Gothenburg.

## Getting started

Install the package directly from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl")
```

Then load the package and its Thermodynamics submodule:

```julia
using GBGCloudPhysics
using GBGCloudPhysics.Thermodynamics
```

## Documentation structure

```@contents
Pages = ["index.md", "api.md"]
Depth = 2
```

- The **Home** page (this page) gives a brief overview and setup
  instructions.
- The **API** page gathers docstrings from the package automatically.

## Contributing

Feel free to open issues or pull requests. Automatic documentation builds
are configured to publish to the `gh-pages` branch via GitHub Actions.
