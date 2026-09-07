# GBGCloudPhysics.jl

Julia package for simulating cloud microphysics developed in Gothenburg.


## Installation

This is an unregistered package, so it is not listed in the `General` Julia registry. To install it, run:

```julia
]add https://github.com/GrigorySarnitsky/GBGStreamingStatistics.jl
]add https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl
```

(the sibling statistics package first — both are unregistered — and Julia ≥ 1.12)

or

```julia
using Pkg

Pkg.add(url="https://github.com/GrigorySarnitsky/GBGStreamingStatistics.jl")
Pkg.add(url="https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl")
```

Then you can use it as usual:

```julia
using GBGCloudPhysics
```

Have fun!

## Running a simulation

One `CloudSystem` — the physical scenario — is realized at any level of description:

```julia
using GBGCloudPhysics

system = CloudSystem(
  reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air             = GasPhase(s_w = 0.0),                     # saturated over water, no updraft
  droplets        = CondensedPhase(n = 20e6,  r = 5e-6),     # 20 cm⁻³ droplets of 5 μm
  ice             = CondensedPhase(n = 0.1e6, r = 1e-6))     # 0.1 cm⁻³ ice of 1 μm

parcel = simulate(ParcelModel(), system)                     # runs to glaciation
parcel.t[end]                                                # the glaciation time [s]

ensemble = simulate(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0),
                    system; t_stop = 100.0, dt = 0.05, dt_save = 10.0)
```

For control over the run, assemble a `Simulation` and drive it yourself — the callback observes the
run after every iteration (reading the state through `sim.state` and the deposited observables
through `sim.cache`) and decides whether it continues:

```julia
using GBGCloudPhysics.Observables: mean_s_w

sim = Simulation(StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0), system; dt = 0.05)
supersaturation = Float64[]
run!(sim; t_stop = 100.0) do s
  push!(supersaturation, mean_s_w(s.cache))
  current_time(s) < 100.0
end

run!(GlaciationCriterion(), Simulation(ParcelModel(), system))   # the parcel, to glaciation
```

## Documentation

Documentation with the full API reference is available from [https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/](https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/).