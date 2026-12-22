# GBGCloudPhysics.jl

Julia package for simulating mixed-phase cloud microphysics — coexisting water droplets and ice
particles.

Everything in the package is SI: pressures in pascals, temperatures in kelvin, radii in metres and so on.

The `GBG` part in the name comes from the city of Göteborg (Gothenburg, Sweden), where the primary
development took place.

## Installation

The package is not yet released. Its two dependencies are — GBGStreamingStatistics, the streaming
statistics behind the stochastic models, and GBGPeriodicFields, the periodic fields behind the
direct numerical simulation — in the GBG registry, so add that registry beside `General` (on a
fresh Julia, adding only the GBG registry leaves `General` out) and then the package from its
repository (Julia ≥ 1.12):

```julia
]registry add General
]registry add https://github.com/GrigorySarnitsky/GBGRegistry
]add https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl
```

or

```julia
using Pkg

Pkg.Registry.add("General")
Pkg.Registry.add(url = "https://github.com/GrigorySarnitsky/GBGRegistry")
Pkg.add(url = "https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl")
```

Then you can use it as usual:

```julia
using GBGCloudPhysics
```

Have fun!

## Running a simulation

A cloud simulation is set up from three parts: the conditions, the initial state and the model.

The first part is the conditions, `Conditions`: the reference pressure, temperature and
supersaturation at which the thermodynamic coefficients are evaluated, and the laws of droplet and
ice growth.

The second part is the initial state: the air, `GasPhase`, with its mean supersaturation and
updraft velocity, and the droplets and the ice particles, each population a
`CondensedPhase` with its number concentration and radii.

The third part is the model, which decides how the turbulence around the particles is represented:

- the parcel model, `ParcelModel`, has no explicit model of the turbulence: the air is
  assumed well mixed, so every particle sees the same supersaturation (the limit of zero
  Damköhler numbers: the turbulence mixes the air much faster than the particles change its
  supersaturation);
- the stochastic models, `StationaryLangevin` and `NonstationaryLangevin`, give each
  particle a supersaturation of its own, whose turbulent fluctuations follow a stochastic
  differential equation; their variance is constant in the first model and evolves in the second;
- the direct numerical simulation, `DNS`, resolves the turbulent velocity and
  supersaturation fields on a grid in a periodic box and carries the particles through them.

The same conditions, droplets and ice can be given to every model, so the models can be compared
with one another. The air can differ: `NonstationaryLangevin` also needs the initial variance of its
supersaturation fluctuations, `var_s_w`, and the number of air samples, `number_of_tracers`.

### The parcel model

The simulation starts at 700 hPa and −15 °C with air saturated over water. Such air is
supersaturated over ice, so the ice particles grow, the supersaturation over water falls below
zero, and the droplets evaporate. The simulation ends at glaciation, when no liquid water is left.

```julia
using GBGCloudPhysics

conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# air saturated over water, without updraft; droplets: 20 cm⁻³ of 5 μm; ice: 100 L⁻¹ of 1 μm
initial_state = (
  air      = GasPhase(s_w = 0.0),
  droplets = CondensedPhase(n = 20e6,  r = 5e-6, number_of_particles = 1000),
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6, number_of_particles = 1000))

sim = Simulation(ParcelModel(); conditions, initial_state...)
glaciated = GlaciationCriterion(ice_fraction = 1)
run!(sim) do sim
  return !glaciated(sim)                          # continue until glaciation
end

current_time(sim)                                 # the glaciation time [s]
sim.state.r_i                                     # the ice radius at glaciation [m]
```

`Simulation` assembles the simulation from the three parts; `initial_state...` passes
the entries of the named tuple as the keywords
`air`, `droplets` and `ice`. The simulation is then advanced in time by `run!`.
It calls the function written after `do`
once at the start and again after every step, and stops when that function returns `false`.

The parcel model follows one mean droplet radius and one mean ice radius, so it does not use
`number_of_particles`. The stochastic models do: it is the number of droplets, or of ice particles,
that they sample.

### A stochastic model

To be added.

### A direct numerical simulation

To be added.

## Documentation

Documentation with the full API reference is available from [https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/](https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/).
