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

- the parcel model, `ParcelModel`, leaves the turbulence out: the air is well mixed, and
  every particle sees the same supersaturation;
- the stochastic models, `StationaryLangevin` and `NonstationaryLangevin`, give each
  particle a supersaturation of its own, whose turbulent fluctuations follow a stochastic
  differential equation; their variance is constant in the first model and evolves in the second;
- the direct numerical simulation, `DNS`, resolves the turbulent velocity and
  supersaturation fields on a grid in a periodic box and carries the particles through them.

The same conditions, droplets and ice can be given to every model, so the models can be compared
with one another. The air can differ: `NonstationaryLangevin` also needs the initial variance of its
supersaturation fluctuations, `var_s_w`, and the number of air samples, `number_of_tracers`. The
examples below run one mixed-phase case with the parcel model, `StationaryLangevin` and `DNS`.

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

A stochastic model needs the statistics of the supersaturation fluctuations: here their variance
`var_s_w` and their Lagrangian autocorrelation time `τ_s_w`, in seconds. It also needs the time step
`dt`. The conditions and the initial state are those of the parcel model above.

```julia
model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
sim = Simulation(model; conditions, initial_state...)

growing = Float64[]                               # the fraction of droplets that grow
run!(sim) do sim
  rates = growth_rates(sim.cache).droplets        # d r²/dt of every droplet [m²/s]
  push!(growing, count(>(0), rates) / length(rates))
  return current_time(sim) < 100.0                # stop at 100 s
end

growing[1], growing[end]                          # at the start and at 100 s
sim.state.droplets.r                              # the radius of every droplet at 100 s [m]
```

The function given to `run!` also decides what is kept from the run. It reads the variables the
model advances from `sim.state`, and the quantities computed from them, such as the growth rates,
from `sim.cache`. To store something less often than at every step, use
`every_steps` or `every_time`.

About half of the droplets grow at the start, and one in eight still grows at 100 s, although the
mean supersaturation is negative by then: turbulent fluctuations keep those droplets in
supersaturated air. The parcel model cannot show this, because all its droplets see the same air.

Calling `run!` again continues the simulation, here to glaciation:

```julia
glaciated = GlaciationCriterion(ice_fraction = 0.9)
run!(sim) do sim
  return !glaciated(sim)
end
```

The criterion is now met when ice makes up 90 % of the condensed water. The time at which the very
last droplet evaporates depends on how many droplets are sampled; the ice fraction converges as that
number grows.

### A direct numerical simulation

A direct numerical simulation needs the grid, the side length of the box and the forcing that
sustains the turbulence, here at the turbulent kinetic energy `k`. The variance and the
autocorrelation time of the supersaturation fluctuations, which a stochastic model has to be given,
are results of the simulation. The example runs on an NVIDIA graphics card in single precision,
with the package [`CUDA`](https://cuda.juliagpu.org/stable/):

```julia
using CUDA

model = DNS(grid_points_per_axis = 192, side_length = 0.512,      # 2.7 mm grid spacing
            element_type = Float32, array_family = CuArray,
            velocity_forcing = VarianceController(), k = 6.3e-3,  # k [m²/s²]
            supersaturation_forcing = NoForcing())

all_particles = (
  droplets = CondensedPhase(n = 20e6,  r = 5e-6),
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6))
sim = Simulation(model; conditions, initial_state..., all_particles...)

every_second = every_time(1.0)
variance = Float64[]                # the variance of the supersaturation fluctuations
run!(sim) do sim
  if every_second(sim)
    push!(variance, scalar_variance(sim.state.fluct_s_w_spectral))
  end
  return current_time(sim) < 100.0
end

sim.state.mean_s_w                  # the mean supersaturation at 100 s
```

Here `all_particles` replaces the droplets and the ice of `initial_state`. Without
`number_of_particles`, the simulation follows every particle in the box, the number concentration
times the volume: 2.7 million droplets and 13 thousand ice particles. With it, the given number of
particles represents the whole population.

The same simulation runs on an AMD graphics card with `array_family = ROCArray` from
[`AMDGPU`](https://amdgpu.juliagpu.org/stable/), and on the CPU without `array_family`. On a CPU, start with a grid of 16³ points in a box of
2 cm, which runs in seconds.

## Documentation

Documentation with the full API reference is available from [https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/](https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/).
