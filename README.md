# GBGCloudPhysics.jl

Julia package for simulating mixed-phase cloud microphysics — coexisting water droplets and ice
particles — developed in Gothenburg.

**Everything in the package is SI**: pressures in pascals, temperatures in kelvin, radii in metres,
number concentrations in m⁻³, velocities in m/s, times in seconds, mixing ratios in kg/kg; the
supersaturations and the scaling factors are dimensionless fractions, so `s_w = 0` is saturation,
`s_w = 0.01` is 1 % and `var_s_w = 0.02^2` a spread of 2 %. Likewise `p_0 = 700e2` is 700 hPa, `T_0 = 258.15` is −15 °C,
`n = 20e6` is 20 cm⁻³ and `r = 5e-6` is a droplet of 5 μm radius.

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

A cloud is set up in two parts, and run by a third. The `Conditions` are the reference pressure,
temperature and supersaturation at which the thermodynamic coefficients are evaluated, with the
growth laws of the droplets and the ice. The descriptions are the cloud at the start: the air
(`GasPhase`) with its mean supersaturation and updraft velocity, and the droplet and ice populations
(`CondensedPhase`) with their number concentrations and radii. The model is the level of
description and how it is computed: a well-mixed parcel, in which every particle sees the same
air; turbulent supersaturation fluctuations followed along particle paths; or the turbulence itself
resolved in a periodic box. The same conditions and descriptions run under every model.

In the cloud below the air starts saturated over water, so the ice grows at the droplets' expense,
and the parcel model runs it to glaciation — the instant the mean droplet radius reaches zero,
which the run locates and stops on. The parcel follows one mean droplet and one mean ice particle,
so it reads no `number_of_particles`; the models that follow particles take that many of each.

```julia
using GBGCloudPhysics

# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water
conditions = Conditions(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

cloud = (air      = GasPhase(s_w = 0.0),                  # initial value; no updraft
         droplets = CondensedPhase(n = 20e6,  r = 5e-6,   # 20 cm⁻³ of 5 μm
                                   number_of_particles = 1000),
         ice      = CondensedPhase(n = 0.1e6, r = 1e-6,   # 0.1 cm⁻³ of 1 μm
                                   number_of_particles = 1000))

parcel = Simulation(ParcelModel(); conditions, cloud...)
glaciated = GlaciationCriterion(ice_fraction = 1)
run!(parcel) do sim; !glaciated(sim) end          # to glaciation
current_time(parcel)                              # the glaciation time [s]
parcel.state.r_i                                  # the ice radius there [m]
```

`Simulation` builds the run and `run!` drives it: it hands the run to the function written after
`do` once at the start and again after every step, and stops when that function returns `false` —
here when `glaciated`, the test of glaciation, holds. The run's state is `parcel.state`, and the
clock `current_time(parcel)`.

The same `conditions` and `cloud` also drive a stochastic model, which follows the sampled droplets
and ice particles through turbulent supersaturation fluctuations. The model states what it assumes
of them — their variance `var_s_w` and Lagrangian autocorrelation time `τ_s_w` — and the step `dt`
it is integrated with. What a run produces is what its function keeps: it reads the state
(`sim.state`) and the observables computed there (`sim.cache`) at the instants it chooses, and
decides when the run ends. A `do` block is that function written inline: the name after `do` is
its argument, and the `return` — here on its last line — hands back the value the run reads, `true`
to continue or `false` to stop. The run below keeps, at every step, the fraction of the droplets
that are growing, and ends at 100 s.

```julia
model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
sim = Simulation(model; conditions, cloud...)
growing = Float64[]                               # one fraction per step

run!(sim) do sim                                  # the block is that function
  rates = growth_rates(sim.cache).droplets        # d r²/dt of every droplet
  push!(growing, count(>(0), rates) / length(rates))
  return current_time(sim) < 100.0                # its value: false stops the run
end

growing[1], growing[end]                          # at the start, and at 100 s
sim.state.droplets.r                              # every droplet's radius there [m]
glaciated = GlaciationCriterion(ice_fraction = 0.99)
run!(sim) do sim; !glaciated(sim) end             # resume it, to glaciation
```

The mean supersaturation falls below zero as the ice grows at the droplets' expense, yet about half
the droplets are growing at first and one in eight still is at 100 s: turbulent fluctuations keep
them in locally supersaturated air. The parcel model, in which every droplet sees the same air, has
no such fraction — it is what the stochastic model adds. A run stopped on its clock stops at the
first instant at or past the time it is given, at most one step beyond it; `every_steps` and
`every_time` give the function a cadence for what it keeps; `?run!` covers the rest.

A direct numerical simulation resolves the turbulence itself, on a grid in a periodic box. The
model `DNS` takes the grid and the box, the forcing that sustains the flow and the level it holds —
here the turbulent kinetic energy `k` — while the spread and the timescale of the supersaturation
fluctuations, which the stochastic models assume, are outcomes: the function reads the variance of
the supersaturation field off the state, and the supersaturation each droplet and ice particle
sees off the cache. A population given a `number_of_particles` is
represented by that many particles; given none, by every particle in the box, the concentration
times the volume, as below. The run is long on a laptop — a 16³ grid on a 2 cm box runs in seconds.

```julia
dns = DNS(grid_points_per_axis = 192, side_length = 0.512,   # 2.7 mm cells
          velocity_forcing = VarianceController(), k = 6.3e-3,  # k [m²/s²]
          supersaturation_forcing = NoForcing())

every = (droplets = CondensedPhase(n = 20e6,  r = 5e-6),   # every particle
         ice      = CondensedPhase(n = 0.1e6, r = 1e-6))   # in the box
sim = Simulation(dns; conditions, cloud..., every...)
each_second, variance = every_time(1.0), Float64[]

run!(sim) do sim
  each_second(sim) && push!(variance, scalar_variance(sim.state.scalar_spectral))
  return current_time(sim) < 100.0
end
sim.state.mean_s_w                                # the mean supersaturation at 100 s
variance[end]                                     # the fluctuations' variance
```

## Documentation

Documentation with the full API reference is available from [https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/](https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/).
