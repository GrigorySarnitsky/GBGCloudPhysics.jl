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

parcel_record = simulate(ParcelModel(); conditions, cloud...)
parcel_record.t[end]                              # the glaciation time [s]
parcel_record.r_i[end]                            # the ice radius there [m]
```

The same `conditions` and `cloud` also drive a stochastic model, which follows the sampled droplets
and ice particles through turbulent supersaturation fluctuations. The model states what it assumes
of them — their variance `var_s_w` and Lagrangian autocorrelation time `τ_s_w` — and the step `dt`
it is integrated with; `simulate` takes the time budget `t_stop` and the interval `dt_save` between
recorded instants, and the cadence has to divide the run exactly: `dt_save` must be a whole
multiple of `dt`, and `t_stop` a whole multiple of `dt_save`. Either model returns a record — a
`ParcelRecord` above, a `LangevinRecord` here — which holds the run's time series and is callable
at any time within the run.

```julia
model = StationaryLangevin(var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
langevin_record = simulate(model; conditions, cloud...,
                           t_stop = 100.0, dt_save = 10.0)
langevin_record(45.0).mean_s_w  # the mean supersaturation there
langevin_record.r_w[:, end]     # every droplet's radius [m]
```

`simulate` stores the radius and the supersaturation fluctuation of every sampled particle at a
chosen cadence and hands them back. Driving the run yourself decides what is computed and kept
instead: a statistic of the population at every iteration — a moment, a fraction, a quantile — rather
than every particle's radius to reduce afterwards; or a quantity the cache holds and no record
keeps, such as the growth rate of each particle. Build a `Simulation` and give `run!` a function as
its first argument: it is called at the initial instant and after every iteration, so `n`
iterations make `n + 1` calls, and it reads the state (`sim.state`) and the observables computed
there (`sim.cache`).

A `do` block is that function written inline: the name after `do` is its argument, and the `return`
— here on its last line — hands back the value the run reads, `true` to continue or `false` to
stop. The loop below keeps, at every iteration, the fraction of the droplets that are growing.

```julia
sim = Simulation(model; conditions, cloud...)
growing = Float64[]                               # one fraction per iteration

run!(sim; t_stop = 100.0) do sim                  # the block is that function
  rates = growth_rates(sim.cache).droplets        # d r²/dt of every droplet
  push!(growing, count(>(0), rates) / length(rates))
  return true                                     # its value: false would stop
end

growing[1], growing[end]                          # at the start, and at 100 s
glaciated = GlaciationCriterion(; ice_fraction = 0.99)
run!(sim) do sim; !glaciated(sim) end             # resume it, to glaciation
```

The mean supersaturation falls below zero as the ice grows at the droplets' expense, yet about half
the droplets are growing at first and one in eight still is at 100 s: turbulent fluctuations keep
them in locally supersaturated air. The parcel model, in which every droplet sees the same air, has
no such fraction — it is what the stochastic model adds. `GlaciationCriterion` is the test of
glaciation such a block reads: `true` once the ice holds the given fraction of the condensed water,
or no liquid is left; `?run!` covers the rest.

A direct numerical simulation resolves the turbulence itself, on a grid in a periodic box. The
model `DNS` takes the grid and the box, the forcing that sustains the flow and the level it holds —
here the turbulent kinetic energy `k` — while the spread and the timescale of the supersaturation
fluctuations, which the stochastic models assume, are outcomes: measured along empty tracers with
`SupersaturationFluctuations(dns_record)`, which returns the `var_s_w` and `τ_s_w` a
`StationaryLangevin` of the same cloud takes. A population given a `number_of_particles` is
represented by that many particles; given none, by every particle in the box, the concentration
times the volume, as below. The run is long on a laptop — a 16³ grid on a 2 cm box runs in seconds.

```julia
dns = DNS(grid_points_per_axis = 192, side_length = 0.512,   # 2.7 mm cells
          velocity_forcing = VarianceController(), k = 6.3e-3,  # k [m²/s²]
          supersaturation_forcing = NoForcing())

every = (droplets = CondensedPhase(n = 20e6,  r = 5e-6),   # every particle
         ice      = CondensedPhase(n = 0.1e6, r = 1e-6))   # in the box
dns_record = simulate(dns; conditions, cloud..., every...,
                      tracers = Tracers(number_of_particles = 1000),
                      t_stop = 100.0, dt_save = 1.0)
dns_record.mean_s_w[end]                          # the mean supersaturation at 100 s
SupersaturationFluctuations(dns_record)           # var_s_w, τ_s_w along the tracers
```

## Documentation

Documentation with the full API reference is available from [https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/](https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/).
