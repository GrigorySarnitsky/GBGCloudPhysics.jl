# GBGCloudPhysics.jl

Julia package for simulating mixed-phase cloud microphysics — coexisting water droplets and ice
particles — developed in Gothenburg.

**Everything in the package is SI**: pressures in pascals, temperatures in kelvin, radii in metres,
number concentrations in m⁻³, velocities in m/s, times in seconds, mixing ratios in kg/kg; the
supersaturations and the scaling factors are dimensionless fractions, so `s_w = 0` is saturation
and `σ_s_w = 0.02` is 2 %. Likewise `p_0 = 700e2` is 700 hPa, `T_0 = 258.15` is −15 °C,
`n = 20e6` is 20 cm⁻³ and `r = 5e-6` is a droplet of 5 μm radius.

## Installation

This is an unregistered package, so it is not listed in the `General` Julia registry. To install it, run:

```julia
]add https://github.com/GrigorySarnitsky/GBGStreamingStatistics.jl
]add https://github.com/GrigorySarnitsky/GBGPeriodicFields.jl
]add https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl
```

(the two sibling packages first — the streaming statistics behind the stochastic models, the
periodic fields behind the direct numerical simulation. All three are unregistered, and an
unregistered dependency must be added before the package that needs it; Julia ≥ 1.12)

or

```julia
using Pkg

Pkg.add(url="https://github.com/GrigorySarnitsky/GBGStreamingStatistics.jl")
Pkg.add(url="https://github.com/GrigorySarnitsky/GBGPeriodicFields.jl")
Pkg.add(url="https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl")
```

Then you can use it as usual:

```julia
using GBGCloudPhysics
```

Have fun!

## Running a simulation

A `CloudSystem` is one physical scenario: the water phases present — vapor, liquid droplets and ice
particles, the air stating the spread and the timescales of its turbulent supersaturation
fluctuations — the condensation and deposition processes that move water between them, and the
reference pressure, temperature and supersaturation at which the thermodynamic coefficients are
evaluated. The same scenario can then be simulated at any level of description: as a well-mixed
parcel, in which every particle sees the same air and the turbulence goes unused, with the
turbulent supersaturation fluctuations followed along particle paths, or with the turbulence
itself resolved in a periodic box. In the one below the air
starts saturated over water, so the ice grows at the droplets' expense, and
`simulate(ParcelModel(), system)` runs it to glaciation — the instant the mean droplet radius
reaches zero, which the run locates and stops on.

```julia
using GBGCloudPhysics

# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water, in turbulent air
reference    = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
fluctuations = SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0)

system = CloudSystem(
  reference_thermodynamic_state = reference,      # the base state
  air      = GasPhase(s_w = 0.0,                  # initial value; no updraft
                      turbulence = fluctuations), # 2 % fluctuations, 60 s
  droplets = CondensedPhase(n = 20e6,  r = 5e-6), # 20 cm⁻³ of 5 μm
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6)) # 0.1 cm⁻³ of 1 μm

parcel_record = simulate(ParcelModel(), system)
parcel_record.t[end]                                     # the glaciation time [s]
parcel_record.r_i[end]                                   # the ice radius there [m]
```

The same `system` also drives a stochastic model, which follows an ensemble of droplets and ice
particles through the supersaturation fluctuations the scenario states. There the numbers `N_w` and
`N_i` of droplets and ice particles to sample, the time budget `t_stop`, the step `dt` and the
interval `dt_save` between recorded instants are given explicitly, and the cadence has to divide
the run exactly: `dt_save` must be a whole multiple of `dt`, and `t_stop` a whole multiple of
`dt_save`. Either model returns a record — a `ParcelRecord` above, a `StochasticModelRecord` here —
which holds the run's time series and is callable at any time within the run.

```julia
model = StationaryLangevin()
langevin_record = simulate(model, system; N_w = 1000, N_i = 1000,
                           t_stop = 100.0, dt = 0.05, dt_save = 10.0)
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
sim = Simulation(model, system; N_w = 1000, N_i = 1000, dt = 0.05)
growing = Float64[]                               # one fraction per iteration

run!(sim; t_stop = 100.0) do sim                  # the block is that function
  rates = growth_rates(sim.cache).droplets        # d r²/dt of every droplet
  push!(growing, count(>(0), rates) / length(rates))
  return true                                     # its value: false would stop
end

growing[1], growing[end]                          # at the start, and at 100 s
run!(GlaciationCriterion(), sim)                  # resume it, to glaciation
```

The mean supersaturation falls below zero as the ice grows at the droplets' expense, yet about half
the droplets are growing at first and one in eight still is at 100 s: turbulent fluctuations keep
them in locally supersaturated air. The parcel model, in which every droplet sees the same air, has
no such fraction — it is what the stochastic model adds. Passing `GlaciationCriterion()` in place of
a `do` block is that same first argument, ready made; `?run!` covers the rest.

A direct numerical simulation resolves the turbulence itself. The cloud is then a periodic box, and
its turbulence is stated as what the simulation sustains — the turbulent kinetic energy `k`, held
by a forcing at the largest scales of the box — while the spread and the timescales of the
supersaturation fluctuations, which the stochastic models assume, are outcomes: measured along
empty tracers with `SupersaturationFluctuations(dns_record)`, and ready to feed a stochastic model
of the same cloud. The grid is the run's: a `Domain` discretizes the scenario's box, and the
particle numbers default to the physical ones, the concentrations times the box's volume. The run
below is the reference case of the first paper, and on a laptop it is a long one — a 16³ grid on a
2 cm box runs in seconds.

```julia
box  = PeriodicBox(0.512)                         # a 51.2 cm cube of turbulent air
flow = ForcedTurbulence(kinetic_energy = 6.3e-3)  # k [m²/s²]; σ_s_w, τ_s_w are outcomes

resolved = CloudSystem(
  reference_thermodynamic_state = reference,      # the base state
  air      = GasPhase(s_w = 0.0, turbulence = flow),
  droplets = CondensedPhase(n = 20e6,  r = 5e-6), # 20 cm⁻³ of 5 μm
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6), # 0.1 cm⁻³ of 1 μm
  box      = box)

domain = Domain(box; grid_points_per_axis = 192)  # 2.7 mm cells
dns_record = simulate(DNS(), resolved; domain, N_tracers = 1000,
                      t_stop = 100.0, dt_save = 1.0)
dns_record.mean_s_w[end]                          # the mean supersaturation at 100 s
SupersaturationFluctuations(dns_record)           # σ_s_w, τ_s_w along the tracers
```

## Documentation

Documentation with the full API reference is available from [https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/](https://GrigorySarnitsky.github.io/GBGCloudPhysics.jl/).
