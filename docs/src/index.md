# GBGCloudPhysics.jl

Welcome to `GBGCloudPhysics.jl`, a package for simulating mixed-phase cloud microphysics —
coexisting water droplets and ice particles — developed in Gothenburg.

**Everything in the package is SI**: pressures in pascals, temperatures in kelvin, radii in metres,
number concentrations in m⁻³, velocities in m/s, times in seconds, mixing ratios in kg/kg; the
supersaturations and the scaling factors are dimensionless fractions, so `s_w = 0` is saturation,
`s_w = 0.01` is 1 % and `var_s_w = 0.02^2` a spread of 2 %. Likewise `p_0 = 700e2` is 700 hPa, `T_0 = 258.15` is −15 °C,
`n = 20e6` is 20 cm⁻³ and `r = 5e-6` is a droplet of 5 μm radius.

The package grew from our code used in

* Sarnitsky G, Sardina G, Svensson G, Pumir A, Hoffmann F, Mehlig B. [Does small-scale turbulence matter for ice growth in mixed-phase clouds?](https://doi.org/10.1103/PhysRevFluids.10.053803) Physical Review Fluids. 2025 May;10(5):053803.
* Wang A, Chen S, Krueger S, Dziekan P, Enokido K, Hoffmann F, Makulska A, Mehlig B, Sardina G, Sarnitsky G, Schmalfuß S. [A model intercomparison study of mixed-phase clouds in a laboratory chamber.](https://arxiv.org/abs/2512.09915) arXiv preprint arXiv:2512.09915. 2025 Dec 10.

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

## Main components

Listed in order of dependence — each module uses the ones before it. The example above ran the other
way round, from the conditions and the descriptions to the model and the run, so the names it used
appear here in reverse: `GasPhase` and `CondensedPhase` in `State`, `Conditions` and the models in
`Generator`, `simulate` and `run!` at the end.

- [`Thermodynamics`](api/Thermodynamics.md): the moist-air thermodynamics the models are written in —
  the physical constants, the saturation vapor pressures and latent heats over liquid water and over
  ice, the transport coefficients of air, the coefficients ``A_1`` to ``A_4`` of the supersaturation
  and growth equations, and `thermodynamic_parameters`, which evaluates the whole set at a reference
  state.
- [`Processes`](api/Processes.md): the rate laws by which water moves between the phases — today
  `DiffusionalGrowth`, with an optional curvature-and-solute term (`KöhlerKelvin`) and an optional
  accommodation factor (`AccommodationCorrection`), and the per-particle `growth_rate`; collection kernels are
  to follow once collisions are described.
- [`SimulationDomain`](api/SimulationDomain.md): the periodic `FixedDomain` a direct numerical
  simulation lives on, built on a `PeriodicBox` — the grid, the transforms, the dealiasing
  strategies (`TwoThirds`, `HouLi`, `PhaseShift`) and the field allocators.
- [`Observables`](api/Observables.md): the quantities computed from a state rather than integrated —
  `mean_s_w` and `mean_water_supersaturation`, the parcel-mean supersaturation over water,
  reconstructed from a conserved combination (`supersaturation_invariant`) of supersaturation and
  condensed water, and `mean_ice_supersaturation`, the one over ice; `mean_cubed_radius`; and the
  water the cloud holds in each phase: `liquid_water_mixing_ratio`, `ice_water_mixing_ratio`, the
  `water_content` per volume of air and the `ice_fraction` they give; and, on the resolved fields, the kinetic energy, the dissipation, the
  scalar variance, the energy spectrum and the scales of the turbulence.
- [`State`](api/State.md): the descriptions a run starts from — the air (`GasPhase`), a droplet or
  ice population (`CondensedPhase`) given by one radius or the radii one per particle, and the
  empty `Tracers` of a direct numerical simulation — and the variables a model integrates, with
  the number concentrations of the phases — the parcel's two mean radii (`ParcelState`), or a sampled ensemble
  (`LangevinState`) of `PhaseSample`s, each particle's radius and the supersaturation
  fluctuation it sees, the air's sample of particles carrying no condensed phase having no radius; or, for the direct numerical simulation, the `DNSState` — the velocity and
  supersaturation fields with their random seeding, and the droplets, ice particles and empty
  tracers carried through them, one `PhaseParticles` each, with the `ParticleTrail` of a quantity
  sampled along their paths.
- [`Cache`](api/Cache.md): `ParcelCache`, `LangevinCache` and the direct numerical
  simulation's `ObservablesCache` — the observables computed at the latest iteration, kept for the
  next one and for your callback to read: the mean supersaturations, the growth rates and, on the
  nonstationary model, the closure estimate and the variance of the fluctuations, or the fields in
  physical representation and the velocity along the particle paths. `growth_rates`,
  `conditional_rates`, `tracer_variance`, `velocity_physical` and `velocity_at_tracers_trail` read them.
- [`Forcing`](api/Forcing.md): the forcing strategies that hold a resolved flow's kinetic energy or
  a field's variance — `VarianceController`, `ConstantPower`, `Linear`, `VarianceRescaling`,
  `StochasticOU` and `NoForcing`.
- [`Generator`](api/Generator.md): the `Conditions` — the reference state, the thermodynamic
  coefficients evaluated there, the growth laws and their multipliers; the models, each a level of
  description with how it is computed — `ParcelModel`, the well-mixed parcel, one droplet radius
  and one ice radius growing in the parcel-mean supersaturations; `StationaryLangevin` and
  `NonstationaryLangevin`, which add turbulent supersaturation fluctuations by following an
  ensemble of Lagrangian particles, the variance of those fluctuations held fixed or evolving
  with the phase change, the latter closed by `ConditionalRatesKDE` or `ConditionalRatesLinear`;
  and `DNS`, the direct numerical simulation (large-eddy simulation is to come); and the
  right-hand side of a model's equations — a `ParcelGenerator` or a `LangevinGenerator`, holding
  the conditions, the model and the conserved supersaturation invariant, or the `DNSGenerator`,
  which joins the pseudospectral
  right-hand side of the resolved flow (`ResolvedGenerator`, `FlowConditions`) to the coupling: every
  droplet and ice particle grows on the supersaturation interpolated to its position and returns
  its condensation to the field.
- [`Propagator`](api/Propagator.md): the interchangeable time-stepping schemes and their step-size
  control (`FixedStep`, `StepController`, `CFLStep`) — `IFHeun` and `IFEuler` for the Langevin models, exact in the
  fluctuations' linear relaxation; `RosenbrockW34` for the parcel, linearly implicit, under the
  embedded-error `StepController`; `land_on_crossing`, which locates complete evaporation; and, for
  the direct numerical simulation, the integrating-factor schemes of the fields (`IFLowStorageRK3`,
  …), on whose stages the radii ride, and the Adams schemes of the particle paths (`TrajectoryHeun`,
  `AB`, `ABM`).
- [`SimulationRun`](api/SimulationRun.md): running a model — `Simulation`, which assembles a run
  from a model, the conditions and the descriptions, or continues one from a state; `advance!` and
  `run!`, the time loop and its callback;
  `GlaciationCriterion`, the test of glaciation; `current_time` and `current_step`; the records
  `ParcelRecord`, `LangevinRecord` and `DNSRecord`, a run's time series — the radii, the mean
  supersaturations, the water contents and the ice fraction — and its interpolant; `simulate`,
  the shorthand for all of it; `predicted_stationary_state`, the stationary state a forcing of
  the direct numerical simulation holds; and `SupersaturationFluctuations`, the statistics of the
  fluctuations measured along its tracers.

## Documentation structure

### General documentation

```@contents
Pages = ["index.md", "architecture.md"]
```

### API reference

```@contents
Pages = [
  "api.md",
  "api/GBGCloudPhysics.md",
  "api/Thermodynamics.md",
  "api/Processes.md",
  "api/SimulationDomain.md",
  "api/Observables.md",
  "api/State.md",
  "api/Cache.md",
  "api/Forcing.md",
  "api/Generator.md",
  "api/Propagator.md",
  "api/SimulationRun.md"]
```
