# GBGCloudPhysics.jl

Welcome to `GBGCloudPhysics.jl`, a package for simulating mixed-phase cloud microphysics —
coexisting water droplets and ice particles — developed in Gothenburg.

**Everything in the package is SI**: pressures in pascals, temperatures in kelvin, radii in metres,
number concentrations in m⁻³, velocities in m/s, times in seconds, mixing ratios in kg/kg; the
supersaturations and the scaling factors are dimensionless fractions, so `s_w = 0` is saturation
and `σ_s_w = 0.02` is 2 %. Likewise `p_0 = 700e2` is 700 hPa, `T_0 = 258.15` is −15 °C,
`n = 20e6` is 20 cm⁻³ and `r = 5e-6` is a droplet of 5 μm radius.

The package grew from our code used in

* Sarnitsky G, Sardina G, Svensson G, Pumir A, Hoffmann F, Mehlig B. [Does small-scale turbulence matter for ice growth in mixed-phase clouds?](https://doi.org/10.1103/PhysRevFluids.10.053803) Physical Review Fluids. 2025 May;10(5):053803.
* Wang A, Chen S, Krueger S, Dziekan P, Enokido K, Hoffmann F, Makulska A, Mehlig B, Sardina G, Sarnitsky G, Schmalfuß S. [A model intercomparison study of mixed-phase clouds in a laboratory chamber.](https://arxiv.org/abs/2512.09915) arXiv preprint arXiv:2512.09915. 2025 Dec 10.

## Installation

This is an unregistered package, so it is not listed in the `General Julia` registry. To install it, run:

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

## Running a simulation

A `CloudSystem` is one physical scenario: the water phases present — vapor, liquid droplets and ice
particles — the condensation and deposition processes that move water between them, and the
reference pressure, temperature and supersaturation at which the thermodynamic coefficients are
evaluated. The same scenario can then be simulated at any level of description: as a well-mixed
parcel, or with turbulent supersaturation fluctuations along particle paths. In the one below the
air starts saturated over water, so the ice grows at the droplets' expense, and
`simulate(ParcelModel(), system)` runs it to glaciation — the instant the mean droplet radius
reaches zero, which the run locates and stops on.

```julia
using GBGCloudPhysics

# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water
reference = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

system = CloudSystem(
  reference_thermodynamic_state = reference,      # the base state
  air      = GasPhase(s_w = 0.0),                 # initial value; no updraft
  droplets = CondensedPhase(n = 20e6,  r = 5e-6), # 20 cm⁻³ of 5 μm
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6)) # 0.1 cm⁻³ of 1 μm

parcel_record = simulate(ParcelModel(), system)
parcel_record.t[end]                                     # the glaciation time [s]
parcel_record.r_i[end]                                   # the ice radius there [m]
```

The same `system` also drives a statistical model, which follows an ensemble of droplets and ice
particles through turbulent supersaturation fluctuations. There the time budget `t_stop`, the step
`dt` and the interval `dt_save` between recorded instants are given explicitly, and the cadence has
to divide the run exactly: `dt_save` must be a whole multiple of `dt`, and `t_stop` a whole multiple
of `dt_save`. Either model returns a record — a `ParcelRecord` above, a `StochasticModelRecord`
here — which holds the run's time series and is callable at any time within the run.

```julia
model = StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0)
langevin_record = simulate(model, system; t_stop = 100.0, dt = 0.05, dt_save = 10.0)
langevin_record(45.0).mean_s_w  # the mean supersaturation there
langevin_record.r_w[:, end]     # every droplet's radius [m]
```

`simulate` stores the radius and the supersaturation fluctuation of every sampled particle at a
chosen cadence and hands them back. Driving the run yourself decides what is computed and kept
instead: a statistic of the population at every step — a moment, a fraction, a quantile — rather
than every particle's radius to reduce afterwards; or a quantity the cache holds and no record
keeps, such as the growth rate of each particle. Build a `Simulation` and give `run!` a function as
its first argument: it is called at the initial instant and after every step, so `n` steps make
`n + 1` calls, and it reads the state (`sim.state`) and the observables computed there (`sim.cache`).

A `do` block is that function written inline: the name after `do` is its argument, and the `return`
— here on its last line — hands back the value the run reads, `true` to continue or `false` to
stop. The loop below keeps, at every step, the fraction of the droplets that are growing.

```julia
sim = Simulation(model, system; dt = 0.05)
growing = Float64[]                               # one fraction per step

run!(sim; t_stop = 100.0) do sim                  # the block is that function
  push!(growing, count(>(0), growth_rates(sim.cache).droplets) / model.N_w)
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

## Main components

Listed in order of dependence — each module uses the ones before it. The example above ran the other
way round, from the scenario to the model to the run, so the names it used appear here in reverse:
`CloudSystem` a third of the way down, `simulate` and `run!` at the end.

- [`Thermodynamics`](api/Thermodynamics.md): the moist-air thermodynamics the models are written in —
  the physical constants, the saturation vapor pressures and latent heats over liquid water and over
  ice, the transport coefficients of air, and the coefficients ``A_1`` to ``A_4`` of the
  supersaturation and growth equations. Each is a plain function of pressure and temperature and
  carries no state; `thermodynamic_parameters` evaluates the whole set once at a reference state.
  These names are reached qualified, as `GBGCloudPhysics.Thermodynamics.p_v_w`, so that short ones
  like `g` and `ν` stay out of your namespace.
- [`Processes`](api/Processes.md): the rate laws by which water moves between the phases — today
  `DiffusionalGrowth`, composed with an optional curvature-and-solute term (`KöhlerKelvin`) and an
  optional kinetic factor (`KineticCorrection`), with collection kernels to follow once collisions
  are described. `growth_rate` gives the rate for one particle and is broadcast over a population.
  The law is written once and evaluated identically by every model, so a correction enabled here
  reaches all of them.
- [`Systems`](api/Systems.md): the scenario, stated independently of how it is afterwards simulated.
  A `CloudSystem` collects a `ReferenceThermodynamicState`, the vapor-carrying `GasPhase`, the
  droplet and ice `CondensedPhase` populations, and the `Condensation` and `Deposition` processes
  that move water between them. `element_type` is the floating-point type a run is carried out in,
  and `simulate` is declared here for every model to extend.
- [`State`](api/State.md): the variables a model integrates, and nothing besides — the parcel's two
  mean radii (`ParcelState`), or a sampled ensemble (`StochasticModelState`) of `PhaseSamples`, each
  particle's radius together with the supersaturation fluctuation it sees, and `TracerSamples` for
  particles carrying no condensed phase. What is stored is the radius itself, in metres; the mean
  supersaturation is deliberately absent.
- [`Observables`](api/Observables.md): the quantities computed from a state rather than integrated
  alongside it. `mean_s_w` and `mean_s_i` reconstruct the parcel-mean supersaturations at any instant
  from a conserved combination of supersaturation and condensed water — which is why the
  supersaturation is not a state variable — and `mean_cubed_radius` is what that reconstruction is
  built on.
- [`Cache`](api/Cache.md): where a step leaves what it computed on the way, kept for the next step
  and for anything that reads between steps — the mean supersaturations, the growth rates, and,
  where a model has them, the turbulent closure estimate and the variance of the fluctuations.
  Nothing is recomputed on a read: a value that was never stored, or one belonging to an earlier
  step, throws rather than quietly returning a wrong number.
- [`Generator`](api/Generator.md): the right-hand side of a model's equations, evaluated at a state
  and a time. A `ParcelGenerator` or a `LangevinGenerator` holds everything that does not change with
  the state — the thermodynamic coefficients, the number concentrations, the growth laws and their
  scaling factors, the turbulence parameters, the conserved supersaturation invariant — in one
  `Conditions` record, and computes from them the growth of every particle, the mean supersaturations
  and the turbulent closure (`StationaryFluctuations`, `ConditionalRatesKDE`, `ConditionalRatesLinear`).
- [`Propagator`](api/Propagator.md): the interchangeable time-stepping schemes and their step-size
  control. `ExponentialHeun` and `ExponentialEuler` advance the Langevin models, integrating the
  fluctuations' linear relaxation exactly and the growth explicitly; `RosenbrockW34` advances the
  parcel, linearly implicit and of order three with an embedded error estimate driving a
  `StepController`. Every scheme advances the growth in ``r^2``, in which diffusional growth is
  linear, so complete evaporation is a crossing of zero that `land_on_crossing` lands on exactly.
- [`ParcelModels`](api/ParcelModels.md): `ParcelModel`, the well-mixed parcel — one droplet radius
  and one ice radius growing in the parcel-mean supersaturations, every particle seeing the same air.
- [`StatisticalModels`](api/StatisticalModels.md): the Langevin models, which add turbulent
  supersaturation fluctuations to that picture by following an ensemble of Lagrangian particles, each
  carrying the fluctuation it sees along its own trajectory. `StationaryLangevin` holds the variance
  of those fluctuations fixed; `NonstationaryLangevin` lets it evolve with the phase change. Direct
  numerical simulation and large-eddy simulation are to come, as further model types run the same way.
- [`SimulationRun`](api/SimulationRun.md): assembling a run and driving it in time.
  `Simulation(model, system)` builds everything the next step needs and `advance!` takes one step of
  it; `run!` calls a function of yours at the initial instant and after every step, continuing while
  it returns `true` — `GlaciationCriterion` is that function ready made. `ParcelRecord` and
  `StochasticModelRecord` are two more: they record a run as it proceeds and afterwards **are** its
  result; `simulate` is the shorthand that assembles a run, records it and hands the record back.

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
  "api/Systems.md",
  "api/State.md",
  "api/Observables.md",
  "api/Cache.md",
  "api/Generator.md",
  "api/Propagator.md",
  "api/ParcelModels.md",
  "api/StatisticalModels.md",
  "api/SimulationRun.md"]
```
