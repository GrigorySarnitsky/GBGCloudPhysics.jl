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

parcel = simulate(ParcelModel(), system)
parcel.t[end]                                     # the glaciation time [s]
parcel.r_i[end]                                   # the ice radius there [m]
```

The same `system` also drives a statistical model, which follows an ensemble of droplets and ice
particles through turbulent supersaturation fluctuations. There the time budget `t_stop`, the step
`dt` and the interval `dt_save` between recorded instants are given explicitly, and the cadence has
to divide the run exactly: `dt_save` must be a whole multiple of `dt`, and `t_stop` a whole multiple
of `dt_save`. Either model returns a recorder — a `ParcelRecorder` above, an `EnsembleRecorder`
here — which holds the run's time series and is callable at any time within the run.

```julia
model = StationaryLangevin(N_w = 1000, N_i = 1000, σ_s_w = 0.02, τ_s_w = 60.0)
ensemble = simulate(model, system; t_stop = 100.0, dt = 0.05, dt_save = 10.0)
ensemble(45.0).mean_s_w                           # the mean supersaturation there
ensemble.r_w[:, end]                              # every droplet's radius [m]
```

For control over the time stepping, build a `Simulation` and drive it yourself: the function you
pass to `run!` is called once at the initial instant and again after every step — a run of `n` steps
therefore makes `n + 1` calls. It reads the state (`sim.state`) and the observables computed at that
state (`sim.cache`), records whatever it needs, and returns `true` to continue or `false` to stop.
`GlaciationCriterion()` is one such function ready made: it stops the run when the droplets are
gone.

```julia
sim = Simulation(model, system; dt = 0.05)
supersaturation = Float64[]

run!(sim; t_stop = 100.0) do sim
  push!(supersaturation, mean_s_w(sim.cache))
  true                                            # false would stop the run
end

run!(GlaciationCriterion(), Simulation(ParcelModel(), system))
```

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
  "api/Generator.md",
  "api/Cache.md",
  "api/Propagator.md",
  "api/ParcelModels.md",
  "api/StatisticalModels.md",
  "api/SimulationRun.md"]
```
