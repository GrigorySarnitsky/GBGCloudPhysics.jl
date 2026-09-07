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
particle_ensemble = simulate(model, system; t_stop = 100.0, dt = 0.05, dt_save = 10.0)
particle_ensemble(45.0).mean_s_w  # the mean supersaturation there
particle_ensemble.r_w[:, end]     # every droplet's radius [m]
```

`simulate` stores the whole ensemble at a chosen cadence and hands it back. Driving the run
yourself decides what is computed and kept instead: one number reduced from the state at each step,
rather than a matrix to reduce afterwards; or a quantity the cache holds and no recorder keeps, such
as the per-particle growth rates. Build a `Simulation` and give `run!` a function as its first
argument: it is called at the initial instant and after every step, so `n` steps make `n + 1` calls,
and it reads the state (`sim.state`) and the observables computed there (`sim.cache`).

A `do` block is that function written inline: the name after `do` is its argument, and the `return`
— here on its last line — hands back the value the run reads, `true` to continue or `false` to
stop. The loop below keeps one integer per step, the count of droplets that have evaporated
completely, where the recorder would hand back the whole radius matrix. Passing
`GlaciationCriterion()` in place of a `do` block is that same first argument, ready made; `?run!`
covers the rest.

```julia
sim = Simulation(model, system; dt = 0.05)
evaporated = Int[]                                # one integer per step

run!(sim; t_stop = 100.0) do sim                  # the block is that function
  push!(evaporated, count(iszero, sim.state.droplets.r))
  return true                                     # its value: false would stop
end

evaporated[end]                                   # droplets gone by t = 100 s
run!(GlaciationCriterion(), sim)                  # resume it, to glaciation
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
