# GBGCloudPhysics.jl

Welcome to `GBGCloudPhysics.jl`, a package for simulating mixed-phase cloud microphysics —
coexisting water droplets and ice particles — developed in Gothenburg.

**Everything in the package is SI**: pressures in pascals, temperatures in kelvin, radii in metres,
number concentrations in m⁻³, velocities in m/s, mixing ratios in kg/kg; the supersaturations and
the conditions' multipliers (scaling growth and the vapor sink) are dimensionless fractions, so
`s_w = 0` (over water) is saturation, `s_w = 0.01` is 1 % and `var_s_w = 0.02^2` (its variance) a
spread of 2 %; `p_0 = 700e2` (pressure) is 700 hPa, `T_0 = 258.15` (temperature) is
−15 °C, `n = 20e6` (concentration) is 20 cm⁻³ and `r = 5e-6` is a 5 μm radius.

The package grew from our code used in

* Sarnitsky G, Sardina G, Svensson G, Pumir A, Hoffmann F, Mehlig B. [Does small-scale turbulence matter for ice growth in mixed-phase clouds?](https://doi.org/10.1103/PhysRevFluids.10.053803) Physical Review Fluids. 2025 May;10(5):053803.
* Wang A, Chen S, Krueger S, Dziekan P, Enokido K, Hoffmann F, Makulska A, Mehlig B, Sardina G, Sarnitsky G, Schmalfuß S. [A model intercomparison study of mixed-phase clouds in a laboratory chamber.](https://arxiv.org/abs/2512.09915) arXiv preprint arXiv:2512.09915. 2025 Dec 10.

## Installation

The package is not yet released. Its two dependencies are —
[GBGStreamingStatistics](https://grigorysarnitsky.github.io/GBGStreamingStatistics.jl/), the streaming
statistics behind the stochastic models, and
[GBGPeriodicFields](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/), the periodic fields behind the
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

A cloud is set up in two parts, and run by a third. The [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions) are the reference pressure,
temperature and supersaturation at which the thermodynamic coefficients are evaluated, with the
growth laws of the droplets and the ice. The descriptions are the cloud at the start: the air
([`GasPhase`](@ref GBGCloudPhysics.State.GasPhase)) with its mean supersaturation and updraft velocity, and the droplet and ice populations
([`CondensedPhase`](@ref GBGCloudPhysics.State.CondensedPhase)) with their number concentrations and radii. The model is the level of
description and how it is computed: a well-mixed parcel, in which every particle sees the same
air; turbulent supersaturation fluctuations followed along particle paths; or the turbulence itself
resolved in a periodic box. The same conditions and descriptions run under every model.

In the cloud below the air starts saturated over water, so the ice grows at the droplets' expense,
and the parcel model runs it to glaciation, when no liquid is left: the instant the mean droplet
radius reaches zero, located and stopped on. The parcel follows one mean droplet and one mean ice particle,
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

[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) builds the run and [`run!`](@ref GBGCloudPhysics.SimulationRun.run!) drives it: it hands the run to the function written after
`do`, a [`do` block](https://docs.julialang.org/en/v1/manual/functions/#Do-Block-Syntax-for-Function-Arguments), once at the start and again after every step, and stops when that function returns `false` —
here when `glaciated`, the test of glaciation, holds. The descriptions reach `Simulation` as a
[keyword splat](https://docs.julialang.org/en/v1/manual/functions/#Keyword-Arguments) of the
named tuple `cloud`, one keyword per entry. The run's state is `parcel.state`, and the
clock `current_time(parcel)`.

The same `conditions` and `cloud` also drive a stochastic model, which follows the sampled droplets
and ice particles through turbulent supersaturation fluctuations. The model states what it assumes
of them — their variance `var_s_w` and Lagrangian autocorrelation time `τ_s_w` — and the step `dt`
it is integrated with. What a run produces is what its function keeps: it reads the state
(`sim.state`) and the observables computed there (`sim.cache`) at the instants it chooses, and
decides when the run ends. In a `do` block the name after `do` is the argument, and the
returned value, `true` or `false`, continues or stops the run. The run below keeps, at every step, the fraction of the droplets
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
glaciated = GlaciationCriterion(ice_fraction = 0.99)  # no liquid, or ice ≥ 99 % of the water
run!(sim) do sim; !glaciated(sim) end             # resume it, to glaciation
```

The mean supersaturation falls below zero as the ice grows at the droplets' expense, yet about half
the droplets are growing at first and one in eight still is at 100 s: turbulent fluctuations keep
them in locally supersaturated air. The parcel model, in which every droplet sees the same air, has
no such fraction — it is what the stochastic model adds. Glaciation is tested there at 0.99 ice:
the last sampled droplet's evaporation moves with the sample size; the ice fraction converges. A run stopped on its clock stops at the
first instant at or past its time; [`every_steps`](@ref GBGCloudPhysics.SimulationRun.every_steps) and
[`every_time`](@ref GBGCloudPhysics.SimulationRun.every_time) give the function a cadence for what it keeps; `?run!` covers the rest.

A direct numerical simulation resolves the turbulence itself, on a grid in a periodic box. The
model [`DNS`](@ref GBGCloudPhysics.Generator.DNS) takes the grid and the box, the forcing that sustains the flow and the level it holds —
here the turbulent kinetic energy `k` — while the spread and the timescale of the supersaturation
fluctuations, which the stochastic models assume, are outcomes: the function reads the variance
([`scalar_variance`](@ref GBGCloudPhysics.Observables.scalar_variance)) of the supersaturation fluctuation, held in spectral form as
`fluct_s_w_spectral`, off the state, and the supersaturation each droplet and ice particle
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
  each_second(sim) && push!(variance, scalar_variance(sim.state.fluct_s_w_spectral))
  return current_time(sim) < 100.0
end
sim.state.mean_s_w                                # the mean supersaturation at 100 s
variance[end]                                     # the fluctuations' variance
```

## Main components

The modules are listed in order of dependence: each uses the ones before it. The example above ran the other
way round, from the conditions and the descriptions to the model and the run, so the names it used
appear here in reverse: `GasPhase` and `CondensedPhase` in `State`, `Conditions` and the models in
`Generator`, `Simulation` and `run!` at the end.

- [`Thermodynamics`](api/Thermodynamics.md): the moist-air thermodynamics the models are written in —
  the physical constants, the saturation vapor pressures and latent heats over liquid water and over
  ice, the transport coefficients of air, the coefficients ``A_1`` to ``A_4`` of the supersaturation
  and growth equations, and [`thermodynamic_parameters`](@ref GBGCloudPhysics.Thermodynamics.thermodynamic_parameters), which evaluates the whole set at a reference
  state.
- [`Processes`](api/Processes.md): the rate laws by which water moves between the phases — today
  [`DiffusionalGrowth`](@ref GBGCloudPhysics.Processes.DiffusionalGrowth), with an optional curvature-and-solute term ([`KöhlerKelvin`](@ref GBGCloudPhysics.Processes.KöhlerKelvin)) and an optional
  accommodation factor ([`AccommodationCorrection`](@ref GBGCloudPhysics.Processes.AccommodationCorrection)), and the per-particle [`growth_rate`](@ref GBGCloudPhysics.Processes.growth_rate); collection kernels are
  to follow once collisions are described.
- [`SimulationDomain`](api/SimulationDomain.md): the periodic cube, [`FixedDomain`](@ref GBGCloudPhysics.SimulationDomain.FixedDomain), a direct
  numerical simulation lives on — the grid, the transforms, the dealiasing strategies
  ([`TwoThirds`](@ref GBGCloudPhysics.SimulationDomain.TwoThirds), [`HouLi`](@ref GBGCloudPhysics.SimulationDomain.HouLi), [`PhaseShift`](@ref GBGCloudPhysics.SimulationDomain.PhaseShift)) and the field allocators.
- [`Observables`](api/Observables.md): the quantities computed from a state rather than integrated —
  [`mean_water_supersaturation`](@ref GBGCloudPhysics.Observables.mean_water_supersaturation), the parcel-mean supersaturation over water,
  reconstructed from a conserved combination ([`supersaturation_invariant`](@ref GBGCloudPhysics.Observables.supersaturation_invariant)) of supersaturation and
  condensed water, and [`mean_ice_supersaturation`](@ref GBGCloudPhysics.Observables.mean_ice_supersaturation), the one over ice; and the
  water the cloud holds in each phase: [`liquid_water_mixing_ratio`](@ref GBGCloudPhysics.Observables.liquid_water_mixing_ratio), [`ice_water_mixing_ratio`](@ref GBGCloudPhysics.Observables.ice_water_mixing_ratio), the
  [`water_content`](@ref GBGCloudPhysics.Observables.water_content) per volume of air and the [`ice_fraction`](@ref GBGCloudPhysics.Observables.ice_fraction) they give; and, on the resolved fields, the kinetic energy, the dissipation, the
  scalar variance, the energy spectrum and the scales of the turbulence.
- [`State`](api/State.md): the descriptions a run starts from — the air (`GasPhase`), a droplet or
  ice population (`CondensedPhase`) given by one radius or the radii one per particle, and the
  empty [`Tracers`](@ref GBGCloudPhysics.State.Tracers) (water-free air samples) of a direct numerical simulation — and the variables a model integrates, with
  the number concentrations of the phases — the parcel's two mean radii ([`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)), or a sampled ensemble
  ([`LangevinState`](@ref GBGCloudPhysics.State.LangevinState)) of [`PhaseSample`](@ref GBGCloudPhysics.State.PhaseSample)s, each particle's radius and the supersaturation
  fluctuation it sees, the air sampled by particles that carry no condensed phase and so have no radius; or, for the direct numerical simulation, the [`DNSState`](@ref GBGCloudPhysics.State.DNSState) — the velocity and
  supersaturation fields with their random seeding, and the droplets, ice particles and empty
  tracers carried through them, one [`PhaseParticles`](@ref GBGCloudPhysics.State.PhaseParticles) each, with the [`ParticleTrail`](@ref GBGCloudPhysics.State.ParticleTrail) of a quantity
  sampled along their paths.
- [`Cache`](api/Cache.md): [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache), [`LangevinCache`](@ref GBGCloudPhysics.Cache.LangevinCache) and the direct numerical
  simulation's [`DNSCache`](@ref GBGCloudPhysics.Cache.DNSCache) — the observables computed at the latest iteration, kept for the
  next one and for your callback to read: the growth rates and, on the nonstationary model (whose
  fluctuations' variance evolves), the conditional condensation and deposition rates (the mean rates
  given a particle's supersaturation fluctuation) at every particle, or the fields in physical
  representation and the velocity along the particle paths. [`growth_rates`](@ref GBGCloudPhysics.Cache.growth_rates),
  [`conditional_condensation_rate_at_droplets`](@ref GBGCloudPhysics.Cache.conditional_condensation_rate_at_droplets), [`velocity_physical`](@ref GBGCloudPhysics.Cache.velocity_physical) and [`velocity_at_tracers_trail`](@ref GBGCloudPhysics.Cache.velocity_at_tracers_trail)
  read them; the mean supersaturation is the state's.
- [`Forcing`](api/Forcing.md): the forcing strategies that hold a resolved flow's kinetic energy or
  a field's variance — [`VarianceController`](@ref GBGCloudPhysics.Forcing.VarianceController), [`ConstantPower`](@ref GBGCloudPhysics.Forcing.ConstantPower), [`Linear`](@ref GBGCloudPhysics.Forcing.Linear), [`VarianceRescaling`](@ref GBGCloudPhysics.Forcing.VarianceRescaling),
  [`StochasticOU`](@ref GBGCloudPhysics.Forcing.StochasticOU) and [`NoForcing`](@ref GBGCloudPhysics.Forcing.NoForcing).
- [`Generator`](api/Generator.md): the `Conditions` — the reference state, the thermodynamic
  coefficients evaluated there, the growth laws and their multipliers (which scale each phase's growth
  and its sink on the vapor); the models, each a level of
  description with how it is computed — [`ParcelModel`](@ref GBGCloudPhysics.Generator.ParcelModel), the well-mixed parcel, one droplet radius
  and one ice radius growing in the parcel-mean supersaturations; [`StationaryLangevin`](@ref GBGCloudPhysics.Generator.StationaryLangevin) and
  [`NonstationaryLangevin`](@ref GBGCloudPhysics.Generator.NonstationaryLangevin), which add turbulent supersaturation fluctuations by following an
  ensemble of Lagrangian particles, the variance of those fluctuations held fixed or evolving
  with the phase change, the latter closed by [`ConditionalRatesKDE`](@ref GBGCloudPhysics.Generator.ConditionalRatesKDE) or [`ConditionalRatesLinear`](@ref GBGCloudPhysics.Generator.ConditionalRatesLinear);
  and `DNS`, the direct numerical simulation (large-eddy simulation is to come); and the
  right-hand side of a model's equations — a [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator) or a [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator), holding
  the conditions, the model and the conserved supersaturation invariant, or the [`DNSGenerator`](@ref GBGCloudPhysics.Generator.DNSGenerator),
  which joins the pseudospectral
  right-hand side of the resolved flow, at the viscosity and diffusivity of the conditions and
  under the model's forcings, to the coupling: every
  droplet and ice particle grows on the supersaturation interpolated to its position and returns
  its condensation to the field.
- [`Propagator`](api/Propagator.md): the interchangeable time-stepping schemes and their step-size
  control ([`FixedStep`](@ref GBGCloudPhysics.Propagator.FixedStep), [`StepController`](@ref GBGCloudPhysics.Propagator.StepController), [`CFLStep`](@ref GBGCloudPhysics.Propagator.CFLStep)) — [`IFHeun`](@ref GBGCloudPhysics.Propagator.IFHeun) and [`IFEuler`](@ref GBGCloudPhysics.Propagator.IFEuler) for the Langevin models, exact in the
  fluctuations' linear relaxation; [`RosenbrockW34`](@ref GBGCloudPhysics.Propagator.RosenbrockW34) for the parcel, linearly implicit, under the
  embedded-error `StepController`; [`land_on_crossing`](@ref GBGCloudPhysics.Propagator.land_on_crossing), which locates complete evaporation; and, for
  the direct numerical simulation, the integrating-factor schemes of the fields ([`IFLowStorageRK3`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK3),
  …), on whose stages the radii ride, and the Adams–Bashforth scheme of the particle paths
  ([`AB`](@ref GBGCloudPhysics.Propagator.AB)).
- [`SimulationRun`](api/SimulationRun.md): running a model — `Simulation`, which assembles a run
  from a model, the conditions and the descriptions, or continues one from a state; [`advance!`](@ref GBGCloudPhysics.SimulationRun.advance!) and
  `run!`, the time loop and its callback;
  [`GlaciationCriterion`](@ref GBGCloudPhysics.SimulationRun.GlaciationCriterion), the test of glaciation; `every_steps` and `every_time`, the cadence a
  callback acts at; [`current_time`](@ref GBGCloudPhysics.SimulationRun.current_time) and [`current_step`](@ref GBGCloudPhysics.SimulationRun.current_step); [`predicted_stationary_state`](@ref GBGCloudPhysics.SimulationRun.predicted_stationary_state), the
  stationary state a forcing of the direct numerical simulation holds.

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
