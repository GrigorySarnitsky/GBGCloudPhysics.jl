# GBGCloudPhysics.jl

Welcome to `GBGCloudPhysics.jl`, a package for simulating mixed-phase cloud microphysics —
coexisting water droplets and ice particles.

Everything in the package is SI: pressures in pascals, temperatures in kelvin, radii in metres and so on.

The package grew from our code used in

* Sarnitsky G, Sardina G, Svensson G, Pumir A, Hoffmann F, Mehlig B. [Does small-scale turbulence matter for ice growth in mixed-phase clouds?](https://doi.org/10.1103/PhysRevFluids.10.053803) Physical Review Fluids. 2025 May;10(5):053803.
* Wang A, Chen S, Krueger S, Dziekan P, Enokido K, Hoffmann F, Makulska A, Mehlig B, Sardina G, Sarnitsky G, Schmalfuß S. [A model intercomparison study of mixed-phase clouds in a laboratory chamber.](https://arxiv.org/abs/2512.09915) arXiv preprint arXiv:2512.09915. 2025 Dec 10.

The `GBG` part in the name comes from the city of Göteborg (Gothenburg, Sweden), where the primary
development took place.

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

A cloud simulation is set up from three parts: the conditions, the initial state and the model.

The first part is the conditions, [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions): the reference pressure, temperature and
supersaturation at which the thermodynamic coefficients are evaluated, and the laws of droplet and
ice growth.

The second part is the initial state: the air, [`GasPhase`](@ref GBGCloudPhysics.State.GasPhase), with its mean supersaturation and
updraft velocity, and the droplets and the ice particles, each population a
[`CondensedPhase`](@ref GBGCloudPhysics.State.CondensedPhase) with its number concentration and radii.

The third part is the model, which decides how the turbulence around the particles is represented:

- the parcel model, [`ParcelModel`](@ref GBGCloudPhysics.Generator.ParcelModel), leaves the turbulence out: the air is well mixed, and
  every particle sees the same supersaturation;
- the stochastic models, [`StationaryLangevin`](@ref GBGCloudPhysics.Generator.StationaryLangevin) and [`NonstationaryLangevin`](@ref GBGCloudPhysics.Generator.NonstationaryLangevin), give each
  particle a supersaturation of its own, whose turbulent fluctuations follow a stochastic
  differential equation; their variance is constant in the first model and evolves in the second;
- the direct numerical simulation, [`DNS`](@ref GBGCloudPhysics.Generator.DNS), resolves the turbulent velocity and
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

[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) assembles the simulation from the three parts; `initial_state...` passes
the entries of the named tuple [as the keywords](https://docs.julialang.org/en/v1/manual/functions/#Keyword-Arguments)
`air`, `droplets` and `ice`. The simulation is then advanced in time by [`run!`](@ref GBGCloudPhysics.SimulationRun.run!).
It calls the function written [after `do`](https://docs.julialang.org/en/v1/manual/functions/#Do-Block-Syntax-for-Function-Arguments)
once at the start and again after every step, and stops when that function returns `false`.

The parcel model follows one mean droplet radius and one mean ice radius, so it does not use
`number_of_particles`. The stochastic models do: it is the number of droplets, or of ice particles,
that they sample.

### A stochastic model

To be added.

````@raw html
<!--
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
[`every_steps`](@ref GBGCloudPhysics.SimulationRun.every_steps) or [`every_time`](@ref GBGCloudPhysics.SimulationRun.every_time).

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
-->
````

### A direct numerical simulation

To be added.

````@raw html
<!--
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
-->
````

## Main components

The components are modules. `SimulationRun`, through which a user runs a simulation, comes
first; the other modules follow in dependency order, none using one below it, as in the
[API overview](api.md).

- [`SimulationRun`](api/SimulationRun.md): running a model — `Simulation`, which assembles a run
  from a model, the conditions and the initial state, or continues one from a state; [`advance!`](@ref GBGCloudPhysics.SimulationRun.advance!) and
  `run!`, the time loop and its callback;
  [`GlaciationCriterion`](@ref GBGCloudPhysics.SimulationRun.GlaciationCriterion), the test of glaciation; [`every_steps`](@ref GBGCloudPhysics.SimulationRun.every_steps) and [`every_time`](@ref GBGCloudPhysics.SimulationRun.every_time), the cadence a
  callback acts at; [`current_time`](@ref GBGCloudPhysics.SimulationRun.current_time) and [`current_step`](@ref GBGCloudPhysics.SimulationRun.current_step); [`predicted_stationary_state`](@ref GBGCloudPhysics.SimulationRun.predicted_stationary_state), the
  stationary state a forcing of the direct numerical simulation holds.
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
- [`Observables`](api/Observables.md): the quantities calculated from the state of a simulation. A
  model solves evolution equations in time for some variables, such as the particle radii; an
  observable has no evolution equation of its own and follows from those variables by a formula. The
  mean supersaturation over water, [`mean_water_supersaturation`](@ref GBGCloudPhysics.Observables.mean_water_supersaturation), follows from the condensed
  water and the height the air has risen, because a combination of the three is conserved ([`supersaturation_invariant`](@ref GBGCloudPhysics.Observables.supersaturation_invariant));
  [`mean_ice_supersaturation`](@ref GBGCloudPhysics.Observables.mean_ice_supersaturation) gives the mean supersaturation over ice. The water in each phase is
  given by [`liquid_water_mixing_ratio`](@ref GBGCloudPhysics.Observables.liquid_water_mixing_ratio), [`ice_water_mixing_ratio`](@ref GBGCloudPhysics.Observables.ice_water_mixing_ratio), [`water_content`](@ref GBGCloudPhysics.Observables.water_content) (per volume of
  air) and [`ice_fraction`](@ref GBGCloudPhysics.Observables.ice_fraction). For a direct numerical simulation there are also the kinetic energy, the
  dissipation, the scalar variance, the energy spectrum and the scales of the turbulence.
- [`State`](api/State.md): the initial state of a run — the air (`GasPhase`), a droplet or
  ice population (`CondensedPhase`) given by one radius or the radii one per particle, and the
  empty [`Tracers`](@ref GBGCloudPhysics.State.Tracers) (water-free air samples) of a direct numerical simulation — and the variables whose evolution equations a model solves in time, with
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

## Documentation structure

### General documentation

```@contents
Pages = ["index.md", "notation.md", "architecture.md"]
```

### API reference

```@contents
Pages = [
  "api.md",
  "api/GBGCloudPhysics.md",
  "api/SimulationRun.md",
  "api/Thermodynamics.md",
  "api/Processes.md",
  "api/SimulationDomain.md",
  "api/Observables.md",
  "api/State.md",
  "api/Cache.md",
  "api/Forcing.md",
  "api/Generator.md",
  "api/Propagator.md"]
```
