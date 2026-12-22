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

- the parcel model, [`ParcelModel`](@ref GBGCloudPhysics.Generator.ParcelModel), has no explicit model of the turbulence: the air is
  assumed well mixed, so every particle sees the same supersaturation (the limit of zero
  Damköhler number: the turbulence mixes the air much faster than the particles change its
  supersaturation);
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
- [`State`](api/State.md): what a simulation starts from, and what it advances. The initial state is
  given by `GasPhase` for the air and by `CondensedPhase` for the droplets and for the ice, with either one
  radius for all particles or a radius for each. A direct numerical simulation can also carry
  [`Tracers`](@ref GBGCloudPhysics.State.Tracers), particles without water that follow the air. From these, each model builds the
  state it advances in time. For the parcel model it is [`ParcelState`](@ref GBGCloudPhysics.State.ParcelState), with the mean droplet
  radius and the mean ice radius. For the stochastic models it is [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState), where a
  [`PhaseSample`](@ref GBGCloudPhysics.State.PhaseSample) holds the radius of every sampled particle and the supersaturation fluctuation
  it sees. For a direct numerical simulation it is [`DNSState`](@ref GBGCloudPhysics.State.DNSState): the velocity and
  supersaturation fields, and a [`PhaseParticles`](@ref GBGCloudPhysics.State.PhaseParticles) for each of the droplets, the ice particles and
  the tracers. A [`ParticleTrail`](@ref GBGCloudPhysics.State.ParticleTrail) keeps the last few values of a quantity along the particle paths.
- [`Cache`](api/Cache.md): the observables computed at the latest time step, stored so that the next
  step and the function given to `run!` can read them without computing them again. Each kind of model
  has its own cache: [`ParcelCache`](@ref GBGCloudPhysics.Cache.ParcelCache), [`LangevinCache`](@ref GBGCloudPhysics.Cache.LangevinCache) and [`DNSCache`](@ref GBGCloudPhysics.Cache.DNSCache).
  The first two store the growth rates of the particles, read with [`growth_rates`](@ref GBGCloudPhysics.Cache.growth_rates). The cache of the nonstationary
  stochastic model also stores the mean condensation and deposition rates at a given supersaturation
  fluctuation, read for example with [`conditional_condensation_rate_at_droplets`](@ref GBGCloudPhysics.Cache.conditional_condensation_rate_at_droplets). The cache of a
  direct numerical simulation stores the fields on the grid points, such as [`velocity_physical`](@ref GBGCloudPhysics.Cache.velocity_physical),
  and the velocity and the supersaturation at the particles, such as [`velocity_at_tracers_trail`](@ref GBGCloudPhysics.Cache.velocity_at_tracers_trail).
- [`Forcing`](api/Forcing.md): the forcing strategies that hold a resolved flow's kinetic energy or
  a field's variance — [`VarianceController`](@ref GBGCloudPhysics.Forcing.VarianceController), [`ConstantPower`](@ref GBGCloudPhysics.Forcing.ConstantPower), [`Linear`](@ref GBGCloudPhysics.Forcing.Linear), [`VarianceRescaling`](@ref GBGCloudPhysics.Forcing.VarianceRescaling),
  [`StochasticOU`](@ref GBGCloudPhysics.Forcing.StochasticOU) and [`NoForcing`](@ref GBGCloudPhysics.Forcing.NoForcing).
- [`Generator`](api/Generator.md): the conditions, the models and their equations. `Conditions` holds
  the reference state, the thermodynamic coefficients evaluated there, and the growth laws with their
  multipliers, which scale the growth of each phase and its uptake of vapor. The models are
  `ParcelModel`, `StationaryLangevin`, `NonstationaryLangevin` and `DNS`; large-eddy simulation is to
  come. `NonstationaryLangevin` needs a closure, a way to estimate the mean condensation rate at a given
  supersaturation fluctuation from the sampled particles: [`ConditionalRatesKDE`](@ref GBGCloudPhysics.Generator.ConditionalRatesKDE) or the simpler
  [`ConditionalRatesLinear`](@ref GBGCloudPhysics.Generator.ConditionalRatesLinear). The right-hand side of the evolution equations is computed by
  [`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator), [`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator) or [`DNSGenerator`](@ref GBGCloudPhysics.Generator.DNSGenerator). In a direct
  numerical simulation, every droplet and ice particle grows at the supersaturation of the air at its
  position, and the vapor it takes up is removed from the supersaturation field around it.
- [`Propagator`](api/Propagator.md): the numerical schemes that advance the state in time, and the
  choice of the time step. The parcel model uses [`RosenbrockW34`](@ref GBGCloudPhysics.Propagator.RosenbrockW34), with a step adapted to the
  estimated error by [`StepController`](@ref GBGCloudPhysics.Propagator.StepController); [`land_on_crossing`](@ref GBGCloudPhysics.Propagator.land_on_crossing) finds the time at which the
  droplets or the ice have evaporated completely. The stochastic models use [`IFHeun`](@ref GBGCloudPhysics.Propagator.IFHeun) or
  [`IFEuler`](@ref GBGCloudPhysics.Propagator.IFEuler), both exact for the relaxation of the fluctuations, with a constant step,
  [`FixedStep`](@ref GBGCloudPhysics.Propagator.FixedStep). A direct numerical simulation advances the fields and the particle radii with
  [`IFLowStorageRK3`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK3) or [`IFLowStorageRK4`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK4), and the particle positions with the
  Adams–Bashforth scheme [`AB`](@ref GBGCloudPhysics.Propagator.AB); its step, [`CFLStep`](@ref GBGCloudPhysics.Propagator.CFLStep), is
  limited by the flow speed, the diffusion and the uptake of vapor.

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
