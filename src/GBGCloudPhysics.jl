"""
    GBGCloudPhysics

Simulations of mixed-phase cloud microphysics: water droplets and ice particles coexisting in a
parcel of moist air, growing and evaporating as they compete for the same water vapor.

**Everything in the package is SI**: pressures in pascals, temperatures in kelvin, radii in metres,
number concentrations in m⁻³, velocities in m/s, times in seconds, mixing ratios in kg/kg; the
supersaturations and the scaling factors are dimensionless fractions, so `s_w = 0` is saturation
and `σ_s_w = 0.02` is 2 %. Likewise `p_0 = 700e2` is 700 hPa, `T_0 = 258.15` is −15 °C,
`n = 20e6` is 20 cm⁻³ and `r = 5e-6` is a droplet of 5 μm radius.

A study is set up in two parts. The physical scenario is a `CloudSystem`: the reference pressure,
temperature and supersaturation, the air with its updraft velocity and, if it is turbulent, the
statistics of its supersaturation fluctuations, the droplet and ice populations
with their number concentrations and initial radii, and the condensation and deposition processes
that move water between them. That one scenario can then be simulated at several levels of
description — `ParcelModel`, the well-mixed parcel, in which every particle sees the parcel-mean
supersaturation; `StationaryLangevin` and `NonstationaryLangevin`, which add turbulent
supersaturation fluctuations along each particle's trajectory, the latter letting the variance of
those fluctuations evolve with the phase change; and, to come, direct numerical simulation and
large-eddy simulation of the underlying turbulent flow.

`simulate(model, system)` runs a model and returns the recorded solution, which can be read as time
series or called at a time for the interpolated state. For control over the time loop — a stopping
rule of your own, diagnostics while the run proceeds — build a `Simulation(model, system)` and
drive it with `run!` and a callback, or take single steps with `advance!`.

The modules:

- [`Thermodynamics`](@ref GBGCloudPhysics.Thermodynamics) — physical constants and the thermodynamic relations of moist air, evaluated at a reference state;
- [`Processes`](@ref GBGCloudPhysics.Processes) — the particle growth laws, with optional curvature, solute and kinetic corrections;
- [`Systems`](@ref GBGCloudPhysics.Systems) — the scenario: `CloudSystem`, and the phases and processes it is built from;
- [`State`](@ref GBGCloudPhysics.State) — the evolving variables, the parcel means or the sampled ensemble;
- [`Observables`](@ref GBGCloudPhysics.Observables) — quantities computed from a state, such as the mean supersaturations and the mean cubed radius;
- [`Cache`](@ref GBGCloudPhysics.Cache) — the observables at the current state, stored for the time stepping and for you to read between steps;
- [`Generator`](@ref GBGCloudPhysics.Generator) — the right-hand sides: growth rates, the supersaturation sink and the turbulent closure;
- [`Propagator`](@ref GBGCloudPhysics.Propagator) — the integration schemes and the step-size control;
- [`ParcelModels`](@ref GBGCloudPhysics.ParcelModels), [`StochasticModels`](@ref GBGCloudPhysics.StochasticModels) — the model types;
- [`SimulationRun`](@ref GBGCloudPhysics.SimulationRun) — assembling a run and driving it in time.
"""
module GBGCloudPhysics

export thermodynamic_parameters,
       DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
       growth_rate, equilibrium_supersaturation, kinetic_factor,
       ReferenceThermodynamicState, Phase, GasPhase, CondensedPhase, SupersaturationFluctuations, element_type,
       Process, Condensation, Deposition, CloudSystem,
       ParcelModel, simulate,
       StationaryLangevin, NonstationaryLangevin,
       ExponentialHeun, ExponentialEuler, RosenbrockW34,
       Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, ParcelRecord, StochasticModelRecord,
       initial_state, initial_radii,
       # the hand-run protocol: the state structs, the observables, the generators and their verbs,
       # the caches and their checked reads, the schemes' step, buffers and event location, the
       # step control — everything a hand-written loop needs, as IT exports it
       ParcelState, PhaseSamples, TracerSamples, StochasticModelState,
       mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii,
       Conditions, ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, stage_growth_rates, growth_jacobian, rhs!, fluctuation_transition,
       growth_rhs!, relaxation_rate, noise_amplitude, estimate_closure, fluctuation_sink!, conditional_sink,
       deposit!, empty_closure,
       StochasticModelCache, ParcelCache, fluctuation_drift, conditional_rates, tracer_variance, state_modified!,
       AbstractIntegrator, IntegratorBuffers, allocate_buffers, step!, propose, order, crosses, land_on_crossing,
       StepController, error_norm, initial_step

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("Processes.jl")
using .Processes: DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
                  growth_rate, equilibrium_supersaturation, kinetic_factor

include("Systems.jl")
using .Systems: ReferenceThermodynamicState, Phase, GasPhase, CondensedPhase, element_type, initial_radii,
                SupersaturationFluctuations, Process, Condensation, Deposition, CloudSystem, simulate

include("State.jl")
using .State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState

include("Observables.jl")
using .Observables: mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii

include("Cache.jl")
using .Cache: StochasticModelCache, ParcelCache, growth_rates, growth_jacobian, fluctuation_drift, conditional_rates,
              tracer_variance, state_modified!

include("Generator.jl")
using .Generator: Conditions, ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
                  KDEConditionalRates, LinearConditionalRates,
                  stage_growth_rates, rhs!, fluctuation_transition, growth_rhs!, relaxation_rate, noise_amplitude,
                  estimate_closure, fluctuation_sink!, conditional_sink, deposit!, empty_closure

include("Propagator.jl")
using .Propagator: ExponentialHeun, ExponentialEuler, RosenbrockW34, AbstractIntegrator, IntegratorBuffers,
                   allocate_buffers, step!, propose, order, crosses, land_on_crossing, StepController, error_norm, initial_step

include("ParcelModels.jl")
using .ParcelModels: ParcelModel

include("StochasticModels.jl")
using .StochasticModels: StationaryLangevin, NonstationaryLangevin

include("SimulationRun.jl")
using .SimulationRun: Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, ParcelRecord, StochasticModelRecord,
                      initial_state


end # module GBGCloudPhysics
