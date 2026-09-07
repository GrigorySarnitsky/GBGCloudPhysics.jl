"""
    GBGCloudPhysics

Mixed-phase cloud microphysics — coexisting water droplets and ice particles — as a ladder of models
over one physical scenario: a `CloudSystem` (the reference state, the phases, the mass-exchange
processes between them) realized by a model rung — the well-mixed `ParcelModel`, the stochastic
`StationaryLangevin` and `NonstationaryLangevin` (turbulent supersaturation fluctuations along
particle paths), and, to come, DNS and LES on GBGPeriodicFields — through one shared constitutive
core. `Simulation`, `advance!` and `run!` are the run layer a hand-written loop drives, the recorders
`ParcelRecorder` / `EnsembleRecorder` its packaged observations; `simulate(model, system)` is the
one-line sugar that runs a rung and hands the recorder back. The modules, bottom up:

- `Thermodynamics` — constants and relations at a reference state;
- `Processes` — the constitutive growth laws a process edge carries;
- `Systems` — the declarative scenario, `CloudSystem`;
- `State`, `Observables`, `Cache`, `Generator`, `Propagator` — the numerical roles a rung is built
  from: the record, the pure measurements, the dated storage, the right-hand side, the schemes;
- `ParcelModels`, `StatisticalModels` — the rung and solution types;
- `SimulationRun` — the observation-first run layer.
"""
module GBGCloudPhysics

export thermodynamic_parameters,
       DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
       growth_rate, equilibrium_supersaturation, kinetic_factor,
       ReferenceState, Phase, GasPhase, CondensedPhase, element_type,
       Process, Condensation, Deposition, CloudSystem,
       ParcelModel, simulate,
       StationaryLangevin, NonstationaryLangevin,
       ExponentialHeun, ExponentialEuler, RosenbrockW34,
       Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, ParcelRecorder, EnsembleRecorder,
       # the hand-run protocol: the state records, the observables, the generators and their verbs,
       # the caches and their checked reads, the schemes' step, buffers and event location, the
       # step control — everything a hand-written loop needs, as IT exports it
       ParcelState, PhaseSamples, TracerSamples, EnsembleState,
       mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii,
       Conditions, ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, stage_growth_rates, growth_jacobian, rhs!, fluctuation_transition,
       growth_rhs!, relaxation_rate, noise_amplitude, estimate_closure, fluctuation_sink!, conditional_sink,
       deposit!, closure_slot,
       EnsembleCache, ParcelCache, fluctuation_drift, conditional_rates, tracer_variance, state_modified!,
       AbstractIntegrator, IntegratorBuffers, allocate_buffers, step!, propose, order, crosses, land_on_crossing,
       StepController, error_norm, initial_step

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("Processes.jl")
using .Processes: DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
                  growth_rate, equilibrium_supersaturation, kinetic_factor

include("Systems.jl")
using .Systems: ReferenceState, Phase, GasPhase, CondensedPhase, element_type,
                Process, Condensation, Deposition, CloudSystem, simulate

include("State.jl")
using .State: ParcelState, PhaseSamples, TracerSamples, EnsembleState

include("Observables.jl")
using .Observables: mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii

include("Cache.jl")
using .Cache: EnsembleCache, ParcelCache, growth_rates, growth_jacobian, fluctuation_drift, conditional_rates,
              tracer_variance, state_modified!

include("Generator.jl")
using .Generator: Conditions, ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
                  KDEConditionalRates, LinearConditionalRates,
                  stage_growth_rates, rhs!, fluctuation_transition, growth_rhs!, relaxation_rate, noise_amplitude,
                  estimate_closure, fluctuation_sink!, conditional_sink, deposit!, closure_slot

include("Propagator.jl")
using .Propagator: ExponentialHeun, ExponentialEuler, RosenbrockW34, AbstractIntegrator, IntegratorBuffers,
                   allocate_buffers, step!, propose, order, crosses, land_on_crossing, StepController, error_norm, initial_step

include("ParcelModels.jl")
using .ParcelModels: ParcelModel

include("StatisticalModels.jl")
using .StatisticalModels: StationaryLangevin, NonstationaryLangevin

include("SimulationRun.jl")
using .SimulationRun: Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, ParcelRecorder, EnsembleRecorder


end # module GBGCloudPhysics
