"""
Our very own package for cloud simulation
"""
module GBGCloudPhysics

export thermodynamic_parameters,
       DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
       growth_rate, equilibrium_supersaturation, kinetic_factor,
       ReferenceState, Phase, GasPhase, CondensedPhase, element_type,
       Process, Condensation, Deposition, CloudSystem,
       ParcelModel, simulate, ParcelSolution,
       StationaryLangevin, NonstationaryLangevin,
       StationaryLangevinSolution, NonstationaryLangevinSolution,
       ExponentialHeun, ExponentialEuler, RosenbrockW34,
       Simulation, advance!, run!, GlaciationCriterion, current_time, current_step,
       # the hand-run protocol: the state records, the observables, the generators and their verbs,
       # the caches and their checked reads, the schemes' step, buffers and event location, the
       # step control — everything a hand-written loop needs, as IT exports it
       ParcelState, PhaseSamples, TracerSamples, EnsembleState,
       mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii,
       ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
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
using .Generator: ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
                  KDEConditionalRates, LinearConditionalRates,
                  stage_growth_rates, rhs!, fluctuation_transition, growth_rhs!, relaxation_rate, noise_amplitude,
                  estimate_closure, fluctuation_sink!, conditional_sink, deposit!, closure_slot

include("Propagator.jl")
using .Propagator: ExponentialHeun, ExponentialEuler, RosenbrockW34, AbstractIntegrator, IntegratorBuffers,
                   allocate_buffers, step!, propose, order, crosses, land_on_crossing, StepController, error_norm, initial_step

include("ParcelModels.jl")
using .ParcelModels: ParcelModel, ParcelSolution

include("StatisticalModels.jl")
using .StatisticalModels: StationaryLangevin, NonstationaryLangevin,
                          StationaryLangevinSolution, NonstationaryLangevinSolution

include("SimulationRun.jl")
using .SimulationRun: Simulation, advance!, run!, GlaciationCriterion, current_time, current_step


end # module GBGCloudPhysics
