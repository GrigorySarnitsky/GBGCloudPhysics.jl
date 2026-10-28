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
       ReferenceThermodynamicState, Phase, GasPhase, CondensedPhase, SupersaturationFluctuations, ForcedTurbulence, PeriodicBox,
       Process, Condensation, Deposition, CloudSystem,
       ParcelModel, simulate,
       StationaryLangevin, NonstationaryLangevin,
       DNS, DNSRecord,
       ExponentialHeun, ExponentialEuler, RosenbrockW34,
       Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, ParcelRecord, StochasticModelRecord,
       initial_state, initial_radii,
       # the hand-run protocol: the state structs, the observables, the generators and their verbs,
       # the caches and their checked reads, the schemes' step, buffers and event location, the
       # step control — everything a hand-written loop needs, as HT exports it
       ParcelState, PhaseSamples, TracerSamples, StochasticModelState,
       mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii,
       liquid_water_content, ice_water_content, ice_fraction,
       Conditions, ParcelGenerator, LangevinGenerator, StationaryFluctuations, ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, stage_growth_rates, growth_jacobian, rhs!, fluctuation_transition,
       growth_rhs!, relaxation_rate, noise_amplitude, estimate_closure, fluctuation_sink!, conditional_sink,
       deposit!, empty_closure,
       StochasticModelCache, ParcelCache, fluctuation_drift, conditional_rates, tracer_variance, state_modified!,
       AbstractIntegrator, IntegratorBuffers, allocate_buffers, step!, propose, order, crosses, land_on_crossing,
       StepController, error_norm, initial_step,
       # the resolved flow of the DNS: the domain, the fields, their forcing, schemes and tracers
       Domain, DealiasingStrategy, TwoThirds, HouLi, PhaseShift, max_retained_wavenumber, max_resolved_wavenumber,
       new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical,
       new_tensor_field_spectral, new_tensor_field_physical, truncate_to_band!,
       kinetic_energy, dissipation, kinetic_energy_and_dissipation, max_speed, vorticity_physical!,
       scalar_variance, scalar_dissipation, scalar_variance_and_dissipation, derivative_skewness, energy_spectrum,
       integral_length, kinetic_energy_and_dissipation_below_scale, taylor_length, kolmogorov_length, kolmogorov_time,
       kolmogorov_velocity, reynolds_box, reynolds_taylor,
       ResolvedFields, random_solenoidal_velocity_spectral!, random_scalar_spectral!,
       ObservablesCache, velocity_physical, vorticity_physical, scalar_physical, velocity_at_particles,
       fields_modified!, particles_modified!,
       AbstractForcing, DeferredForcing, NoForcing, VarianceRescaling, VarianceController, Linear, ConstantPower,
       StochasticOU, StochasticOUState, steady_linear_rate, initial_forcing_state, project_forcing!, prepare_forcing!,
       add_forcing_source!, kinetic_energy_in_box_units, band_energy_fraction,
       FlowConditions, ResolvedGenerator, prepare!, velocity_rhs!, scalar_rhs!,
       velocity_integrating_factor, scalar_integrating_factor, finalize!,
       IFHeun, IFLowStorageRK3, IFLowStorageRK4, IFSSPRK3, FieldIntegratorBuffers, recommended_cfl,
       Tracers, AbstractParticleIntegrator, TrajectoryHeun, AdamsBashforth, ParticleIntegratorBuffers,
       ParticleTraversal, rebuild_traversal!, advect!, restart!, history_depth, interpolate_at_particles!,
       unwrapped_positions, new_vector_point_values, new_scalar_point_values,
       CloudParticles, DNSState, DNSGenerator, DNSBuffers, supersaturation_at_particles

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("Processes.jl")
using .Processes: DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
                  growth_rate, equilibrium_supersaturation, kinetic_factor

include("Systems.jl")
using .Systems: ReferenceThermodynamicState, Phase, GasPhase, CondensedPhase, initial_radii,
                SupersaturationFluctuations, ForcedTurbulence, PeriodicBox, Process, Condensation, Deposition, CloudSystem, simulate

include("State.jl")
using .State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState

include("Observables.jl")
using .Observables: mean_s_w, mean_s_i, mean_cubed_radius, mean_s_w_from_cubed_radii,
                    liquid_water_content, ice_water_content, ice_fraction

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

# The resolved flow of the DNS, lifted from GBGHomogeneousTurbulence onto the package's own generics
# (`step!`, `allocate_buffers`, `deposit!`, `AbstractIntegrator`), included after `Propagator` so it
# can extend them; `FieldDomain` reads the scenario's `PeriodicBox`.
include("dns/FieldDomain.jl")
using .FieldDomain: Domain, DealiasingStrategy, TwoThirds, HouLi, PhaseShift, max_retained_wavenumber, max_resolved_wavenumber,
                    new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical,
                    new_tensor_field_spectral, new_tensor_field_physical, truncate_to_band!

include("dns/FieldObservables.jl")
using .FieldObservables: kinetic_energy, dissipation, kinetic_energy_and_dissipation, max_speed, vorticity_physical!,
                         scalar_variance, scalar_dissipation, scalar_variance_and_dissipation, derivative_skewness, energy_spectrum,
                         integral_length, kinetic_energy_and_dissipation_below_scale, taylor_length, kolmogorov_length, kolmogorov_time,
                         kolmogorov_velocity, reynolds_box, reynolds_taylor

include("dns/FieldState.jl")
using .FieldState: ResolvedFields, random_solenoidal_velocity_spectral!, random_scalar_spectral!

include("dns/FieldCache.jl")
using .FieldCache: ObservablesCache, velocity_physical, vorticity_physical, scalar_physical, velocity_at_particles,
                   fields_modified!, particles_modified!

include("dns/FieldForcing.jl")
using .FieldForcing: AbstractForcing, DeferredForcing, NoForcing, VarianceRescaling, VarianceController, Linear, ConstantPower,
                     StochasticOU, StochasticOUState, steady_linear_rate, initial_forcing_state, project_forcing!, prepare_forcing!,
                     add_forcing_source!, kinetic_energy_in_box_units, band_energy_fraction

include("dns/FieldGenerator.jl")
using .FieldGenerator: FlowConditions, ResolvedGenerator, prepare!, velocity_rhs!, scalar_rhs!,
                       velocity_integrating_factor, scalar_integrating_factor, finalize!

include("dns/FieldPropagator.jl")
using .FieldPropagator: IFHeun, IFLowStorageRK3, IFLowStorageRK4, IFSSPRK3, recommended_cfl
using .FieldPropagator: IntegratorBuffers as FieldIntegratorBuffers

include("dns/Particles.jl")
using .Particles: Tracers, AbstractParticleIntegrator, TrajectoryHeun, AdamsBashforth, ParticleIntegratorBuffers,
                  ParticleTraversal, rebuild_traversal!, advect!, restart!, history_depth, interpolate_at_particles!,
                  unwrapped_positions, new_vector_point_values, new_scalar_point_values

include("dns/CloudDNS.jl")
using .CloudDNS: DNS, CloudParticles, DNSState, DNSGenerator, DNSBuffers, supersaturation_at_particles

include("ParcelModels.jl")
using .ParcelModels: ParcelModel

include("StochasticModels.jl")
using .StochasticModels: StationaryLangevin, NonstationaryLangevin

include("SimulationRun.jl")
using .SimulationRun: Simulation, advance!, run!, GlaciationCriterion, current_time, current_step, ParcelRecord, StochasticModelRecord,
                      initial_state, DNSRecord


end # module GBGCloudPhysics
