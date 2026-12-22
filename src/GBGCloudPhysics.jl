"""
    GBGCloudPhysics

Simulations of mixed-phase cloud microphysics: water droplets and ice particles coexisting in a
parcel of moist air, growing and evaporating as they compete for the same water vapor.

Everything in the package is SI: pressures in pascals, temperatures in kelvin, radii in metres and so on.

A cloud simulation is set up from three parts: the conditions, the initial state and the model.

The first part is the conditions, [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions): the reference pressure, temperature and
supersaturation at which the thermodynamic coefficients are evaluated, and the laws of droplet and
ice growth with their multipliers, scaling growth and the vapor sink.

The second part is the initial state: the air, [`GasPhase`](@ref GBGCloudPhysics.State.GasPhase), with its mean supersaturation and
updraft velocity, and the droplets and the ice particles, each population a
[`CondensedPhase`](@ref GBGCloudPhysics.State.CondensedPhase) with its number concentration and radii.

The third part is the model, which decides how the turbulence around the particles is represented:

- the parcel model, [`ParcelModel`](@ref GBGCloudPhysics.Generator.ParcelModel), has no explicit model of the turbulence: the air is
  assumed well mixed, the limit of zero Damköhler number, so every particle sees the parcel-mean
  supersaturation;
- the stochastic models, [`StationaryLangevin`](@ref GBGCloudPhysics.Generator.StationaryLangevin) and [`NonstationaryLangevin`](@ref GBGCloudPhysics.Generator.NonstationaryLangevin), add turbulent
  supersaturation fluctuations along each particle's trajectory, their variance constant in the
  first and evolving in the second;
- the direct numerical simulation, [`DNS`](@ref GBGCloudPhysics.Generator.DNS), resolves the turbulent flow and carries the
  particles through it.

Large-eddy simulation is to come. The same conditions, droplets and ice
can be given to every model; the nonstationary one also needs the initial fluctuations of the air.

A run of a model is built by
[`Simulation(model; conditions, air, droplets, ice)`](@ref GBGCloudPhysics.SimulationRun.Simulation) and driven by
[`run!`](@ref GBGCloudPhysics.SimulationRun.run!) with a callback that is handed the run once at the start and after every
step: it reads the state (what the model advances) and the observables (values stored
between steps), keeps what it wants, and decides when the run stops.
A single step is taken by [`advance!`](@ref GBGCloudPhysics.SimulationRun.advance!).

The modules:

- [`SimulationRun`](@ref GBGCloudPhysics.SimulationRun) — assembling a run and driving it in time.
- [`Thermodynamics`](@ref GBGCloudPhysics.Thermodynamics) — the constants and thermodynamic relations of moist air;
- [`Processes`](@ref GBGCloudPhysics.Processes) — the particle growth laws, with optional curvature, solute and accommodation corrections;
- [`SimulationDomain`](@ref GBGCloudPhysics.SimulationDomain) — the periodic grid a direct numerical simulation lives on;
- [`Observables`](@ref GBGCloudPhysics.Observables) — quantities computed from a state, such as the mean supersaturations, the mean cubed radius and the energy of a resolved flow;
- [`State`](@ref GBGCloudPhysics.State) — the initial state of a run, and the evolving variables: the parcel means, the Langevin models' particles and their fluctuations, or the resolved fields and the particles carried through them;
- [`Cache`](@ref GBGCloudPhysics.Cache) — the observables at the current state, stored for the time stepping and for you to read between steps;
- [`Forcing`](@ref GBGCloudPhysics.Forcing) — the sources that hold a resolved flow's energy or the supersaturation fluctuation's variance;
- [`Generator`](@ref GBGCloudPhysics.Generator) — the conditions, the models, and the right-hand sides: growth rates, the supersaturation sink, the turbulent closure, and the resolved flow with its coupling to the particles;
- [`Propagator`](@ref GBGCloudPhysics.Propagator) — the integration schemes and the step-size control;

The `GBG` part in the name comes from the city of Göteborg (Gothenburg, Sweden), where the primary
development took place.
"""
module GBGCloudPhysics

export thermodynamic_parameters,
       DiffusionalGrowth, KöhlerKelvin, AccommodationCorrection,
       growth_rate, equilibrium_supersaturation, accommodation_factor,
       Conditions, GasPhase, CondensedPhase, Tracers,
       ParcelModel, predicted_stationary_state,
       StationaryLangevin, NonstationaryLangevin,
       DNS,
       IFHeun, IFEuler, RosenbrockW34,
       Simulation, advance!, run!, GlaciationCriterion, every_steps, every_time, current_time, current_step,
       # the hand-run protocol: the state structs, the observables, the generators and their verbs,
       # the caches and their checked reads, the schemes' step, buffers and event location, the
       # step control — everything a hand-written loop needs, as HT exports it
       ParcelState, PhaseSample, LangevinState,
       mean_water_supersaturation, mean_ice_supersaturation,
       supersaturation_invariant, liquid_water_mixing_ratio, ice_water_mixing_ratio, water_content, ice_fraction,
       ParcelGenerator, LangevinGenerator, ConditionalRatesKDE, ConditionalRatesLinear,
       KDEConditionalRates, LinearConditionalRates,
       growth_rates, stage_growth_rates, growth_jacobian, rhs!, fluctuation_transition, noise_correction,
       growth_rhs!, relaxation_rate, noise_amplitude, estimate_closure, fluctuation_sink!, conditional_condensation_rate,
       conditional_deposition_rate, growth_and_conditional_rates!, deposit!,
       LangevinCache, ParcelCache, conditional_condensation_rate_at_droplets, conditional_condensation_rate_at_ice,
       conditional_condensation_rate_at_tracers, conditional_deposition_rate_at_droplets,
       conditional_deposition_rate_at_ice, conditional_deposition_rate_at_tracers,
       AbstractIntegrator, LangevinBuffers, ParcelBuffers, allocate_buffers, step!, order, crosses, land_on_crossing,
       StepController, FixedStep, CFLStep, error_norm, initial_step,
       # the resolved flow of the DNS: the domain, the fields, their forcing, schemes and tracers
       FixedDomain, DealiasingStrategy, TwoThirds, HouLi, PhaseShift, max_retained_wavenumber, max_resolved_wavenumber,
       new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical,
       new_tensor_field_spectral, new_tensor_field_physical, truncate_to_band!,
       kinetic_energy, dissipation, kinetic_energy_and_dissipation, max_speed, vorticity_physical!,
       scalar_variance, scalar_dissipation, scalar_variance_and_dissipation, derivative_skewness, energy_spectrum,
       integral_length, kinetic_energy_and_dissipation_below_scale, taylor_length, kolmogorov_length, kolmogorov_time,
       kolmogorov_velocity, reynolds_box, reynolds_taylor,
       random_solenoidal_velocity_spectral!, random_scalar_spectral!,
       DNSCache, velocity_physical, vorticity_physical, water_supersaturation_fluctuation_physical, velocity_at_droplets_trail, velocity_at_ice_trail, velocity_at_tracers_trail,
       water_supersaturation_at_droplets_trail, water_supersaturation_at_ice_trail,
       AbstractForcing, DeferredForcing, NoForcing, VarianceRescaling, VarianceController, Linear, ConstantPower,
       StochasticOU, StochasticOUState, steady_linear_rate, initial_forcing_state, project_forcing!, prepare_forcing!,
       add_forcing_source!, kinetic_energy_in_box_units, band_energy_fraction,
       prepare!, velocity_rhs!, supersaturation_rhs!,
       velocity_integrating_factor, supersaturation_integrating_factor, finalize!,
       IFLowStorageRK3, IFLowStorageRK4, FieldIntegratorBuffers, recommended_cfl,
       PhaseParticles, AbstractParticleIntegrator, AB,
       ParticleTraversal, rebuild_traversal!, advect!, interpolate_at_particles!,
       unwrapped_positions, new_vector_point_values, new_scalar_point_values,
       ParticleTrail, time_derivative!, time_derivative,
       DNSState, DNSGenerator, DNSBuffers, PhaseBuffers,
       particle_growth_rates!, advance_supersaturation_depletion!,
       # the HDF5 files (methods loaded with the HDF5 package)
       write_simulation, read_simulation, write_state, read_state, write_domain, read_domain, write_forcing, read_forcing

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("Processes.jl")
using .Processes: DiffusionalGrowth, KöhlerKelvin, AccommodationCorrection,
                  growth_rate, equilibrium_supersaturation, accommodation_factor

include("SimulationDomain.jl")
using .SimulationDomain: FixedDomain, DealiasingStrategy, TwoThirds, HouLi, PhaseShift, max_retained_wavenumber, max_resolved_wavenumber,
                         new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical,
                         new_tensor_field_spectral, new_tensor_field_physical, truncate_to_band!, write_domain, read_domain

include("Observables.jl")
using .Observables: mean_water_supersaturation, mean_ice_supersaturation,
                    supersaturation_invariant, liquid_water_mixing_ratio, ice_water_mixing_ratio, water_content, ice_fraction,
                    kinetic_energy, dissipation, kinetic_energy_and_dissipation, max_speed, vorticity_physical!,
                    scalar_variance, scalar_dissipation, scalar_variance_and_dissipation, derivative_skewness, energy_spectrum,
                    integral_length, kinetic_energy_and_dissipation_below_scale, taylor_length, kolmogorov_length, kolmogorov_time,
                    kolmogorov_velocity, reynolds_box, reynolds_taylor

include("State.jl")
using .State: ParcelState, PhaseSample, LangevinState, GasPhase, CondensedPhase, Tracers,
              random_solenoidal_velocity_spectral!, random_scalar_spectral!,
              PhaseParticles, ParticleTraversal, rebuild_traversal!, interpolate_at_particles!,
              unwrapped_positions, new_vector_point_values, new_scalar_point_values,
              ParticleTrail, time_derivative!, time_derivative, DNSState, write_state, read_state

include("Cache.jl")
using .Cache: LangevinCache, ParcelCache, growth_rates, growth_jacobian, conditional_condensation_rate_at_droplets,
              conditional_condensation_rate_at_ice, conditional_condensation_rate_at_tracers,
              conditional_deposition_rate_at_droplets, conditional_deposition_rate_at_ice,
              conditional_deposition_rate_at_tracers, DNSCache, velocity_physical, vorticity_physical, water_supersaturation_fluctuation_physical, velocity_at_droplets_trail, velocity_at_ice_trail, velocity_at_tracers_trail,
                 water_supersaturation_at_droplets_trail, water_supersaturation_at_ice_trail

include("Forcing.jl")
using .Forcing: AbstractForcing, DeferredForcing, NoForcing, VarianceRescaling, VarianceController, Linear, ConstantPower,
                StochasticOU, StochasticOUState, steady_linear_rate, initial_forcing_state, project_forcing!, prepare_forcing!,
                add_forcing_source!, kinetic_energy_in_box_units, band_energy_fraction, write_forcing, read_forcing

include("Generator.jl")
using .Generator: Conditions, ParcelModel, StationaryLangevin, NonstationaryLangevin,
                  ParcelGenerator, LangevinGenerator, ConditionalRatesKDE, ConditionalRatesLinear,
                  KDEConditionalRates, LinearConditionalRates,
                  stage_growth_rates, rhs!, fluctuation_transition, noise_correction, growth_rhs!, relaxation_rate, noise_amplitude,
                  estimate_closure, fluctuation_sink!, conditional_condensation_rate, conditional_deposition_rate, growth_and_conditional_rates!,
                  prepare!, velocity_rhs!, supersaturation_rhs!,
                  velocity_integrating_factor, supersaturation_integrating_factor, finalize!,
                  DNS, DNSGenerator, particle_growth_rates!, advance_supersaturation_depletion!

include("Propagator.jl")
using .Propagator: IFHeun, IFEuler, RosenbrockW34, AbstractIntegrator, LangevinBuffers, deposit!,
                   ParcelBuffers, allocate_buffers, step!, order, crosses, land_on_crossing, StepController, FixedStep, CFLStep,
                   error_norm, initial_step, IFLowStorageRK3, IFLowStorageRK4, FieldIntegratorBuffers, recommended_cfl,
                   AbstractParticleIntegrator, AB, advect!, DNSBuffers, PhaseBuffers

include("SimulationRun.jl")
using .SimulationRun: Simulation, advance!, run!, GlaciationCriterion, every_steps, every_time, current_time, current_step,
                      predicted_stationary_state, write_simulation, read_simulation


end # module GBGCloudPhysics
