# Where each public operation's tested answer comes from (RULE.TEST.ORACLE_INDEPENDENT): every public
# operation that returns a value is classed by how its tests know the answer, and none rests on other
# operations of the package alone. The engine is GBGCodingTools' `TestHarness.oracle_registry`: it
# derives the required set from the package's names, so a new operation fails until it is classed
# here, and it checks that each test file named exists and mentions the operation. That the file
# really checks the operation is read, not computed: whoever adds a row reads the test it names.
#
#   analytic     a closed form derived independently of the package
#   independent  a direct computation written in the test (a sum, a count, a formula, an expected list)
#   property     an invariant that pins the operation without computing it (a round trip, an order)
#   relational   compared only against other package operations; a finding where it is the only check
#   structural   returns metadata or storage, not a value
#
# Standalone: `julia --project=. -e 'include("test/oracle_registry.jl")'`, with GBGCodingTools and
# HDF5 on the load path.
module TestOracleRegistry

using GBGCloudPhysics
import HDF5                             # the checkpoint's methods are the extension's
import GBGCodingTools

const CP = GBGCloudPhysics
const OWNED_MODULES = [CP.Thermodynamics, CP.Processes, CP.SimulationDomain, CP.Observables, CP.State, CP.Cache,
                       CP.Forcing, CP.Generator, CP.Propagator, CP.SimulationRun]

const PROVENANCE = Dict{Symbol, Tuple{Symbol, String}}(
  # ---- the thermodynamic relations ----
  :p_v_w => (:independent, "thermodynamics.jl — the fit of Murphy and Koop (2005) over water, within 1 %"),
  :p_v_i => (:independent, "thermodynamics.jl — the fit of Murphy and Koop (2005) over ice, within 1 %"),
  :L_w   => (:analytic, "thermodynamics.jl — Clausius–Clapeyron, the slope of ln p_v,w differentiated numerically"),
  :L_i   => (:analytic, "thermodynamics.jl — Clausius–Clapeyron, the slope of ln p_v,i differentiated numerically"),
  :ρ_a   => (:independent, "thermodynamics.jl — the tabulated density of dry air at 0 °C and one atmosphere"),
  :ν     => (:independent, "thermodynamics.jl — the published value at 0 °C and one atmosphere, and its scaling with p and T"),
  :ϰ_T   => (:independent, "thermodynamics.jl — the published value at 0 °C and one atmosphere, and its scaling with p and T"),
  :ϰ_q_v => (:independent, "thermodynamics.jl — the published value at 0 °C and one atmosphere, and its scaling with p and T"),
  :ϰ     => (:independent, "thermodynamics.jl — the geometric mean of the two diffusivities"),
  :q_v   => (:independent, "thermodynamics.jl — the vapour's partial pressure over the saturation pressure"),
  :s_w   => (:independent, "thermodynamics.jl — the vapour's partial pressure over the saturation pressure, less one"),
  :s_i   => (:independent, "thermodynamics.jl — the vapour's partial pressure over the saturation pressure, less one"),
  :A_1   => (:analytic, "thermodynamics.jl — the supersaturation differentiated along a dry-adiabatic lift"),
  :A_2_w => (:analytic, "thermodynamics.jl — the supersaturation differentiated along condensation at constant pressure"),
  :A_2_i => (:analytic, "thermodynamics.jl — the supersaturation differentiated along deposition at constant pressure"),
  :A_3_w => (:analytic, "thermodynamics.jl — a droplet's balance of vapour and heat, solved by bisection"),
  :A_3_i => (:analytic, "thermodynamics.jl — an ice particle's balance of vapour and heat, solved by bisection"),
  :A_4   => (:independent, "thermodynamics.jl — the ratio of the two published saturation pressures"),
  :thermodynamic_parameters => (:property, "propagator.jl — bitwise the coefficients of the conditions, each relation with a row of its own above"),

  # ---- the growth law ----
  :growth_rate                => (:analytic, "processes.jl — 2 A_3 s, and the corrected law written out"),
  :accommodation_factor       => (:independent, "processes.jl — r/(r + ℓ) written out"),
  :equilibrium_supersaturation => (:independent, "processes.jl — the Köhler–Kelvin formula written out"),

  # ---- the observables of the condensed water and the supersaturation ----
  :liquid_water_mixing_ratio  => (:independent, "water_content.jl — 4/3 π (ρ_w/ρ_0) n r³ with the numbers written out"),
  :ice_water_mixing_ratio     => (:independent, "water_content.jl — 4/3 π (ρ_i/ρ_0) n r³ with the numbers written out"),
  :water_content              => (:independent, "water_content.jl — the same water per volume, with the numbers written out"),
  :ice_fraction               => (:independent, "water_content.jl — the ratio written out, 0, 1, and nothing condensed"),
  :supersaturation_invariant  => (:independent, "propagator.jl — the budget written out with its multipliers and height"),
  :mean_water_supersaturation => (:property, "propagator.jl — the inverse of the invariant, itself written out there"),
  :mean_ice_supersaturation   => (:independent, "propagator.jl — A_4 (1 + s_w) − 1 with numbers, and the vapour over the ice's saturation pressure"),

  # ---- the observables of the flow ----
  :kinetic_energy        => (:analytic, "observables_analytic.jl — (A² + B² + C²)/4 on u = (A sin y, B sin z, C sin x)"),
  :dissipation           => (:analytic, "observables_analytic.jl — ν(A² + B² + C²)/2 from the vorticity of the same field"),
  :kinetic_energy_and_dissipation  => (:analytic, "observables_analytic.jl — the same pair"),
  :scalar_variance       => (:analytic, "observables_analytic.jl — D²/2 on D sin x"),
  :scalar_dissipation    => (:analytic, "observables_analytic.jl — ϰD² on D sin x"),
  :scalar_variance_and_dissipation => (:analytic, "observables_analytic.jl — the same pair"),
  :energy_spectrum       => (:analytic, "observables_analytic.jl — all of k in the first shell, as a density in two boxes"),
  :integral_length       => (:analytic, "observables_analytic.jl — 3π/4 for a single shell, and a sum by hand"),
  :max_speed             => (:analytic, "observables_analytic.jl — √(A² + B² + C²); of the cache, dns.jl"),
  :derivative_skewness   => (:analytic, "observables_analytic.jl — zero for the single-shell field, odd in the velocity"),
  :kinetic_energy_and_dissipation_below_scale => (:independent, "observables_analytic.jl — plain loops over the modes, and the box means on a finer grid"),
  :kolmogorov_length     => (:independent, "observables_analytic.jl — (ν³/ε)^{1/4} written out"),
  :kolmogorov_time       => (:independent, "observables_analytic.jl — (ν/ε)^{1/2} written out"),
  :kolmogorov_velocity   => (:independent, "observables_analytic.jl — (εν)^{1/4} written out"),
  :taylor_length         => (:independent, "observables_analytic.jl — √(15νu′²/ε) written out"),
  :reynolds_taylor       => (:independent, "observables_analytic.jl — u′λ/ν written out"),
  :reynolds_box          => (:independent, "observables_analytic.jl — (εL)^{1/3} L/ν written out"),

  # ---- the domain and the step ----
  :max_resolved_wavenumber => (:analytic, "observables_analytic.jl — 2/3, 4/5 and 2√2/3 of (N/2)·2π/L"),
  :max_retained_wavenumber => (:analytic, "observables_analytic.jl — 2/3, 1 and 2√2/3 of (N/2)·2π/L"),
  :velocity_integrating_factor        => (:analytic, "observables_analytic.jl — −ντ, and the forcing's rate its own"),
  :supersaturation_integrating_factor => (:analytic, "observables_analytic.jl — −ϰτ, and no other field's forcing"),
  :recommended_cfl       => (:property, "observables_analytic.jl — C κ_max Δx one value under every dealiasing, below the stability limit"),
  :error_norm            => (:analytic, "propagator.jl — √(25/2) for errors of three and four tolerances"),
  :initial_step          => (:property, "propagator.jl — initial_step's step is accepted at the first attempt"),
  :land_on_crossing      => (:analytic, "propagator.jl — the evaporation time r₀²/(2 A_3 |s|)"),
  :crosses               => (:analytic, "propagator.jl — a step of twice the evaporation time crosses, a vanished droplet does not"),
  :order                 => (:property, "dns_fields.jl — the order each scheme converges at"),

  # ---- the right-hand sides ----
  :growth_rates          => (:analytic, "propagator.jl — the closed-form evaporation time from the rate"),
  :stage_growth_rates    => (:property, "propagator.jl — RosenbrockW34, whose stages take it, converges at third order and crosses zero at the closed-form time"),
  :growth_jacobian       => (:independent, "propagator.jl — central differences of the rates, and the phase relaxation rate written out"),
  :relaxation_rate       => (:analytic, "propagator.jl — −1/τ, and −(1/τ + 1/τ_ε) with the dissipation time"),
  :noise_amplitude       => (:analytic, "propagator.jl — √(2σ²/τ), and the variance decaying at 2/τ_ε"),
  :noise_correction      => (:analytic, "propagator.jl — the variance's recursion under a linear sink, second order"),
  :fluctuation_transition => (:analytic, "propagator.jl — the exact Ornstein–Uhlenbeck transition"),
  :estimate_closure      => (:analytic, "propagator.jl — the rates of particles of one radius in closed form"),
  :conditional_condensation_rate => (:analytic, "propagator.jl — 4π (ρ_w/ρ_0) n r A_3 s′ for droplets of one radius"),
  :conditional_deposition_rate   => (:analytic, "propagator.jl — 4π (ρ_i/ρ_0) n r A_3 A_4 s′ for ice of one radius"),
  :conditional_condensation_rate_at_droplets => (:property, "propagator.jl — the estimate, itself in closed form there, at each particle"),
  :conditional_condensation_rate_at_ice      => (:property, "propagator.jl — the estimate, itself in closed form there, at each particle"),
  :conditional_condensation_rate_at_tracers  => (:property, "propagator.jl — the estimate, itself in closed form there, at each particle"),
  :conditional_deposition_rate_at_droplets   => (:property, "propagator.jl — the estimate, itself in closed form there, at each particle"),
  :conditional_deposition_rate_at_ice        => (:property, "propagator.jl — the estimate, itself in closed form there, at each particle"),
  :conditional_deposition_rate_at_tracers    => (:property, "propagator.jl — the estimate, itself in closed form there, at each particle"),

  # ---- the forcing and the stationary state ----
  :steady_linear_rate          => (:independent, "observables_analytic.jl — the rate on the band's modes, zero elsewhere"),
  :kinetic_energy_in_box_units => (:independent, "stationary_model.jl — the model's three values and the interpolation between them"),
  :band_energy_fraction        => (:independent, "stationary_model.jl — the Kolmogorov tail above the band written out"),
  :predicted_stationary_state  => (:independent, "stationary_model.jl — ε = (k/k̃)^{3/2}/L and the scales written out"),

  # ---- what the cache of a direct numerical simulation stores ----
  :velocity_physical      => (:analytic, "dns.jl — a velocity given by formula"),
  :vorticity_physical     => (:analytic, "dns.jl — the curl of that velocity by hand"),
  :water_supersaturation_fluctuation_physical => (:analytic, "dns.jl — a fluctuation given by formula"),
  :velocity_at_droplets_trail => (:analytic, "dns.jl — the formula at droplets on grid points"),
  :velocity_at_ice_trail      => (:analytic, "dns.jl — the formula at ice particles on grid points"),
  :velocity_at_tracers_trail  => (:analytic, "dns.jl — the formula at tracers on grid points"),
  :water_supersaturation_at_droplets_trail => (:analytic, "dns.jl — the mean plus the formula at droplets on grid points"),
  :water_supersaturation_at_ice_trail      => (:analytic, "dns.jl — the mean plus the formula at ice particles on grid points"),

  # ---- a trail of samples ----
  :time_derivative => (:analytic, "particle_trail.jl — exact on polynomials through uneven times, and the order on a sine"),
  :getindex   => (:independent, "particle_trail.jl — `getindex` by offset and `:middle`, against the samples pushed"),
  :iterate    => (:independent, "particle_trail.jl — `iterate` gives the times pushed, oldest first"),
  :length     => (:independent, "particle_trail.jl — the count pushed, at most the capacity"),
  :isempty    => (:independent, "particle_trail.jl — true before the first sample"),
  :firstindex => (:independent, "particle_trail.jl — one less the count, negated"),
  :lastindex  => (:independent, "particle_trail.jl — zero, the newest"),
  :keys       => (:independent, "particle_trail.jl — the offsets written out"),
  :eltype     => (:structural, "the type of a sample"),

  # ---- the run ----
  :current_step => (:independent, "simulation_run.jl — the iterations the test counted"),
  :current_time => (:independent, "simulation_run.jl — the sum of the steps given"),
  :every_steps  => (:independent, "simulation_run.jl — the firing steps written out"),
  :every_time   => (:independent, "simulation_run.jl — the firing times written out"),

  # ---- the checkpoint: round trips ----
  :write_domain     => (:property, "checkpoint.jl — write_domain, which `file[name] = domain` calls, read back equal"),
  :read_domain      => (:property, "checkpoint.jl — reads back what was written"),
  :write_state      => (:property, "checkpoint.jl — write_state, which `file[name] = state` calls, read back bit for bit"),
  :read_state       => (:property, "checkpoint.jl — reads back what was written, bit for bit"),
  :write_forcing    => (:property, "checkpoint.jl — read back with the same parameters"),
  :read_forcing     => (:property, "checkpoint.jl — reads back what was written"),
  :write_simulation => (:property, "checkpoint.jl — the restored run continues bit for bit as the uninterrupted one"),
  :read_simulation  => (:property, "checkpoint.jl — the restored run continues bit for bit as the uninterrupted one"),

  # ---- storage, metadata and display ----
  :new_scalar_field_physical => (:structural, "allocates a field on the domain"),
  :new_scalar_field_spectral => (:structural, "allocates a field on the domain"),
  :new_vector_field_physical => (:structural, "allocates a field on the domain"),
  :new_vector_field_spectral => (:structural, "allocates a field on the domain"),
  :new_tensor_field_physical => (:structural, "allocates a field on the domain"),
  :new_tensor_field_spectral => (:structural, "allocates a field on the domain"),
  :new_scalar_point_values   => (:structural, "allocates the values at a set of particles"),
  :new_vector_point_values   => (:structural, "allocates the values at a set of particles"),
  :allocate_buffers          => (:structural, "allocates a scheme's working storage"),
  :initial_forcing_state     => (:structural, "allocates a forcing's evolving state, or returns nothing"),
  :unwrapped_positions       => (:structural, "returns the particles' stored unwrapped positions"),
  :show                      => (:structural, "a display"),
)

GBGCodingTools.TestHarness.oracle_registry(CP, OWNED_MODULES,
  Dict("operation" => [Dict("name" => String(name), "class" => String(class), "evidence" => evidence)
                       for (name, (class, evidence)) in PROVENANCE]),
  @__DIR__)

end # module TestOracleRegistry
