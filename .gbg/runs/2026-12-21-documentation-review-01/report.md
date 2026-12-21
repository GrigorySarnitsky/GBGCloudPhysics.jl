# Documentation Review — 2026-12-21-documentation-review-01

!!! info "Written by AI, not regularly reviewed"
    This page is written by AI and is not reviewed regularly by a human.

Run `2026-12-21-documentation-review-01` of `GBGCloudPhysics`, by GBGCodingTools 2.9.0, from commit `ce66bd51`.

It ran to the end. It launched 34 agent(s), with the bound readers, and made 1 of 1 fix pass(es). 23 line(s) went to the work queue, under the heading the end-of-turn hook does not count.

| Stage | Pass | Agents | Cache write | Cache read | Input | Output |
|---|---|---|---|---|---|---|
| find | 0 | 16 | 1581360 | 19303244 | 320 | 281150 |
| verify | 1 | 18 | 1215439 | 7869990 | 252 | 87289 |

Tokens, summed from each agent's transcript by `gbg run cost`.

## Not judged — 2

No reader of this package was given what these need. Nothing below says anything about them.

- RULE.DOC.COORD_FREE needs a differential_geometry reader and GBGCloudPhysics declares none, so nobody judges it
- RULE.DOC.ONE_NOTATION's `notation_page` names docs/src/notation.md, which is not a file here

## Findings — 89

### 2026-12-21-documentation-review-01-001  Several formulas leave out the multipliers λ_2 and λ_3, and the law's corrections, that the code applies. The growth_jacobian docstring gives ∂s_w/∂r_ψ² and the diagonal entry −1/τ_phase without λ_2 or λ_3, and introduces k_φ for λ_3 in one place but not the other. The model equations in StationaryLangevin and NonstationaryLangevin state the mean budget and the fluctuation sink without λ_2, and the radius law as the bare 2A_3(⟨s⟩+s′) with neither λ_3 nor a_3(r) and s_K(r). The code computes every one of these with the multipliers and the composed law.

Rule: `RULE.DOC.VERIFIED`.  
Reported by `full`, decided by an agent.

growth_jacobian code: σ_w = -2*(p.λ_2_w*p.A_2_w)*p.ρ_w/p.ρ_0*n_w*r_w*π, multiplied by ∂s_w = λ_3·∂s growth_rate. growth_rhs! and dr²dt apply λ_3*growth_rate(law,…), the full composed law. _sink_coefficients returns λ_2_w A_2_w and λ_2_i A_2_i. The closed form mean_water_supersaturation subtracts λ_2 A_2 q. The DNS docstring's τ_phase formula does include λ_2 λ_3, so the two docstrings give different expressions for the same rate. The same NonstationaryLangevin docstring later writes the law as 2 λ_3 A_3 s.

**Fix.** Put λ_{2,φ} and λ_{3,φ} into each displayed formula. Write the radius law as λ_3·growth_rate(law, A_3, s, r) (or 2λ_3 A_3 a_3(s − s_K)), linking growth_rate. In growth_jacobian use λ_{3,φ} instead of k_φ.

- `src/Generator.jl`:323  (growth_jacobian)
- `src/Generator.jl`:333  (growth_jacobian)
- `src/Generator.jl`:574  (StationaryLangevin)
- `src/Generator.jl`:601  (StationaryLangevin)
- `src/Generator.jl`:738  (NonstationaryLangevin)
- `src/Generator.jl`:758  (NonstationaryLangevin)
- `src/Generator.jl`:774  (NonstationaryLangevin)
- `src/Generator.jl`:783  (NonstationaryLangevin)

### 2026-12-21-documentation-review-01-002  Several prose statements are false of the code. (1) ϰ is called the vapor diffusivity, but the code stores Thermodynamics.ϰ = √(ϰ_T ϰ_q_v), the supersaturation diffusivity; the vapor diffusivity is ϰ_q_v. (2) Processes says the direct numerical simulation is 'to come', but it exists and calls the same growth_rate. (3) Forcing calls ConstantPower 'the velocity default', but DNS takes velocity_forcing as a required keyword with no default. (4) KDEConditionalRates says the rates are zero only outside the grid. The code also sets them to zero inside the grid wherever the tracers' density is ≤ 1e-2. (5) The DNS docstring's second signature leaves out the fft_flags and fft_timelimit keywords that the method accepts.

Rule: `RULE.DOC.VERIFIED`.  
Reported by `full`, decided by an agent.

Conditions inner constructor: Float64(Thermodynamics.ϰ(p, T)). Thermodynamics.ϰ docstring: 'Supersaturation diffusivity … geometric mean of ϰ_T and ϰ_q_v'. particle_growth_rates! calls dr²dt → growth_rate. Propagator.jl: `function DNS(domain::FixedDomain; velocity_forcing, supersaturation_forcing, …)` has no default. _phase_rates: `tail = !(f[k] > 1e-2)` → C[k] = 0. Propagator.jl: `DNS(; grid_points_per_axis, side_length, dealiasing, element_type, array_family = Array, fft_flags = nothing, fft_timelimit = Inf, kwargs...)`.

**Fix.** Call ϰ the supersaturation diffusivity (√(ϰ_T ϰ_q_v)) in Conditions and ARCHITECTURE §1. Remove 'to come' from Processes. Delete 'the velocity default'. State the in-grid tail cutoff of the kernel closure. Add fft_flags and fft_timelimit to DNS's second form.

- `src/Generator.jl`:121  (Conditions)
- `docs/ARCHITECTURE.md`:91  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `src/Processes.jl`:12  (Processes)
- `src/Forcing.jl`:55  (Forcing)
- `src/Generator.jl`:1178  (KDEConditionalRates)
- `src/Generator.jl`:2058  (DNS)
- pass 1: verifier `FIXED`  (commit `0861f0c1`)

### 2026-12-21-documentation-review-01-003  Several glyphs each name more than one concept, and some concepts carry two symbols or names. There is no notation page (the default docs/src/notation.md does not exist) to settle them. κ is the hygroscopicity, the wavenumber and the noise_correction excess. c is the increment's scale in IFHeun but the corrector factor in noise_correction, which IFHeun calls γ_n. k is the kinetic energy, the AB order and (k_φ) the growth multiplier λ_3. G is the conditional sink, the controller gain and the scatter stencil. u is the velocity, the squared radii in RosenbrockW34 and the radius in error_norm. T is the temperature and also a run length. L is the domain side and also the linear operator. α is the particle index and also the decay factor. The phase index is φ (\varphi) in ARCHITECTURE but ϕ (\phi) in the docstrings, where \varphi is the forced scalar. The concentration is n_w in one place and ⟨n_w⟩ in another. The λ's are called 'multipliers' in one place and 'scaling factors' in another.

Rule: `RULE.DOC.ONE_NOTATION`.  
Reported by `full`, decided by an agent.

Every quote below binds the glyph in its own docstring to a different object. The clashes inside one chain matter most: IFHeun and noise_correction link to each other but bind c differently, and DNS uses k for the kinetic energy and AB(k) for its particle scheme.

**Fix.** Add docs/src/notation.md (or set notation_page) and pick one symbol per concept. For example: χ or δ for the noise-correction excess, c_n for the corrector factor in both places, j for the AB order (the DNS docstring already says AB(j)), λ_{3,φ} for the growth multiplier, a symbol other than G for the gain and the stencil, y for r² in RosenbrockW34, r_φ in error_norm, t_run for the run length, \mathcal{L} for the operator, and \phi for the phase index everywhere. Use n_φ without angle brackets, and one word for the λ's.

- `src/Processes.jl`:53  (KöhlerKelvin)
- `src/Generator.jl`:1068  (noise_correction)
- `src/Observables.jl`:388  (kinetic_energy_and_dissipation_below_scale)
- `src/Propagator.jl`:128  (IFHeun)
- `src/Generator.jl`:1057  (noise_correction)
- `src/Propagator.jl`:130  (IFHeun)
- `src/Generator.jl`:315  (growth_jacobian)
- `src/Propagator.jl`:1279  (AB)
- `src/Generator.jl`:2124  (DNS)
- `src/Propagator.jl`:113  (IFHeun)
- `src/Forcing.jl`:757  (VarianceController)
- `src/Generator.jl`:2110  (DNS)
- `src/Propagator.jl`:448  (RosenbrockW34)
- `src/Propagator.jl`:725  (error_norm)
- `src/Generator.jl`:1026  (fluctuation_transition)
- `src/Generator.jl`:2280  (advance_supersaturation_depletion!)
- `src/Forcing.jl`:656  (ConstantPower)
- `src/Propagator.jl`:111  (IFHeun)
- `src/Observables.jl`:64  (mean_cubed_radius)
- `docs/ARCHITECTURE.md`:42  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `src/Generator.jl`:797  (NonstationaryLangevin)
- `src/Forcing.jl`:36  (Forcing)
- `src/Generator.jl`:583  (StationaryLangevin)
- `src/GBGCloudPhysics.jl`:9  (GBGCloudPhysics)
- `src/Generator.jl`:249  (growth_rates)
- `src/Generator.jl`:892  (growth_rhs!)
- `src/Observables.jl`:387  (kinetic_energy_and_dissipation_below_scale)
- `src/Forcing.jl`:254  (steady_linear_rate)
- `src/Forcing.jl`:257  (steady_linear_rate)
- `src/Forcing.jl`:259  (steady_linear_rate)
- `src/Forcing.jl`:262  (steady_linear_rate)
- `src/Forcing.jl`:597  (Linear)
- `src/Forcing.jl`:729  (VarianceController)
- `src/Forcing.jl`:1137  (StochasticOU)
- `src/Forcing.jl`:1140  (StochasticOU)
- `src/Forcing.jl`:1142  (StochasticOU)
- `src/Forcing.jl`:1148  (StochasticOU)
- `src/Forcing.jl`:1247  (StochasticOUState)
- `src/Generator.jl`:1559  (DNSGenerator)
- `src/Generator.jl`:1832  (velocity_integrating_factor)
- `src/Generator.jl`:1836  (velocity_integrating_factor)
- `src/Generator.jl`:1845  (velocity_integrating_factor)
- `src/Generator.jl`:1846  (velocity_integrating_factor)
- `src/Generator.jl`:1893  (supersaturation_rhs!)
- `src/Generator.jl`:1898  (supersaturation_rhs!)
- `src/Generator.jl`:1922  (supersaturation_rhs!)
- `src/Generator.jl`:1923  (supersaturation_rhs!)
- `src/Observables.jl`:281  (dissipation)
- `src/Observables.jl`:284  (dissipation)
- `src/Observables.jl`:289  (dissipation)
- `src/Observables.jl`:290  (dissipation)
- `src/Observables.jl`:291  (dissipation)
- `src/Observables.jl`:297  (dissipation)
- `src/Observables.jl`:300  (dissipation)
- `src/Observables.jl`:382  (kinetic_energy_and_dissipation_below_scale)
- `src/Observables.jl`:383  (kinetic_energy_and_dissipation_below_scale)
- `src/Observables.jl`:468  (vorticity_physical!)
- `src/Observables.jl`:517  (scalar_dissipation)
- `src/Observables.jl`:518  (scalar_dissipation)
- `src/SimulationDomain.jl`:15  (SimulationDomain)
- `src/SimulationDomain.jl`:16  (SimulationDomain)
- `src/SimulationDomain.jl`:262  (FixedDomain)
- `src/State.jl`:244  (random_solenoidal_velocity_spectral!)
- `src/State.jl`:245  (random_solenoidal_velocity_spectral!)
- `src/State.jl`:247  (random_solenoidal_velocity_spectral!)
- `src/State.jl`:292  (random_scalar_spectral!)
- `src/State.jl`:304  (random_scalar_spectral!)
- `src/State.jl`:306  (random_scalar_spectral!)
- `src/Propagator.jl`:122  (IFHeun)
- `src/Cache.jl`:9  (Cache)
- `src/Cache.jl`:72  (growth_rates)
- `src/Cache.jl`:112  (LangevinCache)
- `src/Cache.jl`:189  (growth_rates)
- `src/Cache.jl`:298  (ParcelCache)
- `src/Generator.jl`:256  (growth_rates)
- `src/Generator.jl`:959  (rhs!)
- `src/Generator.jl`:1120  (growth_and_conditional_rates!)
- `src/Generator.jl`:2240  (particle_growth_rates!)
- `src/Processes.jl`:127  (DiffusionalGrowth)
- `src/Processes.jl`:159  (growth_rate)
- `src/Propagator.jl`:658  (land_on_crossing)
- `docs/ARCHITECTURE.md`:29  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:33  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:68  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:72  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:78  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:82  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:85  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:87  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:92  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:98  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:107  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:108  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:116  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:120  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:121  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:127  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:128  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:129  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:134  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:135  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:186  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- `docs/ARCHITECTURE.md`:187  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- `docs/ARCHITECTURE.md`:190  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- `docs/ARCHITECTURE.md`:306  (GBGCloudPhysics — Architecture and Rationale / 4. The modules, and HT's code)
- `docs/ARCHITECTURE.md`:333  (GBGCloudPhysics — Architecture and Rationale / 4. The modules, and HT's code)
- `docs/ARCHITECTURE.md`:338  (GBGCloudPhysics — Architecture and Rationale / 4. The modules, and HT's code)
- `docs/ARCHITECTURE.md`:388  (GBGCloudPhysics — Architecture and Rationale / 5. State: what there is)
- `docs/ARCHITECTURE.md`:452  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:460  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:464  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:487  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:501  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:539  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:548  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:550  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:643  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:644  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:647  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:648  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:677  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:684  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:694  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:717  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:745  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:748  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:858  (GBGCloudPhysics — Architecture and Rationale / 10. Validation and testing)
- `docs/ARCHITECTURE.md`:979  (GBGCloudPhysics — Architecture and Rationale / 12. Open)
- `docs/ARCHITECTURE.md`:1119  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1248  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1293  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1315  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1337  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1347  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1348  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1362  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1397  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1519  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1595  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1689  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1690  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1703  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1727  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1870  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1999  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2000  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2102  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2107  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2108  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2138  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2160  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2184  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2186  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2392  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:3005  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:3006  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:3021  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:3217  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `src/Generator.jl`:550  (StationaryLangevin)
- `src/Generator.jl`:713  (NonstationaryLangevin)
- `src/Generator.jl`:1873  (supersaturation_rhs!)
- `src/Generator.jl`:1891  (supersaturation_rhs!)
- `src/Generator.jl`:1892  (supersaturation_rhs!)
- `src/Generator.jl`:1909  (supersaturation_rhs!)
- `src/Generator.jl`:1924  (supersaturation_rhs!)
- `src/Generator.jl`:1930  (supersaturation_rhs!)
- `docs/ARCHITECTURE.md`:188  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- `docs/ARCHITECTURE.md`:453  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:549  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:2162  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2164  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2168  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2185  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `src/Generator.jl`:551  (StationaryLangevin)
- `src/Generator.jl`:714  (NonstationaryLangevin)
- `src/Forcing.jl`:283  (project_forcing!)
- `src/Forcing.jl`:355  (add_forcing_source!)
- `src/Forcing.jl`:476  (VarianceRescaling)
- `src/Forcing.jl`:669  (ConstantPower)
- `src/Forcing.jl`:718  (VarianceController)
- `src/Forcing.jl`:754  (VarianceController)
- `src/Forcing.jl`:773  (VarianceController)
- `src/Forcing.jl`:1130  (StochasticOU)
- `src/Forcing.jl`:1159  (StochasticOU)
- `src/Generator.jl`:2294  (advance_supersaturation_depletion!)
- `src/Generator.jl`:2295  (advance_supersaturation_depletion!)
- `src/Observables.jl`:495  (scalar_variance)
- `src/Observables.jl`:496  (scalar_variance)
- `src/Observables.jl`:508  (scalar_dissipation)
- `src/Observables.jl`:515  (scalar_dissipation)
- `src/Observables.jl`:520  (scalar_dissipation)
- `src/Observables.jl`:523  (scalar_dissipation)
- `src/Observables.jl`:533  (scalar_variance_and_dissipation)
- `src/Observables.jl`:534  (scalar_variance_and_dissipation)
- `src/Observables.jl`:542  (scalar_variance_and_dissipation)
- `src/State.jl`:289  (random_scalar_spectral!)
- `src/State.jl`:290  (random_scalar_spectral!)
- `src/State.jl`:293  (random_scalar_spectral!)
- `src/Generator.jl`:747  (NonstationaryLangevin)
- `docs/src/index.md`:8  (GBGCloudPhysics.jl)

### 2026-12-21-documentation-review-01-004  Several formulas are written out in more than one docstring instead of being linked to one home. The sink −λ_2w A_2w⟨C_w′|s′⟩ − λ_2i A_2i⟨C_i′|s′⟩ is written in full in fluctuation_sink!, rhs!, conditional_condensation_rate, the Cache conditional_*_at_* accessors and LangevinCache. The mean-budget, ⟨C_φ⟩ and radius-law display blocks are copied word for word into both StationaryLangevin and NonstationaryLangevin. The phase relaxation rate appears in both growth_jacobian and DNS, and the two copies have already drifted: one includes λ and the other does not.

Rule: `RULE.DOC.ONE_HOME`.  
Reported by `full`, decided by an agent.

rhs! states the sink and then says it is 'the same expression fluctuation_sink! applies'. The display block 'The parcel-mean supersaturations … evolve as' occurs twice in Generator.jl. The DNS formula for τ_phase⁻¹ carries λ_2 λ_3, and growth_jacobian's −1/τ_phase does not.

**Fix.** Keep the sink formula in fluctuation_sink! and replace the other copies with a link. Put the shared Langevin equations in one model docstring, or a page section, and link to it from the other. Give τ_phase one home and link to it.

- `src/Generator.jl`:966  (rhs!)
- `src/Generator.jl`:1269  (conditional_condensation_rate)
- `src/Cache.jl`:227  (conditional_condensation_rate_at_droplets)
- `src/Generator.jl`:569  (StationaryLangevin)
- `src/Generator.jl`:733  (NonstationaryLangevin)
- `src/Generator.jl`:2083  (DNS)
- `src/Generator.jl`:315  (growth_jacobian)
- `src/Generator.jl`:316  (growth_jacobian)
- `src/Generator.jl`:573  (StationaryLangevin)
- `src/Generator.jl`:576  (StationaryLangevin)
- `src/Generator.jl`:601  (StationaryLangevin)
- `src/Generator.jl`:737  (NonstationaryLangevin)
- `src/Generator.jl`:740  (NonstationaryLangevin)
- `src/Generator.jl`:758  (NonstationaryLangevin)
- `src/Observables.jl`:76  (mean_water_supersaturation)
- `src/Observables.jl`:132  (mean_ice_supersaturation)
- `src/State.jl`:130  (LangevinState)
- `src/State.jl`:940  (DNSState)
- `src/Generator.jl`:575  (StationaryLangevin)
- `src/Generator.jl`:606  (StationaryLangevin)
- `src/Generator.jl`:739  (NonstationaryLangevin)
- `src/Generator.jl`:763  (NonstationaryLangevin)

### 2026-12-21-documentation-review-01-005  Some module maps leave out exported operation families. State's map omits the descriptions GasPhase, CondensedPhase and Tracers, and its first sentence says there are 'two representations' although DNSState is a third. SimulationRun's map omits predicted_stationary_state and write_simulation/read_simulation. Generator's map omits noise_correction. The maps of Forcing, SimulationDomain and State omit their write_*/read_* HDF5 pairs.

Rule: `RULE.DOC.MODULE_MAP`.  
Reported by `full`, decided by an agent.

Each name is in the module's export list and on its API page, but no linked line names it in the module docstring. For example, State exports GasPhase, CondensedPhase, Tracers, write_state and read_state, and SimulationRun exports predicted_stationary_state, write_simulation and read_simulation.

**Fix.** Add one linked one-line entry for each missing family in each map. Begin State's map with the descriptions and its three states.

- `src/State.jl`:4  (State)
- `src/SimulationRun.jl`:20  (SimulationRun)
- `src/Generator.jl`:19  (Generator)
- `src/Forcing.jl`:67  (Forcing)
- `src/SimulationDomain.jl`:24  (SimulationDomain)
- pass 1: verifier `FIXED`  (commit `ab1cf093`)

### 2026-12-21-documentation-review-01-006  In several docstrings # Fields is not the last section. Examples, the model-equation sections, # References and even # Arguments come after it.

Rule: `RULE.DOC.HOME_ORDER`.  
Reported by `full`, decided by an agent.

ParcelModel, StationaryLangevin, NonstationaryLangevin and DNS put # Examples after # Fields, and StationaryLangevin and NonstationaryLangevin also put their equations section after it. KöhlerKelvin puts # References after # Fields. Simulation and Tracers put # Examples after # Fields. GasPhase and CondensedPhase put # Fields before # Arguments.

**Fix.** Move # Fields to the end of each docstring, after # Arguments, the formula and caveat prose, any examples and # References. Move the equations sections of the Langevin models before the non-prose sections.

- `src/Generator.jl`:446  (ParcelModel)
- `src/Generator.jl`:563  (StationaryLangevin)
- `src/Generator.jl`:727  (NonstationaryLangevin)
- `src/Generator.jl`:2155  (DNS)
- `src/Processes.jl`:58  (KöhlerKelvin)
- `src/SimulationRun.jl`:105  (Simulation)
- `src/State.jl`:1006  (GasPhase)
- `src/State.jl`:1085  (CondensedPhase)
- `src/State.jl`:1157  (Tracers)
- pass 1: verifier `FIXED`  (commit `bd28276b`)

### 2026-12-21-documentation-review-01-007  Docstrings give measured timings and allocation sizes for the kernel closure: ms per stage and per step at several ensemble sizes, a MiB figure and the CPU they were measured on. These belong, dated, in a performance document. The docstring should state the cost by its structure.

Rule: `RULE.DOC.COST_STRUCTURAL`.  
Reported by `full`, decided by an agent.

ConditionalRatesKDE's admonition titled 'The cost' quotes 1.8, 2.8, 4, 5 and 8 ms and 0.4 MiB 'on one core of an AMD Ryzen 7 9800X3D'. The NonstationaryLangevin example says the closure 'costs about 5 ms a step'. The structural statement (query_points × bins kernel evaluations per stage, independent of ensemble size) is already in the Arguments.

**Fix.** Replace the figures with the structure: five readouts of query_points × bins kernel evaluations per stage, independent of ensemble size, plus one O(N) pass per set. Say 'far more costly than ConditionalRatesLinear' in words. Move the dated measurements to a performance document and link to it.

- `src/Generator.jl`:387  (ConditionalRatesKDE)
- `src/Generator.jl`:391  (ConditionalRatesKDE)
- `src/Generator.jl`:705  (NonstationaryLangevin)

### 2026-12-21-documentation-review-01-008  The rendered ARCHITECTURE page cites sources the reader cannot open: a gitignored study file in inspiration/, and 'the notes' as the authority for the package's symbols and for the name AccommodationCorrection and its length r_{A_3}.

Rule: `RULE.CIT.NO_INACCESSIBLE`.  
Reported by `full`, decided by an agent.

docs/ARCHITECTURE.md is copied to docs/src/architecture.md and built into the site. Line 1102 names `inspiration/IT-architecture-study.md` (gitignored). §3 and decision-log entries derive notation from 'the notes', which §3 itself calls 'our gitignored notes'.

**Fix.** Drop the pointer to the gitignored study. Where a symbol or name comes from a published source, cite the paper (Sarnitsky et al. 2025). Otherwise state the convention on its own authority, without referring to the notes.

- `docs/ARCHITECTURE.md`:1102  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2419  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:205  (GBGCloudPhysics — Architecture and Rationale / 3. Conventions and documentation)
- `docs/ARCHITECTURE.md`:217  (GBGCloudPhysics — Architecture and Rationale / 3. Conventions and documentation)
- pass 1: verifier `LINE_ONLY`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-009  Some in-text citations are not author–year. Bassenne et al. is cited twice without a year. The Hairer–Nørsett–Wanner controller is cited to §14 without a year. Rang & Angermann appears without a year in the Propagator map. The chamber intercomparison is cited by its arXiv number with no authors, both in the text and in the §14 reference list.

Rule: `RULE.CIT.STYLE`.  
Reported by `full`, decided by an agent.

The full references exist: Bassenne et al. (2016) and Hairer, Nørsett & Wanner (1993) in §14, and Rang & Angermann (2005) in RosenbrockW34. The intercomparison has authors (Wang et al. 2025, as index.md lists them), but §14 gives none, so it cannot be cited author–year.

**Fix.** Write 'Bassenne et al. (2016)', 'Hairer, Nørsett & Wanner (1993)' and 'Rang & Angermann (2005)'. Give the intercomparison its authors in §14 and cite it as 'Wang et al. (2025)'.

- `src/Forcing.jl`:757  (VarianceController)
- `src/Forcing.jl`:780  (VarianceController)
- `src/Propagator.jl`:27  (Propagator)
- `docs/ARCHITECTURE.md`:626  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:1183  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:137  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:3252  (GBGCloudPhysics — Architecture and Rationale / 14. References)
- `src/Propagator.jl`:755  (StepController)
- pass 1: verifier `FIXED`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-010  rhs! states an aliasing constraint specific to its own arguments in its prose, not in the bullet for its destination argument.

Rule: `RULE.DOC.ALIASING_BULLET`.  
Reported by `full`, decided by an agent.

The sentence '`dstate` must not alias `state`' closes the formula paragraph. The `dstate` bullet under # Arguments says nothing about aliasing.

**Fix.** Move the sentence into the `dstate` bullet: '… must not alias `state`'.

- `src/Generator.jl`:970  (rhs!)
- pass 1: verifier `FIXED`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-011  On the built architecture page, the table of the pieces by model renders 950 px wide in the 816 px article column, so it scrolls horizontally on a 1200 px desktop window. It is the only element on the fourteen pages that scrolls. The rule's headline is no horizontal scroll on the desktop page. Its hand-wrapping clause names signatures and display formulas, not tables, so the defect is the scroll and the fix is a different layout, not aligned/gathered. The width comes from the scheme row's unbreakable code spans across five columns.

Rule: `RULE.TEX.NO_HSCROLL`.  
Reported by `rendered`, decided by an agent.

Measured in headless Chromium at --window-size=1200,900 after KaTeX had rendered: article.content clientWidth 816; this table's scrollWidth 950 against a clientWidth of 816. No other table, pre block or KaTeX display on any listed page has scrollWidth > clientWidth. The widest display formula (Generator page) inks 730 of 788 px, and the widest docstring code line is 87 of 90 characters.

**Fix.** Cut the table to fit 816 px. Either split the scheme cell (for example, move 'particles `AB(k)`' to a row of its own or a footnote, and write `IFLowStorageRK3`/`RK4` once), or transpose it into one short list per model.

- `docs/ARCHITECTURE.md`:174  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- pass 1: verifier `FIXED`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-012  The page names ten modules of the package, and the reader meets several of them (Cache, Generator, Propagator, Forcing, State, SimulationRun) as bare names with no plain-language gloss; what each is for is sent to another page. Read alone, the page cannot tell a cloud physicist which module holds the growth law, the models or the run.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api`, decided by an agent.

The only binding offered is a pointer elsewhere: 'What each module is for is summarised on the Home page'. Names like Generator or Propagator are not field vocabulary and say nothing about cloud physics by themselves.

**Fix.** Give each module a half-line gloss in the page's own words (e.g. Processes: the per-particle growth laws; Generator: the conditions, the models and their right-hand sides; Propagator: the time-stepping schemes; SimulationRun: building and running a simulation), or drop the include-order sentence and let the linked contents list carry the names.

- `docs/src/api.md`:4  (API overview)
- `docs/src/api.md`:11  (API overview)
- pass 1: verifier `FIXED`  (commit `52f9c91e`)

### 2026-12-21-documentation-review-01-013  'dependency layering' is a term of art that is never defined: the page does not say whether a module depends on those before it in the arrow chain or on those after it, so the arrows carry no meaning a first-time reader can recover. 'include order' is likewise package-build vocabulary with no gloss.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api`, decided by an agent.

The sentence asserts that the order 'reflects the dependency layering' and gives no clause saying what the layering is or which way the arrows point.

**Fix.** State it in a clause: 'each module uses only those to its left' (or the reverse, whichever is true), or remove the sentence if the order is not something a user needs.

- `docs/src/api.md`:3  (API overview)
- pass 1: verifier `FIXED`  (commit `52f9c91e`)

### 2026-12-21-documentation-review-01-014  The identifier `p_v_w` is used as the worked example of qualified access but is bound nowhere on the page and, unlike `g` and `ν` in the same sentence, is not linked to its definition, so the reader cannot tell what quantity the example names.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api`, decided by an agent.

`g` and `ν` are linked to their docstrings; `GBGCloudPhysics.Thermodynamics.p_v_w` is a bare code span with no gloss and no link.

**Fix.** Gloss it ('the saturation vapour pressure over water, `GBGCloudPhysics.Thermodynamics.p_v_w`') or link it as `g` and `ν` are.

- `docs/src/api.md`:7  (API overview)
- pass 1: verifier `FIXED`  (commit `52f9c91e`)

### 2026-12-21-documentation-review-01-015  Several docstrings open, or carry a lead sentence, that is a noun phrase or a participle phrase with no main verb: the identity sentences of the module, growth_rates, growth_jacobian and DNSCache, and the 'Stored at the end of each step' lead-ins of LangevinCache and ParcelCache.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Cache`, decided by an agent.

Read aloud, each stops without a predicate: 'The quantities a step computes on the way, kept until the next step, for any callback ...' has no verb of its own; 'The Jacobian of the parcel model's growth with respect to ...' likewise; 'Stored at the end of each step, ...' has no subject.

**Fix.** Give each a subject and verb, e.g. 'The Cache module keeps the quantities a step computes ...'; 'It returns the growth rate ...'; 'The rates are stored at the end of each step ...'.

- `src/Cache.jl`:4  (Cache)
- `src/Cache.jl`:110  (LangevinCache)
- `src/Cache.jl`:297  (ParcelCache)
- `src/Cache.jl`:74  (growth_rates)
- `src/Cache.jl`:82  (growth_jacobian)
- `src/Cache.jl`:382  (DNSCache)
- pass 1: verifier `FIXED`  (commit `ff1bb22d`)

### 2026-12-21-documentation-review-01-016  The symbols of the conditional rates and the supersaturation sink are never bound on the page: $C_\text{w}'$ and $C_\text{i}'$ (the condensation and deposition rate fluctuations, presumably), $\lambda_2$, $A_2$, and their subscripted forms $\lambda_{2,\text{w}}$, $A_{2,\text{w}}$, $\lambda_{2,\text{i}}$, $A_{2,\text{i}}$, which the LangevinCache text also writes unsubscripted as $\lambda_2 A_2$.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Cache`, decided by an agent.

A cold reader meets $\langle C_\text{w}' \mid s_\text{w}' \rangle$ and 'the coefficients $\lambda_2 A_2$' with no plain-language statement of what C, λ_2 or A_2 are; the sink formula then uses a second, subscripted spelling of the same coefficients.

**Fix.** At first use bind them in a clause: C_w' the fluctuation of the condensation rate (per unit mass, in s⁻¹), λ_2 the multiplier of the supersaturation sink, A_2 the supersaturation-equation coefficient of each phase; use one spelling throughout.

- `src/Cache.jl`:113  (LangevinCache)
- `src/Cache.jl`:117  (LangevinCache)
- `src/Cache.jl`:227  (conditional_condensation_rate_at_droplets)
- `docs/ARCHITECTURE.md`:2919  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2923  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:583  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:697  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:865  (GBGCloudPhysics — Architecture and Rationale / 10. Validation and testing)
- `docs/ARCHITECTURE.md`:2338  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2729  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2759  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2927  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2934  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `src/Generator.jl`:2287  (advance_supersaturation_depletion!)
- pass 1: verifier `FIXED`  (commit `ff1bb22d`)

### 2026-12-21-documentation-review-01-017  The keys of the Jacobian's named tuple are never explained: a reader cannot tell which partial derivative ww, wi, iw, ii, h_w and h_i hold.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Cache`, decided by an agent.

The docstring says only 'with respect to the squared radii and the height'; nothing maps ww to the derivative of the droplets' rate with respect to the droplets' squared radius, or says what h_w is.

**Fix.** Bind each key in a clause or a short list, e.g. ww = ∂(d r_w²/dt)/∂r_w², h_w = ∂(d r_w²/dt)/∂h.

- `src/Cache.jl`:336  (growth_jacobian)
- pass 1: verifier `FIXED`  (commit `ff1bb22d`)

### 2026-12-21-documentation-review-01-018  Two terms of the package are used without definition: 'closure' (the estimate of the conditional rates on the nonstationary Langevin model) and 'tracer' / 'empty tracers' (particles that carry a supersaturation fluctuation but no condensate).

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Cache`, decided by an agent.

The module docstring's first use, 'A stationary Langevin run has no closure and no tracers', assumes both; 'the closure estimated at that state' and 'the empty tracers' recur with no clause saying what they are.

**Fix.** Define each in a clause at first use, e.g. 'tracers, air parcels that sample the supersaturation fluctuation and hold no water' and 'the closure, the estimate of the conditional rates from the particle ensemble'.

- `src/Cache.jl`:16  (Cache)
- `src/Cache.jl`:116  (LangevinCache)
- `src/Cache.jl`:590  (velocity_at_droplets_trail)
- pass 1: verifier `FIXED`  (commit `ff1bb22d`)

### 2026-12-21-documentation-review-01-019  'host number' is computing (GPU) jargon left unexplained to a cloud physicist.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Cache`, decided by an agent.

Nothing on the page says the fields may live on a GPU or that 'host' means a number in CPU memory.

**Fix.** Say it plainly: 'a plain number in CPU memory, even when the fields are on a GPU'.

- `src/Cache.jl`:434  (DNSCache)
- pass 1: verifier `FIXED`  (commit `ff1bb22d`)

### 2026-12-21-documentation-review-01-020  Garbled phrases that do not parse: a doubled possessive, a missing possessor before 'own', and a stacked noun pair.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Cache`, decided by an agent.

'the state's radii's' reads as two possessives on one noun; 'at the own fluctuation' lacks the possessor; 'every field cached value' stacks two modifiers with no relation.

**Fix.** 'the means of the radii are read off the state's radii'; 'at each particle's own fluctuation'; 'it sizes every cached field'.

- `src/Cache.jl`:125  (LangevinCache)
- `src/Cache.jl`:115  (LangevinCache)
- `src/Cache.jl`:401  (DNSCache)
- `docs/ARCHITECTURE.md`:1850  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2919  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2923  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- pass 1: verifier `LINE_ONLY`  (commit `ff1bb22d`)

### 2026-12-21-documentation-review-01-021  The wavevector symbol kappa is used in Linear and steady_linear_rate without ever being bound in words: the page binds only its relatives (kappa_0 the fundamental, kappa_c the band's outer limit), and since k is the kinetic energy here, a reader cannot assume the usual k-for-wavevector convention.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Forcing`, decided by an agent.

Linear's docstring writes the net rate A - D|kappa|^2 and binds D but not kappa; steady_linear_rate writes A(kappa) and A(kappa) - D|kappa|^2 and binds D and the integrating factor but not kappa. The StochasticOU sum over kappa also leaves it bare.

**Fix.** Bind it at first use in each docstring, e.g. 'with $\boldsymbol{\kappa}$ the wavevector of the Fourier mode'.

- `src/Forcing.jl`:596  (Linear)
- `src/Forcing.jl`:254  (steady_linear_rate)
- pass 1: verifier `FIXED`  (commit `249e3844`)

### 2026-12-21-documentation-review-01-022  The note under the HDF5 files heading has no subject: it is a fragment, not a sentence.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Forcing`, decided by an agent.

The page's own prose reads 'Available once the `HDF5` package is loaded.' with no subject or finite verb of its own.

**Fix.** Give it a subject, e.g. 'These functions are available once the `HDF5` package is loaded.'

- `docs/src/api/Forcing.md`:35  (Forcing / HDF5 files)
- `docs/src/api/SimulationDomain.md`:38  (SimulationDomain / HDF5 files)
- `docs/src/api/State.md`:48  (State / HDF5 files)
- `src/SimulationDomain.jl`:613  (read_domain)
- `src/SimulationRun.jl`:1181  (read_simulation)
- `src/State.jl`:1324  (read_state)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-023  'Allocation-free at field scale' uses 'field scale' as a term of the package without defining it; to a turbulence reader 'scale' names a physical length, and the meaning (no allocation that grows with the grid's size) is never stated.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Forcing`, decided by an agent.

AbstractForcing's docstring: 'The four run inside the time loop, which is allocation-free at field scale'; nothing on the page says what 'field scale' means.

**Fix.** Say it plainly, e.g. 'allocates no array the size of a field'.

- `src/Forcing.jl`:147  (AbstractForcing)
- pass 1: verifier `FIXED`  (commit `249e3844`)

### 2026-12-21-documentation-review-01-024  The units paragraph uses the code names `s_w`, `var_s_w`, `p_0`, `T_0` and `n` as worked examples before the page binds any of them. A reader can guess that `s_w` is a supersaturation, but nothing says that it is the supersaturation over water rather than over ice. Nothing says that `var_s_w` is the variance of its fluctuations ("a spread" is not a variance), or what `p_0`, `T_0` and `n` stand for beyond the unit their values imply.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-GBGCloudPhysics`, decided by an agent.

This is the page's first paragraph after the identity sentence. None of these names appears in an earlier sentence, and the page binds none of them elsewhere.

**Fix.** Bind each name in plain language where it first appears. For example: "the water supersaturation `s_w`", "the variance `var_s_w` of its fluctuations", "the reference pressure `p_0` and temperature `T_0`" and "the number concentration `n`".

- `docs/src/api/GBGCloudPhysics.md`  — **the text here has moved and was not found again**
- `docs/src/api/GBGCloudPhysics.md`  — **the text here has moved and was not found again**
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-025  The page names "the scaling factors" and, a paragraph later, "their multipliers" (of the growth laws) without saying what they scale or multiply. A reader cannot tell whether the two words name the same quantities.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-GBGCloudPhysics`, decided by an agent.

The units paragraph declares "the scaling factors" dimensionless before any scaling factor has been mentioned. The Conditions sentence then adds "their multipliers" with no gloss.

**Fix.** Define the factors once, where they first appear: say what they multiply (the particle growth rate and the supersaturation sink, for example). Then use one name for them in both places.

- `docs/src/api/GBGCloudPhysics.md`  — **the text here has moved and was not found again**
- `src/GBGCloudPhysics.jl`:14  (GBGCloudPhysics)
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-026  The run paragraph says the callback "reads the state and the observables". Neither term has been introduced at that point. "The state" is described only later, in the module list ("the evolving variables"), and "the observables" also first appears in the module list.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-GBGCloudPhysics`, decided by an agent.

The run paragraph comes before the module list. Until that sentence the page has introduced only the conditions, the descriptions and the model.

**Fix.** Gloss both terms in the sentence. For example: "it reads the state (the variables the model advances) and quantities computed from it". Alternatively, link the two terms to the State and Observables pages.

- `src/GBGCloudPhysics.jl`:30  (GBGCloudPhysics)
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-027  The State entry names "the sampled ensemble" as one model's evolving variables, but the page never says that any model samples an ensemble. The Langevin sentence speaks only of fluctuations "along each particle's trajectory", so a reader cannot tell which model the ensemble belongs to or what is sampled.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-GBGCloudPhysics`, decided by an agent.

The phrase appears in the module list. No earlier sentence mentions an ensemble or sampling.

**Fix.** Say what the ensemble is and which model it belongs to. For example: "the sample of particles, each with its own supersaturation fluctuation, that the Langevin models advance".

- `src/GBGCloudPhysics.jl`:39  (GBGCloudPhysics)
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-028  The Forcing entry describes the forcings as "strategies", a software term the page does not define. The entry does not say what kind of forcing they are (an energy or variance source added to the equations), and "a field's variance" leaves the field unnamed.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-GBGCloudPhysics`, decided by an agent.

The Forcing entry in the module list. "Strategies" appears nowhere else on the page, and the entry does not say which field's variance is meant.

**Fix.** Describe the forcings in physical terms. For example: "the sources that keep the turbulent kinetic energy, or the variance of the supersaturation fluctuation, at a stated level".

- `src/GBGCloudPhysics.jl`:41  (GBGCloudPhysics)
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-029  Two sentences have no main verb. The NonstationaryLangevin docstring opens with a bare noun phrase, and in noise_correction a sentence after the display is a formula followed by an appositive and a relative clause.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Generator`, decided by an agent.

Read aloud, neither one is a sentence. The first is a title set as a sentence. The second opens with a formula and never gets a verb.

**Fix.** 'The Nonstationary Langevin Model (nSLM) is like StationaryLangevin, but ...'; 'Here E[V*] is the predictor's expected variance over the tracers ..., which does not depend on ...'.

- `src/Generator.jl`:648  (NonstationaryLangevin)
- `src/Generator.jl`:1073  (noise_correction)
- pass 1: verifier `FIXED`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-030  The SLM, nSLM and DNS equations use symbols that this page never binds. They are A_1, A_4, the updraft u_vert and the concentrations n_w, n_i (written ⟨n_w⟩ in the Langevin docstrings). The page sends the reader to another page for them instead of binding them.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Generator`, decided by an agent.

On this page u_vert, n_w and n_i are never named, and A_1 and A_4 appear only as bare field names in the Fields section of Conditions. The page itself admits 'parameters not detailed here'. There is also a stray comma between the subject and its verb ('here, are').

**Fix.** After the first display, bind each symbol in one clause: u_vert the parcel's updraft [m/s], n_w and n_i the droplet and ice concentrations [m⁻³], A_1 g u_vert the production of supersaturation by ascent, and A_4 the ratio that converts water to ice supersaturation. Drop the comma before 'are'.

- `src/Generator.jl`:567  (StationaryLangevin)
- `src/Generator.jl`:574  (StationaryLangevin)
- `src/Generator.jl`:2083  (DNS)
- pass 1: verifier `FIXED`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-031  Some symbols are used but never bound. In growth_jacobian, f_φ is defined through k_φ and g_φ, and neither is ever named; k is also the page's symbol for kinetic energy in the DNS docstring. The nSLM variance equation, and the regression slopes of the linear closure, use the unconditional fluctuating rate C_φ', which the page defines only inside a conditional mean. The KDEConditionalRates example calls `closure` and `s`, which are bound nowhere, and on this page `closure` otherwise names the model's keyword, not the estimate.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Generator`, decided by an agent.

A cold reader cannot tell what k_φ and g_φ are, and k already means kinetic energy on this page. C_φ' on its own is never written as C_φ − ⟨C_φ⟩. In the example, `closure` and `s` have no binding.

**Fix.** Bind them in plain language: 'f_φ = d r_φ²/dt, the multiplier λ_3 (k_φ) times the law g_φ', or reuse λ_3. Add 'C_φ' = C_φ − ⟨C_φ⟩' at the first use. In the example, write 'with `estimate` the KDEConditionalRates and `s` a fluctuation' and rename `closure` to `estimate`.

- `src/Generator.jl`:314  (growth_jacobian)
- `src/Generator.jl`:783  (NonstationaryLangevin)
- `src/Generator.jl`:1182  (KDEConditionalRates)
- pass 1: verifier `FIXED`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-032  Several symbols are used before the sentence that binds them. In fluctuation_transition the update rule uses G two sentences before 'The sink G' binds it. The DNSGenerator note uses `û` before any argument list on the page defines it. The nSLM equation writes ⟨C_w' | s_w', t⟩ before the conditional rates are defined, and the definition then drops the t.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Generator`, decided by an agent.

Reading top to bottom, each of these symbols arrives unbound. In the DNSGenerator docstring, `û` is bound only in the velocity_rhs! docstring further down the page.

**Fix.** Bind each at its first use: 'with G the sink from the conditional rates' in the update sentence; 'the stage velocity in spectral representation `û`' in the DNSGenerator note; and a clause after the nSLM display that points ahead to the definition, written in the same notation.

- `src/Generator.jl`:1012  (fluctuation_transition)
- `src/Generator.jl`:1544  (DNSGenerator)
- `src/Generator.jl`:774  (NonstationaryLangevin)
- pass 1: verifier `LINE_ONLY`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-033  Package terms of art are used without definition: a particle's 'trail' (and 'the trails fill'), a forcing's 'level', the 'cache' a step reads its rates off, and 'the parcel solution'.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Generator`, decided by an agent.

A cloud physicist does not know what is sampled on a 'trail', what a 'level' is (it is explained only later, in the k, ε and var_s_w arguments), what the 'cache' holds, or what object 'the parcel solution' refers to.

**Fix.** Define each in a clause at its first use. Trail: 'the velocity and supersaturation each particle met at its last steps'. Level: 'the stationary k, ε or variance a forcing holds'. Cache: 'the values stored at the end of the last step', or link to its page. For 'the parcel solution', say what interpolates, or drop the clause.

- `src/Generator.jl`:2068  (DNS)
- `src/Generator.jl`:2094  (DNS)
- `src/Generator.jl`:1297  (fluctuation_sink!)
- `src/Generator.jl`:897  (growth_rhs!)
- `src/Generator.jl`:254  (growth_rates)
- pass 1: verifier `LINE_ONLY`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-034  The Conditions docstring defines λ_3_w and λ_3_i as 'dimensionless multipliers'. growth_rates and growth_rhs! call the same quantity 'the growth scaling factor of its process', a term the page never defines, so a cold reader cannot tell it is λ_3.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Generator`, decided by an agent.

Neither 'growth scaling factor' nor 'process' is defined on the page. The quantity they stand for already has a name and a symbol here: λ_3, the multiplier.

**Fix.** Write 'the multiplier λ_3_w or λ_3_i of the conditions times the constitutive growth_rate of its law'.

- `src/Generator.jl`:248  (growth_rates)
- `src/Generator.jl`:892  (growth_rhs!)
- pass 1: verifier `FIXED`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-035  The type docstrings of KDEConditionalRates and LinearConditionalRates show only the bare type name where a type docstring should lead with its constructor.

Rule: `RULE.DOC.RETURNS`.  
Reported by `withheld@api-Generator`, decided by an agent.

The signature blocks read just `KDEConditionalRates` and `LinearConditionalRates`. Every other type on the page shows its constructor call.

**Fix.** Show the constructor signature, for example `KDEConditionalRates(tracers, droplets, ice, droplets_joint, ice_joint, h_tracers, h_w, h_i, grid, C_w, C_i)` and `LinearConditionalRates(slope_w, slope_i)`. If users are not meant to build these, say in the first sentence that estimate_closure is the only constructor.

- `src/Generator.jl`:1173  (KDEConditionalRates)
- `src/Generator.jl`:1215  (LinearConditionalRates)
- pass 1: verifier `FIXED`  (commit `5b5acbb2`)

### 2026-12-21-documentation-review-01-036  The cloud-physics docstrings open with a noun phrase that has no main verb, where the flow docstrings on the same page open with 'The function measures/computes ...'. Each opening reads as a heading followed by a formula, not as a sentence.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Observables`, decided by an agent.

mean_water_supersaturation: 'The parcel-mean supersaturation over water at the height `h` [m], reconstructed from ... :' then a display; supersaturation_invariant, mean_ice_supersaturation, liquid_water_mixing_ratio, ice_water_mixing_ratio, water_content and ice_fraction follow the same pattern. kinetic_energy, by contrast, opens 'The function measures the turbulent kinetic energy ...'.

**Fix.** Give each opening a verb, e.g. 'Return the parcel-mean supersaturation over water at the height h, reconstructed from ...' or 'The function computes ...'.

- `src/Observables.jl`:72  (mean_water_supersaturation)
- `src/Observables.jl`:105  (supersaturation_invariant)
- `src/Observables.jl`:132  (mean_ice_supersaturation)
- `src/Observables.jl`:143  (liquid_water_mixing_ratio)
- `src/Observables.jl`:164  (ice_water_mixing_ratio)
- `src/Observables.jl`:191  (water_content)
- `src/Observables.jl`:202  (ice_fraction)
- pass 1: verifier `FIXED`  (commit `49f51301`)

### 2026-12-21-documentation-review-01-037  The phrase 'computed with in the floating-point type' is garbled. Either 'with' is stray or the object of 'with' is missing, so the sentence does not parse.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Observables`, decided by an agent.

The sentence reads: 'The coefficients are read off `conditions` (a Conditions) and computed with in the floating-point type of `s_w_inv`.'

**Fix.** '... and computed in the floating-point type of `s_w_inv`.'

- `src/Observables.jl`:86  (mean_water_supersaturation)
- pass 1: verifier `FIXED`  (commit `49f51301`)

### 2026-12-21-documentation-review-01-038  The supersaturation-budget formulas use the symbols A_1, A_{2,w}, A_{2,i}, λ_{2,w}, λ_{2,i} and u_vert, and the page never binds them in words. A reader is told only that 'the coefficients are read off conditions', and does not learn that A_1 g is the lift coefficient (supersaturation gained per metre of ascent), that A_2 converts condensed mixing ratio into supersaturation depletion, or what the λ_2 multipliers are. u_vert is suggested by 'in a steady updraft' but never named as the updraft speed. A_4, in contrast, is bound in words.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Observables`, decided by an agent.

mean_water_supersaturation's display ⟨s_w⟩ = s_{w,inv} + A_1 g h − λ_{2,w} A_{2,w} q_w − λ_{2,i} A_{2,i} q_i, and the same display in supersaturation_invariant; no sentence on the page says what A_1, A_2 or λ_2 is.

**Fix.** After the display, bind each symbol in a clause, e.g. 'A_1 g the supersaturation an adiabatic ascent of one metre produces, A_{2,w}, A_{2,i} the supersaturation one kg/kg of condensed water or ice removes, λ_{2,w}, λ_{2,i} the conditions' multipliers on that sink (1 by default), u_vert the updraft speed', and link the Thermodynamics functions.

- `src/Observables.jl`:82  (mean_water_supersaturation)
- `src/Observables.jl`:81  (mean_water_supersaturation)
- `src/Observables.jl`:110  (supersaturation_invariant)
- pass 1: verifier `FIXED`  (commit `49f51301`)

### 2026-12-21-documentation-review-01-039  The page leans on 'the normalized inner product' and 'the normalized convention' to fix how field and spectral-coefficient reductions are scaled, and never says what the normalization is. It might be a division by the number of grid points, or Fourier coefficients scaled so that the sum of |û|² equals the mean of |u|². The coefficient formulas in kinetic_energy_and_dissipation_below_scale (k(l) = ½ Σ_κ [1 − W_l²] |û_κ|²) hold only under one such convention, so a reader cannot check them or use them on their own coefficients.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Observables`, decided by an agent.

kinetic_energy: '... as ½⟨u,u⟩ with the normalized inner product'; dissipation and scalar_variance repeat the phrase; below_scale: 'the sums in the normalized convention of kinetic_energy'. No sentence states the convention.

**Fix.** State the convention once at its first use in kinetic_energy, e.g. '⟨f, g⟩ = N⁻³ Σ_x f·g on the grid, equivalently Σ_κ f̂*·ĝ with coefficients normalized so that Σ_κ |f̂_κ|² = ⟨|f|²⟩', and let later uses refer back to it.

- `src/Observables.jl`:231  (kinetic_energy)
- `src/Observables.jl`:388  (kinetic_energy_and_dissipation_below_scale)
- pass 1: verifier `FIXED`  (commit `49f51301`)

### 2026-12-21-documentation-review-01-040  Six docstrings say 'The arguments run from the largest scale to the smallest', and the sentence carries a convention the page never explains. It is unclear what scale a viscosity or a kinetic energy has, why that ordering matters, or what it is for. On a cold read the sentence states an argument-order rule defined somewhere else.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Observables`, decided by an agent.

The sentence appears verbatim in taylor_length (kinetic_energy, dissipation, viscosity), kolmogorov_length, kolmogorov_time, kolmogorov_velocity and reynolds_box (side_length, dissipation, viscosity), and reynolds_taylor. Nothing on the page says which scale each argument stands for.

**Fix.** Either drop it (the Arguments list already gives the order) or say what it means, e.g. 'The arguments are ordered from the large-scale quantity (L or k) to the dissipative ones (ε, then ν).'

- `src/Observables.jl`:759  (reynolds_box)
- `src/Observables.jl`:794  (reynolds_taylor)
- `src/Observables.jl`:829  (taylor_length)
- `src/Observables.jl`:851  (kolmogorov_length)
- `src/Observables.jl`:872  (kolmogorov_time)
- `src/Observables.jl`:892  (kolmogorov_velocity)
- pass 1: verifier `FIXED`  (commit `49f51301`)

### 2026-12-21-documentation-review-01-041  The module docstring says the DNS is measured on its 'resolved velocity and supersaturation fields', and from then on the page speaks only of 'the scalar' φ (scalar_variance, scalar_dissipation, scalar_variance_and_dissipation). It never says that this scalar is the supersaturation, or its fluctuation about the mean, so a cloud physicist cannot tell whether scalar_variance(φ̂) is the variance of s_w′.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Observables`, decided by an agent.

'A direct numerical simulation is measured on its resolved velocity and supersaturation fields:' followed by 'kinetic_energy, scalar_variance — the turbulent kinetic energy and the scalar variance'. scalar_variance says only 'the scalar field `φ` (for a mean-zero φ)'.

**Fix.** Bind the scalar once, e.g. in the module docstring: 'the scalar φ, in a cloud run the supersaturation fluctuation s_w′ about the mean', and say that a supersaturation variance is scalar_variance of that field.

- `src/Observables.jl`:18  (Observables)
- `src/Observables.jl`:495  (scalar_variance)
- pass 1: verifier `FIXED`  (commit `49f51301`)

### 2026-12-21-documentation-review-01-042  The page's opening and identity sentences are noun phrases with no main verb. The module's first sentence is the clearest case: it is a whole prose sentence, not a docstring's identity line, and it lists what the module holds without saying anything about it. The same verbless form opens the docstrings of the three types and the three functions.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Processes`, decided by an agent.

'The rate laws by which water is exchanged ...: today the law of diffusional particle growth, and collection kernels once collisions are described.' has no finite verb in its main clause. 'Diffusional growth law for a single condensed-phase particle, assembled from optional corrections.' and the other identity lines below are fragments too. In each the only verbs are in subordinate or relative clauses.

**Fix.** Give each one a verb, for example 'This module holds the rate laws by which water is exchanged between the phases of a cloud: today the law of diffusional particle growth, and collection kernels once collisions are described.' and '`DiffusionalGrowth` is the diffusional growth law of a single condensed-phase particle, assembled from optional corrections.' The other identity sentences can be fixed the same way.

- `src/Processes.jl`:4  (Processes)
- `src/Processes.jl`:124  (DiffusionalGrowth)
- `src/Processes.jl`:45  (KöhlerKelvin)
- `src/Processes.jl`:99  (AccommodationCorrection)
- `src/Processes.jl`:159  (growth_rate)
- `src/Processes.jl`:35  (equilibrium_supersaturation)
- `src/Processes.jl`:90  (accommodation_factor)
- `docs/ARCHITECTURE.md`:54  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:55  (GBGCloudPhysics — Architecture and Rationale / 1. What this models)
- `docs/ARCHITECTURE.md`:449  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:525  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:633  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:1298  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1312  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1367  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1369  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1370  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1506  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2594  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2595  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- pass 1: verifier `FIXED`  (commit `23782bed`)

### 2026-12-21-documentation-review-01-043  Several symbols are used without ever being bound on the page. (1) In the formula for the Kelvin length, $T_0$ is never introduced, and neither are $R_\text{v}$ and $\rho_\text{w}$. Only $\sigma_\text{w}$ is glossed. $T_0$ in particular is the package's own reference temperature, not standard notation. (2) The first argument `model` in the signatures of `equilibrium_supersaturation` and `accommodation_factor` is never named in the prose. A reader has to infer from 'Passing `nothing`' and the 'see' link that it is a `KöhlerKelvin` or `AccommodationCorrection` (or `nothing`). (3) The suffixes `_w` and `_i` on the four multipliers are never said to mean water (droplets) and ice.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Processes`, decided by an agent.

'$r_\sigma = 2 \sigma_\text{w} / (R_\text{v} \rho_\text{w} T_0)$ [m], with $\sigma_\text{w}$ the surface tension of water' glosses $\sigma_\text{w}$ only. The signatures 'equilibrium_supersaturation(model, r)' and 'accommodation_factor(model, r)' are followed by prose that binds `r` but never `model`. The page uses '`λ_3_w`, `λ_3_i`, `λ_2_w`, `λ_2_i`' but defines only $\lambda_3$ and $\lambda_2$.

**Fix.** Write 'with $\sigma_\text{w}$ the surface tension of water, $R_\text{v}$ the gas constant of water vapor, $\rho_\text{w}$ the density of liquid water and $T_0$ the reference temperature'. Add 'for the correction `model` (a `KöhlerKelvin`, or `nothing`)' and the matching phrase for `AccommodationCorrection`. Add '(`_w` for the droplets, `_i` for the ice)' after the four multipliers.

- `src/Processes.jl`:62  (KöhlerKelvin)
- `src/Processes.jl`:33  (equilibrium_supersaturation)
- `src/Processes.jl`:88  (accommodation_factor)
- `src/Processes.jl`:134  (DiffusionalGrowth)
- pass 1: verifier `FIXED`  (commit `23782bed`)

### 2026-12-21-documentation-review-01-044  Identity sentences without a verb: many docstrings on the page open with a bare noun phrase (often extended by a colon or dash) rather than a sentence, while other docstrings on the same page were written as sentences ('This is the ...', 'The function returns ...').

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Propagator`, decided by an agent.

Each quoted opening has no finite verb: it names the object but never says it is anything. Other docstrings on this page ('This is the supertype of the time-stepping schemes.', 'This is the per-step storage of a DNS.') show the sentence form.

**Fix.** Give each opening a verb, e.g. 'IFHeun is the two-stage integrating-factor Heun scheme, the default.', 'This is the order of accuracy a scheme declares.', 'This function returns the tolerance-weighted norm of ...'.

- `src/Propagator.jl`:4  (Propagator)
- `src/Propagator.jl`:109  (IFHeun)
- `src/Propagator.jl`:165  (IFEuler)
- `src/Propagator.jl`:433  (RosenbrockW34)
- `src/Propagator.jl`:178  (LangevinBuffers)
- `src/Propagator.jl`:484  (ParcelBuffers)
- `src/Propagator.jl`:471  (order)
- `src/Propagator.jl`:816  (FixedStep)
- `src/Propagator.jl`:828  (CFLStep)
- `src/Propagator.jl`:721  (error_norm)
- `src/Propagator.jl`:750  (StepController)
- `src/Propagator.jl`:846  (initial_step)
- pass 1: verifier `FIXED`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-045  The cost statements closing the scheme docstrings are verbless fragments, and IFEuler's closing clause has no subject or verb either.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Propagator`, decided by an agent.

'Two evaluations of the growth law ... per step;' and 'One evaluation of the growth law per step, and no predictor array in the workspace' state no predicate; 'the scheme to compare the default against, and adequate when ...' hangs off a semicolon with no verb.

**Fix.** Write them as sentences: 'A step evaluates the growth law (and the closure) twice; the workspace holds ...', 'A step evaluates the growth law once and needs no predictor array ...; IFEuler is the scheme to compare the default against, and it is adequate when ...', 'A step evaluates the growth law twice beyond ...; the scheme needs no workspace arrays.'

- `src/Propagator.jl`:156  (IFHeun)
- `src/Propagator.jl`:167  (IFEuler)
- `src/Propagator.jl`:169  (IFEuler)
- `src/Propagator.jl`:460  (RosenbrockW34)
- pass 1: verifier `FIXED`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-046  Symbols are used with no binding at their first use on the page: $A_3$ and $s$ in the module docstring; $h$, $u_\text{vert}$ and the display's bare $s$ (against the $s_\text{w}'$ just named) in IFHeun and step!; the tableau coefficients $\gamma$, $c_i$, $a_{ij}$, $c_{ij}$, $d_i$, $b_i$, $\tilde b_i$ in RosenbrockW34; $\phi$, $u_\phi$, $e_\phi$ in error_norm; $\Delta x$ in CFLStep, where $\boldsymbol{u}$ also silently changes meaning from the squared radii (RosenbrockW34) to the velocity.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Propagator`, decided by an agent.

A reader of the module docstring meets 'the uncorrected law's rate $2 A_3 s$' with no statement of what $A_3$ is. IFHeun binds F, G, alpha, b, eta, c and gamma_n but not the height or updraft in 'its height $h + u_\text{vert} \Delta t$', and its display steps $s$ while the sentence before names $s_\text{w}'$. RosenbrockW34's display uses its method coefficients without saying they are the tableau's. CFLStep uses $\Delta x$, bound only much later in recommended_cfl, and reuses $\boldsymbol{u}$, which RosenbrockW34 bound as $(r_\text{w}^2, r_\text{i}^2)$.

**Fix.** Bind each at first use: '$A_3$ the growth coefficient and $s$ the supersaturation'; '$h$ the height the parcel has risen and $u_\text{vert}$ the updraft'; write $s'$ consistently or say $s$ stands for $s_\text{w}'$; 'with $\gamma$, $a_{ij}$, $c_{ij}$, $b_i$, $\tilde b_i$, $c_i$, $d_i$ the method's coefficients'; '$\phi$ running over the droplets and the ice, $u_\phi$ the radius, $e_\phi$ its error'; '$\Delta x$ the grid spacing and $\boldsymbol{u}$ the velocity'.

- `src/Propagator.jl`:8  (Propagator)
- `src/Propagator.jl`:127  (IFHeun)
- `src/Propagator.jl`:114  (IFHeun)
- `src/Propagator.jl`:304  (step!)
- `src/Propagator.jl`:438  (RosenbrockW34)
- `src/Propagator.jl`:728  (error_norm)
- `src/Propagator.jl`:828  (CFLStep)
- `docs/ARCHITECTURE.md`:618  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:1086  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1134  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1192  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- pass 1: verifier `FIXED`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-047  The Langevin docstrings use the package's own terms without defining them: 'conditional-rate sink' and 'conditional rates', 'closure' / 'nonstationary closure', 'the stationary model' and 'the nonstationary model', 'tracers', and 'the uncorrected law'.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Propagator`, decided by an agent.

The module docstring and IFHeun name 'the conditional-rate sink' and step! names 'the conditional rates `cache` holds', but nothing on the page says what is conditioned on what (the mean condensation rate conditioned on the local fluctuation). 'Closure' appears in IFHeun and step! with no clause. 'Stationary model'/'nonstationary model' are used as if known. 'The tracers of the nonstationary model' are never said to be samples of the air carrying only a fluctuation. 'The uncorrected law' is only inferred later from 'once a curvature correction is composed in'.

**Fix.** Define each at first use in a clause, or @ref-link it: e.g. 'the conditional-rate sink $G$, the depletion of a fluctuation by the mean condensation and deposition rates conditioned on that fluctuation'; 'the closure, the estimate of those conditional rates from the ensemble'; 'the stationary model, whose fluctuations relax to a fixed variance, and the nonstationary model, whose variance decays'; 'tracers, samples of the air carrying a fluctuation and no particle'; 'the uncorrected law, diffusional growth without curvature, solute or kinetic corrections'.

- `src/Propagator.jl`:16  (Propagator)
- `src/Propagator.jl`:113  (IFHeun)
- `src/Propagator.jl`:132  (IFHeun)
- `src/Propagator.jl`:139  (IFHeun)
- `src/Propagator.jl`:300  (step!)
- `src/Propagator.jl`:149  (IFHeun)
- pass 1: verifier `LINE_ONLY`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-048  The bookkeeping and DNS docstrings use the package's own terms without defining them: 'the cache' and 'the observables' it stores, the verb 'deposit' and 'the particle deposit!', a particle's 'trail', 'the empty tracers', and what a particle 'scatters'.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Propagator`, decided by an agent.

The module docstring says deposit! will 'store the observables at the new state' with no account of which observables; IFHeun says rates are 'stored in the cache' before any cache is introduced. PhaseBuffers speaks of s_w 'extrapolated along the particle's trail' before AB says anything about trails, and AB only names them by example. 'The empty tracers' (AbstractParticleIntegrator, advect!) is never glossed (tracers with no condensate?). advect! refers to 'the particle deposit!', but the only deposit! on the page is the 0-D deposit!(cache, state, generator). 'What each particle scatters' is never said to be the water it takes up, spread onto the grid.

**Fix.** Bind each term in a clause at first use: 'the cache, the stored values the next step reads'; 'a trail, the samples of the velocity and supersaturation at a particle at the last few instants'; 'the tracers, fluid points that carry no condensate'; 'scatters, spreads onto the grid the water the particle took up'; and either document the DNS deposit! method on this page or say where it is.

- `src/Propagator.jl`:38  (Propagator)
- `src/Propagator.jl`:126  (IFHeun)
- `src/Propagator.jl`:1509  (PhaseBuffers)
- `src/Propagator.jl`:1271  (AbstractParticleIntegrator)
- `src/Propagator.jl`:1416  (advect!)
- `src/Propagator.jl`:1511  (PhaseBuffers)
- pass 1: verifier `LINE_ONLY`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-049  Types are named in code spans with no link and no gloss: `ScalarPointValues`, `PointSet`, `ScalarBuffers`. A reader of this page cannot tell what they are or where they come from.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Propagator`, decided by an agent.

PhaseBuffers' fields read 'a `ScalarPointValues`' and 'a `PointSet`', and FieldIntegratorBuffers 'a `ScalarBuffers`'; nothing on the page links or describes any of the three, while every other type on the page is linked.

**Fix.** Link each to its documentation (in GBGPeriodicFields or wherever it is defined) or say in plain words what it holds (one value per particle; a set of positions).

- `src/Propagator.jl`:1511  (PhaseBuffers)
- `src/Propagator.jl`:1513  (PhaseBuffers)
- `src/Propagator.jl`:932  (FieldIntegratorBuffers)
- pass 1: verifier `LINE_ONLY`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-050  The parcel scheme's step! has no stated result on the page, and the page states three different results. step! documents only the Langevin signature ('It returns `state`.'); AbstractIntegrator says the parcel step! returns 'its error estimate'; crosses says `squared_radii` is 'the working-variable tuple step! returns'; error_norm says `error` is 'the tuple step! returns'; land_on_crossing speaks of 'the raw $r^2$ that step returned'.

Rule: `RULE.DOC.RETURNS`.  
Reported by `withheld@api-Propagator`, decided by an agent.

The only home for step! on the page shows the Langevin signature and 'It returns `state`.' Several other docstrings then rely on a parcel step! result (an error estimate and squared radii) that nothing states.

**Fix.** Document the parcel method of step! in its own docstring, with a 'Returns' sentence for the result: the embedded error estimate and the raw squared radii. Make AbstractIntegrator, crosses and error_norm agree with it.

- `src/Propagator.jl`:100  (AbstractIntegrator)
- `docs/src/api/Propagator.md`  (step!)  — **the text here has moved and was not found again**
- `src/Propagator.jl`:632  (crosses)
- `src/Propagator.jl`:668  (land_on_crossing)
- pass 1: verifier `FIXED`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-051  allocate_buffers carries the arrow '-> LangevinBuffers', but the signature does not fix that type: the same docstring says the parcel scheme's workspace is a ParcelBuffers, and FieldIntegratorBuffers says it is built by allocate_buffers(scheme, domain; scalar), a method this page never documents.

Rule: `RULE.DOC.RETURNS`.  
Reported by `withheld@api-Propagator`, decided by an agent.

Under the rule, a signature carries an arrow only where the signature fixes the return type. Here the result depends on `scheme`, as the text itself says ('its workspace is the ParcelBuffers').

**Fix.** Drop the arrow and add a sentence: 'Returns the scheme's workspace: a LangevinBuffers for IFHeun or IFEuler, a ParcelBuffers for RosenbrockW34, a FieldIntegratorBuffers for a field scheme.' Document the (scheme, domain; scalar) method beside it.

- `src/Propagator.jl`:207  (allocate_buffers)
- `src/Propagator.jl`:920  (FieldIntegratorBuffers)
- pass 1: verifier `LINE_ONLY`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-052  Three type docstrings lead with the bare type name instead of a constructor: LangevinBuffers, ParcelBuffers and FieldIntegratorBuffers each open with a signature block holding only the name. DNSBuffers and PhaseBuffers on the same page lead with their constructors.

Rule: `RULE.DOC.RETURNS`.  
Reported by `withheld@api-Propagator`, decided by an agent.

The rule says a type docstring leads with its constructor. ParcelBuffers lists the fields start, stage and landed, yet shows no ParcelBuffers(start, stage, landed). The other two show no call form either.

**Fix.** Lead each with its constructor signature, e.g. 'ParcelBuffers(start, stage, landed)'. Where the type is meant to be built only through allocate_buffers, show that call form as the lead.

- `src/Propagator.jl`:178  (LangevinBuffers)
- `src/Propagator.jl`:485  (ParcelBuffers)
- `src/Propagator.jl`:919  (FieldIntegratorBuffers)
- pass 1: verifier `FIXED`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-053  crosses opens with a question and never says what the function returns: a Bool, or which phase crossed.

Rule: `RULE.DOC.RETURNS`.  
Reported by `withheld@api-Propagator`, decided by an agent.

'Did a parcel step from `start` ... carry a phase through complete evaporation?' names no result. The signature has no arrow and there is no 'Returns' sentence.

**Fix.** State it: 'Returns `true` when a phase present at the start ($r > 0$) came out with $r^2 \le 0$.' Or add '-> Bool' to the signature.

- `src/Propagator.jl`:631  (crosses)
- pass 1: verifier `FIXED`  (commit `f21fa04e`)

### 2026-12-21-documentation-review-01-054  Sentences that lack or mis-inflect their verb: a plural subject 'It keeps ... and zero the rest' (should be 'zeroes'), an example caption that is a verbless fragment, and a gapped clause whose second half has no verb.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-SimulationDomain`, decided by an agent.

In TwoThirds the subject 'It' takes 'keeps' and then 'zero', which does not agree; the Examples caption of FixedDomain names two boxes without a verb; in max_resolved_wavenumber 'the energy there numerical residue' drops the verb.

**Fix.** '... and zeroes the rest'; 'The first builds a 19.2 cm box with 3 mm cells; the second keeps a wider band on the same grid:'; '... and the energy there is numerical residue.'

- `src/SimulationDomain.jl`:64  (TwoThirds)
- `src/SimulationDomain.jl`:231  (FixedDomain)
- `src/SimulationDomain.jl`:446  (max_resolved_wavenumber)
- pass 1: verifier `FIXED`  (commit `249e3844`)

### 2026-12-21-documentation-review-01-055  The FFT-planner arguments of FixedDomain name `FieldTransformPlans` before the page says what it is (it is bound only later, in the Fields section, as a GBGPeriodicFields object), refer to 'the planner warning' that 'gives figures' which a cold reader cannot identify, and leave `fft_timelimit` without its meaning or unit.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-SimulationDomain`, decided by an agent.

The argument bullet is read before the Fields section that introduces the GBGPeriodicFields types; 'gives figures' names no quantity; the time limit's unit (seconds of planning) is never stated.

**Fix.** Bind it at first use: 'forwarded to the transform plans (GBGPeriodicFields' `FieldTransformPlans`)'; say what the warning reports; state that `fft_timelimit` is the planner's time budget in seconds.

- `src/SimulationDomain.jl`:222  (FixedDomain)
- `src/SimulationDomain.jl`:225  (FixedDomain)
- pass 1: verifier `FIXED`  (commit `249e3844`)

### 2026-12-21-documentation-review-01-056  The dealias kernel is described as 'a compressed `SpectralKernel`' without saying what 'compressed' means for a per-mode weight; the term is the package's (or its sibling's) and is not defined on the page.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-SimulationDomain`, decided by an agent.

No clause on the page explains in what sense the kernel is compressed (stored per radial shell, per axis, or otherwise), and the bullet contrasts it with nothing.

**Fix.** Define it in the clause, e.g. 'stored compactly (one value per ... rather than per mode)', or drop the adjective.

- `src/SimulationDomain.jl`:273  (FixedDomain)
- pass 1: verifier `FIXED`  (commit `249e3844`)

### 2026-12-21-documentation-review-01-057  'The observables' is used throughout as a package term (what `sim.cache` holds, computed at build, recomputed after each step, read 'each with its accessor') but the page never says what quantities they are or names an accessor. A cold reader cannot tell which values a callback finds in the cache, or how to read them.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-SimulationRun`, decided by an agent.

The module docstring, `Simulation`, `advance!` and `run!` all lean on 'the observables'. No sentence on the page lists them, and no accessor is named or linked.

**Fix.** At first use, say in a clause which quantities the observables are (e.g. the growth rates the next step starts from), and link the page that lists the cache's accessors.

- `src/SimulationRun.jl`:5  (SimulationRun)
- `src/SimulationRun.jl`:82  (Simulation)
- `src/SimulationRun.jl`:359  (advance!)
- pass 1: verifier `FIXED`  (commit `5b7a03de`)

### 2026-12-21-documentation-review-01-058  'Descriptions of the cloud' is the package's term for the initial data, and it is used before the page binds it. The module map never binds it, and the `Simulation` docstring uses it two paragraphs before its Arguments say these are a `GasPhase` and `CondensedPhase`s.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-SimulationRun`, decided by an agent.

The module map's one-liner and the second sentence of `Simulation` both say 'descriptions'. The gloss 'a GasPhase and two CondensedPhases: the cloud at the start' only comes in the Arguments list.

**Fix.** Bind the term at first use: 'the descriptions of the cloud (a `GasPhase` for the air and a `CondensedPhase` per condensed phase, the cloud at the start)'.

- `src/SimulationRun.jl`:16  (SimulationRun)
- `src/SimulationRun.jl`:73  (Simulation)
- pass 1: verifier `FIXED`  (commit `5b7a03de`)

### 2026-12-21-documentation-review-01-059  Several package nouns appear unexplained: the particles' 'trails', a forcing 'built or deferred', the model's 'level', and 'the conserved supersaturation combination'. None of them is defined on the page, and a cloud physicist cannot infer what they refer to.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-SimulationRun`, decided by an agent.

'trails fill' has no antecedent anywhere on the page. 'deferred' forcing is never explained. 'its level being the model's' does not say what level, of what. The 'conserved combination' does not say what is combined or why it is conserved.

**Fix.** Gloss each one in a clause where it first appears. Trails are the earlier samples of velocity and supersaturation at each particle that the step extrapolates from. A deferred forcing is one whose strength is filled in from the predicted state. The level is the supersaturation variance the model holds. The combination is the mean supersaturation plus the condensed water, weighted so that it stays constant.

- `src/SimulationRun.jl`:368  (advance!)
- `src/SimulationRun.jl`:723  (predicted_stationary_state)
- `src/SimulationRun.jl`:80  (Simulation)
- `src/SimulationRun.jl`:1152  (write_simulation)
- pass 1: verifier `FIXED`  (commit `5b7a03de`)

### 2026-12-21-documentation-review-01-060  Identifiers are used without being bound on this page: the model keywords `traversal_mode` (with values `:none` and `:manual`) and `shortened_first_steps`, the description keywords `var_s_w` and `number_of_tracers`, and `sim` in the `every_steps` and `every_time` examples, which never build it. The page does not say what any of them is.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-SimulationRun`, decided by an agent.

`traversal_mode` and `shortened_first_steps` belong to a model constructor documented elsewhere. `var_s_w` and `number_of_tracers` are keywords of `GasPhase`, which is not described here. The two cadence examples start from a `sim` that their docstrings never create or point to.

**Fix.** Bind each one in plain words where it first appears, e.g. 'the air's supersaturation variance `var_s_w`' and '`traversal_mode`, the DNS model's choice of when the particles' visiting order is rebuilt'. Link the model's docstring, and open the cadence examples with 'With `sim` a `Simulation` as in `run!`'.

- `src/SimulationRun.jl`:117  (Simulation)
- `src/SimulationRun.jl`:585  (every_steps)
- `src/SimulationRun.jl`:82  (Simulation)
- `docs/src/api/SimulationRun.md`  (every_time)  — **the text here has moved and was not found again**
- pass 1: verifier `LINE_ONLY`  (commit `5b7a03de`)

### 2026-12-21-documentation-review-01-061  Some clauses drop their verb across a list (gapping), so they do not read as sentences aloud. 'the parcel model a phase given by its radii ...; the Langevin models positions' reads as a garbled noun phrase rather than 'the parcel model refuses ...'.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-SimulationRun`, decided by an agent.

The sentence in `Simulation` states 'refuses' once and then lists three model–object pairs with no verb, with an absolute phrase ('its level being the model's') between them. The module map does the same with '`every_steps`, `every_time` the tests of a cadence'.

**Fix.** Repeat the verb in each clause ('the parcel model refuses ...; the Langevin models refuse positions; a direct numerical simulation refuses ...'), or turn the list into bullets. In the module map, write '`every_steps` and `every_time` are the tests of a cadence'.

- `src/SimulationRun.jl`:79  (Simulation)
- `src/SimulationRun.jl`:12  (SimulationRun)
- pass 1: verifier `FIXED`  (commit `5b7a03de`)

### 2026-12-21-documentation-review-01-062  Two mutating or side-effecting functions with no arrow in their signature state their return value after their caveats rather than before. In `run!` the return is the docstring's last line, placed after the Examples block. In `write_simulation` it follows the caveat about HDF5 and file handling.

Rule: `RULE.DOC.RETURNS`.  
Reported by `withheld@api-SimulationRun`, decided by an agent.

In `run!`, 'It returns `sim`.' is a lone paragraph after the code example and its explanation. In `write_simulation`, 'It returns the created group.' opens a paragraph after 'Available once the `HDF5` package is loaded; opening and closing the file is the caller's.'

**Fix.** Move the return sentence up next to the identity, e.g. 'Advance `sim` until the callback stops it, and return `sim`.' and 'Write ... as one HDF5 group named `name`, and return that group.'

- `src/SimulationRun.jl`:498  (run!)
- `src/SimulationRun.jl`:1159  (write_simulation)
- pass 1: verifier `FIXED`  (commit `5b7a03de`)

### 2026-12-21-documentation-review-01-063  The package's term 'empty tracers' is used before it is defined: the module docstring uses it at its first appearance, and the GasPhase docstring relies on it and never defines it. The definition (Lagrangian particles without a condensed phase that sample the supersaturation fluctuations) comes only later, under Tracers and PhaseSample.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-State`, decided by an agent.

A cold reader meets 'the empty tracers' as an apposition to 'the optional sample of the air' with no clause saying what is empty about them or what they trace. The GasPhase docstring, read alone, says only 'how many empty tracers sample the fluctuations'.

**Fix.** Define the term in a clause at its first use in the module docstring and in GasPhase (e.g. 'the empty tracers, Lagrangian particles without a condensed phase that sample the supersaturation fluctuations'), or link it to the Tracers docstring.

- `src/State.jl`:6  (State)
- `src/State.jl`:1022  (GasPhase)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-064  The page uses 'the stationary model' and 'the nonstationary Langevin model' as names of the package's two Langevin models but never says what distinguishes them. The reader cannot tell why one carries tracers and the other does not, or why one has a fixed variance.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-State`, decided by an agent.

GasPhase, LangevinState and PhaseSample use these names as if the reader already knew them. Only an aside in GasPhase ('whose variance is the model's') hints at the difference.

**Fix.** Say in a clause at first use what each model assumes (e.g. the stationary model holds the fluctuations' variance fixed, and the nonstationary one evolves it from a sample of the air), or link to the models' docstrings.

- `src/State.jl`:1001  (GasPhase)
- `src/State.jl`:129  (LangevinState)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-065  'The coefficients' are referred to with a definite article but are never named on the page, so the sentence binding the height's origin depends on something the reader has not been told.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-State`, decided by an agent.

GasPhase says the height is 'counted from the reference state at which the coefficients are evaluated'. The page names no coefficients anywhere.

**Fix.** Name them, e.g. 'the coefficients of the supersaturation equation, evaluated at the reference state of Conditions', or link to where they are defined.

- `src/State.jl`:995  (GasPhase)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-066  The 'closed form of the supersaturation budget' that completes the mean after every step is not explained in the state docstrings. Only the module docstring links to the function, and none of the docstrings says what the closed form is in terms of (a conserved invariant, the lift and the condensed water).

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-State`, decided by an agent.

ParcelState, LangevinState and DNSState each repeat the sentence with no link and no formula. A reader cannot tell what is held fixed or why the mean need not be integrated.

**Fix.** Link mean_water_supersaturation in each docstring, or add a clause naming the conserved combination the closed form comes from.

- `src/State.jl`:66  (ParcelState)
- `src/State.jl`:136  (LangevinState)
- `src/State.jl`:947  (DNSState)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-067  Types from another package appear unbound and unlinked at their first use: PointSet, ScalarFieldPhysical, VectorPointValues/ScalarPointValues and PointTraversalOrder. Only PointSet is attributed to GBGPeriodicFields, and only later, under PhaseParticles.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-State`, decided by an agent.

The module docstring, CondensedPhase, Tracers and GasPhase name `PointSet` and `ScalarFieldPhysical` with no link and no word on where they come from. interpolate_at_particles! names the point-values types the same way.

**Fix.** At first use, attribute each type to GBGPeriodicFields and link to it, or gloss it in a clause (e.g. 'a `PointSet`, GBGPeriodicFields' set of points in the periodic box').

- `src/State.jl`:24  (State)
- `src/State.jl`:1018  (GasPhase)
- `src/State.jl`:506  (interpolate_at_particles!)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-068  Terms for the run's machinery are used without definition: 'the run's cache', 'the gathers' (before interpolate_at_particles! explains gathering), and 'the step's scatter of the condensed water at positions extrapolated within the step'. The last of these is design rationale that a cold reader cannot follow.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-State`, decided by an agent.

DNSState says the physical fields are 'recovered into the run's cache' without saying what the cache is. The module docstring uses 'the gathers' as a noun before any definition. ParticleTraversal's subsection refers to a scatter step that the page never introduces.

**Fix.** Define each term in a clause or link it (the cache's page, interpolate_at_particles! for gathering), or drop the implementation detail from the docstring.

- `src/State.jl`:943  (DNSState)
- `src/State.jl`:32  (State)
- `src/State.jl`:440  (ParticleTraversal)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-069  The symbol V is used in CondensedPhase without being bound. It is first bound as the box's volume later on the page, under PhaseParticles.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-State`, decided by an agent.

CondensedPhase's `number_of_particles` argument says 'the number of particles in the box on a direct numerical simulation ($n V$ rounded)' and does not say what V is.

**Fix.** Bind it there: '($n V$ rounded, $V$ the box's volume)'.

- `src/State.jl`:1098  (CondensedPhase)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-070  The mathematical symbol N, the number of particles, is set as a code span in new_vector_point_values. The sibling new_scalar_point_values and PhaseParticles write it as mathematics ($N$).

Rule: `RULE.TEX.CODE_SPAN_JULIA`.  
Reported by `withheld@api-State`, decided by an agent.

'with `N` the number of particles' binds a math symbol, not literal code, and it is typeset differently from the $N$ used for the same quantity elsewhere on the page.

**Fix.** Write 'with $N$ the number of particles'. The shape `(N, 3)` may stay as code, or become $(N, 3)$ as in the prose of PhaseParticles.

- `src/State.jl`:550  (new_vector_point_values)
- pass 1: verifier `FIXED`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-071  'Available once the `HDF5` package is loaded.' is written as a sentence but has no subject and no main verb. It appears as the HDF5 section's lead and again inside write_state and read_state.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-State`, decided by an agent.

The fragment opens with a predicate adjective and has nothing to predicate it of.

**Fix.** Give it a subject and a verb, e.g. 'These functions are available once the `HDF5` package is loaded.' (in each docstring: 'It is available once ...').

- `docs/src/api/State.md`:48  (State / HDF5 files)
- `docs/src/api/Forcing.md`:35  (Forcing / HDF5 files)
- `docs/src/api/SimulationDomain.md`:38  (SimulationDomain / HDF5 files)
- `src/SimulationDomain.jl`:613  (read_domain)
- `src/SimulationRun.jl`:1181  (read_simulation)
- `src/State.jl`:1324  (read_state)
- pass 1: verifier `LINE_ONLY`  (commit `4e58dd65`)

### 2026-12-21-documentation-review-01-072  Nearly every docstring on the page opens with a sentence that has no verb (a noun phrase such as 'Dry air density ... as a function of ...'), and most then follow it with a participle fragment that has no subject ('Calculated using ...', 'Calculated with ...', 'Based on ...').

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@api-Thermodynamics`, decided by an agent.

The same two shapes recur in the docstrings of g, R_a, c_p, ρ_a, R_v, ρ_w, ρ_i, p_v_w, p_v_i, L_w, L_i, ν, ϰ_T, ϰ_q_v, ϰ, A_1 to A_4, s_w, s_i and q_v. Read aloud, neither shape is a sentence: the identity has no verb, and 'Calculated using ...' has no subject.

**Fix.** Give each identity a verb, for example 'The dry-air density ρ_a [kg/m³] at pressure p [Pa] and temperature T [K].' becomes 'Return the dry-air density ...' or '`ρ_a(p, T)` is the dry-air density ...'. Give each participle a subject, for example 'It is calculated with the ideal gas law ...' or 'The ideal gas law with R_a gives:'.

- `src/Thermodynamics.jl`:73  (g)
- `src/Thermodynamics.jl`:111  (ρ_a)
- `src/Thermodynamics.jl`:111  (ρ_a)
- `src/Thermodynamics.jl`:123  (p_v_w)
- `src/Thermodynamics.jl`:222  (ϰ)
- `src/Thermodynamics.jl`:308  (A_4)
- pass 1: verifier `LINE_ONLY`  (commit `52f9c91e`)

### 2026-12-21-documentation-review-01-073  The page uses 'state' in two senses with no definition of either. The module docstring says 'nothing carries a state', which is the software sense (stored, evolving data). Later on the same page, 'a reference state' is the thermodynamic sense (p_0, T_0, s_w_0). A thermodynamicist reads 'state' as (p, T), and in that sense every function here does take a state, so the first sentence reads as false.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@api-Thermodynamics`, decided by an agent.

The module docstring's second paragraph opens 'Everything here is a small function of pressure p, temperature T and ... s_w; nothing carries a state.' The same docstring's map, and the thermodynamic_parameters docstring, then use 'a reference state' for the reference pressure, temperature and supersaturation.

**Fix.** Say what is meant in physical words, for example 'nothing here stores or changes between calls; every value follows from its arguments alone'. Keep 'state' only for the thermodynamic reference state.

- `src/Thermodynamics.jl`:11  (Thermodynamics)
- `src/Thermodynamics.jl`:388  (thermodynamic_parameters)
- pass 1: verifier `FIXED`  (commit `52f9c91e`)

### 2026-12-21-documentation-review-01-074  The page never writes the supersaturation equation or the particle-growth equation, so the cold reader cannot tell what A_1, A_2_w, A_2_i, A_3_w and A_3_i multiply. Their definitions say only 'coefficient of the supersaturation equation' or 'of droplet growth'. A_1's unit, s²/m², implies that it multiplies g times the updraft, and A_2 carries no unit at all. Neither the sign convention nor what A_2 multiplies (condensation rate? mixing ratio?) can be recovered.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Thermodynamics`, decided by an agent.

The notation A_1 to A_4 is this package's and its papers', not universal: authors write these coefficients with different letters, normalisations and units. The module map gives the roles in words ('the production by the updraft, and the depletion by condensation onto droplets and deposition onto ice'), but the equation that binds them appears nowhere on the page.

**Fix.** Write the two equations once, for example in the module docstring or at the head of the A-parameters section: the supersaturation equation with A_1 g u, A_2_w and A_2_i on the condensation and deposition terms, and the growth law with A_3 (d r²/dt = 2 A_3 s). Alternatively, link the page that states them. Give A_2 its unit.

- `src/Thermodynamics.jl`:6  (Thermodynamics)
- `src/Thermodynamics.jl`:233  (A_1)
- `src/Thermodynamics.jl`:279  (A_3_w)
- pass 1: verifier `FIXED`  (commit `52f9c91e`)

### 2026-12-21-documentation-review-01-075  The module map says that thermodynamic_parameters returns its tuple 'in its element type', but nothing has said whose element type that is or what fixes it. A cold reader cannot tell whether 'its' means the tuple, the function, or a type argument. Only the function's own docstring, further down the page, explains that the arguments' floating-point type decides it.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@api-Thermodynamics`, decided by an agent.

The binding appears only later, in thermodynamic_parameters: 'Every number is returned in the floating-point element type of the arguments'.

**Fix.** Write 'as one named tuple, every number in the floating-point type of the arguments' in the map entry.

- `src/Thermodynamics.jl`:25  (Thermodynamics)
- pass 1: verifier `FIXED`  (commit `52f9c91e`)

### 2026-12-21-documentation-review-01-076  In §6–§10, symbols appear in formulas without ever being bound on the page. The DNS depletion equation uses A (presumably the linear forcing rate) and κ (presumably the wavenumber), and κ already means the κ-Köhler hygroscopicity in §4. N̂ is the nonlinear term, V_cell the cell volume, ρ has no phase index, c_i are the stage nodes, C and Δ are the CFL number and grid spacing, f is the right-hand side of the Jacobian, and Δ is also the lag in the OU correlation. A cold reader has to guess each one.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@architecture`, decided by an agent.

The page says of itself that it 'defines every physical term and symbol it uses'. No sentence binds A, κ (as a wavenumber), N̂, V_cell, c_i, C, Δ or f.

**Fix.** Bind each one at first use in a clause, e.g. 'A the linear forcing rate of the supersaturation (zero without a Linear forcing), κ the wavenumber magnitude', 'N̂ the advective (nonlinear) term', 'V_cell = (L/N)³ the grid cell volume', 'c_i the stage times of the tableau as fractions of Δt', 'C the CFL number and Δ = L/N the grid spacing', 'f = d r²/dt the growth right-hand side'. Write the lag in the correlation with a different letter, e.g. e^{-t'/τ}.

- `docs/ARCHITECTURE.md`:690  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:705  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:583  (GBGCloudPhysics — Architecture and Rationale / 7. Generator: the equations)
- `docs/ARCHITECTURE.md`:621  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:742  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:446  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:869  (GBGCloudPhysics — Architecture and Rationale / 10. Validation and testing)
- `docs/ARCHITECTURE.md`:706  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:743  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- pass 1: verifier `FIXED`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-077  §1–§12 use the package's architectural nouns before defining them, and some are never defined. The status line and §2 build on 'roles', 'generator', 'propagator' and 'cache', which only §5–§8 explain. 'epoch' is never defined. 'traversal' / 'traversal order' is never defined (§9 says what it is for, not what it is). 'trails' appears in §4 before §6 defines it. 'accumulator entry' and 'HT's one-generic rule' are used and never explained.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@architecture`, decided by an agent.

Each quoted term is the package's own (or HT's), not standard vocabulary of cloud physics or numerical analysis. On a top-to-bottom read, each one is reached before its definition or with none at all.

**Fix.** In the status paragraph, define the roles in one clause each (the state: what is evolved; the generator: the right-hand side; the propagator: the time-stepping scheme; the cache: values the next step reads, stored at the end of an iteration). Define epoch where §6 introduces it ('a counter of iterations that dates each cached value'). Define a traversal as 'the order in which the particles are visited for interpolation and scatter, sorted by grid cell'. Say what the 2N recursion's accumulator is. Either state HT's one-generic rule or drop the label.

- `docs/ARCHITECTURE.md`:16  (GBGCloudPhysics — Architecture and Rationale)
- `docs/ARCHITECTURE.md`:141  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- `docs/ARCHITECTURE.md`:433  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:293  (GBGCloudPhysics — Architecture and Rationale / 4. The modules, and HT's code)
- `docs/ARCHITECTURE.md`:438  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:682  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- pass 1: verifier `LINE_ONLY`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-078  The page leans on documents a reader cannot open. It names 'the target' and its sections, a design 'kept outside the repository', a gitignored study, audit finding codes (T3, H1, R-C, P7, H8), 'roadmap item 0', and HT's decision 125. The page uses these as authority or as the referent of a sentence.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@architecture`, decided by an agent.

None of these is reachable from the page or included in it. A sentence like 'the target's §1 and §8' or 'theme T3: findings H1, R-C, P7' means nothing without the withheld file.

**Fix.** State what each referenced item says in a clause ('the target design, which put X in Y'), or drop the pointer. Replace audit codes with the defect in words, and HT's decision 125 with its finding: the interpolation error sets a floor under the trajectory error. Do not name gitignored files.

- `docs/ARCHITECTURE.md`:2250  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:3061  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1412  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1102  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:726  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:1510  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- pass 1: verifier `LINE_ONLY`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-079  The decision log uses abbreviations and coined words that are never bound anywhere on the page. 'CP', 'PF' and 'SS' are never tied to this package, GBGPeriodicFields and GBGStreamingStatistics. 'IT' appears only in a file name. 'front door', 'sugar', 'register', 'fleet' and 'fingerprint(s)' are never defined. §3 of the same page lists several of these as words that 'say nothing a user can act on'.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@architecture`, decided by an agent.

Only 'HT' is bound (in the status paragraph). Of the log's coined words, 'rung' alone is glossed at first use.

**Fix.** Bind the abbreviations once, at their first use or in the status paragraph: 'CP (this package)', 'PF (GBGPeriodicFields)', 'SS (GBGStreamingStatistics)'. Gloss or replace each coined word at its first use in the log: front door → the constructor that validates its input; sugar → a one-line convenience function; register → stage array; fleet → the GBG sibling packages; fingerprint → the fixed set of reference runs compared bitwise.

- `docs/ARCHITECTURE.md`:1408  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2198  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1096  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1754  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1076  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2194  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2469  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2482  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2511  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- pass 1: verifier `LINE_ONLY`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-080  Several display formulas in the decision log render as inline code spans that start with the word 'math': the LaTeX source is shown verbatim and not typeset. §3's own statement of the math convention also renders as broken backtick runs.

Rule: `RULE.TEX.CODE_SPAN_JULIA`.  
Reported by `withheld@architecture`, decided by an agent.

On the rendered page the formulas appear as `math  \tau^{*} = ...`, `math  \texttt{noise}^2 = ...`, `math  \frac{\partial}{\partial y}...` and `math  \mathrm{LWC} = ...`. These are code spans holding mathematics: the ```math fences have collapsed into inline code. §3 reads '(```…```) and in a ````math` fence', which shows the reader stray backticks and not the convention.

**Fix.** Restore each formula as a proper fenced ```math display block, on its own lines with the fence unindented. In §3, write the convention so it renders, e.g. as a fenced example block or as 'inline mathematics between double backticks; display mathematics in a math-language fenced block'.

- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**
- `docs/ARCHITECTURE.md`:1623  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1291  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:2159  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**

### 2026-12-21-documentation-review-01-081  Underscores in the log were taken as Markdown emphasis, so subscripts and identifiers render with their underscores gone. The water-content oracle reads 's\mathrm{w}', 'A{2,\mathrm{w}}', 'A1' and 'ρ0'. Names render as 'fluctsw', 'particleintegration_scheme', 'sK', '⟨sw⟩', 'νHT' and 'scalarforcing'. The reader sees symbols and names bound nowhere, and the oracle formula does not typeset at all.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@architecture`, decided by an agent.

The water-content oracle spans three broken lines ('```math  \langle s\mathrm{w}\rangle + A{2,\mathrm{w}} ...' through '= s{\mathrm{w},\mathrm{inv}} + A1 g u_\mathrm{vert} t,  ```'). The `DNSCache` signature shows `fluctsw`, where §6 has `fluct_s_w` and `particle_integration_scheme`. These entries also write bare Unicode mathematics (s − sK, ⟨sw⟩, λ = √(ν/νHT)) and not typeset math.

**Fix.** Put the oracle back as one fenced ```math block with its subscripts. Write the identifiers inside intact code spans (`fluct_s_w`, `particle_integration_scheme`, `scalar_forcing`). Set s − s_K, ⟨s_w⟩ and ν_HT as mathematics.

- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**
- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**
- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**
- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**
- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**
- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**
- `docs/ARCHITECTURE.md`  — **the text here has moved and was not found again**

### 2026-12-21-documentation-review-01-082  Several sentences in §1–§12 have no verb: they are colon- or semicolon-joined lists of noun phrases set as prose. In one, the list ends in an ungrammatical tail ('takes and epoch advance').

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@architecture`, decided by an agent.

The 'An iteration.' sentence is a list of nouns after a colon ('the step from the policy, ...; `step!`; ...; the clock'). The §10 oracle items 'The warm parcel's closed-form trajectory ...' and 'The parcel's event: ...' have no verb. The §12 item 'LES; the GPU lane ...' has none either. In §8, 'takes and epoch advance' cannot be parsed.

**Fix.** Give each a verb: 'An iteration, `advance!(sim; dt = nothing)`, takes the step from the policy ..., calls `step!`, ... and advances the clock'. 'The warm parcel reproduces its closed-form trajectory ...; the mixed-phase parcel conserves ...'. 'The parcel's event is located and checked against ...'. 'LES is not built; the GPU lane ... is untested ...'. '... the cache through its reads, its takes and its epoch advance'.

- `docs/ARCHITECTURE.md`:809  (GBGCloudPhysics — Architecture and Rationale / 9. SimulationRun: assembling and driving a run)
- `docs/ARCHITECTURE.md`:866  (GBGCloudPhysics — Architecture and Rationale / 10. Validation and testing)
- `docs/ARCHITECTURE.md`:874  (GBGCloudPhysics — Architecture and Rationale / 10. Validation and testing)
- `docs/ARCHITECTURE.md`:981  (GBGCloudPhysics — Architecture and Rationale / 12. Open)
- `docs/ARCHITECTURE.md`:598  (GBGCloudPhysics — Architecture and Rationale / 8. Propagator: the schemes)
- `docs/ARCHITECTURE.md`:867  (GBGCloudPhysics — Architecture and Rationale / 10. Validation and testing)
- `docs/ARCHITECTURE.md`:1343  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1393  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- `docs/ARCHITECTURE.md`:1798  (GBGCloudPhysics — Architecture and Rationale / 13. Decision log)
- pass 1: verifier `FIXED`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-083  Some code spans hold a made-up alternation notation, not literal code: 'positions | number_of_particles', 'k | ε', and 'rate_at_droplets|ice|tracers'. As Julia, `|` is bitwise or, and `conditional_condensation_rate_at_droplets|ice|tracers(cache)` names no function. A reader cannot type these as written.

Rule: `RULE.TEX.CODE_SPAN_JULIA`.  
Reported by `withheld@architecture`, decided by an agent.

Each span claims to be a callable signature, but the `|` means 'one of' and not code. The real accessors are three separate functions.

**Fix.** Write the alternatives in prose outside the span: '`Tracers(; positions)` or `Tracers(; number_of_particles)`'; '`k` or `ε`'; '`conditional_condensation_rate_at_droplets(cache)` and its `_at_ice` and `_at_tracers` siblings'.

!!! warning "The code may be what is wrong"
    The reader believed the documentation and the code disagree, and that the code is the wrong half. That is a question for the owner, not a documentation fix.

- `docs/ARCHITECTURE.md`:418  (GBGCloudPhysics — Architecture and Rationale / 5. State: what there is)
- `docs/ARCHITECTURE.md`:154  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- `docs/ARCHITECTURE.md`:451  (GBGCloudPhysics — Architecture and Rationale / 6. Cache: what the next step reads)
- `docs/ARCHITECTURE.md`:149  (GBGCloudPhysics — Architecture and Rationale / 2. A run: the conditions, the descriptions, the model)
- pass 1: verifier `FIXED`  (commit `b1d92190`)

### 2026-12-21-documentation-review-01-084  The page names 'the scaling factors' and the growth laws' 'multipliers' as if the reader already knew them. Nothing on the page says what they scale, what they are called or where they are set.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@home`, decided by an agent.

The units paragraph lists 'the scaling factors' among the dimensionless quantities before anything else is introduced. The Generator entry later says the Conditions hold 'the growth laws and their multipliers'. Neither sentence, nor any other on the page, binds them, so a reader cannot tell that the two phrases name the same thing.

**Fix.** Bind them once in a clause at the first use (for example, the multipliers that scale the particles' growth and the vapour sink, set in Conditions) and use one name in both places.

- `docs/src/index.md`:7  (GBGCloudPhysics.jl)
- `docs/src/index.md`:198  (GBGCloudPhysics.jl / Main components)
- `src/GBGCloudPhysics.jl`:8  (GBGCloudPhysics)
- `src/Generator.jl`:6  (Generator)
- `src/Generator.jl`:1516  (DNSGenerator)
- pass 1: verifier `LINE_ONLY`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-085  The Cache entry uses 'the nonstationary model' and 'the conditional condensation and deposition rates' before the page introduces either. The nonstationary model first appears two entries later, as NonstationaryLangevin under Generator, and the conditional rates are never explained.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@home`, decided by an agent.

Up to this point the page has shown only a parcel model and 'a stochastic model' (StationaryLangevin). The Cache entry is the first place 'nonstationary' appears. The conditional rates are this model's closure quantities, and the page never says what they are conditioned on.

**Fix.** Either move the definition ahead of this use or add a clause here: the nonstationary Langevin model, whose fluctuation variance evolves, and the mean condensation and deposition rates conditioned on the local supersaturation fluctuation.

- `docs/src/index.md`:189  (GBGCloudPhysics.jl / Main components)
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-086  The State entry uses package-specific nouns for particles that carry no condensed water before saying what they are. 'The empty Tracers' comes first, and 'the air's sample' appears later in the same sentence. The closing participle clause ('the air's sample ... having no radius') also does not read as a sentence.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@home`, decided by an agent.

No earlier sentence says what an 'empty' tracer is or why the air has a 'sample'. The reader has to work out from the trailing absolute clause that these are fluid particles with no droplet or ice. That clause, 'the air's sample of particles carrying no condensed phase having no radius', has no finite verb.

**Fix.** Define the tracers when they first appear (fluid particles that carry no droplet or ice, sampling the air's supersaturation fluctuation). Recast the trailing clause with a verb, for example 'the air is sampled by particles that carry no condensed phase and so have no radius'.

- `docs/src/index.md`:179  (GBGCloudPhysics.jl / Main components)
- `docs/src/index.md`:183  (GBGCloudPhysics.jl / Main components)
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-087  The examples use names that the surrounding prose never binds. The prose defines glaciation as the mean droplet radius reaching zero, yet the code takes an `ice_fraction` threshold and the second run uses 0.99 without explanation. The DNS example reads `fluct_s_w_spectral` and calls `scalar_variance` without saying what they are.

Rule: `RULE.DOC.SELF_CONTAINED`.  
Reported by `withheld@home`, decided by an agent.

The prose describes `glaciated` only as 'the test of glaciation'. Nothing says what `ice_fraction = 1` or `0.99` means, or why the two runs differ. In the DNS example the prose says the function 'reads the variance of the supersaturation field off the state', but it never says that `fluct_s_w_spectral` is the supersaturation fluctuation in spectral form.

**Fix.** Add a clause on `ice_fraction`, for example 'glaciated once the ice holds this fraction of the condensed water, or no liquid is left', and say why 0.99 is used for the stochastic run. Name `fluct_s_w_spectral` in the DNS prose as the supersaturation fluctuation field in spectral form, whose variance `scalar_variance` returns.

!!! warning "The code may be what is wrong"
    The reader believed the documentation and the code disagree, and that the code is the wrong half. That is a question for the owner, not a documentation fix.

- `docs/src/index.md`:114  (GBGCloudPhysics.jl / Running a simulation)
- `docs/src/index.md`:145  (GBGCloudPhysics.jl / Running a simulation)
- pass 1: verifier `LINE_ONLY`  (commit `ab1cf093`)

### 2026-12-21-documentation-review-01-088  The sentence that opens 'Main components' has no subject and no finite verb in its main clause.

Rule: `RULE.DOC.GRAMMAR`.  
Reported by `withheld@home`, decided by an agent.

'Listed in order of dependence' is a participial fragment: the reader has to supply 'The modules are'.

**Fix.** Write 'The modules are listed in order of dependence: each uses the ones before it.'

- `docs/src/index.md`:154  (GBGCloudPhysics.jl / Main components)
- pass 1: verifier `FIXED`  (commit `c2c3eb3a`)

### 2026-12-21-documentation-review-01-089  The page's contents list shows the abbreviation 'HT', which the page never expands.

Rule: `RULE.DOC.TERMS_DEFINED`.  
Reported by `withheld@home`, decided by an agent.

The documentation-structure list on the home page contains the heading '4. The modules, and HT's code' (taken from the architecture page). A first-time reader of this page cannot tell what HT is.

**Fix.** Spell out the sibling package's name in that heading (GBGHomogeneousTurbulence), or expand the abbreviation where the home page first shows it.

- `docs/ARCHITECTURE.md`:274  (GBGCloudPhysics — Architecture and Rationale / 4. The modules, and HT's code)

## Locations that could not be found again — 14

The text each of these named has changed since it was read. They are named rather than
pointed at whatever now sits on the old line, and no fix was attempted at any of them.

## Questions

### 2026-12-21-documentation-review-01-001-code

This finding needs a change only you may make. Will you make it?

Every fix puts λ_2, λ_3 and the composed law into displayed formulas (growth_jacobian, StationaryLangevin, NonstationaryLangevin): a change of mathematics

- **I make the change** (recommended) — the change is yours: the finding goes on your list, and the run leaves it
- **fix it on my ruling** — the fixer makes it as your --direction says; the finding is open again, and a verifier closes it
- **not a defect** — nothing changes, and the finding is closed

This question does not read as the rules ask:

```
  RULE.ASK.ONE_DECISION         decision: more than one sentence: This finding needs a change only you may make. Will you make it?
```

Answer with: `gbg answer 2026-12-21-documentation-review-01-001-code "<option>"`

### 2026-12-21-documentation-review-01-003-code

This finding needs a change only you may make. Will you make it?

Needs a notation page (docs/src/notation.md or a notation_page setting in .gbg/config.jl) and changes of symbols inside formulas (κ, c, k, G, u, T, L, α, φ/ϕ): config and mathematics

- **I make the change** (recommended) — the change is yours: the finding goes on your list, and the run leaves it
- **fix it on my ruling** — the fixer makes it as your --direction says; the finding is open again, and a verifier closes it
- **not a defect** — nothing changes, and the finding is closed

This question does not read as the rules ask:

```
  RULE.ASK.ONE_DECISION         decision: more than one sentence: This finding needs a change only you may make. Will you make it?
  RULE.ASK.NO_COORDINATES       context: a file path in the context: docs/src/notation.md
```

Answer with: `gbg answer 2026-12-21-documentation-review-01-003-code "<option>"`

### 2026-12-21-documentation-review-01-004-code

This finding needs a change only you may make. Will you make it?

Replacing the repeated formula displays with links removes mathematics from the pages; the drifted τ_phase copy also needs a formula change

- **I make the change** (recommended) — the change is yours: the finding goes on your list, and the run leaves it
- **fix it on my ruling** — the fixer makes it as your --direction says; the finding is open again, and a verifier closes it
- **not a defect** — nothing changes, and the finding is closed

This question does not read as the rules ask:

```
  RULE.ASK.ONE_DECISION         decision: more than one sentence: This finding needs a change only you may make. Will you make it?
```

Answer with: `gbg answer 2026-12-21-documentation-review-01-004-code "<option>"`

### 2026-12-21-documentation-review-01-007-code

This finding needs a change only you may make. Will you make it?

Replacing the measured timings in ConditionalRatesKDE's cost note with the cost's structure removes the math spans 10^3 and 10^4; a dated performance page to move the figures to does not exist

- **I make the change** (recommended) — the change is yours: the finding goes on your list, and the run leaves it
- **fix it on my ruling** — the fixer makes it as your --direction says; the finding is open again, and a verifier closes it
- **not a defect** — nothing changes, and the finding is closed

This question does not read as the rules ask:

```
  RULE.ASK.ONE_DECISION         decision: more than one sentence: This finding needs a change only you may make. Will you make it?
```

Answer with: `gbg answer 2026-12-21-documentation-review-01-007-code "<option>"`

### 2026-12-21-documentation-review-01-080-code

This finding needs a change only you may make. Will you make it?

Six display formulas in decision-log items 10 and later sit in math fences indented four spaces; Julia's Markdown takes the list's content indent from its first item (three spaces), so these render as inline code beginning 'math'. Removing one space of indentation renders them (checked with Markdown.parse), but the change guard counts a block that newly renders as math as changed mathematics (clause 6).

- **I make the change** (recommended) — the change is yours: the finding goes on your list, and the run leaves it
- **fix it on my ruling** — the fixer makes it as your --direction says; the finding is open again, and a verifier closes it
- **not a defect** — nothing changes, and the finding is closed

This question does not read as the rules ask:

```
  RULE.ASK.ONE_DECISION         decision: more than one sentence: This finding needs a change only you may make. Will you make it?
  RULE.ASK.NO_COORDINATES       context: a qualified name in the context: Markdown.parse
```

Answer with: `gbg answer 2026-12-21-documentation-review-01-080-code "<option>"`

### 2026-12-21-documentation-review-01-081-code

This finding needs a change only you may make. Will you make it?

Its one real location, the water-content oracle, is one of the six mis-indented math fences of finding 080 and is fixed by the same one-space re-indent; the identifier artefacts it lists (fluctsw, particleintegration, sK, νHT, scalarforcing) do not occur in the built page docs/build/architecture/index.html, so I believe they came from the reader's text extraction, not the page.

- **I make the change** (recommended) — the change is yours: the finding goes on your list, and the run leaves it
- **fix it on my ruling** — the fixer makes it as your --direction says; the finding is open again, and a verifier closes it
- **not a defect** — nothing changes, and the finding is closed

This question does not read as the rules ask:

```
  RULE.ASK.ONE_DECISION         decision: more than one sentence: This finding needs a change only you may make. Will you make it?
  RULE.ASK.NO_COORDINATES       context: a qualified name in the context: index.html
```

Answer with: `gbg answer 2026-12-21-documentation-review-01-081-code "<option>"`

### 2026-12-21-documentation-review-01-089-code

This finding needs a change only you may make. Will you make it?

Renaming the heading '4. The modules, and HT's code' to spell out GBGHomogeneousTurbulence changes the key of the section's recorded shape baseline, so the guard reads the 598-word section as new and refuses it (longest paragraph over 120 words); expanding HT there needs the baseline re-keyed, which is the tool's record, not documentation.

- **I make the change** (recommended) — the change is yours: the finding goes on your list, and the run leaves it
- **fix it on my ruling** — the fixer makes it as your --direction says; the finding is open again, and a verifier closes it
- **not a defect** — nothing changes, and the finding is closed

This question does not read as the rules ask:

```
  RULE.ASK.ONE_DECISION         decision: more than one sentence: This finding needs a change only you may make. Will you make it?
```

Answer with: `gbg answer 2026-12-21-documentation-review-01-089-code "<option>"`

