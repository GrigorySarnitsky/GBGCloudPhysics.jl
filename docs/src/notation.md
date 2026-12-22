# Notation

This page records what each mathematical symbol in this documentation denotes. The documentation
draws on cloud physics, turbulence and numerical analysis, each with its own conventions, so some
letters carry more than one meaning. A symbol is therefore bound here within
a *context*: the cloud physics, the stochastic models, the turbulent fields of the direct numerical
simulation, and the numerical schemes. Inside one context a symbol has one meaning. The last section
lists every letter that means different things in different contexts, and where each meaning holds.

## Conventions

| Mark | Meaning |
|:-----|:--------|
| subscript ``\text{w}``, ``\text{i}`` | liquid water (the droplets) and ice (the ice particles); an upright ``\text{i}`` is always ice |
| subscript ``\phi``, ``\psi`` | either phase, ``\phi \in \{\text{w}, \text{i}\}`` |
| prime, as in ``s_\text{w}'`` | the fluctuation about the mean; the one exception is ``u'``, a root-mean-square velocity |
| ``\langle \cdot \rangle`` | a mean: over the parcel, over a sample of particles, or over the box, as the sentence says |
| ``\langle a \mid b \rangle`` | the conditional mean of ``a`` given ``b`` |
| hat, as in ``\hat{\boldsymbol{u}}`` | the Fourier (spectral) coefficients of a field |
| bold, as in ``\boldsymbol{u}`` | a vector or a tensor |
| subscript ``n``, superscript ``*`` | a value at the start of step ``n``; a value at a predictor or an intermediate stage |
| ``\mathrm{e}``, ``\mathrm{i}`` | Euler's number; the imaginary unit |

## Cloud physics

The thermodynamics, the growth laws, the conditions of a run and the parcel's observables.

| Symbol | Meaning | Unit |
|:-------|:--------|:-----|
| ``p``, ``T`` | pressure, temperature | Pa, K |
| ``p_0``, ``T_0``, ``s_{\text{w},0}`` | the reference pressure, temperature and supersaturation over water | Pa, K, 1 |
| ``R_\text{a}``, ``R_\text{v}`` | specific gas constants of dry air and of water vapor | J/(kg K) |
| ``c_p`` | specific heat of dry air at constant pressure | J/(kg K) |
| ``g`` | gravitational acceleration | m/s² |
| ``\rho_\text{w}``, ``\rho_\text{i}`` | densities of liquid water and of ice | kg/m³ |
| ``\rho_\text{a}``, ``\rho_0`` | dry-air density; its value at the reference state, ``\rho_0 = \rho_\text{a}(p_0, T_0)`` | kg/m³ |
| ``p_{\text{v},\text{w}}``, ``p_{\text{v},\text{i}}`` | saturation vapor pressures over water and over ice | Pa |
| ``L_\text{w}``, ``L_\text{i}`` | latent heats of evaporation and of sublimation | J/kg |
| ``\nu`` | kinematic viscosity of air | m²/s |
| ``\varkappa_T``, ``\varkappa_{q_\text{v}}``, ``\varkappa`` | thermal diffusivity, vapor diffusivity, and the supersaturation diffusivity (their geometric mean) | m²/s |
| ``q_\text{v}``, ``q_{\text{v},0}`` | water vapor mixing ratio; its reference value | kg/kg |
| ``q_\text{w}``, ``q_\text{i}``, ``q`` | liquid, ice, and any condensed phase's mixing ratio | kg/kg |
| ``A_1`` | production of supersaturation by ascent | s²/m² |
| ``A_{2,\phi}`` | depletion of supersaturation by the phase's growth | 1 |
| ``A_{3,\phi}``, ``A_3`` | the phase's diffusional growth coefficient; ``A_3`` when the phase is implied | m²/s |
| ``A_4`` | ratio of the saturation vapor pressures over water and over ice | 1 |
| ``\lambda_{2,\phi}``, ``\lambda_{3,\phi}`` | the conditions' multipliers of the supersaturation sink and of the growth (``\lambda_2``, ``\lambda_3`` when the phase is implied) | 1 |
| ``s_\text{w}``, ``s_\text{i}`` | supersaturation over water and over ice, ``s_\text{i} = A_4 (1 + s_\text{w}) - 1`` | 1 |
| ``\langle s_\text{w} \rangle``, ``\langle s_\text{i} \rangle`` | their parcel means; the parcel's state and its Jacobian write the mean as ``s_\text{w}`` | 1 |
| ``s`` | the supersaturation a particle sees, the argument of a growth law | 1 |
| ``s_{\text{w},\text{inv}}`` | the conserved supersaturation combination: the mean with the water's depletion added back and the lift removed | 1 |
| ``s_\text{K}(r)`` | the equilibrium supersaturation at the surface of a droplet of radius ``r`` ([`KöhlerKelvin`](@ref GBGCloudPhysics.Processes.KöhlerKelvin)) | 1 |
| ``\kappa`` | hygroscopicity of the dissolved aerosol | 1 |
| ``r_\text{dry}``, ``r_\sigma`` | dry aerosol radius; Kelvin (curvature) length | m |
| ``\sigma_\text{w}`` | surface tension of water | N/m |
| ``a_3(r)``, ``r_{A_3}`` | accommodation factor ([`AccommodationCorrection`](@ref GBGCloudPhysics.Processes.AccommodationCorrection)); accommodation length | 1, m |
| ``r``, ``r_\phi`` | a particle's radius; on the parcel, the phase's mean radius | m |
| ``\langle r^3 \rangle``, ``\langle r_\phi^3 \rangle`` | mean cubed radius | m³ |
| ``g_\phi(s, r)`` | the phase's growth law, ``\mathrm{d}r^2/\mathrm{d}t`` before its multiplier ([`growth_rate`](@ref GBGCloudPhysics.Processes.growth_rate)) | m²/s |
| ``f_\phi`` | ``\lambda_{3,\phi} g_\phi``, the growth the parcel's Jacobian differentiates ([`growth_jacobian`](@ref GBGCloudPhysics.Cache.growth_jacobian)) | m²/s |
| ``n_\phi``, ``\langle n_\phi \rangle`` | the phase's number concentration (both forms denote the same number) | m⁻³ |
| ``N_\phi`` | the number of sampled particles of the phase | 1 |
| ``h``, ``u_\text{vert}`` | the height risen since the run's start; the updraft | m, m/s |
| ``t`` | time | s |
| ``\langle C_\phi \rangle`` | the parcel-mean condensation (``\phi = \text{w}``) or deposition (``\phi = \text{i}``) rate | s⁻¹ |
| ``\tau_\text{phase}`` | the phase relaxation time of the mean supersaturation | s |
| ``\mathrm{LWC}``, ``\mathrm{IWC}`` | liquid and ice water contents | kg/m³ |
| ``f_\text{i}`` | ice fraction, ``q_\text{i}/(q_\text{w} + q_\text{i})`` ([`ice_fraction`](@ref GBGCloudPhysics.Observables.ice_fraction)) | 1 |

## The stochastic models

The fluctuations of [`StationaryLangevin`](@ref) and [`NonstationaryLangevin`](@ref), and the
step that advances them.

| Symbol | Meaning | Unit |
|:-------|:--------|:-----|
| ``s_\text{w}'``, ``s_\text{i}'`` | the supersaturation fluctuation a particle or tracer (a water-free air sample) sees; ``s_\text{i}' = A_4 s_\text{w}'`` | 1 |
| ``s``, ``s'`` | a fluctuation written without its subscript, where the step or a closure needs a free variable | 1 |
| ``\sigma_{s_\text{w}}^2``, ``\langle s_\text{w}'^2 \rangle`` | the fluctuations' variance (over the tracers, in the nonstationary model) | 1 |
| ``V_n``, ``V^*`` | the tracers' variance at the step's start; at the predictor | 1 |
| ``\tau_{s_\text{w}}`` | Lagrangian autocorrelation time of the fluctuations | s |
| ``\tau_{\varepsilon_{s_\text{w}}}``, ``\varepsilon_{s_\text{w}}`` | dissipation time of the variance; its dissipation rate | s, s⁻¹ |
| ``W(t)`` | a Wiener process, independent for each particle | ``\mathrm{s}^{1/2}`` |
| ``\lambda`` | the fluctuations' relaxation rate, negative ([`relaxation_rate`](@ref GBGCloudPhysics.Generator.relaxation_rate)) | s⁻¹ |
| ``b`` | noise amplitude ([`noise_amplitude`](@ref GBGCloudPhysics.Generator.noise_amplitude)) | ``\mathrm{s}^{-1/2}`` |
| ``C_\phi``, ``C_\phi'`` | the condensation or deposition rate of one particle; its fluctuation about the mean | s⁻¹ |
| ``\langle C_\phi' \mid s_\text{w}' \rangle`` | conditional condensation and deposition rates, the mean ``C_\phi'`` given the fluctuation | s⁻¹ |
| ``f_\phi(s_\text{w}')``, ``f(s_\text{w}')`` | probability densities of the fluctuation among the phase's particles and among the tracers | 1 |
| ``\texttt{slope}_\phi`` | regression slope of the linear closure ([`ConditionalRatesLinear`](@ref)) | s⁻¹ |
| ``G`` | the sink the conditional rates exert on a fluctuation | s⁻¹ |
| ``\texttt{decay}``, ``\alpha`` | ``\mathrm{e}^{\lambda \Delta t}``, the relaxation's factor over one step ([`fluctuation_transition`](@ref GBGCloudPhysics.Generator.fluctuation_transition)) | 1 |
| ``\texttt{noise}``, ``c`` in [`IFHeun`](@ref GBGCloudPhysics.Propagator.IFHeun) | the standard deviation of the step's Gaussian increment | 1 |
| ``\xi``, ``\eta`` | a standard normal draw; the increment ``\eta = c \xi`` | 1 |
| ``\gamma_n``, ``c`` in [`noise_correction`](@ref GBGCloudPhysics.Generator.noise_correction) | the factor by which the corrector scales the increment | 1 |
| ``\kappa`` in `noise_correction` | the predictor's relative excess of variance, which sets ``c = \sqrt{1 + \kappa/2}`` | 1 |
| ``F`` | a particle's ``\mathrm{d}r^2/\mathrm{d}t`` in the step | m²/s |
| ``T`` | the length of a run | s |
| ``\alpha`` (an index) | a sampled particle, in a sum over particles | — |

## The turbulent fields

The direct numerical simulation ([`DNS`](@ref)): its domain, its fields and forcings, and the
turbulence statistics.

| Symbol | Meaning | Unit |
|:-------|:--------|:-----|
| ``L``, ``N``, ``V`` | the side of the cubic box; grid points per axis; the box's volume | m, 1, m³ |
| ``\Delta x``, ``\Delta x_a`` | grid spacing, ``L/N``; along axis ``a`` | m |
| ``\boldsymbol{x}``, ``\boldsymbol{X}`` | a position in the box; a particle's position | m |
| ``\boldsymbol{u}``, ``\boldsymbol{\omega}`` | velocity; vorticity | m/s, s⁻¹ |
| ``\mathbb{P}`` | the Leray–Helmholtz projection onto divergence-free fields | — |
| ``\varphi`` | the scalar a forcing drives; in the simulation, the supersaturation fluctuation ``s_\text{w}'`` | 1 |
| ``\boldsymbol{\kappa}``, ``\kappa`` | wavevector; wavenumber magnitude | m⁻¹ |
| ``\kappa_0``, ``\kappa_{\mathrm{Ny}}`` | the fundamental wavenumber ``2\pi/L``; the Nyquist wavenumber ``\tfrac{N}{2}\tfrac{2\pi}{L}`` | m⁻¹ |
| ``\kappa_{\max}^{\mathrm{ret}}``, ``\kappa_{\max}^{\mathrm{res}}`` | the highest wavenumber the dealiasing keeps; the highest it resolves ([`max_resolved_wavenumber`](@ref GBGCloudPhysics.SimulationDomain.max_resolved_wavenumber)), written ``\kappa_{\max}`` in the resolution criterion ``\kappa_{\max}\eta`` | m⁻¹ |
| ``f_{\mathrm{ret}}``, ``f_{\mathrm{res}}`` | those two limits as fractions of ``\kappa_{\mathrm{Ny}}`` | 1 |
| ``\kappa_{\mathrm{p}}``, ``\kappa_{\mathrm{c}}`` | the peak of a seeded spectrum; the outer limit of the forced band | m⁻¹ |
| ``\kappa_m``, ``\Delta\kappa`` | the centre of spectral shell ``m``; the shell width | m⁻¹ |
| ``\nu``, ``\varkappa`` | viscosity; the supersaturation's diffusivity | m²/s |
| ``D`` | a field's diffusivity, ``\nu`` for the velocity and ``\varkappa`` for the scalar | m²/s |
| ``k``, ``\tilde{k}`` | turbulent kinetic energy; in box units, ``k/(\varepsilon L)^{2/3}`` | m²/s², 1 |
| ``k_{\mathrm{band}}``, ``k_\infty`` | the energy (or scalar variance) in the forced band; the target of [`VarianceController`](@ref GBGCloudPhysics.Forcing.VarianceController) | m²/s², or 1 for the scalar |
| ``\varepsilon``, ``\varepsilon_\varphi`` | dissipation rate of kinetic energy; of scalar variance | m²/s³, s⁻¹ |
| ``E(\kappa)``, ``E_m`` | energy spectrum; the energy of shell ``m`` | m³/s², m²/s² |
| ``S_{ij}``, ``\boldsymbol{S}`` | strain-rate tensor | s⁻¹ |
| ``S``, ``C_S`` | velocity-derivative skewness; its isotropy constant ([`derivative_skewness`](@ref GBGCloudPhysics.Observables.derivative_skewness)) | 1 |
| ``\eta``, ``\tau_\eta``, ``u_\eta`` | Kolmogorov length, time and velocity | m, s, m/s |
| ``u'``, ``\lambda`` | root-mean-square velocity of one component; the Taylor microscale | m/s, m |
| ``\mathrm{Re}_\lambda``, ``\mathrm{Re}_{\mathrm{box}}`` | Taylor-microscale and box Reynolds numbers | 1 |
| ``L_{11}``, ``L_{22}``, ``L_\mathrm{E}``, ``R_{ii}(r)`` | longitudinal, transverse and trace integral scales; the trace velocity correlation at separation ``r`` ([`integral_length`](@ref GBGCloudPhysics.Observables.integral_length)) | m, m²/s² |
| ``l``, ``k(l)``, ``\varepsilon(l)`` | the side of a subdomain cube; the energy and dissipation below it | m, m²/s², m²/s³ |
| ``A(\boldsymbol{\kappa})``, ``A`` | the linear forcing rate of a mode | s⁻¹ |
| ``\boldsymbol{f}`` | the forcing term in the momentum or scalar equation | m/s², s⁻¹ |
| ``G``, ``t_\ell`` | the controller's gain; the large-eddy turnover time | 1, s |
| ``\sigma^2``, ``T_{\mathrm{L}}``, ``\boldsymbol{a}_{\boldsymbol{\kappa}}`` | variance, correlation time and mode amplitudes of the [`StochasticOU`](@ref GBGCloudPhysics.Forcing.StochasticOU) forcing | —, s, — |
| ``C_{\mathrm{K}}`` | the Kolmogorov constant, 1.5 | 1 |
| ``\mathfrak{F}^{(s)}`` | the supersaturation forcing | s⁻¹ |
| ``m_\phi`` | the phase's multiplicity: physical particles per particle followed | 1 |
| ``C_\phi(\boldsymbol{x})`` | the phase's condensation rate on the grid, scattered from its particles | s⁻¹ |
| ``G(\boldsymbol{x} - \boldsymbol{x}_\alpha)`` | the scatter stencil: the interpolation stencil divided by the cell volume | m⁻³ |
| ``\hat{D}``, ``\Delta\hat{D}``, ``\hat{C}`` | the supersaturation depletion; the water the particles take over an interval; its rate ([`advance_supersaturation_depletion!`](@ref GBGCloudPhysics.Generator.advance_supersaturation_depletion!)) | 1, 1, s⁻¹ |
| ``L`` in that function, ``z``, ``\varphi_1(z)`` | the linear operator ``A - \varkappa \lvert\boldsymbol{\kappa}\rvert^2``; ``z = L \delta t``; ``(\mathrm{e}^z - 1)/z`` | s⁻¹, 1, 1 |
| ``\tau``, ``j``, ``q``, ``z_j`` | in the step bounds of `DNS`: the smaller of the Kolmogorov and phase relaxation times; the order of `AB(j)`; the exponent of the shortened first steps; the stability length of `AB(j)` | s, 1, 1, 1 |

## The numerical schemes

The parcel's Rosenbrock scheme and its step control, the field schemes, and the particle scheme.

| Symbol | Meaning | Unit |
|:-------|:--------|:-----|
| ``\Delta t``, ``\delta t`` | the step; a substep or interval within it | s |
| ``\Delta t_n``, ``\Delta t_0``, ``t_n`` | the controller's current step; a trial first step; the time of step ``n`` | s |
| ``\boldsymbol{u}`` in [`RosenbrockW34`](@ref GBGCloudPhysics.Propagator.RosenbrockW34) | the scheme's variable, the squared radii ``(r_\text{w}^2, r_\text{i}^2)`` | m² |
| ``\boldsymbol{f}``, ``\boldsymbol{J}``, ``\boldsymbol{I}`` | the growth of both phases, its Jacobian, the identity | m²/s, s⁻¹, 1 |
| ``\boldsymbol{k}_i``; ``a_{ij}``, ``c_{ij}``, ``c_i``, ``d_i``, ``b_i``, ``\tilde{b}_i``, ``\gamma`` | stage increments; the tableau of ROS34PW1a | m²; 1 |
| ``e_{r^2}``, ``e_r``, ``e_\phi`` | embedded error estimates of the squared radius and of the radius | m², m |
| ``u_\phi`` in [`error_norm`](@ref GBGCloudPhysics.Propagator.error_norm) | the phase's radius, scaling the relative tolerance | m |
| ``\mathrm{err}``, ``\mathrm{err}_{\text{old}}`` | the tolerance-weighted error norm; the previous accepted one | 1 |
| ``q``, ``q_{\min}``, ``q_{\max}``, ``\beta_1``, ``\beta_2``, ``\gamma``, ``p`` | in [`StepController`](@ref GBGCloudPhysics.Propagator.StepController): the step divisor, its bounds, the exponents, the safety factor, the scheme's order | 1 |
| ``d_0``, ``d_1``, ``d_2`` | norms of the state, its rate and its second derivative in [`initial_step`](@ref GBGCloudPhysics.Propagator.initial_step), each weighted by the tolerances | 1, s⁻¹, s⁻² |
| ``\tau`` in [`land_on_crossing`](@ref GBGCloudPhysics.Propagator.land_on_crossing) | the trial step of the search for complete evaporation | s |
| ``C``, ``C_{\mathrm{CFL}}``, ``y_{\mathrm{s}}`` | the Courant number; the scheme's imaginary-axis stability limit ([`recommended_cfl`](@ref GBGCloudPhysics.Propagator.recommended_cfl)) | 1 |
| ``\mathcal{E}``, ``\mathcal{E}_D`` | the diffusive integrating factor of a mode | 1 |
| ``\hat{q}``, ``\boldsymbol{h}``, ``\widehat{\boldsymbol{N}}`` | in [`IFLowStorageRK3`](@ref GBGCloudPhysics.Propagator.IFLowStorageRK3): the fields carried, the accumulator, the right-hand side | — |
| ``a_i``, ``b_i``, ``c``, ``d`` | its stage coefficients, abscissae and node increments | 1 |
| ``z``, ``R(z)`` | an eigenvalue of the right-hand side times the step; the stability function | 1 |
| ``k``, ``b_j`` | the order of [`AB`](@ref GBGCloudPhysics.Propagator.AB) (the samples it integrates over); its weights | 1 |
| ``\gamma``, ``\delta``, ``\Lambda``, ``C^m`` | in `AB`: a compression rate of the flow; a perturbation; a Lipschitz constant; an interpolant with ``m`` continuous derivatives | s⁻¹, m, s⁻¹, — |
| ``f(t)``, ``m``, ``d`` | in [`time_derivative!`](@ref GBGCloudPhysics.State.time_derivative!): a quantity along a trajectory; the derivative's order; the number of samples | —, 1, 1 |

## Letters with more than one meaning

Each row is one letter; the meanings are separated by context, and the entry after each names where
it holds.

| Symbol | Meanings, and where each holds |
|:-------|:-------------------------------|
| ``\kappa`` | hygroscopicity (`KöhlerKelvin`); wavenumber magnitude, bold the wavevector (the fields); excess of variance (`noise_correction`) |
| ``\varkappa`` | the supersaturation diffusivity; in the turbulence statistics, the diffusivity of any scalar |
| ``\lambda`` | the fluctuations' relaxation rate (the stochastic models); the Taylor microscale (the turbulence statistics); with a subscript 2 or 3, the conditions' multipliers |
| ``\Lambda`` | a Lipschitz constant (`AB`) |
| ``\gamma`` | the noise correction ``\gamma_n`` (`IFHeun`); the ROS34PW1a diagonal (`RosenbrockW34`); the safety factor (`StepController`); a compression rate (`AB`) |
| ``c`` | the increment's scale (`IFHeun`); the corrector's factor, which `IFHeun` writes ``\gamma_n`` (`noise_correction`); stage abscissae (`RosenbrockW34`, `IFLowStorageRK3`) |
| ``C`` | condensation rates ``C_\phi`` (the stochastic models and the fields); the Courant number ([`CFLStep`](@ref GBGCloudPhysics.Propagator.CFLStep)); the isotropy and Kolmogorov constants ``C_S``, ``C_{\mathrm{K}}``; smoothness ``C^m`` (`AB`) |
| ``G`` | the sink on a fluctuation (the stochastic models); the scatter stencil (`DNS`); the controller's gain (`VarianceController`) |
| ``f`` | the growth ``f_\phi`` (`growth_jacobian`) and ``\boldsymbol{f}`` (`RosenbrockW34`); probability densities (`NonstationaryLangevin`); a forcing term (the fields); a quantity along a trajectory (`time_derivative!`); the ice fraction ``f_\text{i}``; the band fractions ``f_{\mathrm{ret}}``, ``f_{\mathrm{res}}`` |
| ``g`` | gravitational acceleration; with a phase subscript, the growth law |
| ``u`` | the updraft ``u_\text{vert}``; velocity ``\boldsymbol{u}`` (the fields); the squared radii (`RosenbrockW34`); the radii (`error_norm`); ``u'``, ``u_\eta`` (the turbulence statistics) |
| ``k`` | kinetic energy (the fields); the order of `AB`; stage increments ``\boldsymbol{k}_i`` (`RosenbrockW34`) |
| ``A`` | the thermodynamic coefficients ``A_1`` to ``A_4``; a linear forcing rate (the fields) |
| ``L`` | the side of the box; the latent heats ``L_\text{w}``, ``L_\text{i}``; integral scales ``L_{11}``, ``L_{22}``, ``L_\mathrm{E}``; the linear operator (`advance_supersaturation_depletion!`) |
| ``T`` | temperature; the length of a run; ``T_{\mathrm{L}}``, a correlation time |
| ``N`` | grid points per axis; the number of particles in a set ([`PhaseParticles`](@ref GBGCloudPhysics.State.PhaseParticles)); ``N_\phi``, the particles sampled; ``\widehat{\boldsymbol{N}}``, a right-hand side |
| ``n`` | number concentration ``n_\phi``; a step index; the number of steps of a run ([`run!`](@ref)) |
| ``h`` | the height risen; the highest forced shell ([`band_energy_fraction`](@ref GBGCloudPhysics.Forcing.band_energy_fraction)); a displacement ``h_a`` (phase-shift dealiasing); the accumulator ``\boldsymbol{h}`` |
| ``D`` | a diffusivity; the supersaturation depletion ``\hat{D}`` |
| ``d`` | tableau coefficients and node increments; the norms ``d_0``, ``d_1``, ``d_2``; the number of trail samples |
| ``b`` | the noise amplitude; scheme weights |
| ``q`` | mixing ratios; the step divisor (`StepController`); the exponent of the shortened first steps; the fields carried ``\hat{q}`` |
| ``z`` | an eigenvalue times the step; ``L \delta t``; the stability length ``z_j`` |
| ``\alpha`` | a particle index; the relaxation's factor over a step (`IFHeun`, `StochasticOU`) |
| ``\eta`` | the Gaussian increment (`IFHeun`); the Kolmogorov length |
| ``\tau`` | a trial step (`land_on_crossing`); the smaller of two times (`DNS`); with a subscript, the correlation, dissipation, phase relaxation and Kolmogorov times |
| ``\varepsilon`` | dissipation rate of kinetic energy; with a subscript, of a scalar's variance |
| ``\sigma`` | ``\sigma_{s_\text{w}}^2``, the fluctuations' variance; ``\sigma^2``, the forcing's variance; ``\sigma_\text{w}``, surface tension |
| ``\phi``, ``\varphi`` | ``\phi``, the phase index; ``\varphi``, a forced scalar, and ``\varphi_1``, the function ``(\mathrm{e}^z - 1)/z`` |
| ``r`` | a radius; a separation (`integral_length`) |
| ``S`` | the strain-rate tensor, bold or with indices; the skewness, italic |
| ``s``, ``s_\text{w}`` | a supersaturation; in the step, a fluctuation; ``s_\text{w}`` the local value or, on the parcel, the mean |
| ``t``, ``\Delta t`` | time; in `time_derivative!`, ``\Delta t`` the spacing of the samples |
