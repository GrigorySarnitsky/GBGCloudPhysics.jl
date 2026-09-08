"""
    StochasticModels

The statistical (Langevin) models. The Stationary and Nonstationary Langevin Models simulate a
`CloudSystem` as a population of Lagrangian particles, each carrying the supersaturation
fluctuation it sees along its own trajectory, which follows a Langevin equation; the particle radii
grow by the same growth law the parcel model uses. They are the parcel-mean picture with turbulent
supersaturation fluctuations added.

This module defines the two model types. Each is the assumption it makes about the fluctuations and
nothing else: the turbulence itself — the spread and the timescales of the fluctuations — is a
property of the cloud and is stated in the `CloudSystem`, and how many particles are sampled is a
matter of accuracy and is given to the run. A run is set up with `simulate(model, system; …)` or
as a `Simulation`, which samples the ensemble, advances it at a fixed timestep and stores a
snapshot at the requested cadence.

- [`StationaryLangevin`](@ref) — the Stationary Langevin Model (SLM), for fluctuations of fixed variance.
- [`NonstationaryLangevin`](@ref) — the Nonstationary Langevin Model (nSLM), whose fluctuation variance evolves with the phase change.
"""
module StochasticModels

using ..Systems: CloudSystem, SupersaturationFluctuations, simulate   # referenced by the docstrings
using ..Generator: ConditionalRatesKDE, ConditionalRatesLinear

export StationaryLangevin, NonstationaryLangevin


#####################################################
#             Stationary Langevin Model             #
#####################################################

"""
    StationaryLangevin()

The Stationary Langevin Model (SLM), in which the turbulent supersaturation fluctuations are
statistically stationary — of fixed variance, unaffected by the phase change. Simulate a
[`CloudSystem`](@ref) with `simulate(StationaryLangevin(), system; N_w, N_i, …)`: the model samples
``N_\\text{w}`` droplets and ``N_\\text{i}`` ice particles from the system's populations and
evolves each particle's radius together with the supersaturation fluctuation along its trajectory.
The fluctuations' standard deviation ``\\sigma_{s_\\text{w}}`` and autocorrelation time
``\\tau_{s_\\text{w}}`` are the system's
([`SupersaturationFluctuations`](@ref)); ``N_\\text{w}`` and ``N_\\text{i}`` are keywords of the
run, needed when a population gives one radius for every particle and omitted when it gives the
radii themselves, which fix the number.

``N_\\text{w}`` and ``N_\\text{i}`` need not be the physical particle numbers — only the mean cubed
radii and the concentrations ``n_\\text{w}``, ``n_\\text{i}`` (from the [`CloudSystem`](@ref)) enter
the model equations; ``N_\\text{w}`` and ``N_\\text{i}`` only set how well the droplet and ice size
distributions are sampled.

# Examples

```julia
using GBGCloudPhysics, Statistics

# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water, in turbulent air
reference    = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
fluctuations = SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0)

system = CloudSystem(
  reference_thermodynamic_state = reference,        # the base state
  air        = GasPhase(s_w = 0.0),                 # initial value; no updraft
  droplets   = CondensedPhase(n = 20e6,  r = 5e-6), # 20 cm⁻³ of 5 μm
  ice        = CondensedPhase(n = 0.1e6, r = 1e-6), # 0.1 cm⁻³ of 1 μm
  turbulence = fluctuations)                        # 2 % fluctuations, 60 s

model = StationaryLangevin()
langevin_record = simulate(model, system; N_w = 10^4, N_i = 10^3,
                           t_stop = 350.0, dt = 0.01, dt_save = 1.0)

r_w = vec(mean(langevin_record.r_w, dims = 1)) / 1e-6 # ⟨r_w⟩ [μm] per snapshot
r_i = vec(mean(langevin_record.r_i, dims = 1)) / 1e-6 # ⟨r_i⟩ [μm] per snapshot
```

`langevin_record.r_w` holds every sampled droplet's radius, one column per stored instant, so the two
means above are the droplet and the ice radii in micrometres at each of them. Drawing them takes
`Plots`, `LaTeXStrings` and the `PGFPlotsX` backend, none of them dependencies of this package:

```julia
using Plots, LaTeXStrings
pgfplotsx()

label_w = L"\$\\langle r_\\mathrm{w} \\rangle\$, [\$\\mu\$m]"
label_i = L"\$\\langle r_\\mathrm{i} \\rangle\$, [\$\\mu\$m]"

plot(langevin_record.t, [r_w, r_i], label = [label_w label_i], legend = :topleft,
  xlabel = L"\$t\$, [s]", xlims = (0, 350), ylims = (0, 60), size = (640, 480))

savefig("stationary_langevin_solution.svg")
```

This should result in the following plot:

![Stationary Langevin Model radii plot](stationary_langevin_solution.svg)

# The Stationary Langevin Model

The Stationary Langevin Model (SLM) assumes a statistically stationary state of turbulent
supersaturation fluctuations, which is unaffected by the phase change of droplets and ice
particles. In particular, both the variance ``\\sigma_{s_\\text{w}}^2 = \\langle s_\\text{w}'^2 \\rangle`` and its dissipation rate ``\\varepsilon_{s_\\text{w}}`` are constant in time, and ``s_\\text{w}'`` is Gaussian-distributed. Turbulent fluctuations do, however, affect the growth of droplets and ice particles; in that regard the particle dynamics is enslaved to that of supersaturation fluctuations. Below we list the SLM equations. The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics)

The parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle`` and ``\\langle s_\\text{i} \\rangle`` over water and ice evolve as

```math
\\begin{aligned}
  \\frac{\\mathrm{d} \\langle s_\\text{w} \\rangle}{\\mathrm{d} t}
  &= A_1 g u_\\text{vert} - A_{2, \\text{w}} \\langle C_\\text{w} \\rangle - A_{2, \\text{i}} \\langle C_\\text{i} \\rangle, \\\\
  \\langle s_\\text{i} \\rangle
  &= A_4 (\\langle s_\\text{w} \\rangle + 1) - 1.
\\end{aligned}
```

The parcel-mean condensation and deposition rates ``\\langle C_\\text{w} \\rangle`` and ``\\langle C_\\text{i} \\rangle`` are computed as
```math
  \\langle C_\\text{w} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} \\langle n_\\text{w} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{w}^3 \\rangle}{\\mathrm{d}t}, \\qquad
  \\langle C_\\text{i} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{i}}{\\rho_0} \\langle n_\\text{i} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{i}^3 \\rangle}{\\mathrm{d}t},
```

using the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle`` and ``\\langle r_\\text{i}^3 \\rangle`` of droplets and ice particles. Those are calculated over ``N_\\text{w}`` droplets and ``N_\\text{i}`` ice particles:

```math
\\langle r_\\text{w}^3 \\rangle = \\frac{1}{N_\\text{w}} \\sum_{\\alpha = 1}^{N_\\text{w}} r_{\\text{w}, \\alpha}^3 \\quad
\\langle r_\\text{i}^3 \\rangle = \\frac{1}{N_\\text{i}} \\sum_{\\alpha = 1}^{N_\\text{i}} r_{\\text{i}, \\alpha}^3.
```

The radii of each droplet and ice particle evolve according to

```math
\\begin{aligned}
  \\frac{\\mathrm{d} r_\\text{w}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{w}} \\bigl( \\langle s_\\text{w} \\rangle + s_\\text{w}' \\bigr) && \\text{if \$ r_\\text{w} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned} \\\\
  \\frac{\\mathrm{d} r_\\text{i}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{i}} \\bigl(\\langle s_\\text{i} \\rangle + s_\\text{i}' \\bigr) && \\text{if \$ r_\\text{i} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned}
\\end{aligned}
```

where the fluctuating supersaturation along each particle's trajectory is governed by the following stochastic differential equation:

```math
\\begin{aligned}
  \\frac{\\mathrm{d} s_\\text{w}'}{\\mathrm{d} t}
  &= -\\frac{1}{\\tau_{s_\\text{w}}} s_\\text{w}' + \\sqrt \\frac{2 \\sigma_{s_\\text{w}}^2}{\\tau_{s_\\text{w}}} \\frac{\\mathrm{d} W}{\\mathrm{d} t}, \\\\
  s_\\text{i}' &= A_4 s_\\text{w}'.
\\end{aligned}
```

Here ``W(t)`` is a Wiener process with independent realizations for each particle. Turbulence is characterized by the supersaturation variance ``\\sigma_{s_\\text{w}}^2`` and its Lagrangian autocorrelation time ``\\tau_{s_\\text{w}}``,

```math
\\tau_{s_\\text{w}} = \\frac{1}{\\sigma_{s_\\text{w}}^2} \\int_0^{\\infty} \\langle s_\\text{w}'(t) s_\\text{w}'(0) \\rangle \\, \\mathrm{d} t.
```

Both ``\\sigma_{s_\\text{w}}`` and ``\\tau_{s_\\text{w}}`` are treated as constant in time; the model reads them from the system's [`SupersaturationFluctuations`](@ref).
"""
struct StationaryLangevin end


########################################################
#             Nonstationary Langevin Model             #
########################################################

"""
    NonstationaryLangevin(; closure = ConditionalRatesKDE())

The Nonstationary Langevin Model (nSLM). Like [`StationaryLangevin`](@ref), but the
supersaturation variance evolves dynamically — depleted by the phase change and by dissipation —
and is sampled by *empty tracers*, Lagrangian particles without a condensed phase that follow the
parcel's supersaturation field. Simulate a [`CloudSystem`](@ref) with
`simulate(NonstationaryLangevin(), system; N_w, N_i, N_tracers, …)`: the numbers of sampled
droplets, ice particles and tracers are keywords of the run, and the turbulence — the spread
``\\sigma_{s_\\text{w}}`` of the initial fluctuations, the decorrelation time
``\\tau_{s_\\text{w}}`` along a trajectory and the dissipation time
``\\tau_{\\varepsilon_{s_\\text{w}}}`` of the variance — is the system's
([`SupersaturationFluctuations`](@ref)).

The one argument is `closure`: how the conditional condensation and deposition rates that appear
in the fluctuation equation below — the mean rates among the particles that currently see a given
fluctuation ``s_\\text{w}'`` — are estimated from the particle ensemble.
[`ConditionalRatesKDE`](@ref GBGCloudPhysics.Generator.ConditionalRatesKDE) (the default)
estimates them by kernel density estimation, so the fluctuation distributions of droplets, ice
particles and tracers may take any shape;
[`ConditionalRatesLinear`](@ref GBGCloudPhysics.Generator.ConditionalRatesLinear) replaces them by
their linear (Gaussian-closure) approximation, in which each conditional rate is proportional to
``s_\\text{w}'`` — cheaper, and exact when those distributions are jointly Gaussian.

As for the SLM, ``N_\\text{w}``, ``N_\\text{i}`` and the number of tracers ``N`` only control
sampling quality, not the physical particle numbers, which enter through the concentrations
``n_\\text{w}``, ``n_\\text{i}``; at least two tracers are needed for a variance.

# Fields
- `closure` — how the conditional condensation and deposition rates are estimated.

# Examples

```julia
using GBGCloudPhysics, Statistics

# a mixed-phase cloud at 700 hPa and −15 °C, saturated over water, in turbulent air
reference    = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
fluctuations = SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0)

system = CloudSystem(
  reference_thermodynamic_state = reference,        # the base state
  air        = GasPhase(s_w = 0.0),                 # initial value; no updraft
  droplets   = CondensedPhase(n = 20e6,  r = 5e-6), # 20 cm⁻³ of 5 μm
  ice        = CondensedPhase(n = 0.1e6, r = 1e-6), # 0.1 cm⁻³ of 1 μm
  turbulence = fluctuations)                        # 2 % fluctuations, 60 s

model = NonstationaryLangevin()                   # closure = ConditionalRatesKDE()
langevin_record = simulate(model, system; N_w = 10^3, N_i = 10^3, N_tracers = 10^4,
                           t_stop = 350.0, dt = 0.01, dt_save = 1.0)

r_w = vec(mean(langevin_record.r_w, dims = 1)) / 1e-6 # ⟨r_w⟩ [μm] per snapshot
r_i = vec(mean(langevin_record.r_i, dims = 1)) / 1e-6 # ⟨r_i⟩ [μm] per snapshot
```

`langevin_record.r_w` holds every sampled droplet's radius, one column per stored instant, so the two
means above are the droplet and the ice radii in micrometres at each of them. That run takes
minutes: the default kernel-density closure costs about 20 ms a step at these sizes, and
`closure = ConditionalRatesLinear()` is far cheaper. Drawing the radii takes `Plots`,
`LaTeXStrings` and the `PGFPlotsX` backend, none of them dependencies of this package:

```julia
using Plots, LaTeXStrings
pgfplotsx()

label_w = L"\$\\langle r_\\mathrm{w} \\rangle\$, [\$\\mu\$m]"
label_i = L"\$\\langle r_\\mathrm{i} \\rangle\$, [\$\\mu\$m]"

plot(langevin_record.t, [r_w, r_i], label = [label_w label_i], legend = :topleft,
  xlabel = L"\$t\$, [s]", xlims = (0, 350), ylims = (0, 60), size = (640, 480))

savefig("nonstationary_langevin_solution.svg")
```

This should result in the following plot:

![Nonstationary Langevin Model radii plot](nonstationary_langevin_solution.svg)

# The Nonstationary Langevin Model

The Nonstationary Langevin Model (nSLM) assumes that the supersaturation evolution along the paths of droplets, ice particles or empty tracers is governed by the same equation, although the distributions of ``s_\\text{w}'`` might differ between the three kinds of particles. The empty tracers are supposed to sample the Eulerian distribution of supersaturation fluctuations, thus they represent Lagrangian particles uniformly distributed across the parcel (the flow is incompressible). We also neglect the supersaturation production due to the vertical velocity fluctuations inside the parcel and keep only the production of the mean supersaturation due to the motion of the parcel as a whole.

Below we list the nSLM equations. The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics)

The parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle`` and ``\\langle s_\\text{i} \\rangle`` over water and ice evolve as

```math
\\begin{aligned}
  \\frac{\\mathrm{d} \\langle s_\\text{w} \\rangle}{\\mathrm{d} t}
  &= A_1 g u_\\text{vert} - A_{2, \\text{w}} \\langle C_\\text{w} \\rangle - A_{2, \\text{i}} \\langle C_\\text{i} \\rangle, \\\\
  \\langle s_\\text{i} \\rangle
  &= A_4 (\\langle s_\\text{w} \\rangle + 1) - 1.
\\end{aligned}
```

The parcel-mean condensation and deposition rates ``\\langle C_\\text{w} \\rangle`` and ``\\langle C_\\text{i} \\rangle`` are computed as
```math
  \\langle C_\\text{w} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} \\langle n_\\text{w} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{w}^3 \\rangle}{\\mathrm{d}t}, \\qquad
  \\langle C_\\text{i} \\rangle
  = \\frac{4}{3} \\pi \\frac{\\rho_\\text{i}}{\\rho_0} \\langle n_\\text{i} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{i}^3 \\rangle}{\\mathrm{d}t}.
```

The radii of each droplet and ice particle evolve according to

```math
\\begin{aligned}
  \\frac{\\mathrm{d} r_\\text{w}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{w}} \\bigl( \\langle s_\\text{w} \\rangle + s_\\text{w}' \\bigr) && \\text{if \$ r_\\text{w} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned} \\\\
  \\frac{\\mathrm{d} r_\\text{i}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{i}} \\bigl(\\langle s_\\text{i} \\rangle + s_\\text{i}' \\bigr) && \\text{if \$ r_\\text{i} > 0 \$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned}
\\end{aligned}
```

where the fluctuating supersaturation along each particle's trajectory is governed by the following stochastic differential equation:

```math
\\begin{aligned}
  \\frac{\\mathrm{d} s_\\text{w}'}{\\mathrm{d} t}
  &= -A_{2, \\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}', t \\rangle - A_{2, \\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}', t \\rangle - \\biggl( \\frac{1}{\\tau_{s_\\text{w}}} + \\frac{1}{\\tau_{\\varepsilon_{s_\\text{w}}}} \\biggr) s_\\text{w}' + \\sqrt \\frac{2 \\langle s_\\text{w}'^2 \\rangle}{\\tau_{s_\\text{w}}} \\frac{\\mathrm{d} W}{\\mathrm{d} t}, \\\\
  s_\\text{i}' &= A_4 s_\\text{w}'.
\\end{aligned}
```

Here ``W(t)`` is a Wiener process with independent realizations for each particle, and the supersaturation variance ``\\langle s_\\text{w}'^2 \\rangle`` is that over the empty tracers. Turbulence is characterized by the two timescales, ``\\tau_{s_\\text{w}}`` and ``\\tau_{\\varepsilon_{s_\\text{w}}}``. The role of ``\\tau_{\\varepsilon_{s_\\text{w}}}`` is easiest to understand from the equation for ``\\langle s_\\text{w}'^2 \\rangle`` that follows from the nSLM:

```math
  \\frac{\\mathrm{d} \\langle s_\\text{w}'^2 \\rangle}{\\mathrm{d} t}
	= -2 A_{2,\\text{w}} \\langle C_\\text{w}' s_\\text{w}' \\rangle - 2 A_{2,\\text{i}} \\langle C_\\text{i}' s_\\text{w}' \\rangle - \\frac{2 \\langle s_\\text{w}'^2 \\rangle}{\\tau_{\\varepsilon_{s_\\text{w}}}}.
```

The last term is the dissipation of the variance; the longer ``\\tau_{\\varepsilon_{s_\\text{w}}}``, the weaker it is. In the limit ``\\tau_{\\varepsilon_{s_\\text{w}}} \\to \\infty`` the term vanishes and the equations describe a forced supersaturation field, in which dissipation is perfectly countered by the forcing — reached by giving the system's `SupersaturationFluctuations` `τ_ε_s_w = Inf`, its default. The variance is then still depleted by the growing particles through the term before it, so this is not the stationary model, in which the variance never changes at all.

The fluctuating conditional condensation and deposition rates are

```math
\\begin{aligned}
  \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle
	&= 4 \\pi \\frac{\\rho_\\text{w}}{\\rho_0} A_{3, \\text{w}} \\langle n_\\text{w} \\rangle \\frac{f_\\text{w}(s_\\text{w}', t)}{f(s_\\text{w}', t)} \\langle r_\\text{w} \\mid s_\\text{w}', t \\rangle s_\\text{w} - \\langle C_\\text{w} \\rangle, \\\\[2ex]
  \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle
	&= 4 \\pi \\frac{\\rho_\\text{i}}{\\rho_0} A_{3, \\text{i}} \\langle n_\\text{i} \\rangle \\frac{f_\\text{i}(s_\\text{w}', t)}{f(s_\\text{w}', t)} \\langle r_\\text{i} \\mid s_\\text{w}', t \\rangle s_\\text{i} - \\langle C_\\text{i} \\rangle.
\\end{aligned}
```

Here ``f_\\text{w}(s_\\text{w}')``, ``f_\\text{i}(s_\\text{w}')`` and ``f(s_\\text{w}')`` are probability density functions of supersaturation fluctuations among water droplets, ice particles and empty tracers respectively, estimated from the particle ensemble. The model's `closure = ConditionalRatesLinear()` replaces these by their linear (Gaussian-closure) approximation.
"""
struct NonstationaryLangevin{C}
  closure :: C
end
function NonstationaryLangevin(; closure = ConditionalRatesKDE())
  closure isa Union{ConditionalRatesKDE, ConditionalRatesLinear} ||
    throw(ArgumentError("`closure` must be a `ConditionalRatesKDE` or a `ConditionalRatesLinear`, got $(typeof(closure))"))
  return NonstationaryLangevin(closure)
end

end # module StochasticModels
