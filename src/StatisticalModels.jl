"""
    StatisticalModels

Statistical (Langevin) model rungs. The Stationary and Nonstationary Langevin Models realize a
`CloudSystem` as a population of Lagrangian particles whose supersaturation along each trajectory
follows a Langevin equation; the particle radii grow by the shared constitutive law. This module
holds the rungs' model and solution types; the run — the ensemble sampled, advanced with a
`Propagator` scheme, recorded at the storage cadence — is the run layer's (`SimulationRun`),
reached through `simulate(model, system)` or a `Simulation`.

- [`StationaryLangevin`](@ref) — the SLM rung.
- [`NonstationaryLangevin`](@ref) — the nSLM rung.
- [`StationaryLangevinSolution`](@ref) — the SLM's recorded, callable solution.
- [`NonstationaryLangevinSolution`](@ref) — the nSLM's.
"""
module StatisticalModels

using ..Systems: CloudSystem, simulate           # referenced by the docstrings
using ..State: PhaseSamples, TracerSamples, EnsembleState
using ..Observables: mean_s_w, mean_s_i

export StationaryLangevin, NonstationaryLangevin,
       StationaryLangevinSolution, NonstationaryLangevinSolution


# The bracket [t_k, t_{k+1}] of a stored time series containing `t`, and the interpolation weight.
function _bracket(ts, t)
  ts[1] ≤ t ≤ ts[end] ||
    throw(ArgumentError("t = $t lies outside the stored interval [$(ts[1]), $(ts[end])]"))
  k = min(searchsortedlast(ts, t), length(ts) - 1)
  return k, (t - ts[k]) / (ts[k + 1] - ts[k])
end


#####################################################
#             Stationary Langevin Model             #
#####################################################

"""
    StationaryLangevin(; N_w, N_i, σ_s_w, τ_s_w)

The Stationary Langevin Model (SLM) rung. Realize a [`CloudSystem`](@ref) with
`simulate(StationaryLangevin(...), system)`: the rung samples ``N_\\text{w}`` droplets and
``N_\\text{i}`` ice particles from the system's (monodisperse) populations and evolves each
particle's radius together with the supersaturation fluctuation along its trajectory.

# Arguments
- `N_w`: number of sampled droplets ``N_\\text{w}``.
- `N_i`: number of sampled ice particles ``N_\\text{i}``.
- `σ_s_w`: standard deviation ``\\sigma_{s_\\text{w}}`` of the (stationary) supersaturation
  fluctuations; also sets the spread of the sampled initial fluctuations.
- `τ_s_w`: Lagrangian autocorrelation time ``\\tau_{s_\\text{w}}`` [s] of the fluctuations.

``N_\\text{w}`` and ``N_\\text{i}`` need not be the physical particle numbers — only the mean cubed
radii and the concentrations ``n_\\text{w}``, ``n_\\text{i}`` (from the [`CloudSystem`](@ref)) enter
the model equations; ``N_\\text{w}`` and ``N_\\text{i}`` only set how well the droplet and ice size
distributions are sampled.

# Examples

```julia
using GBGCloudPhysics
using Plots
using LaTeXStrings
using Statistics
pgfplotsx()

for command in ["\\\\usepackage{amsmath}"]
  if command ∉ PGFPlotsX.CUSTOM_PREAMBLE
    push!(PGFPlotsX.CUSTOM_PREAMBLE, command)
  end
end

system = CloudSystem(
  reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air             = GasPhase(s_w = 0.0, u_vert = 0.0),
  droplets        = CondensedPhase(n = 20e6,  r = 5e-6),
  ice             = CondensedPhase(n = 0.1e6, r = 1e-6))

sms = @time simulate(
  StationaryLangevin(N_w = 10^4, N_i = 10^3, σ_s_w = 0.02, τ_s_w = 60.0),
  system;
  t_max = 350,
  dt_save = 1.0,
  dt = 0.01,
)

plot(sms.t, [vec(mean(sms.r_w, dims = 1)), vec(mean(sms.r_i, dims = 1))] / 1e-6, xlabel = L"\$t\$, [s]", size = (640, 480),
  label = [L"\$\\langle r_\\text{w} \\rangle\$, [\$\\mu\$m]" L"\$\\langle r_\\text{i} \\rangle\$, [\$\\mu\$m]"],
  xlims = (0, 350), ylims = (0, 60),
  legend = :topleft,
)

display(plot!())

savefig("stationary_langevin_solution.svg")
```

This should result in the following plot:

![Stationary Langevin Model radii plot](stationary_langevin_solution.svg)

# The Stationary Langevin Model

The Stationary Langevin Model (SLM) assumes a statistically stationary state of turbulent
supersaturation fluctuations, which is unaffected by the phase change of droplets and ice
particles. In particular, both the variance ``\\sigma_{s_\\text{w}} = \\langle s_\\text{w}'^2 \\rangle`` and its dissipation rate ``\\varepsilon_{s_\\text{w}}`` are constant in time, and ``s_\\text{w}'`` is Gaussian-distributed. Turbulent fluctuations do, however, affect the growth of droplets and ice particles; in that regard the particle dynamics is enslaved to that of supersaturation fluctuations. Below we list the SLM equations. The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics)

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
  & 2 A_{3, \\text{w}} \\bigl( \\langle s_\\text{w} \\rangle + s_\\text{w}' \\bigr) && \\text{if \$ r_\\text{w} > r_\\text{min}\$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned} \\\\
  \\frac{\\mathrm{d} r_\\text{i}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{i}} \\bigl(\\langle s_\\text{i} \\rangle + s_\\text{i}' \\bigr) && \\text{if \$ r_\\text{i} > r_\\text{min}\$}, \\\\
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

Both ``\\sigma_{s_\\text{w}}`` and ``\\tau_{s_\\text{w}}`` are treated as constant in time and must be supplied to run the model.
"""
struct StationaryLangevin{T}
  N_w   :: Int
  N_i   :: Int
  σ_s_w :: T
  τ_s_w :: T
end
function StationaryLangevin(; N_w, N_i, σ_s_w, τ_s_w)
  N_w ≥ 1 && N_i ≥ 1 || throw(ArgumentError("`N_w` and `N_i` must be at least 1, got N_w = $N_w, N_i = $N_i"))
  isfinite(σ_s_w) && σ_s_w ≥ 0 || throw(ArgumentError("`σ_s_w` must be a non-negative, finite standard deviation, got $σ_s_w"))
  isfinite(τ_s_w) && τ_s_w > 0 || throw(ArgumentError("`τ_s_w` must be a positive, finite time [s], got $τ_s_w"))
  return StationaryLangevin(N_w, N_i, promote(σ_s_w, τ_s_w)...)
end


"""
    StationaryLangevinSolution

Solution returned by `simulate(::StationaryLangevin, system)`, holding the evolution of
``N_\\text{w}`` droplets and ``N_\\text{i}`` ice particles across ``N_t`` stored timesteps.

# Fields

Time series of size ``N_t`` (`t` a `Vector{Float64}`, the run's clock; the rest `Vector{T}`, the run's element type):
- `t`: time points ``t`` [s] at which the solution was stored.
- `mean_s_w`, `mean_s_i`: parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle``,
  ``\\langle s_\\text{i} \\rangle`` over water and ice.

Time series of size ``(N_\\text{w}, N_t)`` and ``(N_\\text{i}, N_t)`` (`Matrix{T}`):
- `r_w`, `r_i`: droplet and ice particle radii [m].
- `fluct_s_w_w`, `fluct_s_w_i`: supersaturation fluctuation ``s_\\text{w}'`` at the droplet and
  ice particle positions.

Additional:
- `parameters`: the run's [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions) record; `s_w_inv`: the conserved invariant the run fixed from its initial ensemble.

# Interpolation

Call the solution object `sol` at a time `t`, i.e. `sol(t)`, for the state **linearly
interpolated** between the two stored instants bracketing `t` (the run has no state between them);
returns a named tuple with fields `mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `fluct_s_w_w`,
`fluct_s_w_i`, the mean supersaturations reconstructed from the interpolated radii.
"""
struct StationaryLangevinSolution{T, P}
  t           :: Vector{Float64}
  mean_s_w    :: Vector{T}
  mean_s_i    :: Vector{T}
  r_w         :: Matrix{T}
  r_i         :: Matrix{T}
  fluct_s_w_w :: Matrix{T}
  fluct_s_w_i :: Matrix{T}
  parameters  :: P
  s_w_inv     :: T
end

function (sms::StationaryLangevinSolution{T})(t) where {T}
  k, θ = _bracket(sms.t, t)
  θ = T(θ)                                                       # the interpolant in the run's element type
  lerp(A) = @views (1 - θ) .* A[:, k] .+ θ .* A[:, k + 1]
  r_w, r_i = lerp(sms.r_w), lerp(sms.r_i)
  fluct_s_w_w, fluct_s_w_i = lerp(sms.fluct_s_w_w), lerp(sms.fluct_s_w_i)
  s_w = mean_s_w(EnsembleState(PhaseSamples(r_w, fluct_s_w_w), PhaseSamples(r_i, fluct_s_w_i), nothing),
                 t, sms.parameters, sms.s_w_inv)
  return (mean_s_w = s_w, mean_s_i = mean_s_i(s_w, sms.parameters), r_w = r_w, r_i = r_i,
          fluct_s_w_w = fluct_s_w_w, fluct_s_w_i = fluct_s_w_i)
end


########################################################
#             Nonstationary Langevin Model             #
########################################################

"""
    NonstationaryLangevin(; N_w, N_i, N, σ_s_w, τ_s_w, τ_ε_s_w)

The Nonstationary Langevin Model (nSLM) rung. Like [`StationaryLangevin`](@ref) but the
supersaturation variance evolves dynamically and is sampled by `N` *empty tracers* — Lagrangian
particles without a condensed phase that track the parcel's supersaturation field. Realize a
[`CloudSystem`](@ref) with `simulate(NonstationaryLangevin(...), system)`.

# Arguments
- `N_w`: number of sampled droplets ``N_\\text{w}``.
- `N_i`: number of sampled ice particles ``N_\\text{i}``.
- `N`: number of empty tracers ``N`` sampling the Eulerian supersaturation distribution.
- `σ_s_w`: standard deviation of the sampled *initial* supersaturation fluctuations (the variance
  evolves thereafter and is read off the tracers).
- `τ_s_w`: timescale ``\\tau_{s_\\text{w}}`` [s] of fluctuation decorrelation along trajectories.
- `τ_ε_s_w`: dissipation timescale ``\\tau_{\\varepsilon_{s_\\text{w}}}`` [s] of the fluctuation
  variance (use `Inf` for a forced, non-decaying field).

As for the SLM, ``N_\\text{w}``, ``N_\\text{i}`` and ``N`` only control sampling quality, not the
physical particle numbers, which enter through the concentrations ``n_\\text{w}``, ``n_\\text{i}``.

# Examples

```julia
using GBGCloudPhysics
using Plots
using LaTeXStrings
using Statistics
pgfplotsx()

for command in ["\\\\usepackage{amsmath}"]
  if command ∉ PGFPlotsX.CUSTOM_PREAMBLE
    push!(PGFPlotsX.CUSTOM_PREAMBLE, command)
  end
end

system = CloudSystem(
  reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air             = GasPhase(s_w = 0.0, u_vert = 0.0),
  droplets        = CondensedPhase(n = 20e6,  r = 5e-6),
  ice             = CondensedPhase(n = 0.1e6, r = 1e-6))

sms = @time simulate(
  NonstationaryLangevin(N_w = 10^3, N_i = 10^3, N = 10^4, σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0),
  system;
  t_max = 350,
  dt_save = 1.0,
  dt = 0.01,
)

plot(sms.t, [vec(mean(sms.r_w, dims = 1)), vec(mean(sms.r_i, dims = 1))] / 1e-6, xlabel = L"\$t\$, [s]", size = (640, 480),
  label = [L"\$\\langle r_\\text{w} \\rangle\$, [\$\\mu\$m]" L"\$\\langle r_\\text{i} \\rangle\$, [\$\\mu\$m]"],
  xlims = (0, 350), ylims = (0, 60),
  legend = :topleft,
)

display(plot!())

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
  & 2 A_{3, \\text{w}} \\bigl( \\langle s_\\text{w} \\rangle + s_\\text{w}' \\bigr) && \\text{if \$ r_\\text{w} > r_\\text{min}\$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned} \\\\
  \\frac{\\mathrm{d} r_\\text{i}^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{i}} \\bigl(\\langle s_\\text{i} \\rangle + s_\\text{i}' \\bigr) && \\text{if \$ r_\\text{i} > r_\\text{min}\$}, \\\\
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

Setting ``\\tau_{\\varepsilon_{s_\\text{w}}} = \\infty`` corresponds to a forced supersaturation field, where dissipation is perfectly countered by the forcing.

The fluctuating conditional condensation and deposition rates are

```math
\\begin{aligned}
  \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle
	&= 4 \\pi \\frac{\\rho_\\text{w}}{\\rho_0} A_{3, \\text{w}} \\langle n_\\text{w} \\rangle \\frac{f_\\text{w}(s_\\text{w}', t)}{f(s_\\text{w}', t)} \\langle r_\\text{w} \\mid s_\\text{w}', t \\rangle s_\\text{w} - \\langle C_\\text{w} \\rangle, \\\\[2ex]
  \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle
	&= 4 \\pi \\frac{\\rho_\\text{i}}{\\rho_0} A_{3, \\text{i}} \\langle n_\\text{i} \\rangle \\frac{f_\\text{i}(s_\\text{w}', t)}{f(s_\\text{w}', t)} \\langle r_\\text{i} \\mid s_\\text{w}', t \\rangle s_\\text{i} - \\langle C_\\text{i} \\rangle.
\\end{aligned}
```

Here ``f_\\text{w}(s_\\text{w}')``, ``f_\\text{i}(s_\\text{w}')`` and ``f(s_\\text{w}')`` are probability density functions of supersaturation fluctuations among water droplets, ice particles and empty tracers respectively, estimated from the ensemble. Setting `fast_condensation_model = true` in [`simulate`](@ref) replaces these by their linear (Gaussian-closure) approximation.
"""
struct NonstationaryLangevin{T}
  N_w     :: Int
  N_i     :: Int
  N       :: Int
  σ_s_w   :: T
  τ_s_w   :: T
  τ_ε_s_w :: T
end
function NonstationaryLangevin(; N_w, N_i, N, σ_s_w, τ_s_w, τ_ε_s_w)
  N_w ≥ 1 && N_i ≥ 1 && N ≥ 2 || throw(ArgumentError("`N_w` and `N_i` must be at least 1 and `N` at least 2 (a variance needs two tracers), got N_w = $N_w, N_i = $N_i, N = $N"))
  isfinite(σ_s_w) && σ_s_w ≥ 0 || throw(ArgumentError("`σ_s_w` must be a non-negative, finite standard deviation, got $σ_s_w"))
  isfinite(τ_s_w) && τ_s_w > 0 || throw(ArgumentError("`τ_s_w` must be a positive, finite time [s], got $τ_s_w"))
  isfinite(τ_ε_s_w) && τ_ε_s_w > 0 || throw(ArgumentError("`τ_ε_s_w` must be a positive, finite time [s], got $τ_ε_s_w"))
  return NonstationaryLangevin(N_w, N_i, N, promote(σ_s_w, τ_s_w, τ_ε_s_w)...)
end


"""
    NonstationaryLangevinSolution

Solution returned by `simulate(::NonstationaryLangevin, system)`. As
[`StationaryLangevinSolution`](@ref), with an extra field `fluct_s_w` of size ``(N, N_t)`` holding
the supersaturation fluctuation ``s_\\text{w}'`` at the ``N`` empty-tracer positions.

# Interpolation

Call the solution object at a time `t` for the state linearly interpolated between the two stored
instants bracketing `t`; returns a named tuple with fields `mean_s_w`, `mean_s_i`, `r_w`, `r_i`,
`fluct_s_w_w`, `fluct_s_w_i`, `fluct_s_w`.
"""
struct NonstationaryLangevinSolution{T, P}
  t           :: Vector{Float64}
  mean_s_w    :: Vector{T}
  mean_s_i    :: Vector{T}
  r_w         :: Matrix{T}
  r_i         :: Matrix{T}
  fluct_s_w_w :: Matrix{T}
  fluct_s_w_i :: Matrix{T}
  fluct_s_w   :: Matrix{T}
  parameters  :: P
  s_w_inv     :: T
end

function (sms::NonstationaryLangevinSolution{T})(t) where {T}
  k, θ = _bracket(sms.t, t)
  θ = T(θ)                                                       # the interpolant in the run's element type
  lerp(A) = @views (1 - θ) .* A[:, k] .+ θ .* A[:, k + 1]
  r_w, r_i = lerp(sms.r_w), lerp(sms.r_i)
  fluct_s_w_w, fluct_s_w_i, fluct_s_w = lerp(sms.fluct_s_w_w), lerp(sms.fluct_s_w_i), lerp(sms.fluct_s_w)
  s_w = mean_s_w(EnsembleState(PhaseSamples(r_w, fluct_s_w_w), PhaseSamples(r_i, fluct_s_w_i),
                               TracerSamples(fluct_s_w)), t, sms.parameters, sms.s_w_inv)
  return (mean_s_w = s_w, mean_s_i = mean_s_i(s_w, sms.parameters), r_w = r_w, r_i = r_i,
          fluct_s_w_w = fluct_s_w_w, fluct_s_w_i = fluct_s_w_i, fluct_s_w = fluct_s_w)
end


end # module StatisticalModels
