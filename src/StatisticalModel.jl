"""
Family of our statistical models.
"""
module StatisticalModel

export stationary_langevin_model_parameters,    simulate_stationary_langevin_model,
       nonstationary_langevin_model_parameters, simulate_nonstationary_langevin_model

using SciMLBase: SDEProblem, solve
using StochasticDiffEq
using RecursiveArrayTools: ArrayPartition
using Statistics: mean, var
using KernelDensity: kde, InterpKDE, pdf

using ..Thermodynamics: thermodynamic_parameters

#####################################################
#             Stationary Langevin Model             #
#####################################################

"""
    StationaryLangevinModelSolution

Solution object for the Stationary Langevin Model (SLM) produced by [`simulate_stationary_langevin_model`](@ref). Contains data on the parcel evolution with ``N_\\text{w}`` droplets and ``N_\\text{i}`` ice particles across ``N_t`` timesteps.

# Fields

Time series data of type `Array{Float64, 1}` and size ``N_t``:
- `t`: time points ``t`` [s] at which the solution was stored by the SDE solver.
- `mean_s_w`: parcel–mean supersaturation ``\\langle s_\\text{w} \\rangle`` with respect to liquid water.
- `mean_s_i`: parcel–mean supersaturation ``\\langle s_\\text{i} \\rangle`` with respect to ice.

Time series data of type `Array{Float64, 2}` and size ``(N_\\text{w}, N_t)``:
- `r_w`: droplet radii ``r_\\text{w}`` [m].
- `fluct_s_w_w`: value of the supersaturation fluctuation ``s_\\text{w}'`` at the droplets positions relative to the parcel-mean ``\\langle s_\\text{w} \\rangle``.

Time series data of type `Array{Float64, 2}` and size ``(N_\\text{i}, N_t)``:
- `r_i`: ice particle radii ``r_\\text{i}`` [m].
- `fluct_s_w_i`: value of the supersaturation fluctuation ``s_\\text{w}'`` at the ice particles positions relative to the parcel-mean ``\\langle s_\\text{w} \\rangle``.

Additional data:
- `parameters`: named tuple containing the thermodynamic and other parameters used in the simulation.
- `sde_solution`: the underlying [`RODESolution`](https://docs.sciml.ai/DiffEqDocs/stable/types/rode_types/#SciMLBase.RODESolution) object returned by [`DifferentialEquations.jl`.](https://docs.sciml.ai/DiffEqDocs/stable/basics/solution/)

# Solution interpolation

To interpolate the solution between the stored time stamps, call the `StationaryLangevinModelSolution` object e.g. `sms` at the time of interest `t`, i.e. `sms(t)`.  
This returns a named tuple with fields `mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `fluct_s_w_w` and `fluct_s_w_i` corresponding to the variables at time `t`.
"""
struct StationaryLangevinModelSolution
  t           :: Array{Float64, 1}
  mean_s_w    :: Array{Float64, 1}
  mean_s_i    :: Array{Float64, 1}
  r_w         :: Array{Float64, 2}
  r_i         :: Array{Float64, 2}
  fluct_s_w_w :: Array{Float64, 2}
  fluct_s_w_i :: Array{Float64, 2}
  parameters
  sde_solution
end


function StationaryLangevinModelSolution(sde_solution, parameters)
  N_t = length(sde_solution.t)
  N_w = length(sde_solution.u[1].x[1])
  N_i = length(sde_solution.u[1].x[2])

  t = sde_solution.t
  
  r_w = Array{Float64, 2}(undef, N_w, N_t)
  r_i = Array{Float64, 2}(undef, N_i, N_t)

  fluct_s_w_w = Array{Float64, 2}(undef, N_w, N_t)
  fluct_s_w_i = Array{Float64, 2}(undef, N_i, N_t)

  for i in 1:N_t
    r_w[:, i]    = exp.(sde_solution.u[i].x[1])
    r_i[:, i]    = exp.(sde_solution.u[i].x[2])
    fluct_s_w_w[:, i] = sde_solution.u[i].x[3]
    fluct_s_w_i[:, i] = sde_solution.u[i].x[4]
  end

  mean_s_w = [get_mean_s_w(sde_solution.u[i].x[1], sde_solution.u[i].x[2], t[i], parameters) for i in 1:N_t]
  mean_s_i = get_s_i.(mean_s_w, Ref(parameters))
    
  return StationaryLangevinModelSolution(t, mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, parameters, sde_solution)
end


function (sms::StationaryLangevinModelSolution)(t)
  u = sms.sde_solution(t)
  r_w, r_i = exp.(u.x[1]), exp.(u.x[2])
  fluct_s_w_w, fluct_s_w_i = u.x[3], u.x[4]
  mean_s_w = get_mean_s_w(u.x[1], u.x[2], t, sms.parameters)
  mean_s_i = get_s_i(mean_s_w, sms.parameters)
  return (;mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i)
end



∂ₜln_r_w(ln_r_w, mean_s_w, fluct_s_w_w, p) = ln_r_w > p.ln_r_min ? p.A_3_w * (mean_s_w + fluct_s_w_w)         * exp(-2*ln_r_w) : 0.0
∂ₜln_r_i(ln_r_i, mean_s_i, fluct_s_w_i, p) = ln_r_i > p.ln_r_min ? p.A_3_i * (mean_s_i + p.A_4 * fluct_s_w_i) * exp(-2*ln_r_i) : 0.0

meanexp3(v) = mapreduce(x -> exp(3x), +, v) / length(v)

get_mean_s_w(ln_r_w, ln_r_i, t, p) = (p.s_w_inv + p.A_1 * p.g * p.u_vert * t
  - p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * meanexp3(ln_r_w)
  - p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * meanexp3(ln_r_i))

get_s_i(s_w, p) = p.A_4 * (s_w + 1) - 1

function diffusion_SLM!(du, u, p, t)
  b = √(2 * p.σ_s_w^2 / p.τ_s_w)
  fill!(du.x[1], 0.0)
  fill!(du.x[2], 0.0)
  fill!(du.x[3], b)
  fill!(du.x[4], b)
end

function drift_SLM!(du, u, p, t)
  ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i = u.x
  
  mean_s_w = get_mean_s_w(ln_r_w, ln_r_i, t, p)
  mean_s_i = get_s_i(mean_s_w, p)
  
  du.x[1] .= ∂ₜln_r_w.(ln_r_w, mean_s_w, fluct_s_w_w, Ref(p))
  du.x[2] .= ∂ₜln_r_i.(ln_r_i, mean_s_i, fluct_s_w_i, Ref(p))

  inv_τ_s_w = -1 / p.τ_s_w
  du.x[3] .= inv_τ_s_w .* fluct_s_w_w
  du.x[4] .= inv_τ_s_w .* fluct_s_w_i
end


"""
    stationary_langevin_model_parameters(;
      p_0, T_0, s_w_0, u_vert, mean_s_w, σ_s_w, τ_s_w,
      n_w, n_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, r_min = 1e-8
    )

Calculate thermodynamic and other parameters used by [`simulate_stationary_langevin_model`](@ref) and specified by the following physical quantities:

- `p_0`: reference pressure ``p_0`` [Pa].
- `T_0`: reference temperature ``T_0`` [K].
- `s_w_0`: reference supersaturation ``s_\\text{w, 0}`` with respect to liquid water used for linearizing the supersaturation as a function of temperature.
- `u_vert`: constant vertical velocity ``u_\\text{vert}`` [m/s] of the parcel.
- `mean_s_w`: initial parcel-mean supersaturation ``\\langle s_\\text{w} \\rangle(0)`` with respect to liquid water.
- `σ_s_w`: standard deviation ``\\sigma_{s_\\text{w}}`` of the supersaturation fluctuations.
- `τ_s_w`: Lagrangian autocorrelation time ``\\tau_{s_\\text{w}}`` [s] of the supersaturation fluctuations.
- `n_w`: parcel-mean droplet concentration ``\\langle n_\\text{w} \\rangle`` [m⁻³].
- `n_i`: parcel-mean ice concentration ``\\langle n_\\text{i} \\rangle`` [m⁻³].
- `r_w`: initial droplet radii ``r_\\text{w}`` [m], array of length ``N_\\text{w}``.
- `r_i`: initial ice particle radii ``r_\\text{i}`` [m], array of length ``N_\\text{i}``.
- `fluct_s_w_w`: initial supersaturation fluctuation values ``s_\\text{w}'(0)`` relative to the parcel-mean ``\\langle s_\\text{w} \\rangle(0)`` at the droplet positions, array of length ``N_\\text{w}``.
- `fluct_s_w_i`: initial supersaturation fluctuation values ``s_\\text{w}'(0)`` relative to the parcel-mean ``\\langle s_\\text{w} \\rangle(0)`` at the ice particle positions, array of length ``N_\\text{i}``.

Droplets (ice particles) are considered evaporated (sublimated) when their radius is smaller or equal to ``r_{\\text{min}}`` [m]. This cutoff is introduced for numerical reasons and is controlled by the argument `r_min`, which should be chosen smaller than any physically relevant particle radius. Also see [the mathematical formulation](@ref simulate_stationary_langevin_model) of the Stationary Langevin Model.

Returns a named tuple. 
"""
function stationary_langevin_model_parameters(;p_0, T_0, s_w_0, u_vert, mean_s_w, σ_s_w, τ_s_w, n_w, n_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, r_min = 1e-8)
  if length(r_w) ≠ length(fluct_s_w_w)
    throw(ArgumentError("r_w and fluct_s_w_w must be of the same length, not " *
      string(length(r_w)) * " and " * string(length(fluct_s_w_w)) * "." ))
  end

  if length(r_i) ≠ length(fluct_s_w_i)
    throw(ArgumentError("r_i and fluct_s_w_i must be of the same length, not " *
      string(length(r_i)) * " and " * string(length(fluct_s_w_i)) * "." ))
  end
  
  p = thermodynamic_parameters(p_0, T_0, s_w_0)
  s_w_inv = mean_s_w + p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * n_w * mean(r_w .^ 3) + p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * n_i * mean(r_i .^ 3)
  p_other = (u_vert = u_vert, mean_s_w_initial = mean_s_w, σ_s_w = σ_s_w, τ_s_w = τ_s_w,
    n_w = n_w, n_i = n_i, s_w_inv = s_w_inv, r_w_initial = r_w, r_i_initial = r_i,
    fluct_s_w_w_initial = fluct_s_w_w, fluct_s_w_i_initial = fluct_s_w_i,
    r_min = r_min, ln_r_min = log(r_min))
  return merge(p, p_other)
end


"""
    simulate_stationary_langevin_model(;parameters, t_max, dt_save, dt = nothing, adaptive = true, progress = false, progress_steps = 1000)

Solve the Stationary Langevin Model (SLM) for the parcel state specified by `parameters` (see [`stationary_langevin_model_parameters`](@ref)) and the following conditions:

- `t_max`: simulation duration [s].
- `dt_save`: how often to store solution [s].
- `dt`: solver timestep for `adaptive = false`, the first timestep for `adaptive = true`.
- `adaptive`: whether to use solver with an adaptive timestep.

Returns a [`StationaryLangevinModelSolution`](@ref) object.


# Example

```julia
using GBGCloudPhysics
using Plots
using LaTeXStrings
using Statistics
using Logging: global_logger
using TerminalLoggers: TerminalLogger

global_logger(TerminalLogger())

pgfplotsx()

for command in ["\\\\usepackage{amsmath}"]
  if command ∉ PGFPlotsX.CUSTOM_PREAMBLE
    push!(PGFPlotsX.CUSTOM_PREAMBLE, command)
  end
end

smp = stationary_langevin_model_parameters(
  p_0 = 700e2,
  T_0 = 258.15,
  s_w_0 = 0.0,
  u_vert = 0.0,
  mean_s_w = 0.0,
  σ_s_w = 0.02,
  τ_s_w = 60.0,
  n_w = 20e6,
  n_i = 0.1e6,
  r_w = fill(5e-6, 10^4),
  r_i = fill(1e-6, 10^3),
  fluct_s_w_w = 0.02 * randn(10^4),
  fluct_s_w_i = 0.02 * randn(10^3),
)

sms = @time simulate_stationary_langevin_model(
  parameters = smp,
  t_max = 350,
  dt_save = 1.0,
  adaptive = false,
  dt = 0.01,
  progress = true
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

The Stationary Langevin Model (SLM) assumes a statistically stationary state of turbulent supersaturation fluctuations, which is unaffected by the phase change of droplets and ice particles. In particular, both the variance ``\\sigma_{s_\\text{w}} = \\langle s_\\text{w}'^2 \\rangle`` and its dissipation rate ``\\varepsilon_{s_\\text{w}}`` are constant in time, and ``s_\\text{w}'`` is Gaussian-distributed. Turbulent fluctuations do, however, affect the growth of droplets and ice particles; in that regard the particle dynamics is enslaved to that of supersaturation fluctuations. Below we list the SLM equations. The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics) See also [`stationary_langevin_model_parameters`](@ref) for some of the notation.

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

Note that ``N_\\text{w}`` and ``N_\\text{i}`` need not be the actual physical numbers of droplets and ice particles in the modelled system since only the mean cubed radii and concentrations ``n_\\text{w}`` and ``n_\\text{i}`` enter the model equations. Numbers ``N_\\text{w}`` and ``N_\\text{i}`` only affect how well we sample the size distributions of droplets and ice particles in our statistical model. The radii of each droplet and ice particle evolve according to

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

A simple go-to model for ``\\tau_{s_\\text{w}}`` is to relate it to the velocity timescale ``k / \\varepsilon``:

```math
\\tau_{s_\\text{w}} = \\frac{2}{3} \\frac{k}{\\varepsilon}.
```

Both ``\\sigma_{s_\\text{w}}`` and ``\\tau_{s_\\text{w}}`` are treated as constant in time and must be supplied to run the model.
"""
function simulate_stationary_langevin_model(;parameters, t_max, dt_save, dt = nothing, adaptive = true, progress = false, progress_steps = 1000)
  u_0 = ArrayPartition(log.(parameters.r_w_initial), log.(parameters.r_i_initial), parameters.fluct_s_w_w_initial, parameters.fluct_s_w_i_initial)
  t_span = (0.0, t_max)

  prob = SDEProblem(drift_SLM!, diffusion_SLM!, u_0, t_span, parameters)

  if !adaptive && isnothing(dt)
    throw(ArgumentError("dt must be provided when adaptive = false"))
  end
  
  kwargs = isnothing(dt) ? (; ) : (; dt = dt)
  
  sol = solve(prob, SRA2(); kwargs..., saveat = dt_save, adaptive, progress = progress, progress_steps = progress_steps)
  
  return StationaryLangevinModelSolution(sol, parameters)
end







########################################################
#             NonStationary Langevin Model             #
########################################################


"""
    NonStationaryLangevinModelSolution

Solution object for the Nonstationary Langevin Model (nSLM) produced by [`simulate_nonstationary_langevin_model`](@ref). Contains data on the parcel evolution with ``N_\\text{w}`` droplets, ``N_\\text{i}`` ice particles and ``N`` empty tracers without the condensed phase across ``N_t`` timesteps.

# Fields

Time series data of type `Array{Float64, 1}` and size ``N_t``:
- `t`: time points ``t`` [s] at which the solution was stored by the SDE solver.
- `mean_s_w`: parcel–mean supersaturation ``\\langle s_\\text{w} \\rangle`` with respect to liquid water.
- `mean_s_i`: parcel–mean supersaturation ``\\langle s_\\text{i} \\rangle`` with respect to ice.

Time series data of type `Array{Float64, 2}` and size ``(N_\\text{w}, N_t)``:
- `r_w`: droplet radii ``r_\\text{w}`` [m].
- `fluct_s_w_w`: value of the supersaturation fluctuation ``s_\\text{w}'`` at the droplets positions relative to the parcel-mean ``\\langle s_\\text{w} \\rangle``.

Time series data of type `Array{Float64, 2}` and size ``(N_\\text{i}, N_t)``:
- `r_i`: ice particle radii ``r_\\text{i}`` [m].
- `fluct_s_w_i`: value of the supersaturation fluctuation ``s_\\text{w}'`` at the ice particles positions relative to the parcel-mean ``\\langle s_\\text{w} \\rangle``.

Time series data of type `Array{Float64, 2}` and size ``(N, N_t)``:
- `fluct_s_w`: value of the supersaturation fluctuation ``s_\\text{w}'`` at the empty tracer positions relative to the parcel-mean ``\\langle s_\\text{w} \\rangle``.

Additional data:
- `parameters`: named tuple containing the thermodynamic and other parameters used in the simulation.
- `sde_solution`: the underlying [`RODESolution`](https://docs.sciml.ai/DiffEqDocs/stable/types/rode_types/#SciMLBase.RODESolution) object returned by [`DifferentialEquations.jl`.](https://docs.sciml.ai/DiffEqDocs/stable/basics/solution/)

# Solution interpolation

To interpolate the solution between the stored time stamps, call the `NonStationaryLangevinModelSolution` object e.g. `sms` at the time of interest `t`, i.e. `sms(t)`.  
This returns a named tuple with fields `mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `fluct_s_w_w`, `fluct_s_w_i` and `fluct_s_w` corresponding to the variables at time `t`.
"""
struct NonStationaryLangevinModelSolution
  t           :: Array{Float64, 1}
  mean_s_w    :: Array{Float64, 1}
  mean_s_i    :: Array{Float64, 1}
  r_w         :: Array{Float64, 2}
  r_i         :: Array{Float64, 2}
  fluct_s_w_w :: Array{Float64, 2}
  fluct_s_w_i :: Array{Float64, 2}
  fluct_s_w   :: Array{Float64, 2}
  parameters
  sde_solution
end


function NonStationaryLangevinModelSolution(sde_solution, parameters)
  N_t = length(sde_solution.t)
  N_w = length(sde_solution.u[1].x[1])
  N_i = length(sde_solution.u[1].x[2])
  N   = length(sde_solution.u[1].x[5])

  t = sde_solution.t
  
  r_w = Array{Float64, 2}(undef, N_w, N_t)
  r_i = Array{Float64, 2}(undef, N_i, N_t)

  fluct_s_w_w = Array{Float64, 2}(undef, N_w, N_t)
  fluct_s_w_i = Array{Float64, 2}(undef, N_i, N_t)
  fluct_s_w   = Array{Float64, 2}(undef, N,   N_t)

  for i in 1:N_t
    r_w[:, i]    = exp.(sde_solution.u[i].x[1])
    r_i[:, i]    = exp.(sde_solution.u[i].x[2])
    fluct_s_w_w[:, i] = sde_solution.u[i].x[3]
    fluct_s_w_i[:, i] = sde_solution.u[i].x[4]
    fluct_s_w[:, i]   = sde_solution.u[i].x[5]
  end

  mean_s_w = [get_mean_s_w(sde_solution.u[i].x[1], sde_solution.u[i].x[2], t[i], parameters) for i in 1:N_t]
  mean_s_i = get_s_i.(mean_s_w, Ref(parameters))
    
  return NonStationaryLangevinModelSolution(t, mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w, parameters, sde_solution)
end


function (sms::NonStationaryLangevinModelSolution)(t)
  u = sms.sde_solution(t)
  r_w, r_i = exp.(u.x[1]), exp.(u.x[2])
  fluct_s_w_w, fluct_s_w_i, fluct_s_w = u.x[3], u.x[4], u.x[5]
  mean_s_w = get_mean_s_w(u.x[1], u.x[2], t, sms.parameters)
  mean_s_i = get_s_i(mean_s_w, sms.parameters)
  return (;mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w)
end




function conditional_condensation_rates(ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w,  mean_s_w, mean_s_i, p)
  r_w = ifelse.(ln_r_w .> p.ln_r_min, exp.(ln_r_w), 0.0)
  r_i = ifelse.(ln_r_i .> p.ln_r_min, exp.(ln_r_i), 0.0)

  var"f(s_w')"                = InterpKDE(kde(fluct_s_w))
  var"f_w(s_w') ⟨r_w | s_w'⟩" = InterpKDE(kde(fluct_s_w_w, weights = r_w))
  var"f_i(s_w') ⟨r_i | s_w'⟩" = InterpKDE(kde(fluct_s_w_i, weights = r_i))

  var"⟨r_w⟩" = mean(r_w)
  var"⟨r_i⟩" = mean(r_i)
  
  var"⟨r_w s_w⟩" = mean(r_w .* (mean_s_w .+ fluct_s_w_w))
  var"⟨r_i s_i⟩" = mean(r_i .* (mean_s_i .+ p.A_4 * fluct_s_w_i))

  prefactor_C_w = 4 * π * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w
  prefactor_C_i = 4 * π * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i
  
  var"⟨C_w' | s_w'⟩"(s) = begin
    f = pdf(var"f(s_w')", s)
    if f ≤ 1e-2 || iszero(var"⟨r_w⟩")
      return 0.0
    end
    return prefactor_C_w * (var"⟨r_w⟩" * pdf(var"f_w(s_w') ⟨r_w | s_w'⟩", s) / f * (mean_s_w + s) - var"⟨r_w s_w⟩")
  end
 
  var"⟨C_i' | s_w'⟩"(s) = begin
    f = pdf(var"f(s_w')", s)
    if f ≤ 1e-2 || iszero(var"⟨r_i⟩")
      return 0.0
    end
    return prefactor_C_i * (var"⟨r_i⟩" * pdf(var"f_i(s_w') ⟨r_i | s_w'⟩", s) / f * (mean_s_i + p.A_4 * s) - var"⟨r_i s_i⟩")
  end

  return var"⟨C_w' | s_w'⟩", var"⟨C_i' | s_w'⟩"
end


function linear_conditional_condensation_rate_factors(ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w,  mean_s_w, mean_s_i, p)
  r_w = ifelse.(ln_r_w .> p.ln_r_min, exp.(ln_r_w), 0.0)
  r_i = ifelse.(ln_r_i .> p.ln_r_min, exp.(ln_r_i), 0.0)

  C_w = 4 * π * p.ρ_w / p.ρ_0 * p.A_3_w * p.n_w * r_w .* (mean_s_w .+ fluct_s_w_w)
  C_i = 4 * π * p.ρ_i / p.ρ_0 * p.A_3_i * p.n_i * r_i .* (mean_s_i .+ p.A_4 * fluct_s_w_i) 
  
  var"⟨s_w'²⟩" = var(fluct_s_w)

  var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" = (mean(C_w .* fluct_s_w_w) - mean(C_w) * mean(fluct_s_w_w)) / var"⟨s_w'²⟩"
  var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" = (mean(C_i .* fluct_s_w_i) - mean(C_i) * mean(fluct_s_w_i)) / var"⟨s_w'²⟩"
  
  return var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩", var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩"
end


function drift_nSLM!(du, u, p, t)
  ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w = u.x
  
  mean_s_w = get_mean_s_w(ln_r_w, ln_r_i, t, p)
  mean_s_i = get_s_i(mean_s_w, p)
  
  du.x[1] .= ∂ₜln_r_w.(ln_r_w, mean_s_w, fluct_s_w_w, Ref(p))
  du.x[2] .= ∂ₜln_r_i.(ln_r_i, mean_s_i, fluct_s_w_i, Ref(p))

  inv_τ = -(1 / p.τ_s_w + 1 / p.τ_ε_s_w)

  var"⟨C_w' | s_w'⟩", var"⟨C_i' | s_w'⟩" = conditional_condensation_rates(ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w, mean_s_w, mean_s_i, p)
  
  du.x[3] .= inv_τ .* fluct_s_w_w .- p.A_2_w .* var"⟨C_w' | s_w'⟩".(fluct_s_w_w) .- p.A_2_i .* var"⟨C_i' | s_w'⟩".(fluct_s_w_w)
  du.x[4] .= inv_τ .* fluct_s_w_i .- p.A_2_w .* var"⟨C_w' | s_w'⟩".(fluct_s_w_i) .- p.A_2_i .* var"⟨C_i' | s_w'⟩".(fluct_s_w_i)
  du.x[5] .= inv_τ .* fluct_s_w   .- p.A_2_w .* var"⟨C_w' | s_w'⟩".(fluct_s_w)   .- p.A_2_i .* var"⟨C_i' | s_w'⟩".(fluct_s_w)
end


function drift_nSLM_fast!(du, u, p, t)
  ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w = u.x
  
  mean_s_w = get_mean_s_w(ln_r_w, ln_r_i, t, p)
  mean_s_i = get_s_i(mean_s_w, p)
  
  du.x[1] .= ∂ₜln_r_w.(ln_r_w, mean_s_w, fluct_s_w_w, Ref(p))
  du.x[2] .= ∂ₜln_r_i.(ln_r_i, mean_s_i, fluct_s_w_i, Ref(p))

  inv_τ = -(1 / p.τ_s_w + 1 / p.τ_ε_s_w)

  var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩",  var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" = linear_conditional_condensation_rate_factors(ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w, mean_s_w, mean_s_i, p)
  
  du.x[3] .= inv_τ .* fluct_s_w_w .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_w .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_w
  du.x[4] .= inv_τ .* fluct_s_w_i .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_i .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_i
  du.x[5] .= inv_τ .* fluct_s_w   .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w   .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w
end


function diffusion_nSLM!(du, u, p, t)
  b = √(2 * var(u.x[5]) / p.τ_s_w)
  fill!(du.x[1], 0.0)
  fill!(du.x[2], 0.0)
  fill!(du.x[3], b)
  fill!(du.x[4], b)
  fill!(du.x[5], b)
end


"""
    nonstationary_langevin_model_parameters(;
      p_0, T_0, s_w_0, u_vert, mean_s_w, τ_s_w, τ_ε_s_w,
      n_w, n_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w, r_min = 1e-8
    )

Calculate thermodynamic and other parameters used by [`simulate_nonstationary_langevin_model`](@ref) and specified by the following physical quantities:

- `p_0`: reference pressure ``p_0`` [Pa].
- `T_0`: reference temperature ``T_0`` [K].
- `s_w_0`: reference supersaturation ``s_\\text{w, 0}`` with respect to liquid water used for linearizing the supersaturation as a function of temperature.
- `u_vert`: constant vertical velocity ``u_\\text{vert}`` [m/s] of the parcel.
- `mean_s_w`: initial parcel-mean supersaturation ``\\langle s_\\text{w} \\rangle(0)`` with respect to liquid water.
- `τ_s_w`: Lagrangian timescale ``\\tau_{s_\\text{w}}`` [s] of the supersaturation fluctuation decorrelation due to turbulence, see [the nSLM formulation](@ref simulate_nonstationary_langevin_model).
- `τ_ε_s_w`: dissipation timescale ``\\tau_{\\varepsilon_{s_\\text{w}}}`` [s] of the supersaturation fluctuations, see [the nSLM formulation](@ref simulate_nonstationary_langevin_model).
- `n_w`: parcel-mean droplet concentration ``\\langle n_\\text{w} \\rangle`` [m⁻³].
- `n_i`: parcel-mean ice concentration ``\\langle n_\\text{i} \\rangle`` [m⁻³].
- `r_w`: initial droplet radii ``r_\\text{w}`` [m], array of length ``N_\\text{w}``.
- `r_i`: initial ice particle radii ``r_\\text{i}`` [m], array of length ``N_\\text{i}``.
- `fluct_s_w_w`: initial supersaturation fluctuation values ``s_\\text{w}'(0)`` relative to the parcel-mean ``\\langle s_\\text{w} \\rangle(0)`` at the droplet positions, array of length ``N_\\text{w}``.
- `fluct_s_w_i`: initial supersaturation fluctuation values ``s_\\text{w}'(0)`` relative to the parcel-mean ``\\langle s_\\text{w} \\rangle(0)`` at the ice particle positions, array of length ``N_\\text{i}``.
- `fluct_s_w`: initial supersaturation fluctuation values ``s_\\text{w}'(0)`` relative to the parcel-mean ``\\langle s_\\text{w} \\rangle(0)`` at the empty tracer positions, array of length ``N``.

Droplets (ice particles) are considered evaporated (sublimated) when their radius is smaller or equal to ``r_{\\text{min}}`` [m]. This cutoff is introduced for numerical reasons and is controlled by the argument `r_min`, which should be chosen smaller than any physically relevant particle radius. Also see [the mathematical formulation](@ref simulate_nonstationary_langevin_model) of the Nonstationary Langevin Model.

Returns a named tuple. 
"""
function nonstationary_langevin_model_parameters(;p_0, T_0, s_w_0, u_vert, mean_s_w, τ_s_w, τ_ε_s_w, n_w, n_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w, r_min = 1e-8)
  if length(r_w) ≠ length(fluct_s_w_w)
    throw(ArgumentError("r_w and fluct_s_w_w must be of the same length, not " * string(length(r_w)) * " and " * string(length(fluct_s_w_w)) * "." ))
  end

  if length(r_i) ≠ length(fluct_s_w_i)
    throw(ArgumentError("r_i and fluct_s_w_i must be of the same length, not " * string(length(r_i)) * " and " * string(length(fluct_s_w_i)) * "." ))
  end
  
  p = thermodynamic_parameters(p_0, T_0, s_w_0)
  s_w_inv = mean_s_w + p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * n_w * mean(r_w .^ 3) + p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * n_i * mean(r_i .^ 3)
  p_other = (u_vert = u_vert, mean_s_w_initial = mean_s_w, τ_s_w = τ_s_w, τ_ε_s_w = τ_ε_s_w,
    n_w = n_w, n_i = n_i, s_w_inv = s_w_inv, r_w_initial = r_w, r_i_initial = r_i,
    fluct_s_w_w_initial = fluct_s_w_w, fluct_s_w_i_initial = fluct_s_w_i, fluct_s_w_initial = fluct_s_w .- mean(fluct_s_w),
    r_min = r_min, ln_r_min = log(r_min))
  return merge(p, p_other)
end


"""
    simulate_nonstationary_langevin_model(;parameters, t_max, dt_save, dt = nothing, adaptive = true, progress = false, progress_steps = 1000)

Solve the Nonstationary Langevin Model (nSLM) for the parcel state specified by `parameters` (see [`nonstationary_langevin_model_parameters`](@ref)) and the following conditions:

- `t_max`: simulation duration [s].
- `dt_save`: how often to store solution [s].
- `dt`: solver timestep for `adaptive = false`, the first timestep for `adaptive = true`.
- `adaptive`: whether to use solver with an adaptive timestep.
- `progress`: whether to display solver progress information.
- `progress_steps`: number of timesteps between progress updates when `progress = true`.

Returns a [`NonStationaryLangevinModelSolution`](@ref) object.


# Example

```julia
using GBGCloudPhysics
using Plots
using LaTeXStrings
using Statistics
using Logging: global_logger
using TerminalLoggers: TerminalLogger

global_logger(TerminalLogger())

pgfplotsx()

for command in ["\\\\usepackage{amsmath}"]
  if command ∉ PGFPlotsX.CUSTOM_PREAMBLE
    push!(PGFPlotsX.CUSTOM_PREAMBLE, command)
  end
end

smp = nonstationary_langevin_model_parameters(
  p_0 = 700e2,
  T_0 = 258.15,
  s_w_0 = 0.0,
  u_vert = 0.0,
  mean_s_w = 0.0,
  τ_s_w = 60.0,
  τ_ε_s_w = 60.0,
  n_w = 20e6,
  n_i = 0.1e6,
  r_w = fill(5e-6, 10^3),
  r_i = fill(1e-6, 10^3),
  fluct_s_w_w = 0.02 * randn(10^3),
  fluct_s_w_i = 0.02 * randn(10^3),
  fluct_s_w   = 0.02 * randn(10^4)
)

sms = @time simulate_nonstationary_langevin_model(
  parameters = smp,
  t_max = 350,
  dt_save = 1.0,
  adaptive = false,
  dt = 0.01,
  progress = true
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

Below we list the nSLM equations. The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics) See also [`nonstationary_langevin_model_parameters`](@ref) for some of the notation.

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

Note that ``N_\\text{w}`` and ``N_\\text{i}`` need not be the actual physical numbers of droplets and ice particles in the modelled system since only the mean cubed radii and concentrations ``n_\\text{w}`` and ``n_\\text{i}`` enter the model equations. Numbers ``N_\\text{w}`` and ``N_\\text{i}`` only affect how well we sample the size distributions of droplets and ice particles in our statistical model. The radii of each droplet and ice particle evolve according to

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

Here ``W(t)`` is a Wiener process with independent realizations for each particle, and the supersaturation variance ``\\langle s_\\text{w}'^2 \\rangle`` is that over the empty tracers. Turbulence is characterized by the two timescales, ``\\tau_{s_\\text{w}}`` and ``\\tau_{\\varepsilon_{s_\\text{w}}}``. Both of them are treated as constant in time and must be supplied to run the model. The first one, ``\\tau_{s_\\text{w}}`` is meant to describe the decorrelation of the supersaturation fluctuations along the particle trajectories. In the case of zero phase change and forced supersaturation field, it coincides with the Lagrangian autocorrelation timescale,

```math
\\tau_{s_\\text{w}} = \\frac{1}{\\sigma_{s_\\text{w}}^2} \\int_0^{\\infty} \\langle s_\\text{w}'(t) s_\\text{w}'(0) \\rangle \\, \\mathrm{d} t.
```

A simple go-to model for ``\\tau_{s_\\text{w}}`` is to relate it to the velocity timescale ``k / \\varepsilon``:

```math
\\tau_{s_\\text{w}} = \\frac{2}{3} \\frac{k}{\\varepsilon}.
```

The role of ``\\tau_{\\varepsilon_{s_\\text{w}}}`` is easiest to understand from the equation for ``\\langle s_\\text{w}'^2 \\rangle`` that follows from the nSLM:

```math
  \\frac{\\mathrm{d} \\langle s_\\text{w}'^2 \\rangle}{\\mathrm{d} t}
	= -2 A_{2,\\text{w}} \\langle C_\\text{w}' s_\\text{w}' \\rangle - 2 A_{2,\\text{i}} \\langle C_\\text{i}' s_\\text{w}' \\rangle - \\frac{2 \\langle s_\\text{w}'^2 \\rangle}{\\tau_{\\varepsilon_{s_\\text{w}}}}.
```

Putting ``\\tau_{\\varepsilon_{s_\\text{w}}} = 2 \\langle s_\\text{w}'^2 \\rangle / \\varepsilon_{s_\\text{w}}`` will get us the correct equation for ``\\langle s_\\text{w}'^2 \\rangle`` for the unforced supersaturation field with the dissipation rate ``\\varepsilon_{s_\\text{w}}`` of ``\\langle s_\\text{w}'^2 \\rangle``. In that case a simple model for ``\\tau_{\\varepsilon_{s_\\text{w}}}`` is

```math
  \\tau_{\\varepsilon_{s_\\text{w}}} = 1. \\frac{k}{\\varepsilon}.
```

On the other hand, setting ``\\tau_{\\varepsilon_{s_\\text{w}}} = \\infty`` corresponds to the case of the forced supersaturation field, where the dissipation is perfectly countered by the forcing.

The fluctuating conditional condensation and deposition rates are

```math
\\begin{aligned}
  \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle
	&= 4 \\pi \\frac{\\rho_\\text{w}}{\\rho_0} A_{3, \\text{w}} \\langle n_\\text{w} \\rangle \\frac{f_\\text{w}(s_\\text{w}', t)}{f(s_\\text{w}', t)} \\langle r_\\text{w} \\mid s_\\text{w}', t \\rangle s_\\text{w} - \\langle C_\\text{w} \\rangle, \\\\[2ex]
  \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle
	&= 4 \\pi \\frac{\\rho_\\text{i}}{\\rho_0} A_{3, \\text{i}} \\langle n_\\text{i} \\rangle \\frac{f_\\text{i}(s_\\text{w}', t)}{f(s_\\text{w}', t)} \\langle r_\\text{i} \\mid s_\\text{w}', t \\rangle s_\\text{i} - \\langle C_\\text{i} \\rangle.
\\end{aligned}
```

Here ``f_\\text{w}(s_\\text{w}')``, ``f_\\text{i}(s_\\text{w}')`` and ``f(s_\\text{w}')`` are probability density functions of supersaturation fluctuations among water droplets, ice particles and empty tracers respectively.
"""
function simulate_nonstationary_langevin_model(;parameters, t_max, dt_save, fast_condensation_model = false, dt = nothing, adaptive = true, progress = false, progress_steps = 1000)
  u_0 = ArrayPartition(log.(parameters.r_w_initial), log.(parameters.r_i_initial), parameters.fluct_s_w_w_initial, parameters.fluct_s_w_i_initial, parameters.fluct_s_w_initial)
  t_span = (0.0, t_max)

  prob = if fast_condensation_model
    SDEProblem(drift_nSLM_fast!, diffusion_nSLM!, u_0, t_span, parameters)
  else
    SDEProblem(drift_nSLM!, diffusion_nSLM!, u_0, t_span, parameters)
  end

  if !adaptive && isnothing(dt)
    throw(ArgumentError("dt must be provided when adaptive = false"))
  end
  
  kwargs = isnothing(dt) ? (; ) : (; dt = dt)
  
  sol = solve(prob, SRIW1(); kwargs..., saveat = dt_save, adaptive, progress = progress, progress_steps = progress_steps)
  
  return NonStationaryLangevinModelSolution(sol, parameters)
end

end #StatisticalModel