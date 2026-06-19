"""
Statistical (Langevin) model rungs. The Stationary and Nonstationary Langevin Models realize a
`CloudSystem` as a population of Lagrangian particles whose supersaturation along each trajectory
follows a Langevin equation; the particle radii grow by the shared constitutive law. See
`docs/ARCHITECTURE.md` §7.
"""
module StatisticalModels

using SciMLBase: SDEProblem, solve
using StochasticDiffEq: SRA2, SRIW1
using RecursiveArrayTools: ArrayPartition
using Statistics: mean, var
using KernelDensity: kde, InterpKDE, pdf
using Random: randn

using ..Thermodynamics: thermodynamic_parameters
using ..Processes: growth_rate
using ..Systems: CloudSystem, process_onto
import ..Systems: simulate

export StationaryLangevin, NonstationaryLangevin,
       StationaryLangevinSolution, NonstationaryLangevinSolution


#####################################################
#             Shared closure helpers                #
#####################################################

# Mean of exp(3 ln r) over the ensemble = mean cubed radius ⟨r³⟩.
meanexp3(v) = mapreduce(x -> exp(3x), +, v) / length(v)

# Parcel-mean supersaturation reconstructed from the conserved invariant s_w_inv, evaluated over
# the particle ensemble; s_i follows from s_w via A_4.
get_mean_s_w(ln_r_w, ln_r_i, t, p) = (p.s_w_inv + p.A_1 * p.g * p.u_vert * t
  - p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * meanexp3(ln_r_w)
  - p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * meanexp3(ln_r_i))

get_s_i(s_w, p) = p.A_4 * (s_w + 1) - 1

# ∂ₜ ln r = (∂ₜ r²)/(2 r²) = growth_rate(law, A_3, s, r) · exp(-2 ln r)/2, where the total
# supersaturation `s` already includes the local fluctuation; growth stops below the cutoff radius.
# For the bare law the ×2 inside growth_rate and the ÷2 here cancel exactly, so this reproduces the
# validated models bitwise while letting Köhler/kinetic corrections compose for free.
∂ₜln_r(law, rate_scale, A_3, s, ln_r, ln_r_min) =
  ln_r > ln_r_min ? rate_scale * growth_rate(law, A_3, s, exp(ln_r)) * exp(-2 * ln_r) / 2 : zero(ln_r)

# Compile the representation-independent CloudSystem plus a sampled ensemble (radii r_w, r_i) into
# the shared SDE parameter set: thermodynamic coefficients, the conserved invariant s_w_inv, the
# concentrations, the growth laws, and the ln-radius cutoff. Each rung merges in its own turbulence
# parameters on top of this.
function compile_common(system::CloudSystem, r_w, r_i)
  ref = system.reference_state
  p = thermodynamic_parameters(ref.p_0, ref.T_0, ref.s_w_0)
  air  = system.phases.air
  cond = process_onto(system, :droplets)   # the condensation edge (vapor → droplets)
  dep  = process_onto(system, :ice)        # the deposition edge   (vapor → ice)
  p = merge(p, (A_2_w = cond.sink_scale * p.A_2_w, A_2_i = dep.sink_scale * p.A_2_i))  # supersaturation-sink Damköhler knob
  n_w = system.phases.droplets.n
  n_i = system.phases.ice.n
  s_w_inv = air.s_w +
    p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * n_w * mean(r_w .^ 3) +
    p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * n_i * mean(r_i .^ 3)
  return merge(p, (u_vert = air.u_vert, n_w = n_w, n_i = n_i, s_w_inv = s_w_inv,
    r_min = system.r_min, ln_r_min = log(system.r_min),
    droplet_growth = cond.law, ice_growth = dep.law,
    rate_scale_w = cond.rate_scale, rate_scale_i = dep.rate_scale))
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
  adaptive = false,
  dt = 0.01,
  progress = true,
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
StationaryLangevin(; N_w, N_i, σ_s_w, τ_s_w) = StationaryLangevin(N_w, N_i, promote(σ_s_w, τ_s_w)...)


"""
    StationaryLangevinSolution

Solution returned by `simulate(::StationaryLangevin, system)`, holding the evolution of
``N_\\text{w}`` droplets and ``N_\\text{i}`` ice particles across ``N_t`` stored timesteps.

# Fields

Time series of size ``N_t`` (`Vector{Float64}`):
- `t`: time points ``t`` [s] at which the solution was stored.
- `mean_s_w`, `mean_s_i`: parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle``,
  ``\\langle s_\\text{i} \\rangle`` over water and ice.

Time series of size ``(N_\\text{w}, N_t)`` and ``(N_\\text{i}, N_t)`` (`Matrix{Float64}`):
- `r_w`, `r_i`: droplet and ice particle radii [m].
- `fluct_s_w_w`, `fluct_s_w_i`: supersaturation fluctuation ``s_\\text{w}'`` at the droplet and
  ice particle positions.

Additional:
- `parameters`: the compiled parameter named tuple.
- `sde_solution`: the underlying SDE solution object.

# Interpolation

Call the solution object `sol` at a time `t`, i.e. `sol(t)`, to interpolate; returns a named tuple
with fields `mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `fluct_s_w_w`, `fluct_s_w_i`.
"""
struct StationaryLangevinSolution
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

function StationaryLangevinSolution(sde_solution, parameters)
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

  return StationaryLangevinSolution(t, mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, parameters, sde_solution)
end

function (sms::StationaryLangevinSolution)(t)
  u = sms.sde_solution(t)
  r_w, r_i = exp.(u.x[1]), exp.(u.x[2])
  fluct_s_w_w, fluct_s_w_i = u.x[3], u.x[4]
  mean_s_w = get_mean_s_w(u.x[1], u.x[2], t, sms.parameters)
  mean_s_i = get_s_i(mean_s_w, sms.parameters)
  return (; mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i)
end


function drift_SLM!(du, u, p, t)
  ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i = u.x

  mean_s_w = get_mean_s_w(ln_r_w, ln_r_i, t, p)
  mean_s_i = get_s_i(mean_s_w, p)

  du.x[1] .= ∂ₜln_r.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, mean_s_w .+ fluct_s_w_w,          ln_r_w, p.ln_r_min)
  du.x[2] .= ∂ₜln_r.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, mean_s_i .+ p.A_4 .* fluct_s_w_i, ln_r_i, p.ln_r_min)

  inv_τ_s_w = -1 / p.τ_s_w
  du.x[3] .= inv_τ_s_w .* fluct_s_w_w
  du.x[4] .= inv_τ_s_w .* fluct_s_w_i
end

function diffusion_SLM!(du, u, p, t)
  b = √(2 * p.σ_s_w^2 / p.τ_s_w)
  fill!(du.x[1], zero(b))
  fill!(du.x[2], zero(b))
  fill!(du.x[3], b)
  fill!(du.x[4], b)
end


"""
    simulate(model::StationaryLangevin, system::CloudSystem;
             t_max, dt_save, dt = nothing, adaptive = true,
             progress = false, progress_steps = 1000)

Solve the Stationary Langevin Model for `system`. The droplet/ice ensembles are sampled from the
system's populations; the initial supersaturation fluctuations are drawn from a Gaussian with
standard deviation `model.σ_s_w`. Conditions:

- `t_max`: simulation duration [s].
- `dt_save`: how often to store the solution [s].
- `dt`: solver timestep for `adaptive = false`, the first timestep for `adaptive = true`.
- `adaptive`: whether to use an adaptive timestep.

Returns a [`StationaryLangevinSolution`](@ref).
"""
function simulate(model::StationaryLangevin, system::CloudSystem;
                  t_max, dt_save, dt = nothing, adaptive = true,
                  progress = false, progress_steps = 1000)
  r_w = fill(system.phases.droplets.r, model.N_w)
  r_i = fill(system.phases.ice.r,      model.N_i)
  fluct_s_w_w = model.σ_s_w * randn(model.N_w)
  fluct_s_w_i = model.σ_s_w * randn(model.N_i)

  p = merge(compile_common(system, r_w, r_i), (σ_s_w = model.σ_s_w, τ_s_w = model.τ_s_w))

  u_0 = ArrayPartition(log.(r_w), log.(r_i), fluct_s_w_w, fluct_s_w_i)
  t_span = (0.0, t_max)

  prob = SDEProblem(drift_SLM!, diffusion_SLM!, u_0, t_span, p)

  if !adaptive && isnothing(dt)
    throw(ArgumentError("dt must be provided when adaptive = false"))
  end

  kwargs = isnothing(dt) ? (;) : (; dt = dt)

  sol = solve(prob, SRA2(); kwargs..., saveat = dt_save, adaptive, progress, progress_steps)

  return StationaryLangevinSolution(sol, p)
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
  adaptive = false,
  dt = 0.01,
  progress = true,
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
NonstationaryLangevin(; N_w, N_i, N, σ_s_w, τ_s_w, τ_ε_s_w) =
  NonstationaryLangevin(N_w, N_i, N, promote(σ_s_w, τ_s_w, τ_ε_s_w)...)


"""
    NonstationaryLangevinSolution

Solution returned by `simulate(::NonstationaryLangevin, system)`. As
[`StationaryLangevinSolution`](@ref), with an extra field `fluct_s_w` of size ``(N, N_t)`` holding
the supersaturation fluctuation ``s_\\text{w}'`` at the ``N`` empty-tracer positions.

# Interpolation

Call the solution object at a time `t` to interpolate; returns a named tuple with fields
`mean_s_w`, `mean_s_i`, `r_w`, `r_i`, `fluct_s_w_w`, `fluct_s_w_i`, `fluct_s_w`.
"""
struct NonstationaryLangevinSolution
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

function NonstationaryLangevinSolution(sde_solution, parameters)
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

  return NonstationaryLangevinSolution(t, mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w, parameters, sde_solution)
end

function (sms::NonstationaryLangevinSolution)(t)
  u = sms.sde_solution(t)
  r_w, r_i = exp.(u.x[1]), exp.(u.x[2])
  fluct_s_w_w, fluct_s_w_i, fluct_s_w = u.x[3], u.x[4], u.x[5]
  mean_s_w = get_mean_s_w(u.x[1], u.x[2], t, sms.parameters)
  mean_s_i = get_s_i(mean_s_w, sms.parameters)
  return (; mean_s_w, mean_s_i, r_w, r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w)
end


# Conditional condensation/deposition rates ⟨C' | s_w'⟩ estimated from the ensemble by kernel
# density estimation (the full nSLM closure). Returned as callables of the fluctuation s.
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


# Linear (Gaussian-closure) approximation of the conditional rates: the regression slopes
# ⟨C' s_w'⟩ / ⟨s_w'²⟩ used by the fast condensation model.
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

  du.x[1] .= ∂ₜln_r.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, mean_s_w .+ fluct_s_w_w,          ln_r_w, p.ln_r_min)
  du.x[2] .= ∂ₜln_r.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, mean_s_i .+ p.A_4 .* fluct_s_w_i, ln_r_i, p.ln_r_min)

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

  du.x[1] .= ∂ₜln_r.(Ref(p.droplet_growth), p.rate_scale_w, p.A_3_w, mean_s_w .+ fluct_s_w_w,          ln_r_w, p.ln_r_min)
  du.x[2] .= ∂ₜln_r.(Ref(p.ice_growth),     p.rate_scale_i, p.A_3_i, mean_s_i .+ p.A_4 .* fluct_s_w_i, ln_r_i, p.ln_r_min)

  inv_τ = -(1 / p.τ_s_w + 1 / p.τ_ε_s_w)

  var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩",  var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" = linear_conditional_condensation_rate_factors(ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i, fluct_s_w, mean_s_w, mean_s_i, p)

  du.x[3] .= inv_τ .* fluct_s_w_w .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_w .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_w
  du.x[4] .= inv_τ .* fluct_s_w_i .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_i .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w_i
  du.x[5] .= inv_τ .* fluct_s_w   .- p.A_2_w .* var"⟨C_w' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w   .- p.A_2_i .* var"⟨C_i' s_w'⟩ / ⟨s_w'²⟩" .* fluct_s_w
end


function diffusion_nSLM!(du, u, p, t)
  b = √(2 * var(u.x[5]) / p.τ_s_w)
  fill!(du.x[1], zero(b))
  fill!(du.x[2], zero(b))
  fill!(du.x[3], b)
  fill!(du.x[4], b)
  fill!(du.x[5], b)
end


"""
    simulate(model::NonstationaryLangevin, system::CloudSystem;
             t_max, dt_save, fast_condensation_model = false, dt = nothing, adaptive = true,
             progress = false, progress_steps = 1000)

Solve the Nonstationary Langevin Model for `system`. The droplet, ice and empty-tracer ensembles
are sampled from the system's populations; the initial supersaturation fluctuations are drawn from
a Gaussian with standard deviation `model.σ_s_w` (the tracer fluctuations are centered). Conditions:

- `t_max`: simulation duration [s].
- `dt_save`: how often to store the solution [s].
- `fast_condensation_model`: use the linear (Gaussian-closure) conditional rates instead of the
  full KDE closure.
- `dt`: solver timestep for `adaptive = false`, the first timestep for `adaptive = true`.
- `adaptive`: whether to use an adaptive timestep.

Returns a [`NonstationaryLangevinSolution`](@ref).
"""
function simulate(model::NonstationaryLangevin, system::CloudSystem;
                  t_max, dt_save, fast_condensation_model = false,
                  dt = nothing, adaptive = true, progress = false, progress_steps = 1000)
  r_w = fill(system.phases.droplets.r, model.N_w)
  r_i = fill(system.phases.ice.r,      model.N_i)
  fluct_s_w_w = model.σ_s_w * randn(model.N_w)
  fluct_s_w_i = model.σ_s_w * randn(model.N_i)
  fluct_s_w   = model.σ_s_w * randn(model.N)
  fluct_s_w   = fluct_s_w .- mean(fluct_s_w)

  p = merge(compile_common(system, r_w, r_i),
            (σ_s_w = model.σ_s_w, τ_s_w = model.τ_s_w, τ_ε_s_w = model.τ_ε_s_w))

  u_0 = ArrayPartition(log.(r_w), log.(r_i), fluct_s_w_w, fluct_s_w_i, fluct_s_w)
  t_span = (0.0, t_max)

  drift = fast_condensation_model ? drift_nSLM_fast! : drift_nSLM!
  prob = SDEProblem(drift, diffusion_nSLM!, u_0, t_span, p)

  if !adaptive && isnothing(dt)
    throw(ArgumentError("dt must be provided when adaptive = false"))
  end

  kwargs = isnothing(dt) ? (;) : (; dt = dt)

  sol = solve(prob, SRIW1(); kwargs..., saveat = dt_save, adaptive, progress, progress_steps)

  return NonstationaryLangevinSolution(sol, p)
end

end # module StatisticalModels
