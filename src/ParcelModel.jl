"""
Implements classic parcel model that is compatible with our statistical models, DNS and LES.
"""
module ParcelModel

export parcel_model_parameters, simulate_parcel_model

using SciMLBase: ODEProblem, solve, DiscreteCallback, terminate!
using OrdinaryDiffEq: ROS34PW1a

using ..Thermodynamics: thermodynamic_parameters

"""
    ParcelModelSolution

Solution object for the parcel model produced by [`simulate_parcel_model`](@ref).

# Fields

Time series data, all of type `Array{Float64, 1}`:
- `t`: time points ``t`` [s] at which the solution was stored by the ODE solver.
- `s_w`: parcel–mean supersaturation ``\\langle s_\\text{w} \\rangle`` with respect to liquid water.
- `s_i`: parcel–mean supersaturation ``\\langle s_\\text{i} \\rangle`` with respect to ice.
- `r_w`: mean droplet radius ``\\langle r_\\text{w} \\rangle`` [m].
- `r_i`: mean ice particle radius ``\\langle r_\\text{i} \\rangle`` [m].

Additional data:
- `parameters`: named tuple containing the thermodynamic and other parameters used in the simulation.
- `ode_solution`: the underlying [`ODESolution`](https://docs.sciml.ai/DiffEqDocs/stable/types/ode_types/#SciMLBase.ODESolution) object returned by [`DifferentialEquations.jl`.](https://docs.sciml.ai/DiffEqDocs/stable/basics/solution/)

# Solution interpolation

To interpolate the solution between the stored time stamps, call the returned `ParcelModelSolution` object e.g. `pms` at the time of interest `t`, i.e. `pms(t)`.  
This returns a named tuple with fields `s_w`, `s_i`, `r_w`, and `r_i` corresponding to the parcel variables at time `t`.
"""
struct ParcelModelSolution
  t   :: Array{Float64, 1}
  s_w :: Array{Float64, 1}
  s_i :: Array{Float64, 1}
  r_w :: Array{Float64, 1}
  r_i :: Array{Float64, 1}
  parameters
  ode_solution
end

function ParcelModelSolution(ode_solution, parameters)
  t   = ode_solution.t
  r_w = exp.(ode_solution[1,:])
  r_i = exp.(ode_solution[2,:])
  s_w = get_s_w.(ode_solution[1,:], ode_solution[2,:], ode_solution.t, Ref(parameters))
  s_i = get_s_i.(s_w, Ref(parameters))
  return ParcelModelSolution(t, s_w, s_i, r_w, r_i, parameters, ode_solution)
end

# TODO: add derivative computation
function (pms::ParcelModelSolution)(t)
  u = pms.ode_solution(t)
  r_w = exp(u[1])
  r_i = exp(u[2])
  s_w = get_s_w(u[1], u[2], t, pms.parameters)
  s_i = get_s_i(s_w, pms.parameters)
  return (s_w = s_w, s_i = s_i, r_w = r_w, r_i = r_i)
end


"""
    parcel_model_parameters(;p_0, T_0, s_w_0, u_vert, s_w, n_w, n_i, r_w, r_i, r_min = 1e-8)

Calculate thermodynamic and other parameters used by [`simulate_parcel_model`](@ref) and specified by the following physical quantities:

- `p_0`: reference pressure ``p_0`` [Pa].
- `T_0`: reference temperature ``T_0`` [K].
- `s_w_0`: reference supersaturation ``s_\\text{w, 0}`` with respect to liquid water used for linearizing the supersaturation as a function of temperature.
- `u_vert`: constant vertical velocity ``u_\\text{vert}`` [m/s] of the parcel.
- `s_w`: initial parcel-mean supersaturation ``\\langle s_\\text{w} \\rangle(0)`` with respect to liquid water.
- `n_w`: parcel-mean droplet concentration ``\\langle n_\\text{w} \\rangle`` [m⁻³].
- `n_i`: parcel-mean ice concentration ``\\langle n_\\text{i} \\rangle`` [m⁻³].
- `r_w`: initial parcel-mean droplet radius ``\\langle r_\\text{w} \\rangle`` [m].
- `r_i`: initial parcel-mean ice particle radius ``\\langle r_\\text{i} \\rangle`` [m].

Droplets (ice particles) are considered evaporated (sublimated) when their radius is smaller or equal to ``r_{\\text{min}}`` [m]. This cutoff is introduced for numerical reasons and is controlled by the argument `r_min`, which should be chosen smaller than any physically relevant particle radius. Also see below the mathematical formulation of the parcel model being solved.

Returns a named tuple. 
"""
function parcel_model_parameters(;p_0, T_0, s_w_0, u_vert, s_w, n_w, n_i, r_w, r_i, r_min = 1e-8)
  p = thermodynamic_parameters(p_0, T_0, s_w_0)
  s_w_inv = s_w + p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * n_w * r_w^3 + p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * n_i * r_i^3
  p_other = (u_vert = u_vert, s_w_initial = s_w, n_w = n_w, n_i = n_i, r_w_initial = r_w, r_i_initial = r_i, s_w_inv = s_w_inv, r_min = r_min, ln_r_min = log(r_min))
  return merge(p, p_other)
end

∂ₜln_r(ln_r, s, A_3, p) = ln_r > p.ln_r_min ? A_3 * s * exp(-2*ln_r) : 0.0

get_s_w(ln_r_w, ln_r_i, t, p) = (p.s_w_inv + p.A_1 * p.g * p.u_vert * t
  - p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * exp(3*ln_r_w) - p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * exp(3*ln_r_i))

get_s_i(s_w, p) = p.A_4 * (s_w + 1) - 1

function parcel_model_system!(dln_r, ln_r, p, t)
  s_w = get_s_w(ln_r[1], ln_r[2], t, p)
  s_i = get_s_i(s_w, p)
  dln_r[1] = ∂ₜln_r(ln_r[1], s_w, p.A_3_w, p)
  dln_r[2] = ∂ₜln_r(ln_r[2], s_i, p.A_3_i, p)
end

glaciation_condition(u, t, integrator) = u[1] ≤ integrator.p.ln_r_min

"""
    simulate_parcel_model(;parameters, stop_condition = :glaciation, t_max = 1e6)

Solve the parcel system for the parcel state specified by `parameters` (see [`parcel_model_parameters`](@ref)) and the following conditions:

- `stop_condition`: simulation stopping criterion. Use `:t_max` to stop at `t_max`, or `:glaciation` to stop at parcel glaciation.
- `t_max`: simulation duration [s]; relevant only when `stop_condition = :t_max`.

Returns a [`ParcelModelSolution`](@ref) object.


# Example

```julia
using GBGCloudPhysics
using Plots
using LaTeXStrings

pgfplotsx()

for command in ["\\\\usepackage{amsmath}"]
  if command ∉ PGFPlotsX.CUSTOM_PREAMBLE
    push!(PGFPlotsX.CUSTOM_PREAMBLE, command)
  end
end

pmp = parcel_model_parameters(
  p_0 = 700e2,
  T_0 = 258.15,
  s_w_0 = 0.0,
  u_vert = 0.0,
  s_w = 0.0,
  n_w = 20e6,
  n_i = 0.1e6,
  r_w = 5e-6,
  r_i = 1e-6,
)

pms = @time simulate_parcel_model(
  parameters = pmp,
  stop_condition = :glaciation,
)

Plots.scalefontsizes(1.5)

plot(pms.t, [pms.r_w, pms.r_i] / 1e-6, xlabel = L"\$t\$, [s]", size = (640, 480),
  label = [L"\$\\langle r_\\text{w} \\rangle\$, [\$\\mu\$m]" L"\$\\langle r_\\text{i} \\rangle\$, [\$\\mu\$m]"],
  xlims = (0, 140), ylims = (0, 40),
  legend = :topleft,
)

display(plot!())

savefig("parcel_model_solution.svg")
```

This should result in the following plot:

![Parcel model radii plot](parcel_model_solution.svg)


# The parcel model system of equations

The ``A``-parameters along with other parameters not detailed here, are described in the [`Thermodynamics` module API.](@ref GBGCloudPhysics.Thermodynamics) See also [`parcel_model_parameters`](@ref) for some of the notation. The parcel system being solved is the following system of ODEs:

```math
\\begin{aligned}
  \\frac{\\mathrm{d} \\langle s_\\text{w} \\rangle}{\\mathrm{d} t}
  &= A_1 g u_\\text{vert} - A_{2, \\text{w}} \\langle C_\\text{w} \\rangle - A_{2, \\text{i}} \\langle C_\\text{i} \\rangle, \\\\
  \\frac{\\mathrm{d} \\langle r_\\text{w} \\rangle^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{w}} \\langle s_\\text{w} \\rangle && \\text{if \$\\langle r_\\text{w} \\rangle > r_\\text{min}\$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned} \\\\
  \\frac{\\mathrm{d} \\langle r_\\text{i} \\rangle^2}{\\mathrm{d} t}
  &= \\Biggl\\{ \\begin{aligned}
  & 2 A_{3, \\text{i}} \\langle s_\\text{i} \\rangle && \\text{if \$\\langle r_\\text{i} \\rangle > r_\\text{min}\$}, \\\\
  & 0 && \\text{otherwise},
  \\end{aligned}
\\end{aligned}
```

where the parcel-mean supersaturation with respect to ice is

```math
\\langle s_\\text{i} \\rangle = A_4 (\\langle s_\\text{w} \\rangle + 1) - 1,
```

and the parcel-mean condensation and deposition rates are
```math
\\langle C_\\text{w} \\rangle = \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} \\langle n_\\text{w} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{w} \\rangle^3}{\\mathrm{d}t}, \\qquad
\\langle C_\\text{i} \\rangle = \\frac{4}{3} \\pi \\frac{\\rho_\\text{i}}{\\rho_0} \\langle n_\\text{i} \\rangle \\frac{\\mathrm{d} \\langle r_\\text{i} \\rangle^3}{\\mathrm{d}t}.
```
"""
function simulate_parcel_model(;parameters, stop_condition = :glaciation, t_max = 1e6)
  ln_r_initial = [log(parameters.r_w_initial), log(parameters.r_i_initial)]
  t_span = stop_condition === :glaciation ? (0.0, 1e14) : (0.0, t_max)
  
  prob = ODEProblem(parcel_model_system!, ln_r_initial, t_span, parameters)
  
  cb_glaciation = DiscreteCallback(glaciation_condition, terminate!)

  solve_kwargs = stop_condition === :glaciation ? (; callback = cb_glaciation) : (;)
  
  sol = solve(prob, ROS34PW1a(); reltol = 1e-8, solve_kwargs...)
  
  return ParcelModelSolution(sol, parameters)
end

end #ParcelModel