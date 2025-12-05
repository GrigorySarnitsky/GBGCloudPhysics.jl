"""
Implements classic parcel model that is compatible with our statistical models, DNS and LES.
"""
module ParcelModel

export simulate_parcel

using DifferentialEquations
using ..Thermodynamics: thermodynamic_parameters

"""
    struct ParcelModelSolution

Solution object for the thermodynamic parcel model produced by [`simulate_parcel`](@ref).

# Fields

Time series data, all of type `Array{Float64, 1}`:
- `t`: time points ``t`` [s] at which the solution was stored by the ODE solver.
- `s_w`: parcel–mean supersaturation ``\\langle s_\\text{w} \\rangle`` with respect to liquid water.
- `s_i`: parcel–mean supersaturation ``\\langle s_\\text{i} \\rangle`` with respect to ice.
- `r_w`: mean droplet radius ``\\langle r_\\text{w} \\rangle`` [m].
- `r_i`: mean ice particle radius ``\\langle r_\\text{i} \\rangle`` [m].

Additional data:
- `parameters`: named tuple containing the thermodynamic and microphysical parameters used in the integration.
- `ode_solution`: the underlying [`ODESolution`](https://docs.sciml.ai/DiffEqDocs/stable/types/ode_types/#SciMLBase.ODESolution) object returned by [`DifferentialEquations.jl`.](https://docs.sciml.ai/DiffEqDocs/stable/basics/solution/)

# Solution interpolation

Given a `ParcelModelSolution` object `pms`, you can interpolate the solution between the stored time stamps `t`. Just call `pms(t)` to get tuple of 

To interpolate the solution between the stored time stamps `t` just call the solution object `sol` at `t`, i.e `sol(t)`. This returns a named tuple with fields `s_w`, `s_i`, `r_w` and `r_i` corresponding to the values of the parcel variables at time t.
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

function (pms::ParcelModelSolution)(t)
  u = pms.ode_solution(t)
  r_w = exp(u[1])
  r_i = exp(u[2])
  s_w = get_s_w(u[1], u[2], t, pms.parameters)
  s_i = get_s_i(s_w, pms.parameters)
  return (s_w = s_w, s_i = s_i, r_w = r_w, r_i = r_i)
end


function parcel_parameters(;p_0, T_0, s_w_0, u_vert, s_w, n_w, n_i, r_w, r_i, r_min)
  p = thermodynamic_parameters(p_0, T_0, s_w_0)
  s_w_inv = s_w + p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * n_w * r_w^3 + p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * n_i * r_i^3
  p_other = (u_vert = u_vert, s_w_initial = s_w, n_w = n_w, n_i = n_i, r_w_initial = r_w, r_i_initial = r_i, s_w_inv = s_w_inv, r_min = r_min, ln_r_min = log(r_min))
  return merge(p, p_other)
end

∂ₜln_r(ln_r, s, A_3, p) = ln_r > p.ln_r_min ? A_3 * s * exp(-2*ln_r) : 0.0

get_s_w(ln_r_w, ln_r_i, t, p) = (p.s_w_inv + p.A_1 * p.g * p.u_vert * t
  - p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * exp(3*ln_r_w) - p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * exp(3*ln_r_i))

get_s_i(s_w, p) = p.A_4 * (s_w + 1) - 1

function cloud_system!(dln_r, ln_r, p, t)
  s_w = get_s_w(ln_r[1], ln_r[2], t, p)
  s_i = get_s_i(s_w, p)
  dln_r[1] = ∂ₜln_r(ln_r[1], s_w, p.A_3_w, p)
  dln_r[2] = ∂ₜln_r(ln_r[2], s_i, p.A_3_i, p)
end

glaciation_condition(u, t, integrator) = u[1] ≤ integrator.p.ln_r_min

"""
    simulate_parcel(;p_0, T_0, s_w_0, u_vert, s_w, n_w, n_i, r_w, r_i, r_min = 1e-8)

Solve the parcel system for the state specified by the following physical quantities:

- Reference pressure `p_0` [Pa].
- Reference tempreture `T_0` [K].
- Reference supersaturation with respect to liquid water `s_w_0` (used for linearizing supersaturatin equatin as a function of temperature).
- Constant vertical velocity `u_vert` [m/s] of the parcel.
- Initial mean supersaturation with respect to liquid water `s_w`.
- Droplet concentration `n_w` [m⁻³].
- Ice particle concentration `n_i` [m⁻³].
- Intitial mean droplet radius `r_w` [m].
- Intitial mean ice particle radius `r_i` [m].

The `r_min` variable. The reuturn value of `simulate_parcel`


The parcel system being solved

```math
\\begin{aligned}
  \\frac{\\mathrm{d} \\langle s_\\text{w} \\rangle}{\\mathrm{d} t}
  &= A_1 g u_\\text{vert} - A_{2, \\text{w}} \\langle C_\\text{w} \\rangle - A_{2, \\text{i}} \\langle C_\\text{i} \\rangle \\\\
  \\langle C_\\text{w} \\rangle
  &= \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} n_\\text{w} \\frac{\\mathrm{d} \\langle r_\\text{w} \\rangle^3}{\\mathrm{dt}}
\\end{aligned}
```

with the mean condensation and deopsitin rates
```math
\\begin{aligned}
  \\langle C_\\text{w} \\rangle
  &= \\frac{4}{3} \\pi \\frac{\\rho_\\text{w}}{\\rho_0} n_\\text{w} \\frac{\\mathrm{d} \\langle r_\\text{w} \\rangle^3}{\\mathrm{dt}}, \\\\
  \\langle C_\\text{i} \\rangle
  &= \\frac{4}{3} \\pi \\frac{\\rho_\\text{i}}{\\rho_0} n_\\text{i} \\frac{\\mathrm{d} \\langle r_\\text{i} \\rangle^3}{\\mathrm{dt}}
\\end{aligned}
```

The system of ODEs is solved via `DifferentialEquations.jl` with `ROS34PW1a()` method ().

"""
function simulate_parcel(;p_0, T_0, s_w_0, u_vert, s_w, n_w, n_i, r_w, r_i, r_min)
  p = parcel_parameters(p_0 = p_0, T_0 = T_0, s_w_0 = s_w_0, u_vert = u_vert, s_w = s_w, n_w = n_w, n_i = n_i, r_w = r_w, r_i = r_i, r_min = r_min)
  ln_r_initial = [log(r_w), log(r_i)]
  t_span = (0.0, 1e14)  
  prob = ODEProblem(cloud_system!, ln_r_initial, t_span, p)
  cb_glaciation = DiscreteCallback(glaciation_condition, terminate!)  
  sol = solve(prob, ROS34PW1a(), callback = cb_glaciation, reltol = 1e-8)
  return ParcelModelSolution(sol, p)
end

end #ParcelModel