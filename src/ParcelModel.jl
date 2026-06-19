"""
The parcel-model rung: realize a `CloudSystem` as a 0-D ODE for the parcel-mean state. Well-mixed
and monodisperse; the parcel-mean supersaturation is reconstructed from the conserved invariant
``s_{\\text{w},\\text{inv}}`` rather than integrated, and the radii are evolved as ``\\ln r`` to
stay positive. See `docs/ARCHITECTURE.md` §7.
"""
module ParcelModels

using SciMLBase: ODEProblem, solve, DiscreteCallback, terminate!
using OrdinaryDiffEq: ROS34PW1a

using ..Thermodynamics: thermodynamic_parameters
using ..Processes: growth_rate
using ..Systems: CloudSystem, process_onto
import ..Systems: simulate

export ParcelModel, ParcelSolution

"""
    ParcelModel()

The 0-D parcel-model rung. Realize a scenario with `simulate(ParcelModel(), system)`.
"""
struct ParcelModel end


# Compile a CloudSystem into the ODE parameter set: thermodynamic coefficients plus the conserved
# invariant s_w_inv, concentrations, the growth laws and Damköhler knobs read off the condensation /
# deposition edges of the phase graph, and the ln-radius cutoff.
function compile(system::CloudSystem)
  ref = system.reference_state
  p = thermodynamic_parameters(ref.p_0, ref.T_0, ref.s_w_0)
  air  = system.phases.air
  cond = process_onto(system, :droplets)   # the condensation edge (vapor → droplets)
  dep  = process_onto(system, :ice)        # the deposition edge   (vapor → ice)
  p = merge(p, (A_2_w = cond.sink_scale * p.A_2_w, A_2_i = dep.sink_scale * p.A_2_i))  # supersaturation-sink Damköhler knob
  n_w = system.phases.droplets.n; r_w = system.phases.droplets.r
  n_i = system.phases.ice.n;      r_i = system.phases.ice.r
  s_w_inv = air.s_w +
    p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * n_w * r_w^3 +
    p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * n_i * r_i^3
  return merge(p, (u_vert = air.u_vert, n_w = n_w, n_i = n_i, s_w_inv = s_w_inv,
    r_w_initial = r_w, r_i_initial = r_i, r_min = system.r_min, ln_r_min = log(system.r_min),
    droplet_growth = cond.law, ice_growth = dep.law,
    rate_scale_w = cond.rate_scale, rate_scale_i = dep.rate_scale))
end

# Parcel-mean supersaturation reconstructed from the invariant, and s_i from s_w via A_4.
get_mean_s_w(ln_r_w, ln_r_i, t, p) = (p.s_w_inv + p.A_1 * p.g * p.u_vert * t
  - p.A_2_w * 4/3 * π * p.ρ_w / p.ρ_0 * p.n_w * exp(3 * ln_r_w)
  - p.A_2_i * 4/3 * π * p.ρ_i / p.ρ_0 * p.n_i * exp(3 * ln_r_i))

get_s_i(s_w, p) = p.A_4 * (s_w + 1) - 1

# ∂ₜ ln r = (∂ₜ r²) / (2 r²); growth stops below the cutoff radius.
function parcel_system!(dln_r, ln_r, p, t)
  r_w = exp(ln_r[1]); r_i = exp(ln_r[2])
  s_w = get_mean_s_w(ln_r[1], ln_r[2], t, p)
  s_i = get_s_i(s_w, p)
  dln_r[1] = ln_r[1] > p.ln_r_min ? p.rate_scale_w * growth_rate(p.droplet_growth, p.A_3_w, s_w, r_w) / (2 * r_w^2) : zero(r_w)
  dln_r[2] = ln_r[2] > p.ln_r_min ? p.rate_scale_i * growth_rate(p.ice_growth, p.A_3_i, s_i, r_i) / (2 * r_i^2) : zero(r_i)
end

glaciation_condition(ln_r, t, integrator) = ln_r[1] ≤ integrator.p.ln_r_min


"""
    ParcelSolution

Solution returned by `simulate(ParcelModel(), system)`. Holds the time series `t` [s], the
parcel-mean supersaturations `s_w`, `s_i` and mean radii `r_w`, `r_i` [m], the compiled
`parameters`, and the underlying `ode_solution`. Callable: `sol(t)` interpolates and returns the
named tuple `(; s_w, s_i, r_w, r_i)`.
"""
struct ParcelSolution{P, O}
  t   :: Vector{Float64}
  s_w :: Vector{Float64}
  s_i :: Vector{Float64}
  r_w :: Vector{Float64}
  r_i :: Vector{Float64}
  parameters   :: P
  ode_solution :: O
end

function ParcelSolution(sol, p)
  r_w = exp.(sol[1, :]); r_i = exp.(sol[2, :])
  s_w = get_mean_s_w.(sol[1, :], sol[2, :], sol.t, Ref(p))
  s_i = get_s_i.(s_w, Ref(p))
  return ParcelSolution(sol.t, s_w, s_i, r_w, r_i, p, sol)
end

function (ps::ParcelSolution)(t)
  u = ps.ode_solution(t)
  s_w = get_mean_s_w(u[1], u[2], t, ps.parameters)
  return (s_w = s_w, s_i = get_s_i(s_w, ps.parameters), r_w = exp(u[1]), r_i = exp(u[2]))
end


"""
    simulate(::ParcelModel, system; stop_condition = :glaciation, t_max = 1e6)

Solve the parcel model for `system`. `stop_condition` is `:glaciation` (stop when the droplets
reach the cutoff radius) or `:t_max` (stop at `t_max` [s]). Returns a [`ParcelSolution`](@ref).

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

system = CloudSystem(
  reference_state = ReferenceState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air             = GasPhase(s_w = 0.0, u_vert = 0.0),
  droplets        = CondensedPhase(n = 20e6,  r = 5e-6),
  ice             = CondensedPhase(n = 0.1e6, r = 1e-6))

pms = @time simulate(ParcelModel(), system; stop_condition = :glaciation)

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
"""
function simulate(::ParcelModel, system::CloudSystem; stop_condition = :glaciation, t_max = 1e6)
  p = compile(system)
  ln_r_0 = [log(p.r_w_initial), log(p.r_i_initial)]
  t_span = stop_condition === :glaciation ? (0.0, 1e14) : (0.0, t_max)
  prob = ODEProblem(parcel_system!, ln_r_0, t_span, p)
  cb = DiscreteCallback(glaciation_condition, terminate!)
  solve_kwargs = stop_condition === :glaciation ? (; callback = cb) : (;)
  sol = solve(prob, ROS34PW1a(); reltol = 1e-8, solve_kwargs...)
  return ParcelSolution(sol, p)
end

end # module ParcelModels
