"""
The parcel-model rung: realize a `CloudSystem` as a 0-D ODE for the parcel-mean state. Well-mixed
and monodisperse; the parcel-mean supersaturation is reconstructed from the conserved invariant
``s_{\\text{w},\\text{inv}}`` rather than integrated, and the radii are evolved as ``\\ln r`` to
stay positive. See `docs/ARCHITECTURE.md` §7.
"""
module ParcelModels

using SciMLBase: ODEProblem, solve, DiscreteCallback, terminate!
using OrdinaryDiffEq: ROS34PW1a

using ..Systems: CloudSystem
using ..State: ParcelState
using ..Observables: mean_s_w, mean_s_i
using ..Generator: ParcelGenerator, growth_rates
import ..Systems: simulate

export ParcelModel, ParcelSolution

"""
    ParcelModel()

The 0-D parcel-model rung. Realize a scenario with `simulate(ParcelModel(), system)`.
"""
struct ParcelModel end


# The SciML adapter: the ODE right-hand side is the generator protocol evaluated on a `ParcelState`
# view of the solver's vector — the mean supersaturations reconstructed once per stage, then the
# growth rates. The generator is the ODE's parameter object.
function parcel_rhs!(dln_r, ln_r, generator, t)
  state = ParcelState(ln_r[1], ln_r[2])
  s_w = mean_s_w(state, t, generator.conditions)
  s_i = mean_s_i(s_w, generator.conditions)
  rates = growth_rates(generator, state, s_w, s_i)
  dln_r[1] = rates.droplets
  dln_r[2] = rates.ice
  return nothing
end

glaciation_condition(ln_r, t, integrator) = ln_r[1] ≤ integrator.p.conditions.ln_r_min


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
  s_w = [mean_s_w(ParcelState(sol[1, k], sol[2, k]), sol.t[k], p) for k in eachindex(sol.t)]
  s_i = mean_s_i.(s_w, Ref(p))
  return ParcelSolution(sol.t, s_w, s_i, r_w, r_i, p, sol)
end

function (ps::ParcelSolution)(t)
  u = ps.ode_solution(t)
  s_w = mean_s_w(ParcelState(u[1], u[2]), t, ps.parameters)
  return (s_w = s_w, s_i = mean_s_i(s_w, ps.parameters), r_w = exp(u[1]), r_i = exp(u[2]))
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
  generator = ParcelGenerator(system)
  p = generator.conditions
  ln_r_0 = [log(p.r_w_initial), log(p.r_i_initial)]
  t_span = stop_condition === :glaciation ? (0.0, 1e14) : (0.0, t_max)
  prob = ODEProblem(parcel_rhs!, ln_r_0, t_span, generator)
  cb = DiscreteCallback(glaciation_condition, terminate!)
  solve_kwargs = stop_condition === :glaciation ? (; callback = cb) : (;)
  sol = solve(prob, ROS34PW1a(); reltol = 1e-8, solve_kwargs...)
  return ParcelSolution(sol, p)
end

end # module ParcelModels
