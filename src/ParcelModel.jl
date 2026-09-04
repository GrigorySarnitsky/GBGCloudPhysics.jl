"""
The parcel-model rung: realize a `CloudSystem` as a 0-D ODE for the parcel-mean state. Well-mixed
and monodisperse; the parcel-mean supersaturation is reconstructed from the conserved invariant
``s_{\\text{w},\\text{inv}}`` rather than integrated, and the radii are evolved as ``\\ln r`` to
stay positive. The run is a linearly-implicit scheme under embedded-error step control, landing
exactly on a phase's evaporation cutoff. See `docs/ARCHITECTURE.md` §9.
"""
module ParcelModels

using ..Systems: CloudSystem
using ..State: ParcelState
using ..Observables: mean_s_w, mean_s_i
using ..Generator: ParcelGenerator
using ..Cache: ParcelCache, deposit!, check_deposits, advance_epoch!, growth_rates
using ..Propagator: AbstractIntegrator, RosenbrockW34, allocate_buffers, step,
                    StepController, error_norm, initial_step, step_factor!, accept_step!, reject_step!
import ..Systems: simulate

export ParcelModel, ParcelSolution

"""
    ParcelModel()

The 0-D parcel-model rung. Realize a scenario with `simulate(ParcelModel(), system)`.
"""
struct ParcelModel end


"""
    ParcelSolution

Solution returned by `simulate(ParcelModel(), system)`. Holds the time series `t` [s] of every
accepted step, the parcel-mean supersaturations `s_w`, `s_i` and mean radii `r_w`, `r_i` [m] at
those instants, and the compiled `parameters`. Callable: `sol(t)` returns the named tuple
`(; s_w, s_i, r_w, r_i)` at any `t` within the run, the log-radii interpolated by the **cubic
Hermite** polynomial through the two bracketing instants and the growth rates recorded there
(fourth-order accurate in the step), the supersaturations reconstructed from them.

# Fields
- `t`, `s_w`, `s_i`, `r_w`, `r_i` — the recorded series.
- `parameters` — the compiled conditions of the run's generator.
- `ln_r_w`, `ln_r_i`, `dln_r_w`, `dln_r_i` — the interpolation data: the log-radii and their
  growth rates at every recorded instant.
"""
struct ParcelSolution{P}
  t          :: Vector{Float64}
  s_w        :: Vector{Float64}
  s_i        :: Vector{Float64}
  r_w        :: Vector{Float64}
  r_i        :: Vector{Float64}
  parameters :: P
  ln_r_w     :: Vector{Float64}
  ln_r_i     :: Vector{Float64}
  dln_r_w    :: Vector{Float64}
  dln_r_i    :: Vector{Float64}
end

function (ps::ParcelSolution)(t)
  ts = ps.t
  ts[1] ≤ t ≤ ts[end] ||
    throw(ArgumentError("t = $t lies outside the run's interval [$(ts[1]), $(ts[end])]"))
  k = min(searchsortedlast(ts, t), length(ts) - 1)
  h = ts[k + 1] - ts[k]
  θ = (t - ts[k]) / h
  h00 = (1 + 2θ) * (1 - θ)^2; h10 = θ * (1 - θ)^2; h01 = θ^2 * (3 - 2θ); h11 = θ^2 * (θ - 1)
  hermite(y, d) = h00 * y[k] + h10 * h * d[k] + h01 * y[k + 1] + h11 * h * d[k + 1]
  state = ParcelState(hermite(ps.ln_r_w, ps.dln_r_w), hermite(ps.ln_r_i, ps.dln_r_i))
  s_w = mean_s_w(state, t, ps.parameters)
  return (s_w = s_w, s_i = mean_s_i(s_w, ps.parameters), r_w = exp(state.ln_r_w), r_i = exp(state.ln_r_i))
end


# Has a phase crossed its evaporation cutoff between the two states? A crossing is from above:
# the frozen phase (already at or below the cutoff, rate zero) never re-crosses.
_crosses(x::ParcelState, y::ParcelState, ln_r_min) =
  (x.ln_r_w > ln_r_min ≥ y.ln_r_w) || (x.ln_r_i > ln_r_min ≥ y.ln_r_i)

# Land the step on the cutoff crossing: bisect the step length between the last length that does
# not cross and the first that does, re-stepping from the same start (the cache is current there),
# and return the shortest crossing step with its state — the phase is then just at or below the
# cutoff, where its rate is frozen. Each trial is one scheme step, so the location costs a few
# dozen 2×2 solves once per crossing.
function _land_on_cutoff(scheme, x, generator, buffers, cache, t, dt, ln_r_min)
  lo, hi = zero(dt), dt
  y_hi, _ = step(scheme, x, generator, buffers, cache, t, hi)
  for _ in 1:64
    hi - lo ≤ 1e-12 * hi && break
    mid = (lo + hi) / 2
    y_mid, _ = step(scheme, x, generator, buffers, cache, t, mid)
    if _crosses(x, y_mid, ln_r_min)
      hi, y_hi = mid, y_mid
    else
      lo = mid
    end
  end
  return hi, y_hi
end


"""
    simulate(::ParcelModel, system; stop_condition = :glaciation, t_max = 1e6,
             scheme = RosenbrockW34(), reltol = 1e-8, abstol = 1e-6)

Solve the parcel model for `system`. The arguments are:

- `stop_condition`: `:glaciation` (the default) stops the run when the droplets reach the
  evaporation cutoff ``r_\\text{min}`` — the run lands on the crossing exactly, by bisecting the
  step that crosses — or at `t_max` if that comes first; `:t_max` runs to `t_max` [s], landing on
  any cutoff crossing on the way (the phase's growth is frozen there) and continuing.
- `t_max`: the run's time bound [s].
- `scheme`: the time-stepping scheme, an
  [`AbstractIntegrator`](@ref GBGCloudPhysics.Propagator.AbstractIntegrator) —
  [`RosenbrockW34`](@ref GBGCloudPhysics.Propagator.RosenbrockW34) by default.
- `reltol`, `abstol`: the tolerances of the embedded-error step control
  ([`StepController`](@ref GBGCloudPhysics.Propagator.StepController)); the state is ``\\ln r``, so
  the absolute tolerance is one in the radius itself.

Every accepted step is recorded. Returns a [`ParcelSolution`](@ref).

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
function simulate(::ParcelModel, system::CloudSystem; stop_condition = :glaciation, t_max = 1e6,
                  scheme::AbstractIntegrator = RosenbrockW34(), reltol = 1e-8, abstol = 1e-6)
  stop_condition in (:glaciation, :t_max) ||
    throw(ArgumentError("`stop_condition` must be `:glaciation` or `:t_max`, got `$stop_condition`"))
  t_max > 0 || throw(ArgumentError("`t_max` must be positive, got $t_max"))
  generator = ParcelGenerator(system)
  p = generator.conditions
  state = ParcelState(log(p.r_w_initial), log(p.r_i_initial))
  cache = ParcelCache(state, generator, 0.0)                      # the seeding deposit
  buffers = allocate_buffers(scheme, state)
  controller = StepController(; reltol, abstol, order = 3)

  record = (t = Float64[], ln_r_w = Float64[], ln_r_i = Float64[], dln_r_w = Float64[], dln_r_i = Float64[])
  _run!(record, state, generator, cache, buffers, scheme, controller, stop_condition, Float64(t_max))
  s_w = [mean_s_w(ParcelState(record.ln_r_w[k], record.ln_r_i[k]), record.t[k], p) for k in eachindex(record.t)]
  s_i = mean_s_i.(s_w, Ref(p))
  return ParcelSolution(record.t, s_w, s_i, exp.(record.ln_r_w), exp.(record.ln_r_i), p,
                        record.ln_r_w, record.ln_r_i, record.dln_r_w, record.dln_r_i)
end

# Record the instant t: the state and the deposited growth rates (the interpolation derivatives).
function _record!(record, t, state::ParcelState, cache::ParcelCache)
  rates = growth_rates(cache)
  push!(record.t, t); push!(record.ln_r_w, state.ln_r_w); push!(record.ln_r_i, state.ln_r_i)
  push!(record.dln_r_w, rates.droplets); push!(record.dln_r_i, rates.ice)
  return record
end

# The parcel run loop, in its own function so every local stays concretely typed (a closure over
# the reassigned `state` and `t` would box them and make the loop dynamic — measured as a 12×
# slowdown before the loop was carved out).
function _run!(record, state::ParcelState, generator::ParcelGenerator, cache::ParcelCache, buffers, scheme,
               controller::StepController, stop_condition::Symbol, t_max::Float64)
  p = generator.conditions
  abstol, reltol = controller.abstol, controller.reltol
  t = 0.0
  _record!(record, t, state, cache)
  dt = initial_step(generator, state, cache, t; abstol, reltol, order = 3, dt_max = t_max)
  steps = 0
  while t < t_max
    dt = min(dt, t_max - t)
    proposal, error = step(scheme, state, generator, buffers, cache, t, dt)
    err = error_norm(error, state, proposal, abstol, reltol)
    q = step_factor!(controller, err)
    if err ≤ 1
      crossing = _crosses(state, proposal, p.ln_r_min)
      taken = dt
      if crossing
        taken, proposal = _land_on_cutoff(scheme, state, generator, buffers, cache, t, dt, p.ln_r_min)
      end
      t += taken
      state = proposal
      advance_epoch!(cache)
      deposit!(cache, state, generator, t)                        # the closing deposit
      check_deposits(cache)
      _record!(record, t, state, cache)
      dt = accept_step!(controller, err, dt, q)                   # the controller judges the full step
      crossing && stop_condition === :glaciation && state.ln_r_w ≤ p.ln_r_min && break
    else
      dt = reject_step!(controller, dt)
    end
    (steps += 1) < 10^7 || error("the parcel run exceeded 10^7 step attempts at t = $t; the tolerances or t_max are unreasonable")
  end
  return record
end

end # module ParcelModels
