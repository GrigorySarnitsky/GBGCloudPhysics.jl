"""
The parcel-model rung: realize a `CloudSystem` as a 0-D ODE for the parcel-mean state. Well-mixed
and monodisperse; the parcel-mean supersaturation is reconstructed from the conserved invariant
``s_{\\text{w},\\text{inv}}`` rather than integrated, and the state is the radii themselves, the
scheme advancing them through ``r^2``. This module holds the rung's model and solution types and the event location at a
phase's evaporation cutoff; the run itself — a linearly-implicit scheme under embedded-error step
control — is the run layer's (`SimulationRun`), reached through `simulate(ParcelModel(), system)`
or a `Simulation`. See `docs/ARCHITECTURE.md` §9.
"""
module ParcelModels

using ..State: ParcelState
using ..Observables: mean_s_w, mean_s_i
using ..Propagator: step

export ParcelModel, ParcelSolution

"""
    ParcelModel()

The 0-D parcel-model rung. Realize a scenario with `simulate(ParcelModel(), system)`, or assemble a
`Simulation(ParcelModel(), system)` and drive it yourself.
"""
struct ParcelModel end


"""
    ParcelSolution

Solution returned by `simulate(ParcelModel(), system)`. Holds the time series `t` [s] of every
accepted step, the parcel-mean supersaturations `s_w`, `s_i` and mean radii `r_w`, `r_i` [m] at
those instants, and the compiled `parameters`. Callable: `sol(t)` returns the named tuple
`(; s_w, s_i, r_w, r_i)` at any `t` within the run, the **squared** radii interpolated by the cubic
Hermite polynomial through the two bracketing instants and the rates
``\\mathrm{d}r^2/\\mathrm{d}t = 2 r\\,\\mathrm{d}r/\\mathrm{d}t`` recorded there, the supersaturations
reconstructed from them. The interpolant is in the same variable the scheme steps in, so for the
bare law at frozen supersaturation — where ``r^2`` is linear in ``t`` — it is exact rather than
merely fourth-order accurate.

# Fields
- `t`, `s_w`, `s_i`, `r_w`, `r_i` — the recorded series; `r_w`, `r_i` are also the interpolation
  nodes, the state being the radius itself.
- `parameters` — the compiled conditions of the run's generator.
- `dr_w`, `dr_i` — the growth rates ``\\mathrm{d}r/\\mathrm{d}t`` [m/s] at every recorded instant, the
  interpolant's derivatives.
"""
struct ParcelSolution{P}
  t          :: Vector{Float64}
  s_w        :: Vector{Float64}
  s_i        :: Vector{Float64}
  r_w        :: Vector{Float64}
  r_i        :: Vector{Float64}
  parameters :: P
  dr_w       :: Vector{Float64}
  dr_i       :: Vector{Float64}
end

function (ps::ParcelSolution)(t)
  ts = ps.t
  ts[1] ≤ t ≤ ts[end] ||
    throw(ArgumentError("t = $t lies outside the run's interval [$(ts[1]), $(ts[end])]"))
  k = min(searchsortedlast(ts, t), length(ts) - 1)
  h = ts[k + 1] - ts[k]
  θ = (t - ts[k]) / h
  h00 = (1 + 2θ) * (1 - θ)^2; h10 = θ * (1 - θ)^2; h01 = θ^2 * (3 - 2θ); h11 = θ^2 * (θ - 1)
  # Hermite in r², the variable the scheme steps in: nodes r², derivatives d(r²)/dt = 2 r (dr/dt).
  hermite(r, d) = (h00 * r[k]^2 + h10 * h * 2 * r[k] * d[k] +
                   h01 * r[k + 1]^2 + h11 * h * 2 * r[k + 1] * d[k + 1])
  root(y) = y > 0 ? sqrt(y) : zero(y)
  state = ParcelState(root(hermite(ps.r_w, ps.dr_w)), root(hermite(ps.r_i, ps.dr_i)))
  s_w = mean_s_w(state, t, ps.parameters)
  return (s_w = s_w, s_i = mean_s_i(s_w, ps.parameters), r_w = state.r_w, r_i = state.r_i)
end


# Has a phase crossed its evaporation cutoff between the two states? A crossing is from above:
# the frozen phase (already at or below the cutoff, rate zero) never re-crosses.
_crosses(x::ParcelState, y::ParcelState, r_min) =
  (x.r_w > r_min ≥ y.r_w) || (x.r_i > r_min ≥ y.r_i)

# Land the step on the cutoff crossing: bisect the step length between the last length that does
# not cross and the first that does, re-stepping from the same start (the cache is current there),
# and return the shortest crossing step with its state — the phase is then just at or below the
# cutoff, where its rate is frozen. Each trial is one scheme step, so the location costs a few
# dozen 2×2 solves once per crossing.
function _land_on_cutoff(scheme, x, generator, buffers, cache, t, dt, r_min)
  lo, hi = zero(dt), dt
  y_hi, _ = step(scheme, x, generator, buffers, cache, t, hi)
  for _ in 1:64
    hi - lo ≤ 1e-12 * hi && break
    mid = (lo + hi) / 2
    y_mid, _ = step(scheme, x, generator, buffers, cache, t, mid)
    if _crosses(x, y_mid, r_min)
      hi, y_hi = mid, y_mid
    else
      lo = mid
    end
  end
  return hi, y_hi
end


end # module ParcelModels
