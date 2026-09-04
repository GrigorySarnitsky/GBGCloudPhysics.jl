"""
The parcel-model rung: realize a `CloudSystem` as a 0-D ODE for the parcel-mean state. Well-mixed
and monodisperse; the parcel-mean supersaturation is reconstructed from the conserved invariant
``s_{\\text{w},\\text{inv}}`` rather than integrated, and the radii are evolved as ``\\ln r`` to
stay positive. This module holds the rung's model and solution types and the event location at a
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


end # module ParcelModels
