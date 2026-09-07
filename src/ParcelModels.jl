"""
    ParcelModels

The parcel-model rung: realize a `CloudSystem` as a 0-D ODE for the parcel-mean state. Well-mixed
and monodisperse; the parcel-mean supersaturation is reconstructed from the conserved invariant
``s_{\\text{w},\\text{inv}}`` rather than integrated, and the state is the radii themselves, the
scheme advancing them through ``r^2``. This module holds the rung's model and solution types; the
run itself — a linearly-implicit scheme under embedded-error step control, with the evaporation
crossing located by `Propagator` — is the run layer's (`SimulationRun`), reached through
`simulate(ParcelModel(), system)` or a `Simulation`.

- [`ParcelModel`](@ref) — the rung.
- [`ParcelSolution`](@ref) — its recorded, callable solution.
"""
module ParcelModels

using ..State: ParcelState
using ..Observables: mean_s_w, mean_s_i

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
Hermite polynomial through the two bracketing instants and the rates ``\\mathrm{d}r^2/\\mathrm{d}t``
recorded there, the supersaturations reconstructed from them. The interpolant is in the same variable the scheme steps in, so for the
bare law at frozen supersaturation — where ``r^2`` is linear in ``t`` — it is exact rather than
merely fourth-order accurate.

# Fields
- `t`, `s_w`, `s_i`, `r_w`, `r_i` — the recorded series (`t` in `Float64`, the run's clock; the rest
  in the run's element type `T`); `r_w`, `r_i` are also the interpolation nodes, the state being the
  radius itself.
- `parameters` — the run's [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions) record; `s_w_inv` — the conserved invariant the run fixed from its initial state.
- `dr²_w`, `dr²_i` — the growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] at every recorded
  instant, the interpolant's derivatives.
"""
struct ParcelSolution{T, P}
  t          :: Vector{Float64}
  s_w        :: Vector{T}
  s_i        :: Vector{T}
  r_w        :: Vector{T}
  r_i        :: Vector{T}
  parameters :: P
  s_w_inv    :: T
  dr²_w      :: Vector{T}
  dr²_i      :: Vector{T}
end

function (ps::ParcelSolution{T})(t) where {T}
  ts = ps.t
  ts[1] ≤ t ≤ ts[end] ||
    throw(ArgumentError("t = $t lies outside the run's interval [$(ts[1]), $(ts[end])]"))
  k = min(searchsortedlast(ts, t), length(ts) - 1)
  h = T(ts[k + 1] - ts[k])                                       # the interpolant in the run's element type
  θ = T((t - ts[k]) / (ts[k + 1] - ts[k]))
  h00 = (1 + 2θ) * (1 - θ)^2; h10 = θ * (1 - θ)^2; h01 = θ^2 * (3 - 2θ); h11 = θ^2 * (θ - 1)
  # Hermite in r², the variable the scheme steps in: nodes r², derivatives the recorded d(r²)/dt.
  hermite(r, d) = h00 * r[k]^2 + h10 * h * d[k] + h01 * r[k + 1]^2 + h11 * h * d[k + 1]
  root(y) = y > 0 ? sqrt(y) : zero(y)
  state = ParcelState(root(hermite(ps.r_w, ps.dr²_w)), root(hermite(ps.r_i, ps.dr²_i)))
  s_w = mean_s_w(state, t, ps.parameters, ps.s_w_inv)
  return (s_w = s_w, s_i = mean_s_i(s_w, ps.parameters), r_w = state.r_w, r_i = state.r_i)
end




end # module ParcelModels
