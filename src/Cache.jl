"""
The observables cache — where an iteration leaves the observables it produces, for the run's own
components and for any **observation** (a callback between iterations) to read. It is the data-flow
contract of a run rather than a speed-up: the state holds only what is integrated; every value one
component computes for another is deposited into a dated **slot** at the iteration's end, from the
state just produced; a slot *is* the register its producer computed it in; nothing is ever
recomputed on a read — a read either finds the deposited value or throws; and the contents are
derived from the scheme's schedule, so they follow the solver options. See `docs/ARCHITECTURE.md`
§9 and decision 16.

- [`EnsembleCache`](@ref) — the cache of a Langevin rung: the slots, their epochs, and the counter.
- [`ParcelCache`](@ref) — the cache of the parcel rung: the means, the growth rates, and the
  Jacobian a linearly-implicit scheme reads at its first stage.
- [`mean_s_w`](@ref GBGCloudPhysics.Observables.mean_s_w), [`mean_s_i`](@ref GBGCloudPhysics.Observables.mean_s_i),
  [`mean_cubed_radius`](@ref GBGCloudPhysics.Observables.mean_cubed_radius) — the checked reads of the
  deposited numbers (one generic each with the reduction in `Observables`).
- [`growth_rates`](@ref), [`fluctuation_drift`](@ref), [`conditional_rates`](@ref),
  [`tracer_variance`](@ref), [`growth_jacobian`](@ref) — the checked reads of the deposited
  per-particle rates, the closure estimate, the tracer variance, and the parcel's Jacobian.
- [`state_modified!`](@ref) — announce a mutation of the state made outside the iteration.
"""
module Cache

using Statistics: var

using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState
import ..Observables: mean_s_w, mean_s_i, mean_cubed_radius
using ..Observables: mean_s_w_from_cubed_radii
import ..Generator: growth_rates, growth_jacobian
using ..Generator: ParcelGenerator, LangevinGenerator, growth_rhs!, estimate_closure, fluctuation_sink!

export EnsembleCache, ParcelCache, growth_rates, fluctuation_drift, conditional_rates, tracer_variance,
       growth_jacobian, state_modified!


# Epoch sentinels: a slot's epoch is the counter value it was deposited at; the sentinels mark the
# two states with no value — never deposited, and taken as a producer's mid-iteration scratch.
const NEVER_DEPOSITED = -2
const SCRATCH = -1


"""
    EnsembleCache(state, generator, t)

The observables cache of a Langevin rung, built on the initial `state` (an
[`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)) and its
[`LangevinGenerator`](@ref GBGCloudPhysics.Generator.LangevinGenerator) at time `t` [s] — the
construction *is* the seeding deposit, so the first iteration finds the initial instant's
observables and every slot's type is fixed by what the generator produces.

The contents are derived from the schedule, not declared. An observable is cached exactly when it is
a function of the state at one instant, some component of the iteration computes it anyway, it is
materialized whole, and it survives to the iteration's end in a register the iteration already owns:

- the parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle``, ``\\langle s_\\text{i} \\rangle``
  and the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle`` —
  the closing reconstruction, read by the next step's first stage and by observations;
- the per-particle growth rates ``\\mathrm{d}\\ln r/\\mathrm{d}t`` of the droplets and the ice —
  the first-stage register of the scheme, deposited at the close;
- under a nonstationary closure: the tracer variance ``\\langle s_\\text{w}'^2 \\rangle`` (the noise
  amplitude is scalar arithmetic on it), the closure estimate itself, and the per-particle
  conditional-rate drift ``-A_{2,\\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle - A_{2,\\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle``
  of every droplet, ice particle and tracer (the first-stage sink register). The stationary rung
  carries none of these three: its slots are `nothing`.

Read through the accessors — `mean_s_w`, `mean_s_i`, `mean_cubed_radius`, [`growth_rates`](@ref),
[`fluctuation_drift`](@ref), [`conditional_rates`](@ref), [`tracer_variance`](@ref) — each of which
returns the deposited value or throws an `ErrorException` naming the slot and its state (stale,
taken as scratch, or never deposited). Nothing is recomputed on a read: a throw reports a scheduling
error whose only repair is to fix the schedule.

!!! note "A cached array is the scheme's register"
    The per-particle slots are the arrays the scheme computes its first stage into, and the
    closure slot is rebuilt at the predictor mid-iteration; a cached value is meaningful only
    between iterations. Treat every returned array as read-only.

# Fields
The two kinds of *epoch*: `epoch` is the counter, advanced by every completed step and by
[`state_modified!`](@ref); every other `*_epoch` records the counter's value when its slot was
filled, or a sentinel. A slot is readable exactly while its epoch equals the counter.
- `mean_s_w`, `mean_s_i`, `mean_r_w_cubed`, `mean_r_i_cubed`, `tracer_variance` — the deposited
  numbers (`tracer_variance` is `NaN` on the stationary rung), dated by `numbers_epoch`.
- `growth_rate_w`, `growth_rate_i` — the per-particle growth rates, dated by `growth_epoch`.
- `closure` — the closure estimate (see
  [`estimate_closure`](@ref GBGCloudPhysics.Generator.estimate_closure)) or `nothing`, dated by
  `closure_epoch`.
- `fluctuation_drift` — the named tuple `(; droplets, ice, tracers)` of per-particle sink arrays,
  or `nothing`, dated by `drift_epoch`.
"""
mutable struct EnsembleCache{T, W, I, C, D}
  mean_s_w         :: T
  mean_s_i         :: T
  mean_r_w_cubed   :: T
  mean_r_i_cubed   :: T
  tracer_variance  :: T
  const growth_rate_w     :: W
  const growth_rate_i     :: I
  closure                 :: C
  const fluctuation_drift :: D
  numbers_epoch :: Int
  growth_epoch  :: Int
  closure_epoch :: Int
  drift_epoch   :: Int
  epoch         :: Int
end

function EnsembleCache(state::EnsembleState, generator::LangevinGenerator, t)
  T = eltype(state.droplets.ln_r)
  growth_w, growth_i = similar(state.droplets.ln_r), similar(state.ice.ln_r)
  drift = state.tracers === nothing ? nothing :
    (droplets = similar(state.droplets.fluct_s_w), ice = similar(state.ice.fluct_s_w),
     tracers = similar(state.tracers.fluct_s_w))
  # The seeding deposit runs the producers once here, so the closure slot's type is the type the
  # generator actually produces and the first iteration finds every slot current.
  r_w_cubed, r_i_cubed = mean_cubed_radius(state.droplets.ln_r), mean_cubed_radius(state.ice.ln_r)
  s_w = mean_s_w_from_cubed_radii(r_w_cubed, r_i_cubed, t, generator.conditions)
  s_i = mean_s_i(s_w, generator.conditions)
  closure = estimate_closure(generator, state, s_w, s_i)
  cache = EnsembleCache(T(s_w), T(s_i), T(r_w_cubed), T(r_i_cubed), T(NaN),
                        growth_w, growth_i, closure, drift,
                        NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, 1)
  deposit!(cache, state, generator, t)
  return cache
end


# The checked read shared by every accessor: serve only when the slot's epoch is the current one.
function _checked(cache, epoch::Int, what::String)
  epoch == cache.epoch && return nothing
  if epoch == SCRATCH
    error("the cached $what is in use as the scheme's scratch: mid-iteration the slot holds a " *
          "stage intermediate, not the observable; read it only between iterations")
  elseif epoch == NEVER_DEPOSITED
    error("the cached $what was never deposited: the schedule of this run does not fill the slot " *
          "before this read")
  else
    error("the cached $what is stale: the state has advanced past the deposited value, and " *
          "nothing in the cache is ever recomputed; read between iterations, after the closing deposit")
  end
end

# The cached reads of the numbers — one generic each with the reduction in `Observables`.
mean_s_w(cache::EnsembleCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_w)
mean_s_i(cache::EnsembleCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_i)

function mean_cubed_radius(cache::EnsembleCache, phase::Symbol)
  _checked(cache, cache.numbers_epoch, "mean cubed radius")
  phase === :droplets && return cache.mean_r_w_cubed
  phase === :ice && return cache.mean_r_i_cubed
  throw(ArgumentError("`phase` must be `:droplets` or `:ice`, got `$phase`"))
end

"""
    tracer_variance(cache)

The supersaturation-fluctuation variance ``\\langle s_\\text{w}'^2 \\rangle`` over the empty tracers
at the current epoch — the checked read of the [`EnsembleCache`](@ref) `cache`'s variance slot,
deposited at the iteration's close and read by the next step's noise amplitude. Throws an
`ArgumentError` on the stationary rung, which carries no tracers.
"""
function tracer_variance(cache::EnsembleCache)
  cache.fluctuation_drift === nothing &&
    throw(ArgumentError("this run carries no empty tracers, so the cache has no tracer-variance slot"))
  _checked(cache, cache.numbers_epoch, "tracer variance")
  return cache.tracer_variance
end

"""
    growth_rates(cache)

The per-particle growth rates ``\\mathrm{d}\\ln r/\\mathrm{d}t`` of the droplets and the ice at the
current epoch, as the named tuple `(; droplets, ice)` of arrays — the checked read of the
[`EnsembleCache`](@ref) `cache`'s growth slots, the scheme's first-stage register deposited at the
iteration's close. Read-only: the next step computes into these arrays.
"""
function growth_rates(cache::EnsembleCache)
  _checked(cache, cache.growth_epoch, "growth rates")
  return (droplets = cache.growth_rate_w, ice = cache.growth_rate_i)
end

"""
    fluctuation_drift(cache)

The per-particle conditional-rate drift of the supersaturation fluctuations,
``-A_{2,\\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle - A_{2,\\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle``
evaluated at every droplet, ice particle and tracer, at the current epoch, as the named tuple
`(; droplets, ice, tracers)` of arrays — the checked read of the [`EnsembleCache`](@ref) `cache`'s
drift slots, the scheme's first-stage sink register. Throws an `ArgumentError` on the stationary
rung, whose fluctuations carry no sink.
"""
function fluctuation_drift(cache::EnsembleCache)
  cache.fluctuation_drift === nothing &&
    throw(ArgumentError("this run's fluctuations carry no conditional-rate sink, so the cache has no drift slots"))
  _checked(cache, cache.drift_epoch, "fluctuation drift")
  return cache.fluctuation_drift
end

"""
    conditional_rates(cache)

The closure estimate at the current epoch — the object
[`estimate_closure`](@ref GBGCloudPhysics.Generator.estimate_closure) built from the state at the
iteration's close (the kernel-density conditional rates, or the linear slopes) — the checked read of
the [`EnsembleCache`](@ref) `cache`'s closure slot. Mid-iteration the slot is rebuilt at the
scheme's predictor state and reads throw. Throws an `ArgumentError` on the stationary rung.
"""
function conditional_rates(cache::EnsembleCache)
  cache.closure === nothing &&
    throw(ArgumentError("this run's fluctuations carry no conditional-rate closure, so the cache has no closure slot"))
  _checked(cache, cache.closure_epoch, "closure estimate")
  return cache.closure
end


# ————————————————————————————————————————————————————————————————————————————————————————————
# The producers' side.

# Take the closure slot as the scheme's mid-iteration scratch (its epoch goes to SCRATCH).
take_closure!(cache::EnsembleCache) = (cache.closure_epoch = SCRATCH; cache.closure)
# Take the drift slots as scratch for the scheme's corrector.
take_drift!(cache::EnsembleCache) = (cache.drift_epoch = SCRATCH; cache.fluctuation_drift)

# The run's own advance: the step completed, so every slot is stale until the closing deposit.
advance_epoch!(cache::EnsembleCache) = (cache.epoch += 1; cache)

# Views that let the generator's verbs write straight into the cache's registers.
_growth_view(cache::EnsembleCache) =
  EnsembleState(PhaseSamples(cache.growth_rate_w, nothing), PhaseSamples(cache.growth_rate_i, nothing), nothing)
_drift_view(drift) =
  EnsembleState(PhaseSamples(nothing, drift.droplets), PhaseSamples(nothing, drift.ice), TracerSamples(drift.tracers))

"""
    deposit!(cache, state, generator, t)

Close an iteration: compute every observable the schedule leaves at its end from the `state` the
step has just produced — the mean cubed radii and supersaturations at time `t`, the per-particle
growth rates, and under a nonstationary closure the tracer variance, the closure estimate and the
per-particle drift — write them into the [`EnsembleCache`](@ref) `cache`'s slots, and record each at
the current epoch. Every recovery is work the next step's first stage would have done anyway, so
closing the iteration costs nothing beyond the last one of a run.

The `Simulation` of a run makes the seeding deposit at construction and the closing deposit after
every step; a hand-run loop calls this after each `step!`, and after any out-of-band mutation it
announced with [`state_modified!`](@ref).

Returns `cache`.
"""
function deposit!(cache::EnsembleCache{T}, state::EnsembleState, generator::LangevinGenerator, t) where {T}
  p = generator.conditions
  r_w_cubed, r_i_cubed = mean_cubed_radius(state.droplets.ln_r), mean_cubed_radius(state.ice.ln_r)
  s_w = mean_s_w_from_cubed_radii(r_w_cubed, r_i_cubed, t, p)
  s_i = mean_s_i(s_w, p)
  cache.mean_r_w_cubed, cache.mean_r_i_cubed = T(r_w_cubed), T(r_i_cubed)
  cache.mean_s_w, cache.mean_s_i = T(s_w), T(s_i)
  cache.tracer_variance = state.tracers === nothing ? T(NaN) : T(var(state.tracers.fluct_s_w))
  cache.numbers_epoch = cache.epoch
  growth_rhs!(_growth_view(cache), generator, state, s_w, s_i)
  cache.growth_epoch = cache.epoch
  cache.closure = estimate_closure(generator, state, s_w, s_i)
  cache.closure_epoch = cache.epoch
  if cache.fluctuation_drift !== nothing
    fluctuation_sink!(_drift_view(cache.fluctuation_drift), generator, state, cache.closure)
    cache.drift_epoch = cache.epoch
  end
  return cache
end

# The deposit-completeness check: every slot the configuration carries must sit at the current
# epoch when an iteration closes — a throw here names a scheduling bug at its source.
function check_deposits(cache::EnsembleCache)
  cache.numbers_epoch == cache.epoch ||
    error("iteration closed with the mean supersaturations undeposited — a scheduling bug")
  cache.growth_epoch == cache.epoch ||
    error("iteration closed with the growth rates undeposited — a scheduling bug")
  cache.closure === nothing || cache.closure_epoch == cache.epoch ||
    error("iteration closed with the closure estimate undeposited — a scheduling bug")
  cache.fluctuation_drift === nothing || cache.drift_epoch == cache.epoch ||
    error("iteration closed with the fluctuation drift undeposited — a scheduling bug")
  return cache
end

#####################################################
#                  The parcel cache                  #
#####################################################

"""
    ParcelCache(state, generator, t)

The observables cache of the parcel rung, built on the initial `state` (a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) and its
[`ParcelGenerator`](@ref GBGCloudPhysics.Generator.ParcelGenerator) at time `t` [s] — the
construction is the seeding deposit. Its slots, on [`EnsembleCache`](@ref)'s terms (deposited at the
iteration's close, read or thrown, never recomputed): the parcel-mean supersaturations
``\\langle s_\\text{w} \\rangle``, ``\\langle s_\\text{i} \\rangle``; the growth rates
``\\mathrm{d}\\ln r/\\mathrm{d}t`` of the two phases (the right-hand side at the stored instant — the
first stage of the next step and the derivative the solution interpolates with); and the Jacobian
with the explicit time derivative, which a linearly-implicit scheme forms at its first stage
(`growth_jacobian`). Read through `mean_s_w`, `mean_s_i`, [`growth_rates`](@ref) and
[`growth_jacobian`](@ref).

# Fields
- `mean_s_w`, `mean_s_i` — the deposited means, dated by `numbers_epoch`.
- `growth_rate_w`, `growth_rate_i` — the deposited rates, dated by `growth_epoch`.
- `jacobian` — the named tuple `growth_jacobian` returns, dated by `jacobian_epoch`.
- `epoch` — the counter, advanced by every completed step and by [`state_modified!`](@ref).
"""
mutable struct ParcelCache{T, J}
  mean_s_w      :: T
  mean_s_i      :: T
  growth_rate_w :: T
  growth_rate_i :: T
  jacobian      :: J
  numbers_epoch  :: Int
  growth_epoch   :: Int
  jacobian_epoch :: Int
  epoch          :: Int
end

function ParcelCache(state::ParcelState{T}, generator::ParcelGenerator, t) where {T}
  s_w = mean_s_w(state, t, generator.conditions)
  s_i = mean_s_i(s_w, generator.conditions)
  cache = ParcelCache(T(s_w), T(s_i), zero(T), zero(T), growth_jacobian(generator, state, s_w, s_i),
                      NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, 1)
  deposit!(cache, state, generator, t)
  return cache
end

mean_s_w(cache::ParcelCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_w)
mean_s_i(cache::ParcelCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_i)

# `growth_rates(cache)` — the parcel form of the checked read documented with the ensemble form.
function growth_rates(cache::ParcelCache)
  _checked(cache, cache.growth_epoch, "growth rates")
  return (droplets = cache.growth_rate_w, ice = cache.growth_rate_i)
end

"""
    growth_jacobian(cache)

The Jacobian and explicit time derivative of the parcel's growth at the current epoch — the named
tuple `(; ww, wi, iw, ii, dt_w, dt_i)` of
[`growth_jacobian`](@ref GBGCloudPhysics.Generator.growth_jacobian) — the checked read of the
[`ParcelCache`](@ref) `cache`'s Jacobian slot, deposited at the iteration's close for the next step's
first stage.
"""
function growth_jacobian(cache::ParcelCache)
  _checked(cache, cache.jacobian_epoch, "growth Jacobian")
  return cache.jacobian
end

advance_epoch!(cache::ParcelCache) = (cache.epoch += 1; cache)

function deposit!(cache::ParcelCache{T}, state::ParcelState, generator::ParcelGenerator, t) where {T}
  s_w = mean_s_w(state, t, generator.conditions)
  s_i = mean_s_i(s_w, generator.conditions)
  cache.mean_s_w, cache.mean_s_i = T(s_w), T(s_i)
  cache.numbers_epoch = cache.epoch
  rates = growth_rates(generator, state, s_w, s_i)
  cache.growth_rate_w, cache.growth_rate_i = T(rates.droplets), T(rates.ice)
  cache.growth_epoch = cache.epoch
  cache.jacobian = growth_jacobian(generator, state, s_w, s_i)
  cache.jacobian_epoch = cache.epoch
  return cache
end

function check_deposits(cache::ParcelCache)
  cache.numbers_epoch == cache.epoch ||
    error("iteration closed with the mean supersaturations undeposited — a scheduling bug")
  cache.growth_epoch == cache.epoch ||
    error("iteration closed with the growth rates undeposited — a scheduling bug")
  cache.jacobian_epoch == cache.epoch ||
    error("iteration closed with the growth Jacobian undeposited — a scheduling bug")
  return cache
end

state_modified!(cache::ParcelCache) = advance_epoch!(cache)


"""
    state_modified!(cache)

Announce that the state was changed outside the iteration (a re-seeded ensemble, any direct write
to the state's arrays). Advances the epoch of `cache` (an [`EnsembleCache`](@ref) or a
[`ParcelCache`](@ref)), so every cached
observable is stale and reads throw until the next [`deposit!`](@ref) — the interval belongs to
whoever made the change. The run's own `step!` advances the epoch itself. Returns `cache`.
"""
state_modified!(cache::EnsembleCache) = advance_epoch!(cache)

end # module Cache
