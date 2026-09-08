"""
    Cache

The quantities a step computes on the way, kept until the next step, for any callback that runs
between steps.

The state of a simulation holds only what is integrated; everything else a step produces is stored
here at the end of that step. A [`ParcelCache`](@ref) holds the mean supersaturations over water and
over ice, the parcel-mean growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of the two phases, and
the Jacobian of the growth. An [`StochasticModelCache`](@ref) holds the mean supersaturations, the mean
cubed radii, the growth rate of every particle, and — for the nonstationary Langevin model — the
variance of the supersaturation fluctuations over the tracers, the closure estimate, and the
supersaturation sink at every particle.

Nothing is ever recomputed on a read: reading a value that was never stored, that belongs to an
earlier iteration, or that the scheme is part-way through overwriting **throws an error** instead of
quietly returning a wrong number. A stationary Langevin run has no closure, no supersaturation sink
and no tracers: those entries are stored as `nothing` and its tracer variance is `NaN`, and asking
for any of the three throws an `ArgumentError`.

- [`ParcelCache`](@ref) — the parcel model's stored observables: the mean supersaturations, the
  parcel-mean growth rates, and the Jacobian the linearly implicit scheme needs at its first stage.
- [`StochasticModelCache`](@ref) — the Langevin models' stored observables, at every particle as well as in
  the mean.
- [`mean_s_w`](@ref GBGCloudPhysics.Observables.mean_s_w), [`mean_s_i`](@ref GBGCloudPhysics.Observables.mean_s_i),
  [`mean_cubed_radius`](@ref GBGCloudPhysics.Observables.mean_cubed_radius) — the mean
  supersaturations of either cache, and the mean cubed radii an [`StochasticModelCache`](@ref) stores.
- [`growth_rates`](@ref), [`fluctuation_drift`](@ref), [`conditional_rates`](@ref),
  [`tracer_variance`](@ref), [`growth_jacobian`](@ref) — the growth rates, the supersaturation sink
  at every particle, the closure estimate, the tracer variance, and the parcel model's Jacobian.
- [`state_modified!`](@ref) — call after changing the state outside the normal step, so the stored
  values are not read as if they still matched it.
"""
module Cache

using ..State: ParcelState, PhaseSamples, TracerSamples, StochasticModelState
import ..Observables: mean_s_w, mean_s_i, mean_cubed_radius

export StochasticModelCache, ParcelCache, growth_rates, fluctuation_drift, conditional_rates, tracer_variance,
       growth_jacobian, state_modified!

# The two generics shared with the generator, homed here in the lower module (the one-generic
# rule: the same name reads the deposited value off a cache and evaluates it on a state through a
# generator; `Generator` extends them). The cache never computes either.
"""
    growth_rates(cache)
    growth_rates(generator, state, t)

The growth rate ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s]. `growth_rates(cache)` returns the rates
stored at the end of the latest step; `growth_rates(generator, state, t)` computes them at the given
state and time `t` [s]. The same quantity either way.
"""
function growth_rates end

"""
    growth_jacobian(cache)
    growth_jacobian(generator, state, t)

The Jacobian of the parcel model's growth, together with its explicit time derivative.
`growth_jacobian(cache)` returns the value a [`ParcelCache`](@ref) stored at the end of the latest
step; `growth_jacobian(generator, state, t)` computes it at the given state and time `t` [s].
"""
function growth_jacobian end


# Epoch sentinels: a slot's epoch is the counter value it was deposited at; the sentinels mark the
# two states with no value — never deposited, and taken as a producer's mid-iteration scratch.
const NEVER_DEPOSITED = -2
const SCRATCH = -1


# Design note (moved out of the docstring; the rationale lives in `docs/ARCHITECTURE.md`): the
# contents are derived from the scheme's schedule, not declared. An observable is cached exactly
# when it is a function of the state at one instant, some component of the iteration computes it
# anyway, it is materialized whole, and it survives to the iteration's end in a register the
# iteration already owns. The cache never computes: it is dated storage, and a read either finds the
# deposited value or throws — nothing is ever recomputed on a read, so a throw reports a scheduling
# error whose only repair is to fix the schedule.
"""
    StochasticModelCache(state; closure = nothing)

The observables of a Langevin model, stored between steps: every entry is sized from `state` (an
[`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState)) and marked as never stored, so a read
before the first `deposit!` throws. The observables at the initial state are stored when the run is
built.

The arguments are:
- `state` — the [`StochasticModelState`](@ref GBGCloudPhysics.State.StochasticModelState) the arrays are sized from.
- `closure` — an empty value of the type the closure estimate will have, which fixes the type of the
  closure entry and is never read — the run builds one from the generator — or `nothing` for the
  stationary model, which has no closure.

Stored at the end of each step:

- the mean supersaturations ``\\langle s_\\text{w} \\rangle``, ``\\langle s_\\text{i} \\rangle``
  and the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle``,
  reconstructed at the new state and read by the next step's first stage and by any callback;
- the per-particle growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of the droplets and of the ice,
  which are also the scheme's first stage for the next step;
- for the nonstationary Langevin model only: the variance ``\\langle s_\\text{w}'^2 \\rangle`` of the
  supersaturation fluctuations over the tracers (which sets the noise amplitude), the closure
  estimate itself, and the per-particle supersaturation sink
  ``-A_{2,\\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle - A_{2,\\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle``
  at every droplet, ice particle and tracer. The stationary model has none of these three: they are
  `nothing`, and the variance is `NaN`.

Read through the accessors — `mean_s_w`, `mean_s_i`, `mean_cubed_radius`, [`growth_rates`](@ref),
[`fluctuation_drift`](@ref), [`conditional_rates`](@ref), [`tracer_variance`](@ref) — each of which
returns the stored value or throws an `ErrorException` naming the quantity and saying whether it is
stale (it belongs to an earlier iteration), is part-way through being overwritten by the scheme, or
was never stored. Nothing is recomputed on a read.

!!! note "The stored arrays are the scheme's own working arrays"
    The per-particle entries are the arrays the scheme computes its first stage into, and the
    closure estimate is rebuilt part-way through a step at the predictor state; the stored values
    are meaningful only between steps. Treat every returned array as read-only.

# Fields
`epoch` counts the iterations; it is advanced by every completed step and by
[`state_modified!`](@ref). Every other `*_epoch` field records the iteration at which its value was
stored, and a value is readable exactly while the two agree.
- `mean_s_w`, `mean_s_i`, `mean_r_w_cubed`, `mean_r_i_cubed`, `tracer_variance` — the stored numbers
  (`tracer_variance` is `NaN` for the stationary model); `numbers_epoch` is the iteration they were
  stored at.
- `growth_rate_w`, `growth_rate_i` — the per-particle growth rates; `growth_epoch` is their iteration.
- `closure` — the closure estimate (see
  [`estimate_closure`](@ref GBGCloudPhysics.Generator.estimate_closure)) or `nothing`;
  `closure_epoch` is its iteration.
- `fluctuation_drift` — the named tuple `(; droplets, ice, tracers)` of per-particle sink arrays,
  or `nothing`; `drift_epoch` is their iteration.
"""
mutable struct StochasticModelCache{T, W, I, C, D}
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

function StochasticModelCache(state::StochasticModelState; closure = nothing)
  T = eltype(state.droplets.r)
  growth_w, growth_i = similar(state.droplets.r), similar(state.ice.r)
  drift = state.tracers === nothing ? nothing :
    (droplets = similar(state.droplets.fluct_s_w), ice = similar(state.ice.fluct_s_w),
     tracers = similar(state.tracers.fluct_s_w))
  return StochasticModelCache(T(NaN), T(NaN), T(NaN), T(NaN), T(NaN), growth_w, growth_i, closure, drift,
                       NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, 1)
end


# The checked read shared by every accessor: serve only when the slot's epoch is the current one.
function _checked(cache, epoch::Int, what::String)
  epoch == cache.epoch && return nothing
  if epoch == SCRATCH
    error("the cached $what holds an intermediate value part-way through a step, not the observable; " *
          "read it only between steps")
  elseif epoch == NEVER_DEPOSITED
    error("the cached $what was never computed: this run does not produce it before this point")
  else
    error("the cached $what is out of date: the state has advanced past the stored value, and a cache " *
          "never recomputes anything; read it after the step has stored its observables with `deposit!`")
  end
end

# The cached reads of the numbers — one generic each with the reduction in `Observables`.
"""
    mean_s_w(cache)

The mean supersaturation over water ``\\langle s_\\text{w} \\rangle`` (dimensionless) of a Langevin
run — the mean field each particle's fluctuation is measured from — as stored in the
[`StochasticModelCache`](@ref) `cache` at the end of the latest step, where it was reconstructed from the
mean cubed radii of the two condensed phases. Throws an `ErrorException` if the value is out of date
(the state has advanced past it) or was never stored; nothing is recomputed on a read.
"""
mean_s_w(cache::StochasticModelCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_w)

"""
    mean_s_i(cache)

The mean supersaturation over ice
``\\langle s_\\text{i} \\rangle = A_4 (\\langle s_\\text{w} \\rangle + 1) - 1`` (dimensionless) of a
Langevin run, as stored in the [`StochasticModelCache`](@ref) `cache` at the end of the latest step. Throws
an `ErrorException` if the value is out of date (the state has advanced past it) or was never
stored; nothing is recomputed on a read.
"""
mean_s_i(cache::StochasticModelCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_i)

"""
    mean_cubed_radius(cache, phase)

The mean cubed radius ``\\langle r^3 \\rangle`` [m³] of one condensed phase of a Langevin run,
averaged over its population and stored in the [`StochasticModelCache`](@ref) `cache` at the end of the
latest step; it is what the mean supersaturations are reconstructed from. `phase` is
`:droplets` or `:ice` — any other symbol throws an `ArgumentError`. Throws an `ErrorException` if
the value is out of date (the state has advanced past it) or was never stored; nothing is recomputed
on a read.
"""
function mean_cubed_radius(cache::StochasticModelCache, phase::Symbol)
  _checked(cache, cache.numbers_epoch, "mean cubed radius")
  phase === :droplets && return cache.mean_r_w_cubed
  phase === :ice && return cache.mean_r_i_cubed
  throw(ArgumentError("`phase` must be `:droplets` or `:ice`, got `$phase`"))
end

"""
    tracer_variance(cache)

The variance ``\\langle s_\\text{w}'^2 \\rangle`` of the supersaturation fluctuations over the tracers
that carry no particle, as stored in the [`StochasticModelCache`](@ref) `cache` at the end of the latest
step; it sets the noise amplitude of the next step. Throws an `ArgumentError` for the stationary
model, which carries no tracers, and an `ErrorException` if the value is stale or was never stored.
"""
function tracer_variance(cache::StochasticModelCache)
  cache.fluctuation_drift === nothing &&
    throw(ArgumentError("this run has no tracer particles, so no tracer variance is computed"))
  _checked(cache, cache.numbers_epoch, "tracer variance")
  return cache.tracer_variance
end

"""
    growth_rates(cache)

The growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of the droplets and of the ice, as stored in
`cache` at the end of the latest step, returned as the named tuple `(; droplets, ice)`. From an
[`StochasticModelCache`](@ref) the two entries are arrays, the rate of every droplet and of every ice
particle; from a [`ParcelCache`](@ref) they are the two numbers ``\\mathrm{d}r_\\text{w}^2/\\mathrm{d}t``
and ``\\mathrm{d}r_\\text{i}^2/\\mathrm{d}t`` [m²/s] of the parcel-mean radii. Throws if the value is
out of date, is part-way through being overwritten by the scheme, or was never stored. The arrays of
an [`StochasticModelCache`](@ref) are read-only: the next step computes into those same arrays.
"""
function growth_rates(cache::StochasticModelCache)
  _checked(cache, cache.growth_epoch, "growth rates")
  return (droplets = cache.growth_rate_w, ice = cache.growth_rate_i)
end

"""
    fluctuation_drift(cache)

The per-particle sink of the supersaturation fluctuations,
``-A_{2,\\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle - A_{2,\\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle``
evaluated at every droplet, ice particle and tracer, as stored in the [`StochasticModelCache`](@ref)
`cache` at the end of the latest step and returned as the named tuple `(; droplets, ice, tracers)`
of arrays. Throws an `ArgumentError` for the stationary model, whose fluctuations have no such sink,
and an `ErrorException` if the value is out of date, is part-way through being overwritten by the
scheme, or was never stored.
"""
function fluctuation_drift(cache::StochasticModelCache)
  cache.fluctuation_drift === nothing &&
    throw(ArgumentError("the fluctuations of this run have no conditional-rate sink, so no per-particle drift is computed"))
  _checked(cache, cache.drift_epoch, "fluctuation drift")
  return cache.fluctuation_drift
end

"""
    conditional_rates(cache)

The closure estimate — the conditional condensation rates given the supersaturation fluctuation,
either as a kernel-density estimate or as the linear Gaussian slopes — built by
[`estimate_closure`](@ref GBGCloudPhysics.Generator.estimate_closure) from the state at the end of
the latest step and stored in the [`StochasticModelCache`](@ref) `cache`. Part-way through a step the
estimate is rebuilt at the scheme's predictor state, and reads throw until the step closes. Throws
an `ArgumentError` for the stationary model, which has no closure.
"""
function conditional_rates(cache::StochasticModelCache)
  cache.closure === nothing &&
    throw(ArgumentError("the fluctuations of this run have no closure, so no conditional rates are computed"))
  _checked(cache, cache.closure_epoch, "closure estimate")
  return cache.closure
end


# ————————————————————————————————————————————————————————————————————————————————————————————
# The producers' side.

# A producer takes a slot's registers to write into (its epoch goes to SCRATCH: reads throw until
# the matching stamper dates it), then stamps it at the current epoch. The cache does none of the
# computing; `deposit!` in `Generator` is the one orchestration of these, at an iteration's close,
# and the scheme takes the closure and drift slots as its mid-iteration scratch.
take_growth!(cache::StochasticModelCache)  = (cache.growth_epoch = SCRATCH; (droplets = cache.growth_rate_w, ice = cache.growth_rate_i))
take_closure!(cache::StochasticModelCache) = (cache.closure_epoch = SCRATCH; cache.closure)
take_drift!(cache::StochasticModelCache)   = (cache.drift_epoch = SCRATCH; cache.fluctuation_drift)

deposit_growth!(cache::StochasticModelCache) = (cache.growth_epoch = cache.epoch; cache)
deposit_closure!(cache::StochasticModelCache, closure) = (cache.closure = closure; cache.closure_epoch = cache.epoch; cache)
deposit_drift!(cache::StochasticModelCache) = (cache.drift_epoch = cache.epoch; cache)
function deposit_numbers!(cache::StochasticModelCache{T}, mean_s_w, mean_s_i, mean_r_w_cubed, mean_r_i_cubed, tracer_variance) where {T}
  cache.mean_s_w, cache.mean_s_i = T(mean_s_w), T(mean_s_i)
  cache.mean_r_w_cubed, cache.mean_r_i_cubed = T(mean_r_w_cubed), T(mean_r_i_cubed)
  cache.tracer_variance = T(tracer_variance)
  cache.numbers_epoch = cache.epoch
  return cache
end

# The run's own advance: the step completed, so every slot is stale until the closing deposit.
advance_epoch!(cache::StochasticModelCache) = (cache.epoch += 1; cache)


# The deposit-completeness check: every slot the configuration carries must sit at the current
# epoch when an iteration closes — a throw here names a scheduling bug at its source.
function check_deposits(cache::StochasticModelCache)
  cache.numbers_epoch == cache.epoch ||
    error("the step finished without storing the mean supersaturations")
  cache.growth_epoch == cache.epoch ||
    error("the step finished without storing the growth rates")
  cache.closure === nothing || cache.closure_epoch == cache.epoch ||
    error("the step finished without storing the closure estimate")
  cache.fluctuation_drift === nothing || cache.drift_epoch == cache.epoch ||
    error("the step finished without storing the fluctuation drift")
  return cache
end

#####################################################
#                  The parcel cache                  #
#####################################################

"""
    ParcelCache(state)

The observables of the parcel model, stored between steps: allocated for the `state` (a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) with every entry marked as never stored,
and filled with the observables at the initial state when the run is built.

Stored at the end of each step: the mean supersaturations ``\\langle s_\\text{w} \\rangle``,
``\\langle s_\\text{i} \\rangle``; the parcel-mean growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s]
of the two phases — the right-hand side at the stored instant, reused as the first stage of the next
step and as the derivative the solution interpolates with; and the Jacobian together with the
explicit time derivative, which the linearly implicit scheme forms at its first stage. Read through
`mean_s_w`, `mean_s_i`, [`growth_rates`](@ref) and [`growth_jacobian`](@ref); each returns the
stored value or throws if it is out of date or was never stored, and nothing is recomputed on a read.

# Fields
- `mean_s_w`, `mean_s_i` — the stored mean supersaturations; `numbers_epoch` is their iteration.
- `growth_rate_w`, `growth_rate_i` — the stored parcel-mean growth rates; `growth_epoch` is their iteration.
- `jacobian` — the named tuple `growth_jacobian` returns (zeros until the first values are stored); `jacobian_epoch` is its iteration.
- `epoch` — the current iteration, advanced by every completed step and by [`state_modified!`](@ref).
  Every `*_epoch` field above records the iteration at which its value was stored, and a value is
  readable exactly while the two agree.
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

function ParcelCache(state::ParcelState{T}) where {T}
  z = zero(T)
  jacobian = (ww = z, wi = z, iw = z, ii = z, dt_w = z, dt_i = z)
  return ParcelCache(T(NaN), T(NaN), z, z, jacobian, NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, 1)
end

"""
    mean_s_w(cache)

The parcel-mean supersaturation over water ``\\langle s_\\text{w} \\rangle`` (dimensionless), as
stored in the [`ParcelCache`](@ref) `cache` at the end of the latest step, where it was reconstructed
from the mean radii of the droplets and the ice. Throws an `ErrorException` if the value is out of
date (the state has advanced past it) or was never stored; nothing is recomputed on a read.
"""
mean_s_w(cache::ParcelCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_w)

"""
    mean_s_i(cache)

The parcel-mean supersaturation over ice
``\\langle s_\\text{i} \\rangle = A_4 (\\langle s_\\text{w} \\rangle + 1) - 1`` (dimensionless), as
stored in the [`ParcelCache`](@ref) `cache` at the end of the latest step. Throws an
`ErrorException` if the value is out of date (the state has advanced past it) or was never stored;
nothing is recomputed on a read.
"""
mean_s_i(cache::ParcelCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_i)

# `growth_rates(cache)` — the parcel form of the checked read documented with the ensemble form.
function growth_rates(cache::ParcelCache)
  _checked(cache, cache.growth_epoch, "growth rates")
  return (droplets = cache.growth_rate_w, ice = cache.growth_rate_i)
end

"""
    growth_jacobian(cache)

The Jacobian of the parcel model's growth together with its explicit time derivative, as the named
tuple `(; ww, wi, iw, ii, dt_w, dt_i)`, stored in the [`ParcelCache`](@ref) `cache` at the end of
the latest step for the next step's first stage. Throws if the value is stale or was never stored.
"""
function growth_jacobian(cache::ParcelCache)
  _checked(cache, cache.jacobian_epoch, "growth Jacobian")
  return cache.jacobian
end

advance_epoch!(cache::ParcelCache) = (cache.epoch += 1; cache)

# The parcel cache's stampers: value slots, each dated as it is written.
function deposit_numbers!(cache::ParcelCache{T}, mean_s_w, mean_s_i) where {T}
  cache.mean_s_w, cache.mean_s_i = T(mean_s_w), T(mean_s_i)
  cache.numbers_epoch = cache.epoch
  return cache
end
function deposit_growth!(cache::ParcelCache{T}, rates) where {T}
  cache.growth_rate_w, cache.growth_rate_i = T(rates.droplets), T(rates.ice)
  cache.growth_epoch = cache.epoch
  return cache
end
deposit_jacobian!(cache::ParcelCache, jacobian) = (cache.jacobian = jacobian; cache.jacobian_epoch = cache.epoch; cache)

function check_deposits(cache::ParcelCache)
  cache.numbers_epoch == cache.epoch ||
    error("the step finished without storing the mean supersaturations")
  cache.growth_epoch == cache.epoch ||
    error("the step finished without storing the growth rates")
  cache.jacobian_epoch == cache.epoch ||
    error("the step finished without storing the growth Jacobian")
  return cache
end

state_modified!(cache::ParcelCache) = advance_epoch!(cache)


"""
    state_modified!(cache)

Announce that the state was changed outside the normal step — a re-seeded ensemble, or any direct
write to the state's arrays. Every value in `cache` (an [`StochasticModelCache`](@ref) or a
[`ParcelCache`](@ref)) then counts as belonging to an earlier iteration, so reads throw until the
next `deposit!` stores the observables at the new state; nothing can be read as if it still matched
the state. A completed step of the run does this by itself. Returns `cache`.
"""
state_modified!(cache::StochasticModelCache) = advance_epoch!(cache)

end # module Cache
