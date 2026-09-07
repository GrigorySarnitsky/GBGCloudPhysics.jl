"""
The observables cache — where an iteration leaves the observables it produces, for the run's own
components and for any **observation** (a callback between iterations) to read. It is the data-flow
contract of a run rather than a speed-up: the state holds only what is integrated; every value one
component computes for another is deposited into a dated **slot** at the iteration's end, from the
state just produced; a slot *is* the register its producer computed it in; nothing is ever
recomputed on a read — a read either finds the deposited value or throws; and the contents are
derived from the scheme's schedule, so they follow the solver options.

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

The cache never computes: it is dated storage below the generator. A constructor allocates every
slot at "never deposited"; the producers fill the slots through this module's stampers, and the
verb that closes an iteration — `deposit!`, which evaluates the generator at the new state — lives
with the producer, in `Generator`, as IT homes it with the scheme. The run seeds a fresh cache with
that deposit at construction.
"""
module Cache

using ..State: ParcelState, PhaseSamples, TracerSamples, EnsembleState
import ..Observables: mean_s_w, mean_s_i, mean_cubed_radius

export EnsembleCache, ParcelCache, growth_rates, fluctuation_drift, conditional_rates, tracer_variance,
       growth_jacobian, state_modified!

# The two generics shared with the generator, homed here in the lower module (the one-generic
# rule: the same name reads the deposited value off a cache and evaluates it on a state through a
# generator; `Generator` extends them). The cache never computes either.
"""
    growth_rates(cache)
    growth_rates(generator, state, t)

The growth ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s]: read off a cache at the current epoch (the checked
read below), or evaluated on a state by a generator (see `GBGCloudPhysics.Generator`). One generic,
two homes, the same quantity.
"""
function growth_rates end

"""
    growth_jacobian(cache)
    growth_jacobian(generator, state, t)

The parcel growth's Jacobian and explicit time derivative: read off a [`ParcelCache`](@ref) at the
current epoch, or evaluated on a state by a `ParcelGenerator` (see `GBGCloudPhysics.Generator`).
"""
function growth_jacobian end


# Epoch sentinels: a slot's epoch is the counter value it was deposited at; the sentinels mark the
# two states with no value — never deposited, and taken as a producer's mid-iteration scratch.
const NEVER_DEPOSITED = -2
const SCRATCH = -1


"""
    EnsembleCache(state; closure = nothing)

The observables cache of a Langevin rung, allocated for the `state` (an
[`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState)): every slot sized from the state and
marked never deposited. `closure` is the **prototype** of the closure slot — a value of the type the
generator's closure estimate has (`closure_slot(generator, state)` in `Generator` builds an empty
one), or `nothing` on the stationary rung — it fixes the slot's type and is never read. The run
seeds the cache with `deposit!(cache, state, generator, t)` (in `Generator`) right after
construction; a read before that throws "never deposited".

The arguments are:
- `state` — the [`EnsembleState`](@ref GBGCloudPhysics.State.EnsembleState) the slots are sized from.
- `closure` — the prototype that types the closure slot, or `nothing`.

The contents are derived from the schedule, not declared. An observable is cached exactly when it is
a function of the state at one instant, some component of the iteration computes it anyway, it is
materialized whole, and it survives to the iteration's end in a register the iteration already owns:

- the parcel-mean supersaturations ``\\langle s_\\text{w} \\rangle``, ``\\langle s_\\text{i} \\rangle``
  and the mean cubed radii ``\\langle r_\\text{w}^3 \\rangle``, ``\\langle r_\\text{i}^3 \\rangle`` —
  the closing reconstruction, read by the next step's first stage and by observations;
- the per-particle growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` of the droplets and the ice —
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

function EnsembleCache(state::EnsembleState; closure = nothing)
  T = eltype(state.droplets.r)
  growth_w, growth_i = similar(state.droplets.r), similar(state.ice.r)
  drift = state.tracers === nothing ? nothing :
    (droplets = similar(state.droplets.fluct_s_w), ice = similar(state.ice.fluct_s_w),
     tracers = similar(state.tracers.fluct_s_w))
  return EnsembleCache(T(NaN), T(NaN), T(NaN), T(NaN), T(NaN), growth_w, growth_i, closure, drift,
                       NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, 1)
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

The per-particle growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of the droplets and the ice at the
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

# A producer takes a slot's registers to write into (its epoch goes to SCRATCH: reads throw until
# the matching stamper dates it), then stamps it at the current epoch. The cache does none of the
# computing; `deposit!` in `Generator` is the one orchestration of these, at an iteration's close,
# and the scheme takes the closure and drift slots as its mid-iteration scratch.
take_growth!(cache::EnsembleCache)  = (cache.growth_epoch = SCRATCH; (droplets = cache.growth_rate_w, ice = cache.growth_rate_i))
take_closure!(cache::EnsembleCache) = (cache.closure_epoch = SCRATCH; cache.closure)
take_drift!(cache::EnsembleCache)   = (cache.drift_epoch = SCRATCH; cache.fluctuation_drift)

deposit_growth!(cache::EnsembleCache) = (cache.growth_epoch = cache.epoch; cache)
deposit_closure!(cache::EnsembleCache, closure) = (cache.closure = closure; cache.closure_epoch = cache.epoch; cache)
deposit_drift!(cache::EnsembleCache) = (cache.drift_epoch = cache.epoch; cache)
function deposit_numbers!(cache::EnsembleCache{T}, mean_s_w, mean_s_i, mean_r_w_cubed, mean_r_i_cubed, tracer_variance) where {T}
  cache.mean_s_w, cache.mean_s_i = T(mean_s_w), T(mean_s_i)
  cache.mean_r_w_cubed, cache.mean_r_i_cubed = T(mean_r_w_cubed), T(mean_r_i_cubed)
  cache.tracer_variance = T(tracer_variance)
  cache.numbers_epoch = cache.epoch
  return cache
end

# The run's own advance: the step completed, so every slot is stale until the closing deposit.
advance_epoch!(cache::EnsembleCache) = (cache.epoch += 1; cache)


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
    ParcelCache(state)

The observables cache of the parcel rung, allocated for the `state` (a
[`ParcelState`](@ref GBGCloudPhysics.State.ParcelState)) with every slot never deposited; the run
seeds it with `deposit!(cache, state, generator, t)` (in `Generator`) at construction. Its slots, on [`EnsembleCache`](@ref)'s terms (deposited at the
iteration's close, read or thrown, never recomputed): the parcel-mean supersaturations
``\\langle s_\\text{w} \\rangle``, ``\\langle s_\\text{i} \\rangle``; the growth rates
``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of the two phases (the right-hand side at the stored instant — the
first stage of the next step and the derivative the solution interpolates with); and the Jacobian
with the explicit time derivative, which a linearly-implicit scheme forms at its first stage
(`growth_jacobian`). Read through `mean_s_w`, `mean_s_i`, [`growth_rates`](@ref) and
[`growth_jacobian`](@ref).

# Fields
- `mean_s_w`, `mean_s_i` — the deposited means, dated by `numbers_epoch`.
- `growth_rate_w`, `growth_rate_i` — the deposited rates, dated by `growth_epoch`.
- `jacobian` — the named tuple `growth_jacobian` returns (zeros until the seeding deposit), dated by `jacobian_epoch`.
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

function ParcelCache(state::ParcelState{T}) where {T}
  z = zero(T)
  jacobian = (ww = z, wi = z, iw = z, ii = z, dt_w = z, dt_i = z)
  return ParcelCache(T(NaN), T(NaN), z, z, jacobian, NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, 1)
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
[`growth_jacobian`](@ref GBGCloudPhysics.Cache.growth_jacobian) — the checked read of the
[`ParcelCache`](@ref) `cache`'s Jacobian slot, deposited at the iteration's close for the next step's
first stage.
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
observable is stale and reads throw until the next `deposit!` (in `Generator`) — the interval belongs to
whoever made the change. The run's own `step!` advances the epoch itself. Returns `cache`.
"""
state_modified!(cache::EnsembleCache) = advance_epoch!(cache)

end # module Cache
