"""
    Cache

The quantities a step computes on the way, kept until the next step, for any callback that runs
between steps.

The state of a simulation holds only what is integrated; everything else a step produces is stored
here at the end of that step. A [`ParcelCache`](@ref) holds the mean supersaturations over water and
over ice, the parcel-mean growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of the two phases, and
the Jacobian of the growth. An [`LangevinCache`](@ref) holds the mean supersaturations, the mean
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
- [`LangevinCache`](@ref) — the Langevin models' stored observables, at every particle as well as in
  the mean.
- [`mean_s_w`](@ref GBGCloudPhysics.Observables.mean_s_w), [`mean_s_i`](@ref GBGCloudPhysics.Observables.mean_s_i),
  [`mean_cubed_radius`](@ref GBGCloudPhysics.Observables.mean_cubed_radius) — the mean
  supersaturations of either cache, and the mean cubed radii an [`LangevinCache`](@ref) stores.
- [`growth_rates`](@ref), [`fluctuation_drift`](@ref), [`conditional_rates`](@ref),
  [`tracer_variance`](@ref), [`growth_jacobian`](@ref) — the growth rates, the supersaturation sink
  at every particle, the closure estimate, the tracer variance, and the parcel model's Jacobian.

A direct numerical simulation stores the fields in physical representation and the velocity along
the particle paths in an [`ObservablesCache`](@ref). There the version of the state is counted twice:
the fields counter rises with each step, and the particles counter with each advance of the
particles; a stored value is readable exactly while its epoch equals the counter its observable
depends on.
- [`ObservablesCache`](@ref) — the cache itself, holding the values, their epochs, and the two counters.
- [`velocity_physical`](@ref), [`vorticity_physical`](@ref),
  [`water_supersaturation_fluctuation_physical`](@ref) — the checked reads of the stored fields (the
  velocity, the vorticity and the supersaturation fluctuation in physical representation).
- [`max_speed`](@ref GBGCloudPhysics.Observables.max_speed) — the stored largest flow speed, the
  number the time-step choice reads; the same function measures it on the field.
- [`velocity_at_droplets_trail`](@ref), [`velocity_at_ice_trail`](@ref),
  [`velocity_at_tracers_trail`](@ref) — the checked reads of the velocity sampled along the
  trajectories of each set of particles, its last few samples with their times.
- [`water_supersaturation_at_droplets_trail`](@ref), [`water_supersaturation_at_ice_trail`](@ref)
  — the checked reads of the supersaturation over water sampled along the trajectories of the
  droplets and of the ice particles, the same few samples.

The stored fields are written by [`deposit!`](@ref GBGCloudPhysics.Generator.deposit!) at the end of
every step, from the time-stepping scheme's working arrays; the trail of the velocity at the
particles receives its new sample from the particle method of `deposit!`, after the particles move.
"""
module Cache

using GBGPeriodicFields: field_scalar_type

using ..SimulationDomain: FixedDomain, new_vector_field_physical, new_scalar_field_physical
using ..State: ParcelState, PhaseSample, LangevinState,
               PhaseParticles, ParticleTrail, new_vector_point_values, new_scalar_point_values, trail_capacity,
               _new_trail, _next_slot!, _check_time, _push!, _capacity
import ..Observables: mean_s_w, mean_s_i, mean_cubed_radius,
                      max_speed           # one generic: the field reduction there, the cached read here

export LangevinCache, ParcelCache, growth_rates, fluctuation_drift, conditional_rates, tracer_variance,
       growth_jacobian,
       ObservablesCache, velocity_physical, vorticity_physical, water_supersaturation_fluctuation_physical,
       velocity_at_droplets_trail, velocity_at_ice_trail, velocity_at_tracers_trail,
       water_supersaturation_at_droplets_trail, water_supersaturation_at_ice_trail

# The two generics shared with the generator, homed here in the lower module (the one-generic
# rule: the same name reads the deposited value off a cache and evaluates it on a state through a
# generator; `Generator` extends them). The cache never computes either.
"""
    growth_rates(cache)
    growth_rates(generator, state)

The growth rate ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s]. `growth_rates(cache)` returns the rates
stored at the end of the latest step; `growth_rates(generator, state)` computes them at the given
parcel state. The same quantity either way.
"""
function growth_rates end

"""
    growth_jacobian(cache)
    growth_jacobian(generator, state)

The Jacobian of the parcel model's growth with respect to the squared radii and the height.
`growth_jacobian(cache)` returns the value a [`ParcelCache`](@ref) stored at the end of the latest
step; `growth_jacobian(generator, state)` computes it at the given parcel state.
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
    LangevinCache(state; closure = nothing)

The observables of a Langevin model, stored between steps: every entry is sized from `state` (an
[`LangevinState`](@ref GBGCloudPhysics.State.LangevinState)) and marked as never stored, so a read
before the first `deposit!` throws. The observables at the initial state are stored when the run is
built.

The arguments are:
- `state` — the [`LangevinState`](@ref GBGCloudPhysics.State.LangevinState) the arrays are sized from.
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
`epoch` counts the iterations; it is advanced by every completed step. Every other `*_epoch` field records the iteration at which its value was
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
mutable struct LangevinCache{T, W, I, C, D}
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

# A phase's arrays, `nothing` for an absent phase.
_similar_radii(::Nothing) = nothing
_similar_radii(phase::PhaseSample) = similar(phase.r)
_similar_fluctuations(::Nothing) = nothing
_similar_fluctuations(phase::PhaseSample) = similar(phase.fluct_s_w)

function LangevinCache(state::LangevinState; closure = nothing)
  T = typeof(state.mean_s_w)
  growth_w, growth_i = _similar_radii(state.droplets), _similar_radii(state.ice)
  drift = state.tracers === nothing ? nothing :
    (droplets = _similar_fluctuations(state.droplets), ice = _similar_fluctuations(state.ice),
     tracers = similar(state.tracers.fluct_s_w))
  return LangevinCache(T(NaN), T(NaN), T(NaN), T(NaN), T(NaN), growth_w, growth_i, closure, drift,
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
[`LangevinCache`](@ref) `cache` at the end of the latest step, where it was read off the
state, whose mean every step completes in closed form from the mean cubed radii of the two
condensed phases and the height. Throws an `ErrorException` if the value is out of date
(the state has advanced past it) or was never stored; nothing is recomputed on a read.
"""
mean_s_w(cache::LangevinCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_w)

"""
    mean_s_i(cache)

The mean supersaturation over ice
``\\langle s_\\text{i} \\rangle = A_4 (\\langle s_\\text{w} \\rangle + 1) - 1`` (dimensionless) of a
Langevin run, as stored in the [`LangevinCache`](@ref) `cache` at the end of the latest step. Throws
an `ErrorException` if the value is out of date (the state has advanced past it) or was never
stored; nothing is recomputed on a read.
"""
mean_s_i(cache::LangevinCache) = (_checked(cache, cache.numbers_epoch, "mean supersaturation"); cache.mean_s_i)

"""
    mean_cubed_radius(cache, phase)

The mean cubed radius ``\\langle r^3 \\rangle`` [m³] of one condensed phase of a Langevin run,
averaged over its population and stored in the [`LangevinCache`](@ref) `cache` at the end of the
latest step; it is what the mean supersaturations are reconstructed from. `phase` is
`:droplets` or `:ice` — any other symbol, or a phase the run does not have, throws an
`ArgumentError`. Throws an `ErrorException` if the value is out of date (the state has advanced
past it) or was never stored; nothing is recomputed on a read.
"""
function mean_cubed_radius(cache::LangevinCache, phase::Symbol)
  phase in (:droplets, :ice) || throw(ArgumentError("`phase` must be `:droplets` or `:ice`, got `$phase`"))
  (phase === :droplets ? cache.growth_rate_w : cache.growth_rate_i) === nothing &&
    throw(ArgumentError("this run has no $phase, so no mean cubed radius of them is computed"))
  _checked(cache, cache.numbers_epoch, "mean cubed radius")
  return phase === :droplets ? cache.mean_r_w_cubed : cache.mean_r_i_cubed
end

"""
    tracer_variance(cache)

The variance ``\\langle s_\\text{w}'^2 \\rangle`` of the supersaturation fluctuations over the tracers
that carry no particle, as stored in the [`LangevinCache`](@ref) `cache` at the end of the latest
step; it sets the noise amplitude of the next step. Throws an `ArgumentError` for the stationary
model, which carries no tracers, and an `ErrorException` if the value is stale or was never stored.
"""
function tracer_variance(cache::LangevinCache)
  cache.fluctuation_drift === nothing &&
    throw(ArgumentError("this run has no tracer particles, so no tracer variance is computed"))
  _checked(cache, cache.numbers_epoch, "tracer variance")
  return cache.tracer_variance
end

"""
    growth_rates(cache)

The growth rates ``\\mathrm{d}r^2/\\mathrm{d}t`` [m²/s] of the droplets and of the ice, as stored in
`cache` at the end of the latest step, returned as the named tuple `(; droplets, ice)`. From an
[`LangevinCache`](@ref) the two entries are arrays, the rate of every droplet and of every ice
particle, or `nothing` for a phase the run does not have; from a [`ParcelCache`](@ref) they are the two numbers ``\\mathrm{d}r_\\text{w}^2/\\mathrm{d}t``
and ``\\mathrm{d}r_\\text{i}^2/\\mathrm{d}t`` [m²/s] of the parcel-mean radii. Throws if the value is
out of date, is part-way through being overwritten by the scheme, or was never stored. The arrays of
an [`LangevinCache`](@ref) are read-only: the next step computes into those same arrays.
"""
function growth_rates(cache::LangevinCache)
  _checked(cache, cache.growth_epoch, "growth rates")
  return (droplets = cache.growth_rate_w, ice = cache.growth_rate_i)
end

"""
    fluctuation_drift(cache)

The per-particle sink of the supersaturation fluctuations,
``-A_{2,\\text{w}} \\langle C_\\text{w}' \\mid s_\\text{w}' \\rangle - A_{2,\\text{i}} \\langle C_\\text{i}' \\mid s_\\text{w}' \\rangle``
evaluated at every droplet, ice particle and tracer, as stored in the [`LangevinCache`](@ref)
`cache` at the end of the latest step and returned as the named tuple `(; droplets, ice, tracers)`
of arrays. Throws an `ArgumentError` for the stationary model, whose fluctuations have no such sink,
and an `ErrorException` if the value is out of date, is part-way through being overwritten by the
scheme, or was never stored.
"""
function fluctuation_drift(cache::LangevinCache)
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
the latest step and stored in the [`LangevinCache`](@ref) `cache`. Part-way through a step the
estimate is rebuilt at the scheme's predictor state, and reads throw until the step closes. Throws
an `ArgumentError` for the stationary model, which has no closure.
"""
function conditional_rates(cache::LangevinCache)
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
take_growth!(cache::LangevinCache)  = (cache.growth_epoch = SCRATCH; (droplets = cache.growth_rate_w, ice = cache.growth_rate_i))
take_closure!(cache::LangevinCache) = (cache.closure_epoch = SCRATCH; cache.closure)
take_drift!(cache::LangevinCache)   = (cache.drift_epoch = SCRATCH; cache.fluctuation_drift)

deposit_growth!(cache::LangevinCache) = (cache.growth_epoch = cache.epoch; cache)
deposit_closure!(cache::LangevinCache, closure) = (cache.closure = closure; cache.closure_epoch = cache.epoch; cache)
deposit_drift!(cache::LangevinCache) = (cache.drift_epoch = cache.epoch; cache)
function deposit_numbers!(cache::LangevinCache{T}, mean_s_w, mean_s_i, mean_r_w_cubed, mean_r_i_cubed, tracer_variance) where {T}
  cache.mean_s_w, cache.mean_s_i = T(mean_s_w), T(mean_s_i)
  cache.mean_r_w_cubed, cache.mean_r_i_cubed = T(mean_r_w_cubed), T(mean_r_i_cubed)
  cache.tracer_variance = T(tracer_variance)
  cache.numbers_epoch = cache.epoch
  return cache
end

# The run's own advance: the step completed, so every slot is stale until the closing deposit.
advance_epoch!(cache::LangevinCache) = (cache.epoch += 1; cache)


# The deposit-completeness check: every slot the configuration carries must sit at the current
# epoch when an iteration closes — a throw here names a scheduling bug at its source.
function check_deposits(cache::LangevinCache)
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
step and as the derivative the solution interpolates with; and the Jacobian with respect to the
squared radii and the height, which the linearly implicit scheme forms at its first stage. Read through
`mean_s_w`, `mean_s_i`, [`growth_rates`](@ref) and [`growth_jacobian`](@ref); each returns the
stored value or throws if it is out of date or was never stored, and nothing is recomputed on a read.

# Fields
- `mean_s_w`, `mean_s_i` — the stored mean supersaturations; `numbers_epoch` is their iteration.
- `growth_rate_w`, `growth_rate_i` — the stored parcel-mean growth rates; `growth_epoch` is their iteration.
- `jacobian` — the named tuple `growth_jacobian` returns (zeros until the first values are stored); `jacobian_epoch` is its iteration.
- `epoch` — the current iteration, advanced by every completed step.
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
  jacobian = (ww = z, wi = z, iw = z, ii = z, h_w = z, h_i = z)
  return ParcelCache(T(NaN), T(NaN), z, z, jacobian, NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED, 1)
end

"""
    mean_s_w(cache)

The parcel-mean supersaturation over water ``\\langle s_\\text{w} \\rangle`` (dimensionless), as
stored in the [`ParcelCache`](@ref) `cache` at the end of the latest step, where it was read off the
state, whose mean supersaturation every step completes in closed form from the mean radii of the
droplets and the ice and the height. Throws an `ErrorException` if the value is out of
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

The Jacobian of the parcel model's growth with respect to the squared radii and the height, as the
named tuple `(; ww, wi, iw, ii, h_w, h_i)`, stored in the [`ParcelCache`](@ref) `cache` at the end of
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

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Cache — the observables cache: the storage where a component of the iteration puts a value another
# component (or the caller, between iterations) will read. The design is the no-recompute rule
# (docs/src/observables_cache.md): the schedule is fixed at construction and identical on every
# iteration; every slot is deposited at the end of the iteration from the state it has just
# produced; a read either finds a current value or throws — there is no path, internal or on
# request, by which reading causes a computation. A slot IS the register its producer computes in:
# mid-iteration the step takes the array as stage scratch (marking its epoch as scratch), and the
# closing deposit re-fills it, so caching adds nothing to what an iteration computes, moves, or stores.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# The epoch sentinels `NEVER_DEPOSITED` and `SCRATCH` are the ones defined above, shared by every cache.


"""
    ObservablesCache(domain; fluct_s_w = false,
                     droplets = nothing, ice = nothing, tracers = nothing,
                     particle_integration_scheme = nothing)

The observables cache of a run is the storage where each iteration deposits, at its end, the
observables its own schedule produces: the velocity ``\\boldsymbol{u}`` and vorticity
``\\boldsymbol{\\omega}`` in physical representation, the supersaturation fluctuation
``s_\\text{w}'`` in physical representation when the run carries the supersaturation, the fastest flow speed on the grid (the
[`max_speed`](@ref GBGCloudPhysics.Observables.max_speed) number the next timestep choice
reads), and — for each set of particles the run advects — the flow velocity at the particle
positions ``\\boldsymbol{X}``, ``\\boldsymbol{u}(t, \\boldsymbol{X}(t))``, at the current time and at
the few earlier times the particle integration scheme works from; and, when the run carries the
supersaturation, the supersaturation over water ``s_\\text{w}(t, \\boldsymbol{X}(t))`` at the
droplets and at the ice particles, at the same times.

The contents are automatic, derived from the configuration: the cache holds
exactly what the iteration computes, materializes, and leaves alive at its end, and nothing more.
The cache allocates and owns every cached value, the velocity at the particles included — that sample is an
observable of the flow, not particle state (a tracer has no velocity of its own), so its storage
lives here and the particle advance writes into it exactly as the step writes into the field cached values.

Build it on a [`FixedDomain`](@ref) `domain`. [`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) builds, wires,
and seeds one for you.

# Arguments
- `domain` — the `FixedDomain` the run lives on; it sizes every field cached value.
- `fluct_s_w = false` — pass `true` when the run carries the supersaturation, which adds the cached
  supersaturation fluctuation and the trails of the supersaturation at the droplets and the ice.
- `droplets`, `ice`, `tracers` — the [`PhaseParticles`](@ref GBGCloudPhysics.State.PhaseParticles)
  the run advects, each sizing the trail of the velocity at its particles, or `nothing` for a set
  the run does not carry.
- `particle_integration_scheme = nothing` — the scheme that advances the particles, which fixes how
  many samples each trail keeps. Give it exactly when at least one set is given.

Read through the accessors — [`velocity_physical`](@ref), [`vorticity_physical`](@ref),
[`water_supersaturation_fluctuation_physical`](@ref), [`velocity_at_droplets_trail`](@ref) and its two siblings, and `max_speed` — each of which
returns the deposited value or throws.
Nothing in the cache is ever recomputed: a read that finds a cached value stale, *taken* (in use as the
step's own working storage mid-iteration), or never deposited throws an `ErrorException` naming the cached value
and its state — a scheduling error whose only repair is to fix the schedule that failed to
deposit.

!!! note "A cached array is the next iteration's working storage"
    A cached value is also the array its producer computes in: between deposits the step writes its own
    stage values there, so a cached field is meaningful only between iterations. Treat every
    returned array as read-only — it is the storage the next iteration will work in.

# Fields
The word *epoch* names two things here, and these fields are of both kinds. The two counters, `fields_epoch` and
`particles_epoch`, rise as the state and the positions change; every other `*_epoch` field records the counter's value at the moment its cached value
was filled. A cached value is readable exactly while the epoch it records still equals the counter it
depends on.

- `velocity_physical`, `vorticity_physical` — the cached velocity and vorticity in physical
  representation. Mid-iteration the step also writes each stage's velocity and vorticity *into
  these same arrays*, which is why they are not readable then.

- `fluct_s_w_physical` — the cached supersaturation fluctuation in physical representation, or
  `nothing` for a run without the supersaturation.

- `max_speed` — the cached fastest flow speed (a host number in the field's own element type).

- `velocity_at_droplets_trail`, `velocity_at_ice_trail`, `velocity_at_tracers_trail` — the
  [`ParticleTrail`](@ref GBGCloudPhysics.State.ParticleTrail) of the velocity sampled
  at the positions of each set of particles, or `nothing` for a set the run does not carry.

- `s_w_at_droplets_trail`, `s_w_at_ice_trail` — the trail of the supersaturation over water, the
  mean plus the fluctuation, sampled at the droplets and at the ice particles at the same times as
  the velocity, or `nothing` for a phase the run does not carry or a run without the
  supersaturation.

- `velocity_epoch`, `vorticity_epoch`, `fluct_s_w_epoch`, `max_speed_epoch` — the epoch each cached value's
  value was deposited at, or a sentinel (never deposited / in use as working storage).

- `velocity_at_particles_epoch` — the particles epoch every trail's newest samples were taken at.

- `fields_epoch` — the resolved fields' counter, advanced by every completed step. A field-derived
  cached value is readable exactly when its epoch equals this.

- `particles_epoch` — the particle positions' counter, advanced by every particle advance,
  [`advect!`](@ref GBGCloudPhysics.Propagator.advect!).
"""
mutable struct ObservablesCache{PV, PS, TW, TI, TT, SW, SI, T <: AbstractFloat}
  const velocity_physical::PV
  const vorticity_physical::PV
  const fluct_s_w_physical::PS
  # The velocity at each set of particles, as the trail of its last few samples: the newest is the
  # current observable, the earlier ones are what a multistep scheme integrates over and what a time
  # derivative along the trajectories is taken from. One particles epoch dates all three: the sets
  # move together, in one advance.
  const velocity_at_droplets_trail::TW
  const velocity_at_ice_trail::TI
  const velocity_at_tracers_trail::TT
  # The supersaturation over water at the droplets and the ice, sampled with the velocity: the
  # coupling extrapolates along them through the step (the tracers carry none).
  const s_w_at_droplets_trail::SW
  const s_w_at_ice_trail::SI
  velocity_epoch::Int
  vorticity_epoch::Int
  fluct_s_w_epoch::Int
  max_speed::T
  max_speed_epoch::Int
  velocity_at_particles_epoch::Int
  fields_epoch::Int
  particles_epoch::Int
end

function ObservablesCache(domain::FixedDomain; fluct_s_w::Bool = false,
                          droplets::Union{Nothing, PhaseParticles} = nothing,
                          ice::Union{Nothing, PhaseParticles} = nothing,
                          tracers::Union{Nothing, PhaseParticles} = nothing,
                          particle_integration_scheme = nothing)
  all(isnothing, (droplets, ice, tracers)) == (particle_integration_scheme === nothing) ||
    throw(ArgumentError("give `particle_integration_scheme` exactly when a set of particles is given: " *
                        "the particles size the trails of the velocity at them and the " *
                        "scheme fixes how many samples each keeps"))
  velocity = new_vector_field_physical(domain)
  # The speed slot takes the field's own element type, read off the velocity slot beside it: a
  # hardwired `Float64` promoted a Float32 run's timestep arithmetic and broke the element-type
  # contract the rest of the observables surface keeps. `NaN` in that type is the never-deposited
  # value, matching the epoch sentinel next to it.
  T = field_scalar_type(velocity)
  # The trail is the cache's own, like every other cached value (decision 67 — the sample is an observable of
  # the flow, not particle state, so its storage lives with the observables), built by the
  # constructor a caller's own trail is built by, and marked so that only the particle deposit adds
  # to it.
  trail(particles) = particles === nothing ? nothing :
    _new_trail(new_vector_point_values, particles, trail_capacity(particle_integration_scheme), true)
  s_trail(particles) = (particles === nothing || !fluct_s_w) ? nothing :
    _new_trail(new_scalar_point_values, particles, trail_capacity(particle_integration_scheme), true)
  return ObservablesCache(velocity, new_vector_field_physical(domain),
                          fluct_s_w ? new_scalar_field_physical(domain) : nothing,
                          trail(droplets), trail(ice), trail(tracers), s_trail(droplets), s_trail(ice),
                          NEVER_DEPOSITED, NEVER_DEPOSITED, NEVER_DEPOSITED,
                          T(NaN), NEVER_DEPOSITED, NEVER_DEPOSITED, 1, 1)
end


# The checked read shared by every accessor: serve the slot only when its epoch names the current
# fields epoch; otherwise throw with the schedule-facing message.
function _checked(cache::ObservablesCache, epoch::Int, what::String)
  epoch == cache.fields_epoch && return nothing
  if epoch == SCRATCH
    error("the cached $what is in use as a producer's scratch: mid-iteration the slot holds a " *
          "stage intermediate, not the observable; read it only between iterations")
  elseif epoch == NEVER_DEPOSITED
    error("the cached $what was never deposited: the schedule of this run does not fill the slot " *
          "before this read (a fresh cache is seeded by its deposit at construction)")
  else
    error("the cached $what is stale: the state has advanced past the deposited value, and " *
          "nothing in the cache is ever recomputed; read between iterations, after the closing deposit")
  end
end


"""
    velocity_physical(cache)

It returns the velocity ``\\boldsymbol{u}`` in physical representation at the current epoch, the
checked read of the [`ObservablesCache`](@ref) `cache`'s velocity cached value: the deposited field when its
epoch is current, and throws otherwise (the cached value is mid-iteration working storage, stale, or was never
deposited): the throw is an `ErrorException` naming the cached value and which of the three states it is in,
and nothing is ever recomputed on a read. Treat the returned field as read-only — it is the
storage the next iteration works in.
"""
function velocity_physical(cache::ObservablesCache)
  _checked(cache, cache.velocity_epoch, "velocity")
  return cache.velocity_physical
end


"""
    vorticity_physical(cache)

It returns the vorticity in physical representation at the current epoch, the checked read of the
[`ObservablesCache`](@ref) `cache`'s vorticity cached value, with exactly
[`velocity_physical`](@ref)'s contract (the deposited field or a throw; never a recomputation;
read-only). The deposited value is produced by
[`vorticity_physical!`](@ref GBGCloudPhysics.Observables.vorticity_physical!) — measure with
that function, read with this one.
"""
function vorticity_physical(cache::ObservablesCache)
  _checked(cache, cache.vorticity_epoch, "vorticity")
  return cache.vorticity_physical
end


"""
    water_supersaturation_fluctuation_physical(cache)

It returns the fluctuation of the supersaturation over water ``s_\\text{w}'`` in physical
representation at the current epoch (the field without its mean, the state's `mean_s_w`), the
checked read of the [`ObservablesCache`](@ref) `cache`, on [`velocity_physical`](@ref)'s terms (the
deposited field or a throw; never a recomputation; read-only) plus one of its own: it throws an
`ArgumentError` when the run carries no supersaturation, so there is no cached value to read.
"""
function water_supersaturation_fluctuation_physical(cache::ObservablesCache)
  cache.fluct_s_w_physical === nothing &&
    throw(ArgumentError("this run carries no supersaturation, so the cache holds no supersaturation fluctuation"))
  _checked(cache, cache.fluct_s_w_epoch, "supersaturation fluctuation")
  return cache.fluct_s_w_physical
end


# The cached-number read of the maximum speed. The generic and its docstring are homed in
# `Observables` (the field reduction); this method extends it with the checked cached read.
function max_speed(cache::ObservablesCache)
  _checked(cache, cache.max_speed_epoch, "maximum speed")
  return cache.max_speed
end


"""
    velocity_at_droplets_trail(cache)
    velocity_at_ice_trail(cache)
    velocity_at_tracers_trail(cache)

It returns the flow velocity at the positions ``\\boldsymbol{X}`` of the droplets, of the ice
particles or of the empty tracers, ``\\boldsymbol{u}(t, \\boldsymbol{X}(t))``, which is the genuine
Lagrangian velocity and the input to the caller's statistics, as a
[`ParticleTrail`](@ref GBGCloudPhysics.State.ParticleTrail) of its last few samples.
For `trail = velocity_at_tracers_trail(cache)`, `trail[0].value` is the velocity at the current
time ``t_n``, one vector per tracer, and `trail[0].time` is that time; `trail[-1]` is the sample
one iteration back. How many samples a trail keeps is fixed by the run's particle integration
scheme, whose docstring states it. Treat every value as read-only — it is the cache's own storage,
and the particle advance writes into it mid-iteration.

Each is the checked read of the [`ObservablesCache`](@ref) `cache`: it serves the deposited
samples or throws an `ErrorException`, like every cached read. The samples belong to the
particles' time, so they are current exactly while the positions have not moved since the newest
was taken. Throws an `ArgumentError` when the run carries no such particles.
"""
velocity_at_droplets_trail(cache::ObservablesCache) = _checked_trail(cache, cache.velocity_at_droplets_trail, "droplets")

@doc (@doc velocity_at_droplets_trail)
velocity_at_ice_trail(cache::ObservablesCache) = _checked_trail(cache, cache.velocity_at_ice_trail, "ice particles")

@doc (@doc velocity_at_droplets_trail)
velocity_at_tracers_trail(cache::ObservablesCache) = _checked_trail(cache, cache.velocity_at_tracers_trail, "empty tracers")


"""
    water_supersaturation_at_droplets_trail(cache)
    water_supersaturation_at_ice_trail(cache)

It returns the supersaturation over water at the positions ``\\boldsymbol{X}`` of the droplets or
of the ice particles, ``s_\\text{w}(t, \\boldsymbol{X}(t))``, the mean plus the fluctuation
interpolated there, as a [`ParticleTrail`](@ref GBGCloudPhysics.State.ParticleTrail) of its last
few samples, taken at the same times as the velocity's
([`velocity_at_droplets_trail`](@ref)): `trail[0].value` holds one number per particle at the
current time ``t_n``, `trail[-1]` the sample one iteration back. Through a step each particle grows
on the polynomial through these samples, extrapolated to the step's stages. For an ice particle
the supersaturation over ice follows as ``s_\\text{i} = A_4 (1 + s_\\text{w}) - 1``.

Each is the checked read of the [`ObservablesCache`](@ref) `cache`, on the terms of
`velocity_at_droplets_trail`. Throws an `ArgumentError` when the run carries no such particles or
no supersaturation.
"""
water_supersaturation_at_droplets_trail(cache::ObservablesCache) =
  _checked_trail(cache, cache.s_w_at_droplets_trail, "droplets", "supersaturation")

@doc (@doc water_supersaturation_at_droplets_trail)
water_supersaturation_at_ice_trail(cache::ObservablesCache) =
  _checked_trail(cache, cache.s_w_at_ice_trail, "ice particles", "supersaturation")

function _checked_trail(cache::ObservablesCache, trail, name::String, what::String = "velocity")
  trail === nothing &&
    throw(ArgumentError("this run carries no $name" * (what == "velocity" ? "" : " or no supersaturation") *
                        ", so the cache has no trail of the $what at them"))
  cache.velocity_at_particles_epoch == NEVER_DEPOSITED &&
    error("the cached $what at the particles was never deposited: the schedule of this run " *
          "does not fill it before this read (a fresh cache is seeded by its deposit at construction)")
  # The particles counter alone: a sample is u(t, X(t)) at the time the positions were at X, so a
  # field step taken since does not date it — only a move of the positions does.
  cache.velocity_at_particles_epoch == cache.particles_epoch ||
    error("the cached $what at the particles is stale: the particle positions have advanced " *
          "past the newest sample, and nothing in the cache is ever recomputed; read " *
          "between iterations, after the closing deposit")
  return trail
end


# ————————————————————————————————————————————————————————————————————————————————————————————————
# The producers' side: take a slot as scratch (its epoch goes to SCRATCH), deposit into it (its
# epoch becomes the current fields epoch). Deposits happen at the end of the iteration, from the state it has
# just produced; the completeness check refuses to close an iteration with an undeposited slot.

# Take a slot's array as mid-iteration scratch. The epoch goes to SCRATCH, so a read between the
# take and the next deposit throws instead of returning a stage intermediate.
take_velocity!(cache::ObservablesCache) = (cache.velocity_epoch = SCRATCH; cache.velocity_physical)
take_vorticity!(cache::ObservablesCache) = (cache.vorticity_epoch = SCRATCH; cache.vorticity_physical)
take_fluct_s_w!(cache::ObservablesCache) = (cache.fluct_s_w_epoch = SCRATCH; cache.fluct_s_w_physical)

# Mark a slot as holding the observable at the current fields epoch. The producer writes the value
# into the slot's array first, then sets the epoch.
deposit_velocity!(cache::ObservablesCache) = (cache.velocity_epoch = cache.fields_epoch; cache.velocity_physical)
deposit_vorticity!(cache::ObservablesCache) = (cache.vorticity_epoch = cache.fields_epoch; cache.vorticity_physical)
deposit_fluct_s_w!(cache::ObservablesCache) = (cache.fluct_s_w_epoch = cache.fields_epoch; cache.fluct_s_w_physical)
deposit_max_speed!(cache::ObservablesCache{PV, PS, TW, TI, TT, SW, SI, T}, value::Real) where {PV, PS, TW, TI, TT, SW, SI, T} =
  (cache.max_speed = T(value); cache.max_speed_epoch = cache.fields_epoch; value)

# ————————————————————————————————————————————————————————————————————————————————————————————————
# The particle side. The trail is written through these functions alone, by the particle step, the
# particle deposit and the checkpoint's restore, so that no other module reaches into its state.
#
# Two counters say whether a field and a set of positions belong to one time: each rises by one
# with its own advance, and they are equal exactly when the positions have caught up with the
# fields. An iteration reads them as
#
#     start: fields n, particles n → field step: n + 1, n → particle step: n + 1, n + 1 → sample.

# The trails of the sets the run carries, by name; `nothing` for a set it does not.
_particle_trails(cache::ObservablesCache) =
  (droplets = cache.velocity_at_droplets_trail, ice = cache.velocity_at_ice_trail,
   tracers = cache.velocity_at_tracers_trail)

function _any_trail(cache::ObservablesCache)
  all(isnothing, _particle_trails(cache)) &&
    throw(ArgumentError("this cache carries no trail of the velocity at the particles: build it " *
                        "with the run's sets of particles and `particle_integration_scheme`"))
  return cache
end

# The read the particle step makes, with the check that belongs to it: the fields have taken
# exactly one step past the positions, and the newest samples were taken at these positions. The
# velocity field the step then interpolates is read through its own checked accessor. Returns the
# trails by name.
function trails_for_particle_step(cache::ObservablesCache, capacity::Integer)
  _any_trail(cache)
  map(trail -> _check_capacity(trail, capacity), _particle_trails(cache))
  cache.velocity_at_particles_epoch == cache.particles_epoch ||
    error("the particle step has no current velocity sample to start from: the particle deposit " *
          "that closes the previous advance was not made")
  cache.fields_epoch == cache.particles_epoch + 1 ||
    error("the particle step needs the fields exactly one step ahead of the particle positions, " *
          "and they are $(cache.fields_epoch - cache.particles_epoch) ahead: advance the fields " *
          "once, deposit, then advance the particles")
  return _particle_trails(cache)
end

_check_capacity(::Nothing, capacity) = nothing
function _check_capacity(trail::ParticleTrail, capacity::Integer)
  _capacity(trail) == capacity ||
    throw(ArgumentError("this cache's trails of the velocity at the particles keep " *
                        "$(_capacity(trail)) sample(s), but the particle integration scheme " *
                        "works from $capacity: build the cache with the scheme that advances the particles"))
  return nothing
end

# The storage the particle step may use as working storage for the velocity at a set's predicted
# positions: the cached value the closing deposit will fill, which no read can reach meanwhile.
take_velocity_at_particles!(trail::ParticleTrail) = _next_slot!(trail)

# The particle deposit, around the interpolation the caller supplies as `fill_value!(value, set)`,
# called once for each set the run carries with that set's next cached value and `Val(:droplets)`,
# `Val(:ice)` or `Val(:tracers)`, and `fill_s_w!(value, set)` likewise for the supersaturation's
# trails at the droplets and the ice (unused without them): check that the field and the positions
# belong to one time, add the samples at time `t` to every trail, and stamp them once.
function deposit_velocity_at_particles!(fill_value!, cache::ObservablesCache, t::Real; fill_s_w! = nothing)
  _any_trail(cache)
  trails = _particle_trails(cache)
  map(trail -> trail === nothing || _check_time(trail, t), trails)    # refused before anything is changed
  if cache.velocity_at_particles_epoch == NEVER_DEPOSITED
    # The first sample starts the pairing: fields stepped alone before any tracking began leave the
    # counters apart, and from here on they must move together.
    cache.particles_epoch = cache.fields_epoch
  else
    lead = cache.fields_epoch - cache.particles_epoch
    lead == 0 ||
      error("the velocity cannot be sampled at the particles: the fields and the particle " *
            "positions belong to different times (" *
            (lead > 0 ? "the fields are $lead step(s) ahead of the particle positions" :
                        "the particle positions are $(-lead) step(s) ahead of the fields") *
            "). A run that has let them part cannot be repaired; build a new one")
    cache.velocity_at_particles_epoch == cache.particles_epoch &&
      error("the velocity at the particles is already sampled at these positions; the next " *
            "sample follows the next particle step")
  end
  _push_set!(fill_value!, trails.droplets, t, Val(:droplets))
  _push_set!(fill_value!, trails.ice, t, Val(:ice))
  _push_set!(fill_value!, trails.tracers, t, Val(:tracers))
  if !(cache.s_w_at_droplets_trail === nothing && cache.s_w_at_ice_trail === nothing)
    fill_s_w! === nothing && error("the supersaturation at the particles has no producer — a solver scheduling bug")
    _push_set!(fill_s_w!, cache.s_w_at_droplets_trail, t, Val(:droplets))
    _push_set!(fill_s_w!, cache.s_w_at_ice_trail, t, Val(:ice))
  end
  cache.velocity_at_particles_epoch = cache.particles_epoch
  return cache
end

_push_set!(fill_value!, ::Nothing, t, set) = nothing
_push_set!(fill_value!, trail::ParticleTrail, t, set) = _push!(value -> fill_value!(value, set), trail, t)


# The deposit-completeness check: every slot the configuration carries must sit at the
# current epoch when an iteration closes. No caller can fail this — a slot exists only because the
# schedule fills it — so a throw here names a solver bug at its source rather than letting the slot
# hold scratch for the rest of the run.
function check_deposits(cache::ObservablesCache)
  cache.velocity_epoch == cache.fields_epoch ||
    error("iteration closed with the velocity slot undeposited — a solver scheduling bug")
  cache.vorticity_epoch == cache.fields_epoch ||
    error("iteration closed with the vorticity slot undeposited — a solver scheduling bug")
  cache.fluct_s_w_physical === nothing || cache.fluct_s_w_epoch == cache.fields_epoch ||
    error("iteration closed with the supersaturation fluctuation undeposited — a solver scheduling bug")
  cache.max_speed_epoch == cache.fields_epoch ||
    error("iteration closed with the maximum speed undeposited — a solver scheduling bug")
  all(isnothing, _particle_trails(cache)) ||
    (cache.velocity_at_particles_epoch == cache.particles_epoch &&
     cache.particles_epoch == cache.fields_epoch) ||
    error("iteration closed with the velocity sample undeposited — a solver scheduling bug")
  return cache
end


# The run's field advance: `step!` calls this as the step completes, so every field-derived cached value reads
# as stale until the closing deposit. The trail of the velocity at the particles is untouched: its
# samples belong to the particles' time, and are what the particle step integrates over next.
advance_fields_epoch!(cache::ObservablesCache) = (cache.fields_epoch += 1; cache)


# The run's particle advance: every `advect!` calls this once, so the trails of the velocity at the
# particles read as stale until the closing particle deposit adds the samples at the new positions.
advance_particles_epoch!(cache::ObservablesCache) = (cache.particles_epoch += 1; cache)


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section). The one line
# carries what a consumer refuses on: the velocity cached value (grid, element type, storage — the library's
# spelling), the optional scalar cached value and the particle trails through their own displays — a trail's
# carries the count a particle set is matched on and the capacity a particle scheme is matched on.
# An absent cached value is said aloud as `no supersaturation` / `no particles`, the package's one spelling
# of an absent companion. The REPL form adds each cached value's standing, read off the epochs exactly as the
# checked reads decide it — and reads nothing, so it prints where a read would throw.

function Base.show(io::IO, cache::ObservablesCache)
  print(io, "ObservablesCache(", cache.velocity_physical)
  isnothing(cache.fluct_s_w_physical) ? print(io, ", no supersaturation") :
    print(io, ", water_supersaturation_fluctuation_physical ", cache.fluct_s_w_physical)
  trails = _particle_trails(cache)
  all(isnothing, trails) && print(io, ", no particles")
  for name in keys(trails)
    trails[name] === nothing || print(io, ", velocity_at_", name, "_trail ", trails[name])
  end
  cache.s_w_at_droplets_trail === nothing || print(io, ", s_w_at_droplets_trail ", cache.s_w_at_droplets_trail)
  cache.s_w_at_ice_trail === nothing || print(io, ", s_w_at_ice_trail ", cache.s_w_at_ice_trail)
  print(io, ")")
end

# The standing of a slot, in the words the checked read would refuse it with.
function _standing(epoch::Int, current::Int)
  epoch == current && return "current"
  epoch == SCRATCH && return "a producer's scratch (mid-iteration)"
  epoch == NEVER_DEPOSITED && return "never deposited"
  return "stale (deposited at fields epoch $epoch)"
end

# The trail answers to the particles counter alone: its samples belong to the particles' time.
function _particle_standing(cache::ObservablesCache)
  cache.velocity_at_particles_epoch == NEVER_DEPOSITED && return "never deposited"
  cache.velocity_at_particles_epoch == cache.particles_epoch && return "current"
  return "stale (the particle positions have advanced past the newest sample)"
end

function Base.show(io::IO, ::MIME"text/plain", cache::ObservablesCache)
  now = cache.fields_epoch
  slot(name, value, standing) = print(io, "\n  ", rpad(name, 29), value, " — ", standing)
  absent(name, why) = print(io, "\n  ", rpad(name, 29), "nothing (", why, ")")
  print(io, "ObservablesCache (fields epoch ", now, ", particles epoch ", cache.particles_epoch, ")")
  slot("velocity_physical", cache.velocity_physical, _standing(cache.velocity_epoch, now))
  slot("vorticity_physical", cache.vorticity_physical, _standing(cache.vorticity_epoch, now))
  isnothing(cache.fluct_s_w_physical) ? absent("fluct_s_w_physical", "no supersaturation") :
    slot("fluct_s_w_physical", cache.fluct_s_w_physical, _standing(cache.fluct_s_w_epoch, now))
  slot("max_speed", cache.max_speed, _standing(cache.max_speed_epoch, now))
  trails = _particle_trails(cache)
  for name in keys(trails)
    field = "velocity_at_$(name)_trail"
    trails[name] === nothing ? absent(field, "no $name") : slot(field, trails[name], _particle_standing(cache))
  end
  for (field, trail) in (("s_w_at_droplets_trail", cache.s_w_at_droplets_trail), ("s_w_at_ice_trail", cache.s_w_at_ice_trail))
    trail === nothing || slot(field, trail, _particle_standing(cache))
  end
end

end # module Cache
