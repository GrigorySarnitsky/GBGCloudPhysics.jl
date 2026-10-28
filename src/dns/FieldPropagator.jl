# Propagator — the interchangeable time-marching schemes, as concrete `AbstractIntegrator` subtypes
# dispatched by `step!`. All schemes are of the integrating-factor family: the stiff diffusive part
# is advanced exactly through exp(-diffusivity·|k|²Δt), and the nonlinear term is advanced explicitly
# by a Runge–Kutta stage combination. A scheme consumes the physics only through the ResolvedGenerator
# protocol (prepare!/velocity_rhs!/scalar_rhs!/velocity_integrating_factor/scalar_integrating_factor/finalize!) — it does
# stage arithmetic and stage-state recoveries, never assembling the right-hand side itself.
#
# `step!` advances the velocity û and the passive scalar φ̂ *together* through the same RK stages: the
# scalar is passive, so the only time-accurate coupling is to evaluate both nonlinear terms at each
# stage's state — the velocity rotated by its viscous integrating factor E_ν, the scalar by its
# diffusive one E_κ (κ = ν/Sc), both reaching the same lab time each substep. Advancing velocity
# fully and then the scalar would drop the substage velocities and degrade the coupling to first order.
#
# IFLowStorageRK3 (Williamson 2N) is the general-purpose workhorse; IFHeun trades a register
# for a transform (cheaper in transforms, dearer in memory) and is an option that is
# imaginary-axis unstable for advection (see its docstring). Each `step!` reads the deposited velocity
# and vorticity from the `ObservablesCache` (deposited by the previous iteration's closing `deposit!`,
# nothing recomputed), takes the same slots as its stage recovery registers from stage 2 on, and
# advances the cache's fields epoch on completion; the caller closes the iteration with `deposit!`.

"""
    FieldPropagator

The interchangeable time-marching schemes of a DNS (lifted from the sibling turbulence package's
`Propagator`), concrete subtypes of the package's
[`AbstractIntegrator`](@ref GBGCloudPhysics.Propagator.AbstractIntegrator); a run chooses one as the
`scheme` of its [`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation). All are of the
integrating-factor family: the stiff diffusive part is advanced exactly and the nonlinear term
explicitly by a Runge–Kutta stage combination.

- [`IFLowStorageRK3`](@ref), [`IFLowStorageRK4`](@ref), [`IFSSPRK3`](@ref), [`IFHeun`](@ref) — the
  schemes (RK3 low-storage, the workhorse; the Carpenter–Kennedy fourth-order sibling at the same
  two field-sized stage arrays, for stability-limited runs; the Shu–Osher SSPRK3 as arranged in the
  DNS code TurTLE, for
  code-to-code comparison; IFHeun a two-stage Heun — cheaper in transforms, dearer by one stage array
  per field, and imaginary-axis unstable).
- [`IntegratorBuffers`](@ref), [`allocate_buffers`](@ref) — the preallocated per-step working storage.
- [`step!`](@ref) — advance the coupled velocity and passive scalar one timestep.
- [`deposit!`](@ref) — close the iteration: recover the advanced state's observables into the run's
  cache.
- [`recommended_cfl`](@ref) — a scheme's advective-CFL ceiling.
"""
module FieldPropagator

using GBGPeriodicFields
using ..FieldDomain: Domain, _retained_nyquist_fraction,
                          new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical
using ..FieldGenerator: ResolvedGenerator, prepare!, finalize!,
                   velocity_rhs!, scalar_rhs!, velocity_integrating_factor, scalar_integrating_factor
using ..FieldState: ResolvedFields
using ..FieldCache: ObservablesCache, velocity_physical, vorticity_physical, scalar_physical,
               fields_modified!, advance_fields_epoch!,
               take_velocity!, take_vorticity!, take_scalar!,
               deposit_velocity!, deposit_vorticity!, deposit_scalar!, deposit_max_speed!
using ..FieldObservables: max_speed, vorticity_physical!
# The package's own generics, extended here with the field methods: one `step!`, one
# `allocate_buffers`, one `deposit!` for every model.
import ..Propagator: AbstractIntegrator, step!, allocate_buffers
import ..Generator: deposit!

export IFHeun, IFLowStorageRK3, IFLowStorageRK4, IFSSPRK3, IntegratorBuffers,
       allocate_buffers, step!,
       deposit!, recommended_cfl


# The passive-scalar step buffers — held by `IntegratorBuffers` only when a scalar is evolved,
# `nothing` otherwise (so a velocity-only run allocates none of them).
struct ScalarBuffers{SS, ST2, SST, NL}
  stage1::SS
  stage2::ST2                    # IFHeun only (nothing for IFLowStorageRK3)
  predictor_spectral::SST             # IFHeun only
  nonlinear::NL                  # every scheme but IFHeun (nothing there)
end


"""
    IntegratorBuffers

The preallocated per-step working storage the scheme writes into, sized so a step allocates no field-sized
memory. Built per scheme by [`allocate_buffers(scheme, domain; scalar)`](@ref GBGCloudPhysics.Propagator.allocate_buffers), which allocates
exactly that scheme's working set: an array another scheme would use is left `nothing`, never
allocated.

Each such array is a *stage array*: storage a scheme computes one stage into and overwrites at the
next, holding nothing a caller should read between steps. The observables cache's cached values serve the
same purpose mid-iteration — the step computes its stage recoveries into them — which is why a cached
field is meaningful only between iterations.

There are deliberately no physical-representation stage arrays here: the substage velocity,
vorticity, and scalar recoveries write into the run's
[`ObservablesCache`](@ref GBGCloudPhysics.FieldCache.ObservablesCache) cached values, taken as working storage
mid-iteration and re-deposited at the iteration's end by [`deposit!`](@ref) — a cached value IS its producer's stage array.
Likewise there is no integrating-factor stage array: the exact linear subflow is applied by the
backend's fused exponential convolution
(`exponential_convolve!`),
evaluated per mode from the factor's parameters, so no
kernel field is ever built or stored. The right-hand-side assembly working storage (the quadratic
products, the phase-shift buffers, any steady forcing rate) lives with the generator, on the
[`ResolvedGenerator`](@ref GBGCloudPhysics.FieldGenerator.ResolvedGenerator) — the buffers here
are
only the scheme's own spectral stage arrays.

# Fields
- `stage1` — the first Runge–Kutta stage array, allocated by every scheme (the accumulator for
  [`IFLowStorageRK3`](@ref) and [`IFLowStorageRK4`](@ref), the stage state for [`IFSSPRK3`](@ref),
  the first stage for [`IFHeun`](@ref)).
- `nonlinear` — the assembled right-hand side; every scheme but `IFHeun`, where it is `nothing`.
- `stage2`, `velocity_predictor_spectral` — the second stage array and the substage velocity predictor
  ``\\hat{\\boldsymbol{u}}^{*}`` in spectral representation; `IFHeun` only, else `nothing`.
- `scalar` — a `ScalarBuffers` (an internal record; this entry is its full description) for the
  passive scalar ``\\varphi`` when `scalar = true`, else `nothing`;
  when `nothing`, the run evolves no scalar and none of its field-sized buffers are allocated. Its
  fields mirror the per-scheme breakdown above, sized to the scalar: `stage1` (every scheme),
  `stage2` and `predictor_spectral` (`IFHeun`'s corrector array and predictor state ``\\hat\\varphi^*``),
  and `nonlinear` (every scheme but `IFHeun`).

"""
struct IntegratorBuffers{VS, ST2, VSS, NL, SB}
  stage1::VS
  stage2::ST2                    # IFHeun only (nothing for IFLowStorageRK3)
  velocity_predictor_spectral::VSS    # IFHeun only
  nonlinear::NL                  # every scheme but IFHeun (nothing there)
  scalar::SB                     # ScalarBuffers, or nothing when no passive scalar is evolved
end


# The two shapes the fused exponential serves in a stage: the update fuses a weighted combination
# with the factor — dest ← E ⊙ (α a + β b) — and the rotation applies the factor alone. Both evaluate
# E = exp(coefficient·|κ|² [+ offset_scale·Â]) per mode from the wavenumber arrays, the bracket only
# when a linear forcing rate is present (the factor's `offset`, else `nothing`); no kernel field
# exists.
function _exponential_update!(dest, α, a, β, b, domain::Domain, ℰ)
  exponential_convolve!(dest, α, a, β, b, domain.multipliers;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return dest
end

function _exponential_rotate!(field, domain::Domain, ℰ)
  exponential_convolve!(field, field, domain.multipliers;
                        coefficient = ℰ.coefficient, offset = ℰ.offset, offset_scale = ℰ.offset_scale)
  return field
end

# `allocate_buffers(scheme, domain; scalar = false) -> IntegratorBuffers` — the field form of the
# package's generic (its docstring is the home, in `Propagator`): IFLowStorageRK3, IFLowStorageRK4
# and IFSSPRK3 allocate `stage1` and `nonlinear`; IFHeun allocates `stage1`, `stage2` and
# `velocity_predictor_spectral`. The particle form, `allocate_buffers(scheme, tracers, cache)`, is
# in `Particles`. A scheme with no method here is a hard error; there is no over-allocating fallback.

# `step!(scheme, state, generator, domain, buffers, cache, dt)` — the field form of the package's
# generic `step!`, whose docstring is the home:
#
# Advance the velocity û and scalar φ̂ held in `state` by one timestep `dt` in place. Dispatches on
# the concrete `scheme` type.

# The arguments: `scheme` (the dispatch tag), `state` (the `ResolvedFields`, mutated), `generator`
# (the `ResolvedGenerator`), `domain`, `buffers` (the scheme's `IntegratorBuffers`), `cache` (the
# run's `ObservablesCache`), `dt`. A scheme does only stage arithmetic: it opens the step with the
# generator's `prepare!`, evaluates the right-hand sides and exact linear factors through the
# generator protocol at each stage, and closes with `finalize!`. The first stage reads the deposited
# velocity, vorticity and scalar in physical representation from the cache; the later stages compute
# their recoveries into those same slots. The cache's fields epoch is advanced when the step
# completes; the caller closes the iteration with `deposit!`. Returns `state`.


"""
    IFLowStorageRK3()

Integrating-factor third-order low-storage Runge–Kutta of the Williamson (1980) 2N-array family. The
general-purpose workhorse: third-order and stable on the imaginary axis (limit ``\\sqrt{3}``),
unlike [`IFHeun`](@ref).

The diffusive integrating factor ``\\mathcal{E}_D(\\delta t)`` over a substep interval ``\\delta t``
(``D = \\nu`` for the velocity, ``\\varkappa = \\nu/\\mathrm{Sc}`` for the scalar) takes its
parameters from the generator's
[`velocity_integrating_factor`](@ref GBGCloudPhysics.FieldGenerator.velocity_integrating_factor) /
[`scalar_integrating_factor`](@ref GBGCloudPhysics.FieldGenerator.scalar_integrating_factor) and
is applied per mode by [`GBGPeriodicFields`](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/)' fused exponential convolution, never built as a field. With
``\\widehat{\\boldsymbol{N}}`` each field's right-hand side, the step carries a state ``\\hat q``
and a single accumulator ``\\boldsymbol{h}`` through three stages ``i = 1,2,3``,

```math
\\begin{aligned}
\\boldsymbol{h} &\\leftarrow A_i \\boldsymbol{h} + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q), \\\\
\\hat q &\\leftarrow \\hat q + B_i \\boldsymbol{h}, \\\\
\\hat q &\\leftarrow \\mathcal{E}_D(d_i\\Delta t) \\hat q, \\\\
\\boldsymbol{h} &\\leftarrow \\mathcal{E}_D(d_i\\Delta t) \\boldsymbol{h},
\\end{aligned}
```

(the accumulator's transport by the integrating factor is skipped at the last stage, where nothing
reads it again),

with stage coefficients ``A_i = (0, -5/9, -153/128)``, ``B = (1/3, 15/16, 8/15)``, and node
increments ``d = (1/3, 5/12, 1/4)`` (abscissae ``c = (0, 1/3, 3/4)``). The velocity and scalar are
advanced in lockstep (the same ``A,B,d``), each with its own diffusivity, and any forcing's post-step
projection ([`project_forcing!`](@ref GBGCloudPhysics.FieldForcing.project_forcing!)) is applied after the third stage.

The cost is three nonlinear evaluations per step and — in Williamson's 2N-storage count, whose
label is unrelated to the grid's ``N`` — two stage arrays per field: the state's own array plus one accumulator
(`stage1`). The [`IntegratorBuffers`](@ref) a run allocates also holds `nonlinear`, the stage array the
right-hand-side assembly and its dealiasing pass write through: the 2N count measures the scheme,
not the solver it is embedded in.

# References
- Williamson, J. H. (1980). [*Low-storage Runge–Kutta schemes*](https://doi.org/10.1016/0021-9991%2880%2990033-9). *J. Comput. Phys.* 35, 48–56.
"""
struct IFLowStorageRK3 <: AbstractIntegrator end


function step!(::IFLowStorageRK3, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::IntegratorBuffers, cache::ObservablesCache, dt::Real)
  T = field_scalar_type(state.velocity_spectral)
  a = (zero(T), T(-5 // 9), T(-153 // 128))
  b = (T(1 // 3), T(15 // 16), T(8 // 15))
  d = (T(1 // 3), T(5 // 12), T(1 // 4))
  return _low_storage_2n_step!(a, b, d, state, generator, domain, buffers, cache, dt)
end


"""
    IFLowStorageRK4()

Integrating-factor fourth-order low-storage Runge–Kutta of Carpenter & Kennedy (1994,
*Fourth-order 2N-storage Runge–Kutta schemes*, NASA TM-109112): five stages in the same
Williamson 2N form — and therefore the same two arrays per field — as
[`IFLowStorageRK3`](@ref), advancing the same shared stage loop with Carpenter & Kennedy's
coefficients (stated in the technical memorandum as exact rationals; abscissae
``c \\approx (0, 0.1497, 0.3704, 0.6223, 0.9583)``).

Use it when the run is stability-limited and the transforms dominate: its stability function is
``R(z) = \\sum_{k \\le 4} z^{k}/k! + z^{5}/200``, whose imaginary-axis stability limit is

```math
y_s = \\sqrt{\\tfrac{5(\\sqrt{2041} - 5)}{18}} \\approx 3.3407,
```

That limit is a factor ``1.93`` above the ``\\sqrt{3}`` of `IFLowStorageRK3`, and a step makes ``5/3``
as many nonlinear evaluations. Every per-stage cost scales with the five stages alike, so a step costs
``5/3`` of `IFLowStorageRK3`'s, and a stability-limited run advances ``1.93/(5/3) \\approx 1.16``
times the physical time per unit compute. Its fourth-order accuracy also removes the field's own time error as the limit on an
[`AdamsBashforth(order = 4)`](@ref GBGCloudPhysics.Particles.AdamsBashforth) tracer,
whose [`TrajectoryHeun`](@ref GBGCloudPhysics.Particles.TrajectoryHeun) bootstrap still caps its measured
convergence near third order.
"""
struct IFLowStorageRK4 <: AbstractIntegrator end


function step!(::IFLowStorageRK4, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::IntegratorBuffers, cache::ObservablesCache, dt::Real)
  T = field_scalar_type(state.velocity_spectral)
  # Carpenter & Kennedy's exact rationals; the node increments d are differences of the abscissae
  # c = (0, B₁, …), rounded to T only after the exact subtraction is set up.
  a = (zero(T), T(-567301805773 // 1357537059087), T(-2404267990393 // 2016746695238),
       T(-3550918686646 // 2091501179385), T(-1275806237668 // 842570457699))
  b = (T(1432997174477 // 9575080441755), T(5161836677717 // 13612068292357),
       T(1720146321549 // 2090206949498), T(3134564353537 // 4481467310338),
       T(2277821191437 // 14882151754819))
  c₂ = T(1432997174477 // 9575080441755)
  c₃ = T(2526269341429 // 6820363962896)
  c₄ = T(2006345519317 // 3224310063776)
  c₅ = T(2802321613138 // 2924317926251)
  d = (c₂, c₃ - c₂, c₄ - c₃, c₅ - c₄, one(T) - c₅)
  return _low_storage_2n_step!(a, b, d, state, generator, domain, buffers, cache, dt)
end


# The tableaux of the two low-storage schemes, in the element type T, for a step written outside this
# module (the cloud DNS rides its radii on the same stages): the same coefficients the `step!`
# methods above spell.
function _tableau(::IFLowStorageRK3, ::Type{T}) where {T}
  a = (zero(T), T(-5 // 9), T(-153 // 128))
  b = (T(1 // 3), T(15 // 16), T(8 // 15))
  d = (T(1 // 3), T(5 // 12), T(1 // 4))
  return a, b, d
end
function _tableau(::IFLowStorageRK4, ::Type{T}) where {T}
  a = (zero(T), T(-567301805773 // 1357537059087), T(-2404267990393 // 2016746695238),
       T(-3550918686646 // 2091501179385), T(-1275806237668 // 842570457699))
  b = (T(1432997174477 // 9575080441755), T(5161836677717 // 13612068292357),
       T(1720146321549 // 2090206949498), T(3134564353537 // 4481467310338),
       T(2277821191437 // 14882151754819))
  c₂ = T(1432997174477 // 9575080441755)
  c₃ = T(2526269341429 // 6820363962896)
  c₄ = T(2006345519317 // 3224310063776)
  c₅ = T(2802321613138 // 2924317926251)
  d = (c₂, c₃ - c₂, c₄ - c₃, c₅ - c₄, one(T) - c₅)
  return a, b, d
end

# The shared 2N (Williamson-form) loop both low-storage schemes instantiate: S stages over one
# accumulator, the per-stage integrating-factor rotation skipped at the last stage. The op
# sequence for S = 3 is bit-identical to the pre-refactor IFLowStorageRK3 body.
function _low_storage_2n_step!(a::Tuple, b::Tuple, d::Tuple,
                               state::ResolvedFields, generator::ResolvedGenerator,
                               domain::Domain, buffers::IntegratorBuffers,
                               cache::ObservablesCache, dt::Real)
  # The stage count and the element type read off the tableau (an `NTuple{S, T}` signature leaves
  # both unbound on an empty tuple, which the package's Aqua gate refuses).
  S, T = length(a), eltype(a)
  û, φ̂ = state.velocity_spectral, state.scalar_spectral
  dt_T = T(dt)
  hu = buffers.stage1                                                             # velocity accumulator
  sb = buffers.scalar                                                             # ScalarBuffers, or nothing
  has_scalar = φ̂ !== nothing

  prepare!(generator, state, domain, dt)          # per-step forcing state advance

  for i in 1:S
    if i == 1
      u = velocity_physical(cache)                     # the deposited observables, deposited by the
      ω = vorticity_physical(cache)                    # previous iteration's closing deposit (never recomputed)
      take_vorticity!(cache)                           # the assembly forms u×ω, the negated Lamb vector, in ω's stage array
      has_scalar && take_velocity!(cache)              # …and, with a scalar, the flux in u's stage array
    else
      # From stage 2 on the cache slots ARE the recovery registers: take them (their epochs go to
      # scratch, so a mid-iteration read throws) and recover the stage state into them. The spectral
      # scratch is `nonlinear` — dead here, consumed into the accumulator at the previous stage.
      u, ω = take_velocity!(cache), take_vorticity!(cache)
      to_physical!(u, û, domain.transform_plans, buffers.nonlinear)
      vorticity_physical!(ω, û, domain, buffers.nonlinear)
    end

    # BOTH right-hand sides are evaluated at the stage state before either field is updated: the
    # PhaseShift displaced evaluations read û (and φ̂), so an assembly after the velocity update
    # would pair u at the next stage with φ at this one — breaking the alias cancellation and
    # degrading the scalar's coupling to first order (caught by the convergence-matrix test).
    velocity_rhs!(buffers.nonlinear, generator, û, u, ω, domain)                  # N̂_u
    if has_scalar
      if i == 1
        φ = scalar_physical(cache)                                             # the deposited scalar
      else
        φ = take_scalar!(cache)
        to_physical!(φ, φ̂, domain.transform_plans, sb.nonlinear)                          # φ at the stage state
      end
      scalar_rhs!(sb.nonlinear, generator, û, φ̂, u, φ, domain;                   # N̂_φ (N̂_u already banked)
                  displaced_velocity_current = true)
    end

    if i == 1
      multiply!(hu, dt_T, buffers.nonlinear)                                      # A₁ = 0
    else
      combine!(hu, a[i], hu, dt_T, buffers.nonlinear)                             # hu ← Aᵢ hu + Δt N̂_u
    end
    # The stage update and its integrating-factor rotation fuse into ONE pass: the fused exponential
    # evaluates E(dᵢΔt) per mode from the factor's parameters — nothing built, stored, or swept.
    ℰ = velocity_integrating_factor(generator, d[i] * dt)
    _exponential_update!(û, one(T), û, b[i], hu, domain, ℰ)                       # ûᵢ ← E_ν (ûᵢ + Bᵢ hu)
    i < S && _exponential_rotate!(hu, domain, ℰ)

    # The passive scalar rides the same stages (skipped, with its buffers unallocated, when absent).
    if has_scalar
      hφ = sb.stage1                                                              # scalar accumulator
      if i == 1
        multiply!(hφ, dt_T, sb.nonlinear)
      else
        combine!(hφ, a[i], hφ, dt_T, sb.nonlinear)
      end
      ℰφ = scalar_integrating_factor(generator, d[i] * dt)
      _exponential_update!(φ̂, one(T), φ̂, b[i], hφ, domain, ℰφ)                    # φ̂ᵢ ← E_κ (φ̂ᵢ + Bᵢ hφ)
      i < S && _exponential_rotate!(hφ, domain, ℰφ)
    end
  end

  finalize!(generator, state, domain)             # post-step forcing projections (e.g. VarianceRescaling)
  # Re-project the advanced STATE. Every stage's tendency is projected, but the state's own
  # divergence — injected at roundoff by the stage combinations — is damped only by exp(−νκ²Δt),
  # nearly nothing at the largest scales, and it compounds: measured in Float32 at 32³, |∇·u| grew
  # ×120 per 1500 steps, reaching 800×eps by step 2000. One in-place pointwise pass (the backend's
  # projection may alias destination and source) pins it at roundoff every step. Placed AFTER
  # finalize! so whatever a post-step forcing did to the state is covered too.
  helmholtz_projection!(û, û, domain.multipliers)
  # …and onto real-field spectra (decision 88, the twin of decision 61 for the second linear
  # constraint the discretisation does not hold by construction). The rfft layout stores both
  # members of a conjugate pair on the folded axis's zero plane; their anti-Hermitian part is
  # invisible to the inverse real transform — so the nonlinear term neither sees nor feeds it — is
  # damped only by νκ² at κ ≈ 1, and is AMPLIFIED by every forcing proportional to the field with
  # the same coefficient as the physical modes. From the transform's round-off floor it grew at
  # ≈ 0.26 per time unit and held all of k by t ≈ 70 while the physical field died (six Float32 seeds
  # at 96³). One O(N²) pass on one or two planes per field pins it at exactly zero every step; the
  # nonlinear term is decoupled from it, so once per step suffices and a stage-wise pass buys nothing.
  reality_projection!(û)
  has_scalar && reality_projection!(φ̂)
  advance_fields_epoch!(cache)                # the step advanced the fields — the cache goes stale
  # `state`, as the single home docstring says and as the in-place convention requires.
  # Both methods returned the bare `(û, φ̂)` tuple, so a hand-run loop written to the
  # documented shape — `state = step!(...)` — silently rebound `state` to a Tuple and the
  # next call failed on a type nothing in the docs had mentioned.
  return state
end


"""
    IFHeun()

Integrating-factor Heun — the two-stage, second-order Runge–Kutta. With the velocity and scalar integrating
factors ``\\mathcal{E}_\\nu`` and ``\\mathcal{E}_\\varkappa`` (the generator's
[`velocity_integrating_factor`](@ref GBGCloudPhysics.FieldGenerator.velocity_integrating_factor) /
[`scalar_integrating_factor`](@ref GBGCloudPhysics.FieldGenerator.scalar_integrating_factor) at ``D = \\nu`` and
``D = \\varkappa = \\nu/\\mathrm{Sc}`` over the step
``\\Delta t``) and ``\\widehat{\\boldsymbol{N}}`` each field's right-hand side, one step of a
field ``\\hat q`` with
integrating factor ``\\mathcal{E}`` is

```math
\\begin{aligned}
\\hat q^{*} &= \\mathcal{E} (\\hat q_n + \\Delta t \\widehat{\\boldsymbol{N}}_1), \\\\
\\hat q_{n+1} &= \\mathcal{E} \\hat q_n + \\tfrac{\\Delta t}{2}(\\mathcal{E} \\widehat{\\boldsymbol{N}}_1 + \\widehat{\\boldsymbol{N}}_2),
\\end{aligned}
```

with ``\\widehat{\\boldsymbol{N}}_1`` at ``\\hat q_n`` and ``\\widehat{\\boldsymbol{N}}_2`` at the predictor
``\\hat q^{*}``; velocity and scalar use ``\\mathcal{E}_\\nu`` and ``\\mathcal{E}_\\varkappa``
respectively, then the forcings are applied. A step costs two nonlinear evaluations.

!!! note "Unstable on the imaginary axis without viscous damping"
    Every second-order two-stage explicit Runge–Kutta has stability function
    ``R(z) = 1 + z + z^{2}/2``, for which ``\\lvert R(\\mathrm{i}y)\\rvert^{2} = 1 + y^{4}/4 > 1``: the
    scheme is unstable on the imaginary axis, so it is stable only where the viscous damping of the
    integrating factor dominates. It is adequate
    for well-resolved, modest-Reynolds-number runs — prefer
    [`IFLowStorageRK3`](@ref) for high Reynolds number or marginal resolution.
"""
struct IFHeun <: AbstractIntegrator end


function step!(::IFHeun, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::IntegratorBuffers, cache::ObservablesCache, dt::Real)
  û, φ̂ = state.velocity_spectral, state.scalar_spectral
  T = field_scalar_type(û)
  dt_T = T(dt)
  half = dt_T / 2
  sb = buffers.scalar                                                            # ScalarBuffers, or nothing
  has_scalar = φ̂ !== nothing

  prepare!(generator, state, domain, dt)          # per-step forcing state advance

  # stage 1 — right-hand sides at the state between iterations, read from the cache (deposited by the previous
  # iteration's closing deposit; never recomputed). The assemblies consume the chart stage arrays — the negated Lamb
  # vector u×ω forms in the vorticity's, and the scalar flux in the velocity's — so those cached values are taken first.
  u = velocity_physical(cache)
  ω = vorticity_physical(cache)
  take_vorticity!(cache)
  has_scalar && take_velocity!(cache)
  velocity_rhs!(buffers.stage1, generator, û, u, ω, domain)                      # N̂_u,1
  if has_scalar
    scalar_rhs!(sb.stage1, generator, û, φ̂, u, scalar_physical(cache), domain;  # N̂_φ,1
                displaced_velocity_current = true)
  end

  # Predictors û*, φ̂*, and the corrector's integrating-factor rotations banked in the same visit.
  # Every use of a field's ℰ over the whole step is at the one substep Δt: the predictor combination
  # fuses with its rotation into one exponential pass, and ûₙ and N̂_u,1 are rotated here rather than
  # after stage 2 (neither is read by the stage-2 assembly, which works off the predictor). The
  # factor is never materialized — the fused exponential evaluates it per mode from its parameters.
  ℰ = velocity_integrating_factor(generator, dt)                                                             # E_ν parameters
  _exponential_update!(buffers.velocity_predictor_spectral, one(T), û, dt_T, buffers.stage1, domain, ℰ)  # û* ← E_ν(ûₙ + Δt N̂_u,1)
  _exponential_rotate!(buffers.stage1, domain, ℰ)                                                # E_ν N̂_u,1
  _exponential_rotate!(û, domain, ℰ)                                                             # E_ν ûₙ
  if has_scalar
    ℰφ = scalar_integrating_factor(generator, dt)                                                            # E_κ parameters
    _exponential_update!(sb.predictor_spectral, one(T), φ̂, dt_T, sb.stage1, domain, ℰφ)               # φ̂* ← E_κ(φ̂ₙ + Δt N̂_φ,1)
    _exponential_rotate!(sb.stage1, domain, ℰφ)                                                  # E_κ N̂_φ,1
    _exponential_rotate!(φ̂, domain, ℰφ)                                                          # E_κ φ̂ₙ
  end

  # stage 2 — right-hand sides at the predictor state. The cache slots are taken as the recovery
  # registers (epochs to scratch); `stage2` is the spectral scratch, written by the assembly just after.
  u_star, ω_star = take_velocity!(cache), take_vorticity!(cache)
  to_physical!(u_star, buffers.velocity_predictor_spectral, domain.transform_plans, buffers.stage2)
  vorticity_physical!(ω_star, buffers.velocity_predictor_spectral, domain, buffers.stage2)
  velocity_rhs!(buffers.stage2, generator, buffers.velocity_predictor_spectral, u_star, ω_star, domain)  # N̂_u,2
  if has_scalar
    φ_star = take_scalar!(cache)
    to_physical!(φ_star, sb.predictor_spectral, domain.transform_plans, sb.stage2)
    scalar_rhs!(sb.stage2, generator, buffers.velocity_predictor_spectral, sb.predictor_spectral,   # N̂_φ,2
                u_star, φ_star, domain; displaced_velocity_current = true)
  end

  # velocity update: ûₙ₊₁ = E_ν ûₙ + (Δt/2)(E_ν N̂_u,1 + N̂_u,2) — both rotated halves already banked
  combine!(û, one(T), û, half, buffers.stage1)                                             # ûₙ₊₁ += (Δt/2)(E_ν N̂_u,1 + N̂_u,2)
  combine!(û, one(T), û, half, buffers.stage2)

  # scalar update: φ̂ₙ₊₁ = E_κ φ̂ₙ + (Δt/2)(E_κ N̂_φ,1 + N̂_φ,2)
  if has_scalar
    combine!(φ̂, one(T), φ̂, half, sb.stage1)                                  # φ̂ₙ₊₁ += (Δt/2)(E_κ N̂_φ,1 + N̂_φ,2)
    combine!(φ̂, one(T), φ̂, half, sb.stage2)
  end

  finalize!(generator, state, domain)             # post-step forcing projections (e.g. VarianceRescaling)
  # Re-project the advanced STATE. Every stage's tendency is projected, but the state's own
  # divergence — injected at roundoff by the stage combinations — is damped only by exp(−νκ²Δt),
  # nearly nothing at the largest scales, and it compounds: measured in Float32 at 32³, |∇·u| grew
  # ×120 per 1500 steps, reaching 800×eps by step 2000. One in-place pointwise pass (the backend's
  # projection may alias destination and source) pins it at roundoff every step. Placed AFTER
  # finalize! so whatever a post-step forcing did to the state is covered too.
  helmholtz_projection!(û, û, domain.multipliers)
  # …and onto real-field spectra (decision 88, the twin of decision 61 for the second linear
  # constraint the discretisation does not hold by construction). The rfft layout stores both
  # members of a conjugate pair on the folded axis's zero plane; their anti-Hermitian part is
  # invisible to the inverse real transform — so the nonlinear term neither sees nor feeds it — is
  # damped only by νκ² at κ ≈ 1, and is AMPLIFIED by every forcing proportional to the field with
  # the same coefficient as the physical modes. From the transform's round-off floor it grew at
  # ≈ 0.26 per time unit and held all of k by t ≈ 70 while the physical field died (six Float32 seeds
  # at 96³). One O(N²) pass on one or two planes per field pins it at exactly zero every step; the
  # nonlinear term is decoupled from it, so once per step suffices and a stage-wise pass buys nothing.
  reality_projection!(û)
  has_scalar && reality_projection!(φ̂)
  advance_fields_epoch!(cache)                # the step advanced the fields — the cache goes stale
  # `state`, as the single home docstring says and as the in-place convention requires.
  # Both methods returned the bare `(û, φ̂)` tuple, so a hand-run loop written to the
  # documented shape — `state = step!(...)` — silently rebound `state` to a Tuple and the
  # next call failed on a type nothing in the docs had mentioned.
  return state
end


"""
    IFSSPRK3()

Integrating-factor strong-stability-preserving third-order Runge–Kutta of Shu & Osher (1988) — the SSPRK3 tableau, in exactly the stage arrangement of
TurTLE, the reference pseudospectral solver, so a code-to-code comparison against it shares the time
discretization. Choose it for that comparison; for everything else it and [`IFLowStorageRK3`](@ref)
are interchangeable — same order, same three right-hand-side evaluations, same two stage arrays per
field, and the same linear stability (every three-stage third-order explicit Runge–Kutta has
stability function ``R(z) = 1 + z + z^2/2 + z^3/6``, imaginary-axis limit ``\\sqrt{3}``), differing
only in the nonlinear error constants.

With ``\\mathcal{E}(\\delta t)`` the diffusive integrating factor over a span ``\\delta t`` (from the generator's
[`velocity_integrating_factor`](@ref GBGCloudPhysics.FieldGenerator.velocity_integrating_factor) /
[`scalar_integrating_factor`](@ref GBGCloudPhysics.FieldGenerator.scalar_integrating_factor);
applied per mode by the fused exponential convolution, never built as a field) and
``\\widehat{\\boldsymbol{N}}`` each field's right-hand side, one step of a field ``\\hat q`` is the
Shu–Osher convex-combination form, each term transported to its stage's time:

```math
\\begin{aligned}
\\hat q^{(1)} &= \\mathcal{E}(\\Delta t)\\bigl[\\hat q_n + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q_n)\\bigr], \\\\
\\hat q^{(2)} &= \\tfrac{3}{4} \\mathcal{E}(\\tfrac{\\Delta t}{2}) \\hat q_n
  + \\tfrac{1}{4} \\mathcal{E}(-\\tfrac{\\Delta t}{2})\\bigl[\\hat q^{(1)} + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q^{(1)})\\bigr], \\\\
\\hat q_{n+1} &= \\tfrac{1}{3} \\mathcal{E}(\\Delta t) \\hat q_n
  + \\tfrac{2}{3} \\mathcal{E}(\\tfrac{\\Delta t}{2})\\bigl[\\hat q^{(2)} + \\Delta t \\widehat{\\boldsymbol{N}}(\\hat q^{(2)})\\bigr],
\\end{aligned}
```

with abscissae ``c = (0, 1, \\tfrac{1}{2})``: the stages step forward to ``t_{n+1}``, back to the
midpoint, forward again. The velocity and scalar are advanced in lockstep, each with its own
diffusivity, and any forcing's post-step projection
([`project_forcing!`](@ref GBGCloudPhysics.FieldForcing.project_forcing!)) is applied after the third stage.

The cost is three nonlinear evaluations per step and two stage arrays per field — the stage state and
the right-hand-side stage array — the same count as `IFLowStorageRK3` (one pointwise pass fewer, since
no accumulator is transported by the integrating factor).

!!! note "The midpoint stage transports backward"
    At wavenumber magnitude ``\\kappa``, the ``\\mathcal{E}(-\\Delta t/2)`` factor is
    ``\\mathrm{e}^{+\\nu\\kappa^{2}\\Delta t/2}`` — a growing
    exponential, exact but amplifying at large ``\\nu\\kappa^{2}\\Delta t`` before the convex
    combination cancels it. Under an advective CFL step this exponent is small and the loss is
    roundoff-level; a run driven with a hand-fixed ``\\Delta t \\gg`` the advective step would
    amplify high-wavenumber roundoff instead. `IFLowStorageRK3`'s stages only ever transport
    forward and carry no such term.

# References
- Shu, C.-W. & Osher, S. (1988). [*Efficient implementation of essentially non-oscillatory shock-capturing schemes*](https://doi.org/10.1016/0021-9991%2888%2990177-5). *J. Comput. Phys.* 77, 439–471.
"""
struct IFSSPRK3 <: AbstractIntegrator end


function step!(::IFSSPRK3, state::ResolvedFields, generator::ResolvedGenerator,
               domain::Domain, buffers::IntegratorBuffers, cache::ObservablesCache, dt::Real)
  û, φ̂ = state.velocity_spectral, state.scalar_spectral
  T = field_scalar_type(û)
  dt_T = T(dt)
  s = buffers.stage1                                    # the STAGE STATE q⁽¹⁾, then q⁽²⁾ — where
  nl = buffers.nonlinear                                # IFLowStorageRK3 accumulates, this holds the
  sb = buffers.scalar                                   # stage; û stays at t_n until the last line
  has_scalar = φ̂ !== nothing

  prepare!(generator, state, domain, dt)          # per-step forcing state advance

  # ---- stage 1: N̂ at the deposited state; q⁽¹⁾ = E(Δt)(û + Δt N̂) ----
  u = velocity_physical(cache)                     # the deposited observables, deposited by the
  ω = vorticity_physical(cache)                    # previous iteration's closing deposit
  take_vorticity!(cache)                           # the assembly forms u×ω, the negated Lamb vector, in ω's stage array
  has_scalar && take_velocity!(cache)              # …and, with a scalar, the flux in u's stage array
  velocity_rhs!(nl, generator, û, u, ω, domain)
  if has_scalar
    φ = scalar_physical(cache)
    scalar_rhs!(sb.nonlinear, generator, û, φ̂, u, φ, domain; displaced_velocity_current = true)
  end
  ℰ_full = velocity_integrating_factor(generator, dt)
  _exponential_update!(s, one(T), û, dt_T, nl, domain, ℰ_full)                    # q⁽¹⁾, û untouched
  if has_scalar
    ℰφ_full = scalar_integrating_factor(generator, dt)
    _exponential_update!(sb.stage1, one(T), φ̂, dt_T, sb.nonlinear, domain, ℰφ_full)
  end

  # ---- stage 2: N̂ at q⁽¹⁾ (t_{n+1}); q⁽²⁾ = ¾ E(Δt/2) û + ¼ E(−Δt/2)(q⁽¹⁾ + Δt N̂) ----
  u, ω = take_velocity!(cache), take_vorticity!(cache)
  to_physical!(u, s, domain.transform_plans, nl)          # nl is spent — the preserving scratch
  vorticity_physical!(ω, s, domain, nl)
  velocity_rhs!(nl, generator, s, u, ω, domain)
  if has_scalar
    φ = take_scalar!(cache)
    to_physical!(φ, sb.stage1, domain.transform_plans, sb.nonlinear)
    scalar_rhs!(sb.nonlinear, generator, s, sb.stage1, u, φ, domain; displaced_velocity_current = true)
  end
  # The two terms carry DIFFERENT factors, so the combination cannot be one fused pass: transport
  # the stage term back a half step in place, form the transported t_n term in the spent nl, add.
  ℰ_back = velocity_integrating_factor(generator, -dt / 2)
  ℰ_half = velocity_integrating_factor(generator, dt / 2)
  _exponential_update!(s, one(T), s, dt_T, nl, domain, ℰ_back)                    # E(−Δt/2)(q⁽¹⁾+Δt N̂)
  _exponential_update!(nl, T(3 // 4), û, zero(T), û, domain, ℰ_half)              # ¾ E(Δt/2) û
  combine!(s, T(1 // 4), s, one(T), nl)                                           # q⁽²⁾
  if has_scalar
    ℰφ_back = scalar_integrating_factor(generator, -dt / 2)
    ℰφ_half = scalar_integrating_factor(generator, dt / 2)
    _exponential_update!(sb.stage1, one(T), sb.stage1, dt_T, sb.nonlinear, domain, ℰφ_back)
    _exponential_update!(sb.nonlinear, T(3 // 4), φ̂, zero(T), φ̂, domain, ℰφ_half)
    combine!(sb.stage1, T(1 // 4), sb.stage1, one(T), sb.nonlinear)
  end

  # ---- stage 3: N̂ at q⁽²⁾ (the midpoint); û ← ⅓ E(Δt) û + ⅔ E(Δt/2)(q⁽²⁾ + Δt N̂) ----
  u, ω = take_velocity!(cache), take_vorticity!(cache)
  to_physical!(u, s, domain.transform_plans, nl)
  vorticity_physical!(ω, s, domain, nl)
  velocity_rhs!(nl, generator, s, u, ω, domain)
  if has_scalar
    φ = take_scalar!(cache)
    to_physical!(φ, sb.stage1, domain.transform_plans, sb.nonlinear)
    scalar_rhs!(sb.nonlinear, generator, s, sb.stage1, u, φ, domain; displaced_velocity_current = true)
  end
  _exponential_update!(s, one(T), s, dt_T, nl, domain, ℰ_half)                    # E(Δt/2)(q⁽²⁾+Δt N̂)
  _exponential_update!(û, T(1 // 3), û, zero(T), û, domain, ℰ_full)               # ⅓ E(Δt) û
  combine!(û, one(T), û, T(2 // 3), s)
  if has_scalar
    ℰφ_full = scalar_integrating_factor(generator, dt)
    ℰφ_half = scalar_integrating_factor(generator, dt / 2)
    _exponential_update!(sb.stage1, one(T), sb.stage1, dt_T, sb.nonlinear, domain, ℰφ_half)
    _exponential_update!(φ̂, T(1 // 3), φ̂, zero(T), φ̂, domain, ℰφ_full)
    combine!(φ̂, one(T), φ̂, T(2 // 3), sb.stage1)
  end

  finalize!(generator, state, domain)             # post-step forcing projections (e.g. VarianceRescaling)
  # Same rationale as IFLowStorageRK3 (decision 61): the stage tendencies are projected, the state's
  # own roundoff divergence is not, and it compounds — one in-place pass pins it every step.
  helmholtz_projection!(û, û, domain.multipliers)
  # …and onto real-field spectra (decision 88, the twin of decision 61 for the second linear
  # constraint the discretisation does not hold by construction). The rfft layout stores both
  # members of a conjugate pair on the folded axis's zero plane; their anti-Hermitian part is
  # invisible to the inverse real transform — so the nonlinear term neither sees nor feeds it — is
  # damped only by νκ² at κ ≈ 1, and is AMPLIFIED by every forcing proportional to the field with
  # the same coefficient as the physical modes. From the transform's round-off floor it grew at
  # ≈ 0.26 per time unit and held all of k by t ≈ 70 while the physical field died (six Float32 seeds
  # at 96³). One O(N²) pass on one or two planes per field pins it at exactly zero every step; the
  # nonlinear term is decoupled from it, so once per step suffices and a stage-wise pass buys nothing.
  reality_projection!(û)
  has_scalar && reality_projection!(φ̂)
  advance_fields_epoch!(cache)                # the step advanced the fields — the cache goes stale
  return state
end


# Per-scheme scratch — each scheme allocates exactly its working set; there is no `::AbstractIntegrator`
# fallback, so a scheme with no method here is a hard error (never a silent over-allocation).
# IFLowStorageRK3 uses stage1 + nonlinear; IFHeun uses stage1 + stage2 + velocity_predictor_spectral; each
# leaves the other scheme's registers `nothing`.
ScalarBuffers(::IFLowStorageRK3, domain::Domain) = ScalarBuffers(
  new_scalar_field_spectral(domain), nothing, nothing, new_scalar_field_spectral(domain),           # stage1, stage2, predictor_spectral, nonlinear
)
ScalarBuffers(::IFLowStorageRK4, domain::Domain) = ScalarBuffers(IFLowStorageRK3(), domain)
ScalarBuffers(::IFSSPRK3, domain::Domain) = ScalarBuffers(
  new_scalar_field_spectral(domain), nothing, nothing, new_scalar_field_spectral(domain),           # stage1, stage2, predictor_spectral, nonlinear
)
ScalarBuffers(::IFHeun, domain::Domain) = ScalarBuffers(
  new_scalar_field_spectral(domain), new_scalar_field_spectral(domain), new_scalar_field_spectral(domain), nothing,   # stage1, stage2, predictor_spectral, nonlinear
)

allocate_buffers(::IFLowStorageRK3, domain::Domain; scalar::Bool = false) = IntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1
  nothing,                                                # stage2 (IFHeun only)
  nothing,                                                # velocity_predictor_spectral (IFHeun only)
  new_vector_field_spectral(domain),                                # nonlinear
  scalar ? ScalarBuffers(IFLowStorageRK3(), domain) : nothing,
)

allocate_buffers(::IFLowStorageRK4, domain::Domain; scalar::Bool = false) = IntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1 — same 2N registers as RK3
  nothing,
  nothing,
  new_vector_field_spectral(domain),                                # nonlinear
  scalar ? ScalarBuffers(IFLowStorageRK4(), domain) : nothing,
)

allocate_buffers(::IFSSPRK3, domain::Domain; scalar::Bool = false) = IntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1 — the stage state q⁽¹⁾/q⁽²⁾
  nothing,                                                # stage2 (IFHeun only)
  nothing,                                                # velocity_predictor_spectral (IFHeun only)
  new_vector_field_spectral(domain),                                # nonlinear
  scalar ? ScalarBuffers(IFSSPRK3(), domain) : nothing,
)

allocate_buffers(::IFHeun, domain::Domain; scalar::Bool = false) = IntegratorBuffers(
  new_vector_field_spectral(domain),                                # stage1
  new_vector_field_spectral(domain),                                # stage2
  new_vector_field_spectral(domain),                                # velocity_predictor_spectral
  nothing,                                                # nonlinear (every other scheme)
  scalar ? ScalarBuffers(IFHeun(), domain) : nothing,
)


# The closing deposit's spectral working space is a stage register that is dead once the step closes
# (and, before the first step, merely zeroed): `nonlinear` for IFLowStorageRK3, `stage2` for IFHeun —
# each consumed into its update before `step!` returns.
_recovery_scratch(buffers::IntegratorBuffers) =
  buffers.nonlinear === nothing ? buffers.stage2 : buffers.nonlinear
_recovery_scratch(sb::ScalarBuffers) =
  sb.nonlinear === nothing ? sb.stage2 : sb.nonlinear


# `deposit!(cache, state, domain, buffers)` — the field form of the package's generic `deposit!`
# (its docstring is the home, in `Generator`): close the step by depositing the field-derived
# observables — the velocity, vorticity and (when carried) scalar recoveries in physical
# representation, then the maximum-speed reduction — into `cache`, each slot recorded at the current
# fields epoch. Every recovery is work the next iteration's first stage would have done anyway. The
# particle form, `deposit!(cache, tracers, u; traversal)`, is in `Particles`; the run form
# `deposit!(sim)` in `SimulationRun`. Returns `cache`.
function deposit!(cache::ObservablesCache, state::ResolvedFields, domain::Domain,
                  buffers::IntegratorBuffers)
  # A scalar-carrying state paired with a scalar-less cache used to deposit the velocity and the
  # vorticity and simply SKIP the scalar — leaving no slot to read, no error, and a run whose scalar
  # is never observed. The pairing is a construction mistake, so it is named here rather than
  # discovered later as a missing-slot throw from an accessor.
  # Only this direction is checked. The reverse — a cache slot no state fills — is already caught
  # when the iteration closes, as an undeposited slot; this one is the silent one, because a skipped
  # deposit leaves nothing behind to notice.
  state.scalar_spectral === nothing || cache.scalar_physical !== nothing ||
    throw(ArgumentError("this state carries a passive scalar but the cache has no scalar slot to " *
                        "receive it, so the scalar would be evolved and never observed. Build the " *
                        "cache with `scalar = true`."))
  # …and the same mispairing on the buffers leg: `allocate_buffers` defaults to `scalar = false`,
  # so the hand-assembled route reaches the scalar recovery with no scalar scratch and used to die
  # as a MethodError inside a private helper, naming nothing the caller typed.
  state.scalar_spectral === nothing || cache.scalar_physical === nothing || buffers.scalar !== nothing ||
    throw(ArgumentError("this state and cache carry a passive scalar but the `IntegratorBuffers` " *
                        "were built without one, so the scalar cannot be recovered for the " *
                        "deposit. Build the buffers with `allocate_buffers(scheme, domain; " *
                        "scalar = true)`."))
  u = take_velocity!(cache)
  to_physical!(u, state.velocity_spectral, domain.transform_plans, _recovery_scratch(buffers))
  deposit_velocity!(cache)
  ω = take_vorticity!(cache)
  vorticity_physical!(ω, state.velocity_spectral, domain, _recovery_scratch(buffers))
  deposit_vorticity!(cache)
  if state.scalar_spectral !== nothing && cache.scalar_physical !== nothing
    φ = take_scalar!(cache)
    to_physical!(φ, state.scalar_spectral, domain.transform_plans, _recovery_scratch(buffers.scalar))
    deposit_scalar!(cache)
  end
  deposit_max_speed!(cache, max_speed(u))
  return cache
end


"""
    recommended_cfl(scheme, domain)

A conservative advective-CFL (Courant–Friedrichs–Lewy) ceiling ``C_{\\mathrm{CFL}}`` for the scheme
`scheme` on the [`Domain`](@ref) `domain`, for a timestep
``\\Delta t = C_{\\mathrm{CFL}} \\Delta x / \\max_{\\boldsymbol{x}}\\lvert\\boldsymbol{u}\\rvert``,
with ``\\Delta x = L/N`` the grid spacing, ``L`` the box side and ``N`` the grid points per
axis.

The advective eigenvalues of the dealiased system are imaginary, of magnitude up to
``\\kappa_{\\max}^{\\mathrm{ret}}\\sup\\lvert\\boldsymbol{u}\\rvert``, with ``\\kappa_{\\max}^{\\mathrm{ret}}`` the highest
wavenumber the dealiasing keeps — a rate. Stability needs that rate times the
step, which once ``\\Delta t`` is substituted is ``C_{\\mathrm{CFL}} \\kappa_{\\max}^{\\mathrm{ret}}\\Delta x``, to
stay inside the scheme's imaginary-axis stability limit ``y_{\\mathrm{s}}``, a pure number.

Two loosenesses sit in that estimate and they pull in opposite directions. The speed in the
denominator is [`max_speed`](@ref GBGCloudPhysics.FieldObservables.max_speed), a maximum over grid
points, so the continuum supremum between them can be larger — making the computed step too long.
Against it, the eigenvalue bound over-estimates the true spectral radius, since not every mode
carries the peak speed — making the ceiling too small. They are independent, so the second is not
guaranteed to cover the first, which is why the base ceiling carries a margin.

That base is calibrated for the ``2/3`` rule, where ``\\kappa_{\\max}^{\\mathrm{ret}}\\Delta x = 2\\pi/3 \\approx 2.09``.
For [`IFLowStorageRK3`](@ref) the limit ``y_{\\mathrm{s}} = \\sqrt{3}`` gives
``C_{\\mathrm{CFL}} \\lesssim 0.83``, taken conservatively as ``0.5``; [`IFSSPRK3`](@ref) shares
that ``0.5`` exactly, every three-stage third-order explicit scheme having the same stability
function; [`IFLowStorageRK4`](@ref) scales it by the ratio of imaginary-axis extents,
``y_{\\mathrm{s}} \\approx 3.34`` against ``\\sqrt{3}``, rounded down to ``0.96``.
[`IFHeun`](@ref) is imaginary-axis unstable (``y_{\\mathrm{s}} = 0``, relying on viscous
damping), which makes the formula degenerate: its ``0.25`` is an empirical margin rather than a
computed limit.

The base is then scaled by the domain's dealiasing: a strategy that keeps modes to a higher
``\\kappa_{\\max}^{\\mathrm{ret}}`` (e.g. [`HouLi`](@ref GBGCloudPhysics.FieldDomain.HouLi), out to the
Nyquist wavenumber) takes a proportionally smaller step,
``C_{\\mathrm{CFL}} \\propto 1/\\kappa_{\\max}^{\\mathrm{ret}}``. That scaling applies to every scheme's base,
`IFHeun`'s empirical one included: for a computed base it is the geometry of the retained band; for
the empirical base it is an extrapolation in the same proportion, not a derived limit — and the
scaled value is only as trustworthy as its base. This is the value [`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation) uses;
override `cfl` for a specific run.

!!! warning "The IFHeun margin does not know the viscosity"
    This function takes no ``\\nu``, by design — a CFL ceiling is a property of the scheme and the
    grid — but `IFHeun`'s margin is the one value that depends on a quantity it cannot see.
    The same `0.25` is returned at every Reynolds number while the viscous damping it rests on
    weakens as ``\\nu`` falls. No code-level guard exists — adding one would give a grid-and-scheme
    property a physics argument. The practical course at high Reynolds number is to prefer
    `IFLowStorageRK3`, whose ceiling has no such dependence, or to pass an explicit `cfl` and
    verify stability directly: the run's energy must stay bounded over a trial stretch.
"""
function recommended_cfl end

# The base (2/3-calibrated) advective-CFL ceiling per scheme — internal; the public `recommended_cfl`
# corrects it for the domain's dealiasing band.
#
# NO `::AbstractIntegrator` FALLBACK, matching `allocate_buffers` on the same supertype: a scheme
# that has not declared its stability limit gets a hard error, not a number. The fallback that stood
# here returned 0.3, which is not a conservative choice — it sits ABOVE `IFHeun`'s 0.25 — so a new
# scheme with a tighter limit would have been handed too large a timestep silently, and 0.3 appeared
# in no docstring or doc page a reader could check it against. A stability limit is a property of the
# scheme, so the scheme states it or the run refuses to guess.
_base_cfl(::IFHeun) = 0.25
_base_cfl(::IFLowStorageRK3) = 0.5
# Same 0.5 as IFLowStorageRK3, and not by coincidence: every three-stage third-order explicit RK has
# the SAME stability function R(z) = 1 + z + z²/2 + z³/6, so the imaginary-axis limit √3 is shared
# and the advective ceiling with it.
_base_cfl(::IFSSPRK3) = 0.5
# Scaled from RK3's 0.5 by the imaginary-axis extents: 0.5 · y_s(CK)/√3 = 0.5 · 3.3407/1.7321,
# rounded DOWN — the ceiling stays conservative the same way the others are.
_base_cfl(::IFLowStorageRK4) = 0.96

# Scale the base ceiling by the active dealiasing: factor = (2/3)/f, f the retained Nyquist fraction
# (2/3 for TwoThirds ⇒ unchanged, 1 for HouLi ⇒ ×2/3, since it keeps modes to Nyquist).
recommended_cfl(scheme::AbstractIntegrator, domain::Domain) =
  _base_cfl(scheme) * (2 // 3) / _retained_nyquist_fraction(domain.dealiasing)


# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display (the convention is stated once, at `SimulationDomain`'s display section). A register set
# is its leading register through the field library's `show` (grid, element type, storage), the
# names of the registers it holds — the set is the scheme's signature, `stage1, nonlinear` for the
# low-storage schemes against `stage1, stage2, velocity_predictor_spectral` for `IFHeun` — and the
# scalar set riding along, through its own display, or `no scalar` — the closing deposit refuses a
# scalar state whose buffers carry none.

_registers(buffers, names) = join((String(n) for n in names if !isnothing(getfield(buffers, n))), ", ")

Base.show(io::IO, buffers::ScalarBuffers) =
  print(io, "ScalarBuffers(", buffers.stage1, ", registers ",
        _registers(buffers, (:stage1, :stage2, :predictor_spectral, :nonlinear)), ")")

function Base.show(io::IO, buffers::IntegratorBuffers)
  print(io, "IntegratorBuffers(", buffers.stage1, ", registers ",
        _registers(buffers, (:stage1, :stage2, :velocity_predictor_spectral, :nonlinear)))
  isnothing(buffers.scalar) ? print(io, ", no scalar") : print(io, ", scalar ", buffers.scalar)
  print(io, ")")
end


end # module FieldPropagator
