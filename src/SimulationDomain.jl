# SimulationDomain — the discretized, periodic box a DNS lives on: the grid, the real–Fourier
# layout, the transform plans, the spectral multipliers, and the lazy per-mode kernels (|k|² and the
# dealias mask — compressed symbols, never materialized as arrays; decision 38).
# Reusable and read-only; precision and backend enter here (element_type / array_family) and flow
# everywhere from here. The concrete frame is `FixedDomain` (fixed, orthogonal, unsheared); a sheared
# (Rogallo) frame is deferred (ARCHITECTURE §7). Field-sized allocators (new_vector_field_spectral, …) build
# scratch fields sized to the domain.

"""
    SimulationDomain

The discretized periodic box a direct numerical simulation lives on — the reusable, read-only
frame, a cube:
- [`FixedDomain`](@ref) — the fixed, unsheared box (grid, transform plans, spectral multipliers,
  and the squared-wavenumber ``\\lvert\\boldsymbol{\\kappa}\\rvert^2`` and dealias kernels, evaluated
  per mode, with ``\\boldsymbol{\\kappa}`` the wavevector).
- [`DealiasingStrategy`](@ref) — the aliasing-control strategy, [`TwoThirds`](@ref), [`HouLi`](@ref), or
  [`PhaseShift`](@ref), and the two band limits it sets, [`max_retained_wavenumber`](@ref) and
  [`max_resolved_wavenumber`](@ref).
- [`new_vector_field_spectral`](@ref), [`new_vector_field_physical`](@ref),
  [`new_scalar_field_spectral`](@ref), [`new_scalar_field_physical`](@ref),
  [`new_tensor_field_spectral`](@ref), [`new_tensor_field_physical`](@ref) — the field allocators
  (a zeroed field of the named kind and representation, on the domain's backend and element type).
- [`truncate_to_band!`](@ref) — apply the dealias kernel to a field in spectral representation, in place.

Every field built on the domain takes its element type and storage backend. Its HDF5 form is written
by [`write_domain`](@ref) and read by [`read_domain`](@ref).
"""
module SimulationDomain

using GBGPeriodicFields

export FixedDomain,
       new_vector_field_spectral, new_vector_field_physical, new_scalar_field_spectral, new_scalar_field_physical,
       new_tensor_field_spectral, new_tensor_field_physical,
       truncate_to_band!, DealiasingStrategy, TwoThirds, HouLi, PhaseShift,
       max_retained_wavenumber, max_resolved_wavenumber, write_domain, read_domain

# ── Dealiasing strategies ────────────────────────────────────────────────────────────────────────
# How the aliasing of the quadratic nonlinearity is controlled. Each strategy builds the `domain.dealias`
# kernel (applied by `truncate_to_band!`/`convolve!`) and declares the Nyquist fraction it keeps energetic,
# which sets the advective-CFL ceiling (see `recommended_cfl`).

"""
    DealiasingStrategy

A dealiasing strategy says how the aliasing of the quadratic nonlinearity is controlled. A [`FixedDomain`](@ref) is built
with one; it fixes the `domain.dealias` kernel and, through
[`recommended_cfl`](@ref GBGCloudPhysics.Propagator.recommended_cfl), the advective-CFL
ceiling. They come in two families: a *mask* strategy
acts on the assembled quadratic product alone; a *shift* strategy also changes how it is
evaluated. The concrete strategies are [`TwoThirds`](@ref) (the sharp ``2/3`` rule, a mask),
[`HouLi`](@ref) (the smooth Hou–Li filter, a mask), and [`PhaseShift`](@ref) (the half-cell shift-average, a shift,
truncated spherically at ``\\tfrac{2\\sqrt{2}}{3}\\kappa_{\\mathrm{Ny}}``, with
``\\kappa_{\\mathrm{Ny}} = \\tfrac{N}{2}\\cdot\\tfrac{2\\pi}{L}`` the Nyquist wavenumber of ``N`` points per side of
length ``L``). The
[`DNS`](@ref GBGCloudPhysics.Generator.DNS) model's keyword constructor defaults to `TwoThirds`.
"""
abstract type DealiasingStrategy end

"""
    TwoThirds()

The sharp isotropic ``2/3``-rule truncation of Orszag (1971).
It keeps the modes of wavenumber magnitude
``\\kappa \\le \\kappa_{\\max} = \\tfrac{2}{3}\\kappa_{\\mathrm{Ny}}`` and zeroes the rest, where
``\\kappa_{\\mathrm{Ny}} = \\tfrac{N}{2}\\cdot\\tfrac{2\\pi}{L}`` is the Nyquist wavenumber of ``N``
points per side of length ``L``, and ``\\kappa_{\\max}`` the [resolved-band](@ref max_resolved_wavenumber) limit, which a sharp cutoff makes the [retained](@ref max_retained_wavenumber) limit too. It dealiases
the quadratic nonlinearity exactly, with the narrowest retained band of the three and no taper to evaluate.

# References
- Orszag, S. A. (1971). [*On the elimination of aliasing in finite-difference schemes by filtering high-wavenumber components*](https://doi.org/10.1175/1520-0469%281971%29028%3C1074:OTEOAI%3E2.0.CO;2). *J. Atmos. Sci.* 28, 1074.
"""
struct TwoThirds <: DealiasingStrategy end

"""
    HouLi(; order = 36, strength = nothing, materialized = false)

The smooth spectral filter of Hou & Li (2007). Each mode is multiplied
by the transfer function
``\\exp\\bigl(- \\texttt{strength} (\\kappa/\\kappa_{\\mathrm{Ny}})^{\\texttt{order}}\\bigr)``,
applied isotropically in the wavenumber magnitude ``\\kappa``, with
``\\kappa_{\\mathrm{Ny}} = \\tfrac{N}{2}\\cdot\\tfrac{2\\pi}{L}`` the Nyquist wavenumber of ``N`` points per
side of length ``L``. It keeps more
modes than the ``2/3`` rule but only *damps* aliasing rather than removing it exactly — a
stabilization.

Because the filter retains energy out to the Nyquist wavenumber it takes a proportionally smaller
CFL step than the ``2/3`` rule — handled automatically by
[`recommended_cfl`](@ref GBGCloudPhysics.Propagator.recommended_cfl).

# Arguments
- `order = 36` — the sharpness of the spectral roll-off; higher is closer to a sharp cutoff.
- `strength = nothing` — the damping at the Nyquist mode, which is multiplied by
  ``\\mathrm{e}^{-\\texttt{strength}}``. By default it is chosen for the domain's element type as
  ``-\\log`` of its machine epsilon — ``\\approx 36`` for
  `Float64`, ``\\approx 16`` for
  `Float32` — so the Nyquist mode always damps to that
  precision's machine epsilon; pass a value to override.
- `materialized = false` — how the filter is *applied*, a memory-for-compute choice with no effect
  on the numbers. `false` keeps the filter as a closed-form radial symbol re-evaluated per mode in
  every traversal of the spectral array, with no stored array. `true` evaluates the same expression
  once into a stored coefficient array — one resident complex array of spectral-mode size (``\\approx 17`` MB at
  ``128^3`` `Float64`, ``\\approx 135`` MB at ``256^3``) — that each traversal then merely reads. Because
  the coefficients are the same expression evaluated once, the two settings advance a run
  bit-identically.

With `materialized = false`, every traversal recomputes the filter's exponential and power per mode;
`materialized = true` makes that an array read, but the integrating factor's exponential is still
computed per mode, so only part of the cost is recovered. Prefer `true` when compute is the scarce resource, `false` when memory is.

!!! note "Retained is not resolved"
    The filter keeps every mode energetic ([`max_retained_wavenumber`](@ref) is the Nyquist), but
    applying it every step of length ``\\Delta t`` adds a damping rate
    ``\\texttt{strength} (\\kappa/\\kappa_{\\mathrm{Ny}})^{\\texttt{order}}/\\Delta t`` that
    overtakes the viscous rate ``\\nu\\kappa^{2}``, ``\\nu`` the kinematic viscosity, near ``0.8 \\kappa_{\\mathrm{Ny}}`` at the
    default `order`; beyond that, mode amplitudes are set by the filter, not by Navier–Stokes.
    The resolution criterion ``\\kappa_{\\max}\\eta``, with ``\\eta`` the Kolmogorov microscale, therefore uses
    [`max_resolved_wavenumber`](@ref), which is ``\\tfrac{4}{5} \\kappa_{\\mathrm{Ny}}`` under
    this strategy whatever the `order` — not the Nyquist (its docstring scopes the convention).

# References
- Hou, T. Y. & Li, R. (2007). [*Computing nearly singular solutions using pseudo-spectral methods*](https://doi.org/10.1016/j.jcp.2007.04.014). *J. Comput. Phys.* 226, 379–397.

# Fields
The plain constructor `HouLi(order, strength, materialized)` takes the three fields directly:
- `order` — the exponent of the spectral roll-off.
- `strength` — the damping at the Nyquist mode, or `nothing` for the element-type default described
  above.
- `materialized` — whether the filter is stored coefficientwise rather than re-evaluated per mode.
"""
struct HouLi <: DealiasingStrategy
  order::Int
  strength::Union{Float64, Nothing}
  materialized::Bool
end
HouLi(; order::Integer = 36, strength::Union{Real, Nothing} = nothing,
        materialized::Bool = false) =
  HouLi(Int(order), isnothing(strength) ? nothing : Float64(strength), materialized)

"""
    PhaseShift()

Phase-shift dealiasing, after Patterson & Orszag (1971) with the spherical truncation of
Rogallo (1981), assembles each quadratic nonlinear term on the grid and on a half-cell-displaced
grid, averages the two, and truncates spherically at
``\\kappa_{\\max} = \\tfrac{\\sqrt{2}}{3}N\\cdot\\tfrac{2\\pi}{L} = \\tfrac{2\\sqrt{2}}{3}\\kappa_{\\mathrm{Ny}}``
(with ``\\kappa_{\\mathrm{Ny}} = \\tfrac{N}{2}\\cdot\\tfrac{2\\pi}{L}`` the Nyquist wavenumber of ``N`` points
per side of length ``L``, and ``\\kappa_{\\max}`` the resolved-band limit, which a sharp cutoff makes the
retained limit too).

The half-cell average cancels the aliasing images that wrap in an odd number of axes — the spurious
spectral replicas the under-resolved quadratic product folds back into the resolved band — and the
spherical cutoff removes the surviving two-axis images. It dealiases the quadratic exactly while
keeping the resolved band out to
``\\tfrac{2\\sqrt{2}}{3}\\kappa_{\\mathrm{Ny}} \\approx 0.94 \\kappa_{\\mathrm{Ny}}`` — a factor ``\\sqrt{2}``
further than the [`TwoThirds`](@ref) rule's ``\\tfrac{2}{3}\\kappa_{\\mathrm{Ny}}``
(``\\approx 2.8\\times`` the modes in the retained sphere).

Use it when the modes between ``\\tfrac{2}{3}\\kappa_{\\mathrm{Ny}}`` and ``\\approx 0.94\\kappa_{\\mathrm{Ny}}``,
which the two-thirds rule discards, are worth the price: a second nonlinear-term transform per
time-integration stage (``2\\times`` the transforms) and the second evaluation's storage (a field-sized
array in spectral representation per phase-shifted term). Because it retains energy out to
``\\tfrac{2\\sqrt{2}}{3}\\kappa_{\\mathrm{Ny}}`` it takes a proportionally smaller advective-CFL step
than the ``2/3`` rule — handled automatically by
[`recommended_cfl`](@ref GBGCloudPhysics.Propagator.recommended_cfl).

!!! note "A half-cell shift attenuates the Nyquist mode"
    A half-cell displacement cannot translate the Nyquist mode of a real field — a displacement
    ``h_a`` along axis ``a``, of grid spacing ``\\Delta x_a = L/N``, *attenuates* it by
    ``\\cos(\\pi h_a/\\Delta x_a)``, which vanishes at half a cell. The spherical
    cutoff at ``\\tfrac{2\\sqrt{2}}{3}\\kappa_{\\mathrm{Ny}} < \\kappa_{\\mathrm{Ny}}`` leaves no
    Nyquist content to mistranslate.

# References
- Patterson, G. S. & Orszag, S. A. (1971). [*Spectral calculations of isotropic turbulence: efficient removal of aliasing interactions*](https://doi.org/10.1063/1.1693365). *Phys. Fluids* 14, 2538–2541.
- Rogallo, R. S. (1981). [*Numerical experiments in homogeneous turbulence*](https://ntrs.nasa.gov/citations/19810022965). NASA TM-81315. *(No DOI.)*
"""
struct PhaseShift <: DealiasingStrategy end

# The fraction of the Nyquist wavenumber a strategy keeps energetic — the retained band, which sets
# κ_max for the advective-CFL and bounds where seeding/forcing can put energy.
_retained_nyquist_fraction(::TwoThirds) = 2 // 3
_retained_nyquist_fraction(::HouLi) = 1 // 1
# Phase-shift keeps the spherical band to κ_max = √2·N/3·(2π/L) = (2√2/3)·κ_Ny (Rogallo).
_retained_nyquist_fraction(::PhaseShift) = 2 * sqrt(2) / 3

# The fraction of the Nyquist wavenumber a strategy RESOLVES — the band whose dynamics is genuine
# Navier–Stokes, the resolution criterion's κ_max (decision 82). For the sharp strategies the two
# fractions coincide (inside a sharp cutoff nothing is damped). Hou–Li's per-step filter is an extra
# damping rate strength·(κ/κ_Ny)^order/dt that crosses the viscous rate νκ² at
# κ/κ_Ny = (νκ_Ny²dt/strength)^(1/(order-2)); the 1/34 power (order 36) pins that crossover near
# 0.8 across any sane ν, dt, and strength — hence a constant 4/5 convention (also TurTLE's),
# not a per-run solve.
_resolved_nyquist_fraction(::TwoThirds) = 2 // 3
_resolved_nyquist_fraction(::HouLi) = 4 // 5
_resolved_nyquist_fraction(::PhaseShift) = 2 * sqrt(2) / 3


"""
    FixedDomain(; grid_points_per_axis, side_length, dealiasing, element_type,
                array_family, fft_flags = nothing, fft_timelimit = Inf)

The discretized periodic box a direct numerical simulation lives on — the reusable, read-only
frame: a cube of side length `side_length` [m] sampled with `grid_points_per_axis` points along
each axis, holding everything the pseudospectral method needs on that box. The side is physics:
the volume the number concentrations fill and, with the forcing's band, the largest eddy. The grid
is an accuracy setting.

# Arguments
Every argument is a keyword; the five naming the box are required:
- `grid_points_per_axis` — grid points ``N`` along each axis (the box is ``N^{3}``).
- `side_length` — the physical side length ``L`` [m] (the box is ``[0,L)^{3}``).
- `dealiasing` — the dealiasing strategy: [`TwoThirds`](@ref) (the sharp ``2/3`` rule) and [`HouLi`](@ref)
  (the smooth Hou–Li filter) apply [`truncate_to_band!`](@ref) as a coefficientwise multiply, while
  [`PhaseShift`](@ref) averages a half-cell-displaced evaluation (exact, keeping a fuller band at
  ``2\\times`` the transforms). It controls the aliasing of the quadratic nonlinearity and sets the
  advective-CFL ceiling through
  [`recommended_cfl`](@ref GBGCloudPhysics.Propagator.recommended_cfl).
- `element_type` — the real element type of every field, `Float64` or `Float32` (GPU-friendly);
  the run's element type.
- `array_family` — the storage backend: `Array` (CPU) or `CuArray` / `ROCArray` (GPU).
- `fft_flags = nothing`, `fft_timelimit = Inf` — the FFT planner's flag and its time limit [s],
  forwarded to the transform plans (`FieldTransformPlans`).
  On the CPU the default is FFTW's instant `ESTIMATE` heuristic, which can
  mis-plan single-precision transforms (several times slower than a timed plan); for a long CPU run pass `FFTW.MEASURE`, whose plan search is paid once. The GPU FFT libraries take no planner flag, so on a
  GPU backend the setting is inert.

# Examples

The first builds a 19.2 cm box with 3 mm cells; the second keeps a wider band on the same grid:

```julia
domain = FixedDomain(; grid_points_per_axis = 64, side_length = 0.192,
                       dealiasing = TwoThirds(), element_type = Float64,
                       array_family = Array)

wide = FixedDomain(; grid_points_per_axis = 64, side_length = 0.192,
                     dealiasing = HouLi(), element_type = Float64,
                     array_family = Array)
```

!!! note "Nothing here defaults"
    The grid, the box, the aliasing control, the precision and the storage backend are each a
    decision about the run; the keyword constructor
    [`DNS(; grid_points_per_axis, side_length, …)`](@ref GBGCloudPhysics.Generator.DNS)
    still takes the grid and the box, and defaults the rest: `TwoThirds()`, `Float64` and `Array`.

# Fields
The types below are [`GBGPeriodicFields`](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl)
objects, documented there.
- `grid`, `layout` — the `Grid3D` and its
  `RealFourierLayout` memory layout.
- `transform_plans` — the real-to-complex
  `FieldTransformPlans`,
  one pair for every field whatever its tensor order: the plans transform one component and are
  applied per component, so the velocity, the scalar, and the rank-2 strain tensor all use
  this one object.
- `multipliers` — the
  `FieldSpectralMultipliers`,
  the spectral first-derivative operators.
- `squared_wavenumber_kernel` — ``\\lvert\\boldsymbol{\\kappa}\\rvert^{2}``, ``\\boldsymbol{\\kappa}`` the
  wavevector, as a `RadialKernel` evaluated per mode from the multipliers, with no array allocated
  (in spectral representation ``-\\nabla^{2}`` acts as multiplication by it): the weight that turns a
  Parseval sum into a mean-square-gradient (Dirichlet-energy) sum.
- `unit_kernel` — the constant weight ``1``, evaluated per mode the same way: the identity weight that lets a plain
  variance join a multi-weight fused reduction (one traversal answering several weighted sums at
  once), since for a field ``f`` the inner product ``\\langle f, 1\\cdot f\\rangle`` is the mean square — the variance of a
  mean-zero field.
- `array_family` — the array family (`Array` /
  `CuArray` / `ROCArray`) the run's arrays live in — a type,
  not an array.
- `dealias`, `dealiasing` — the dealias kernel (a `SpectralKernel`,
  evaluated per mode when used, never
  stored as an array) and the [`DealiasingStrategy`](@ref) that built it.
"""
struct FixedDomain{G, L, TP, M, SK, UK, D, DS, SF}
  grid::G
  layout::L
  transform_plans::TP              # ONE rank-blind plan pair (PF decision 76) — every field, every rank
  multipliers::M
  squared_wavenumber_kernel::SK    # |κ|² as a lazy RadialKernel — the Dirichlet-energy weight for `weighted_inner`
  unit_kernel::UK                  # the constant-1 weight, same lazy form — lets a variance join a fused multi-weight reduction
  dealias::D                       # isotropic low-pass kernel (compressed, per-mode), built by `dealiasing`
  dealiasing::DS                   # the DealiasingStrategy that built `dealias` (TwoThirds / HouLi / PhaseShift)
  array_family::SF               # the array family (`Array`, `CuArray`, `ROCArray`) — a TYPE, not an array:
                                   # what the allocators hand PF's family-taking constructors (PF decision 74)
end


_unit_symbol(κ²) = one(κ²)


function FixedDomain(; grid_points_per_axis::Integer, side_length::Real,
                       dealiasing::DealiasingStrategy,
                       element_type::Type{T},
                       array_family,
                       fft_flags = nothing, fft_timelimit::Real = Inf) where {T<:AbstractFloat}
  N = Int(grid_points_per_axis)
  L = T(side_length)
  N > 0 || throw(ArgumentError("`grid_points_per_axis` must be positive, got $N"))
  isfinite(L) && L > 0 || throw(ArgumentError("`side_length` must be a positive, finite length [m], got $side_length"))
  grid = Grid3D((N, N, N), (L, L, L))
  layout = RealFourierLayout()

  # ONE plan pair serves every field since PF's decision 76 made the plans rank-blind: they
  # transform a single component and are applied per component, so the velocity (3), the scalar (1)
  # and the strain tensor (9) share this object. Built from the array family and the grid alone
  # (PF decision 93): the planner plans on one-component arrays of its own, so a timed planner
  # (`MEASURE`) clobbers nothing of the run's, and no template field is built here for it.
  # `nothing` leaves the planner flag to the field library's own default (FFTW's ESTIMATE), which
  # takes a flag value, never `nothing` (PF decision 103).
  planner_flag = fft_flags === nothing ? (;) : (; fft_flags)
  transform_plans = FieldTransformPlans(array_family, grid; layout, planner_flag...,
                                        fft_timelimit = Float64(fft_timelimit))
  # The multipliers from the array family and the grid alone (PF decision 94): no template field.
  multipliers = FieldSpectralMultipliers(array_family, grid; layout)
  # |κ|² as the identity radial symbol — evaluated per mode from the multipliers' axis arrays, so it
  # occupies no field (the stored |κ|² arrays this frame once carried are gone with PF's decision 60).
  squared_wavenumber_kernel = radial_kernel(identity, multipliers)
  # The constant-1 symbol under the same lazy form, so a whole-field variance can ride the SAME
  # fused traversal as its weighted siblings (inner(f, f) and weighted_inner(f, unit) agree to
  # rounding, not to the last bit). A named function, not a closure: the kernel's type is then a constant
  # across constructions, which keeps every downstream specialization stable.
  unit_kernel = radial_kernel(_unit_symbol, multipliers)
  dealias = _build_dealias(dealiasing, multipliers, N, L, T)

  return FixedDomain(grid, layout, transform_plans, multipliers, squared_wavenumber_kernel, unit_kernel, dealias, dealiasing, array_family)
end


# Build the `domain.dealias` kernel for a strategy — each a compressed radial kernel (a symbol of
# |κ|², evaluated per mode), so no strategy stores a field of coefficients.
# Both sharp strategies keep a ball of radius (retained fraction)·κ_Ny. This is that radius, in the
# grid's element type: what `max_retained_wavenumber` reports and κ_max·η is computed from. Which modes
# the ball holds is not decided by comparing with it, since it is rounded — see `_build_dealias` below.
_cutoff_wavenumber(strategy, N, L, ::Type{T}) where {T} =
  T(_retained_nyquist_fraction(strategy)) * T(N / 2) * T(2π / L)

# The resolved cutoff, likewise in the grid's element type, from the resolved fraction.
_resolved_wavenumber(strategy, N, L, ::Type{T}) where {T} =
  T(_resolved_nyquist_fraction(strategy)) * T(N / 2) * T(2π / L)


# Both sharp masks keep the CLOSED ball — boundary shell included — and that is EXACT for this
# formulation, not an oversight. The textbook worry: at cutoff N/3, a product of two boundary modes
# can alias back into the ball (N/3 + N/3 → −N/3). Expanded for THIS discretization, the only pair
# whose image lands inside the ball is the axis self-pair (N/3,0,0)+(N/3,0,0) — every other boundary
# pair either does not wrap past Nyquist or lands outside the mask — and that image is a PURE
# GRADIENT (the single-mode Lamb vector is −∇(|u|²/2), since u·∇u vanishes for one mode, and its alias stays gradient-shaped), which
# the Leray projection annihilates exactly; the scalar's aliased flux is transverse to its
# wavevector, so the divergence kills it the same way. Demonstrated against a 2N zero-padded oracle
# at N = 12 (3|N, every stored boundary mode populated): the closed ball matches to 1.5e-16 ON the
# boundary shell — the regression test pins it. A strict edge (√(N²−1)/3, after TurTLE) was tried
# 2026-08-23 and REVERTED: it buys no exactness here and shrinks the band; the references cut
# strictly below for their own formulations. PhaseShift's closed ball at √2·N/3 is likewise
# oracle-exact — the shift-average cancels the single-alias images outright.
#
# Which modes the ball holds is settled in integers (HT's). A mode is (2π/L)·n with n an integer vector,
# so the ball is |n|² ≤ f²N²/4, f the retained fraction. On a 3|N grid some modes lie exactly on it, and
# comparing |κ|² with the squared cutoff, each rounded on its own, dropped them in Float32. The mask's
# edge therefore lies halfway between the last |n|² kept and the next integer, where no mode is.
_retained_shell_squared(::TwoThirds, N) = N^2 ÷ 9        # f = 2/3
_retained_shell_squared(::PhaseShift, N) = 2N^2 ÷ 9      # f = 2√2/3

_build_dealias(strategy::Union{TwoThirds, PhaseShift}, multipliers, N, L, ::Type{T}) where {T} =
  spectral_cutoff(multipliers, T(2π / L) * sqrt(T(_retained_shell_squared(strategy, N)) + T(0.5)))

function _build_dealias(strategy::HouLi, multipliers, N, L, ::Type{T}) where {T}
  # The smooth filter is a closed-form radial symbol; the closure captures VALUES only (a captured
  # `Type` is not a bitstype and a GPU launch rejects it — PF's radial-kernel contract).
  inverse_nyquist = one(T) / T((N / 2) * (2π / L))
  strength = T(isnothing(strategy.strength) ? -log(eps(T)) : strategy.strength)
  order = strategy.order
  kernel = radial_kernel(k2 -> exp(-strength * (sqrt(k2) * inverse_nyquist)^order), multipliers)
  # `materialized` trades one resident spectral scalar for the per-mode exp/power chain every
  # pass would otherwise re-evaluate (decision 84); the stored coefficients are the SAME closure
  # evaluated once, so the materialized and the lazy kernel advance a run bit-identically.
  return strategy.materialized ? materialize_kernel(kernel) : kernel
end


# Internal: the element type is the grid's own — PF's family-taking constructors state that contract — and
# the backend is the stored family, so no borrowed array stands witness for either (the
# `_reference`/`_blank` composition this replaces read a multipliers axis vector off-label; PF
# decision 74 closed it at the source).
_real_type(domain::FixedDomain) = eltype(domain.grid.domain_size)



"""
    max_retained_wavenumber(domain)

The highest wavenumber magnitude `domain` (a [`FixedDomain`](@ref)) keeps energetic — the dealiasing
cutoff, the limit of the *retained* band

```math
\\kappa_{\\max}^{\\mathrm{ret}} = f_{\\mathrm{ret}} \\frac{N}{2} \\frac{2\\pi}{L},
```

with ``N`` the grid points per side, ``L`` the domain side, ``f_{\\mathrm{ret}}`` the retained-Nyquist
fraction of the [`DealiasingStrategy`](@ref) (``2/3`` for `TwoThirds`, ``1`` for `HouLi`,
``\\tfrac{2\\sqrt{2}}{3}`` for `PhaseShift`). For the sharp-cutoff strategies, `TwoThirds` and `PhaseShift`, the cutoff sits strictly
below the grid Nyquist ``\\tfrac{N}{2}\\tfrac{2\\pi}{L}`` — they zero the modes above it each
step. `HouLi` is the exception its ``f_{\\mathrm{ret}} = 1`` implies: it zeroes nothing, damping
modes progressively as they approach the Nyquist (to machine epsilon there), so its retained band is
the whole representable band.

Retained is not resolved: a mode can carry energy while its dynamics is dominated by the filter
rather than by Navier–Stokes — [`max_resolved_wavenumber`](@ref) bounds the trusted band. The
retained cutoff is the one for everything that must see every energetic mode: the advective-CFL
step ([`recommended_cfl`](@ref GBGCloudPhysics.Propagator.recommended_cfl)), the
random initial velocity field's warning on its spectrum's peak
([`random_solenoidal_velocity_spectral!`](@ref GBGCloudPhysics.State.random_solenoidal_velocity_spectral!)),
and each forcing's check of the wavenumber band it drives against it.
"""
function max_retained_wavenumber(domain::FixedDomain)
  N = field_physical_shape(domain.grid, Val(0))[1]
  L = domain.grid.domain_size[1]
  # The radius of the closed ball whose modes `_build_dealias` keeps, in the grid's element type.
  return _cutoff_wavenumber(domain.dealiasing, N, L, typeof(L))
end


"""
    max_resolved_wavenumber(domain)

The highest wavenumber magnitude whose dynamics `domain` (a [`FixedDomain`](@ref)) resolves as
genuine Navier–Stokes — the *resolved*-band limit

```math
\\kappa_{\\max}^{\\mathrm{res}} = f_{\\mathrm{res}} \\frac{N}{2} \\frac{2\\pi}{L},
```

with ``N`` the grid points per side, ``L`` the domain side, ``f_{\\mathrm{res}}`` the resolved-Nyquist
fraction of the [`DealiasingStrategy`](@ref) (``2/3`` for `TwoThirds`, ``4/5`` for `HouLi`,
``\\tfrac{2\\sqrt{2}}{3}`` for `PhaseShift`). This is the ``\\kappa_{\\max}`` of the resolution
criterion ``\\kappa_{\\max}\\eta`` — with ``\\eta`` the Kolmogorov (dissipation) microscale — that a
run is set up to meet.

For the sharp-cutoff strategies, `TwoThirds` and `PhaseShift`, resolved and retained coincide, since a sharp cutoff damps no mode.
Under `HouLi` they differ, because the filter, applied every time step of length ``\\Delta t``, acts as an
extra damping rate
``\\texttt{strength} (\\kappa/\\kappa_{\\mathrm{Ny}})^{\\texttt{order}}/\\Delta t``, with
``\\texttt{strength}`` and ``\\texttt{order}`` the parameters of `HouLi` of those names and ``\\kappa_{\\mathrm{Ny}} = \\tfrac{N}{2}\\cdot\\tfrac{2\\pi}{L}`` the Nyquist wavenumber of ``N`` points per side. This rate overtakes
the viscous rate ``\\nu\\kappa^{2}`` (``\\nu`` the kinematic viscosity, ``\\kappa`` the wavenumber
magnitude) near ``0.8 \\kappa_{\\mathrm{Ny}}`` at the default `order = 36`; beyond it the dynamics is
the filter's, and the energy there is numerical residue.

The ``4/5`` value is a convention, but a robust one: the crossover scales as the
``1/(\\texttt{order} - 2)``-th power — the ``1/34``-th at the default — of
``\\nu \\kappa_{\\mathrm{Ny}}^{2} \\Delta t/\\texttt{strength}``, so it stays near ``0.8`` for
any practical viscosity, timestep, and filter strength. The convention is pinned to the default
order: a `HouLi` built with another ``\\texttt{order}`` still reports ``\\tfrac{4}{5}``, which overstates the
resolved range at a lower order (the crossover moves inward) and understates it at a higher one.
"""
function max_resolved_wavenumber(domain::FixedDomain)
  N = field_physical_shape(domain.grid, Val(0))[1]
  L = domain.grid.domain_size[1]
  return _resolved_wavenumber(domain.dealiasing, N, L, typeof(L))
end


"""
    new_vector_field_spectral(domain)

Allocate a single zeroed vector field in spectral representation on the [`FixedDomain`](@ref) `domain`'s backend and element type.
"""
new_vector_field_spectral(domain::FixedDomain) =
  (f = VectorFieldSpectral(domain.array_family, domain.grid; layout = domain.layout);
   fill!(field_data(f), zero(eltype(field_data(f)))); f)


"""
    new_vector_field_physical(domain)

Allocate a single zeroed vector field in physical representation on the [`FixedDomain`](@ref) `domain`'s backend and element type.
"""
new_vector_field_physical(domain::FixedDomain) =
  (f = VectorFieldPhysical(domain.array_family, domain.grid; layout = domain.layout);
   fill!(field_data(f), zero(eltype(field_data(f)))); f)


"""
    new_scalar_field_spectral(domain)

Allocate a single zeroed scalar field in spectral representation on the [`FixedDomain`](@ref) `domain`'s backend and element type.
"""
new_scalar_field_spectral(domain::FixedDomain) =
  (f = ScalarFieldSpectral(domain.array_family, domain.grid; layout = domain.layout);
   fill!(field_data(f), zero(eltype(field_data(f)))); f)


"""
    new_scalar_field_physical(domain)

Allocate a single zeroed scalar field in physical representation on the [`FixedDomain`](@ref) `domain`'s backend and element type.
"""
new_scalar_field_physical(domain::FixedDomain) =
  (f = ScalarFieldPhysical(domain.array_family, domain.grid; layout = domain.layout);
   fill!(field_data(f), zero(eltype(field_data(f)))); f)


"""
    new_tensor_field_spectral(domain)

Allocate a single zeroed second-order tensor field in spectral representation on the [`FixedDomain`](@ref) `domain`'s backend and element type.
"""
new_tensor_field_spectral(domain::FixedDomain) =
  (f = TensorFieldSpectral(domain.array_family, domain.grid; layout = domain.layout);
   fill!(field_data(f), zero(eltype(field_data(f)))); f)


"""
    new_tensor_field_physical(domain)

Allocate a single zeroed second-order tensor field in physical representation on the [`FixedDomain`](@ref) `domain`'s backend and element type.
"""
new_tensor_field_physical(domain::FixedDomain) =
  (f = TensorFieldPhysical(domain.array_family, domain.grid; layout = domain.layout);
   fill!(field_data(f), zero(eltype(field_data(f)))); f)


"""
    truncate_to_band!(field, domain)

Apply the dealias kernel `domain.dealias` — `domain` a [`FixedDomain`](@ref) — to
`field` in place, controlling the quadratic nonlinearity's aliasing. The kernel is what the
[`DealiasingStrategy`](@ref) built: the sharp ``2/3`` cutoff ([`TwoThirds`](@ref), exact dealiasing),
the smooth [`HouLi`](@ref) filter (which only damps aliasing), or the spherical
``\\tfrac{2\\sqrt{2}}{3}\\kappa_{\\mathrm{Ny}}`` truncation ([`PhaseShift`](@ref)), with
``\\kappa_{\\mathrm{Ny}} = \\tfrac{N}{2}\\cdot\\tfrac{2\\pi}{L}`` the Nyquist wavenumber of ``N`` points per side of length ``L``. The `field` is a vector or
scalar field in spectral representation. It returns `field`.

!!! note "This function truncates; under PhaseShift that is half the dealiasing"
    For `TwoThirds` this call is the whole of it; for `HouLi` the taper damps the aliases rather than
    removing them. Under `PhaseShift` it is only the second half — a product assembled without the
    displaced-evaluation average stays aliased, so a hand-built assembly must pair the two as the
    [`DNSGenerator`](@ref GBGCloudPhysics.Generator.DNSGenerator) does.
"""
truncate_to_band!(field, domain::FixedDomain) = convolve!(field, field, domain.dealias)



# ————————————————————————————————————————————————————————————————————————————————————————————————
# Display. Every concrete type of the package shows itself, on the field library's two-form
# convention (PF decision 82): the two-argument `show` is ONE self-delimiting line, `Type(body)`,
# the form containers, string interpolation, and error messages reach; the three-argument
# `MIME"text/plain"` form is the REPL's and may spend lines. The body carries what a check REFUSES
# on — two objects a constructor would reject together must render differently — in the one
# vocabulary `name value`, spelling a size `32×32×32` and a count `500 points`; the `name = value`
# form is reserved for a display that IS the constructor call (`HouLi(order = 24)`, which round-trips).
# A nested field-library object prints through its own `show`, so a domain, a state, or a buffer
# set never restates the grid the library already spells. NOTHING here reads an element: a display
# holds under `allowscalar(false)`, and never touches a device array. The gate is `test/display.jl`.

# The constructor call, printing only what departs from the defaults — `HouLi()` at the defaults.
function Base.show(io::IO, strategy::HouLi)
  default = HouLi()
  parts = String[]
  strategy.order == default.order || push!(parts, "order = $(strategy.order)")
  strategy.strength === default.strength || push!(parts, "strength = $(strategy.strength)")
  strategy.materialized == default.materialized || push!(parts, "materialized = $(strategy.materialized)")
  print(io, "HouLi(", join(parts, ", "), ")")
end

# The one-line form carries what a run refuses on: the grid (size, extent, element type — the
# library's spelling) and the array family, which a run checks a state against before adopting it
# (and a tracer set against the array family alone), and the dealiasing strategy, which decides
# what assembly working storage a generator is built with. The REPL form adds the resolved wavenumber the
# strategy leaves — the one number the resolution checks (κ_max·η) read a strategy through —
# beside the grid and strategy it derives from.
Base.show(io::IO, domain::FixedDomain) =
  print(io, "FixedDomain(", domain.grid, ", ", domain.dealiasing, ", ", nameof(domain.array_family), ")")

function Base.show(io::IO, ::MIME"text/plain", domain::FixedDomain)
  print(io, "FixedDomain")
  print(io, "\n  grid        ", domain.grid)
  print(io, "\n  dealiasing  ", domain.dealiasing, ", max_resolved_wavenumber ", max_resolved_wavenumber(domain))
  print(io, "\n  storage     ", nameof(domain.array_family))
end



# ————————————————————————————————————————————————————————————————————————————————————————————————

# ————————————————————————————————————————————————————————————————————————————————————————————————
# The HDF5 pair: generics here, methods in the package's HDF5 extension, loaded with the HDF5 package
# (HT's arrangement).

"""
    write_domain(parent, name, domain)

Write the [`FixedDomain`](@ref) `domain` under `parent` (an open HDF5 file or group) as one HDF5
group named `name`: its defining parameters — the grid points per axis, the side length, the
element type and the dealiasing strategy with its settings — and never the transform plans,
wavenumbers or kernels, which [`read_domain`](@ref) rebuilds. It is available once the `HDF5` package is loaded;
opening and closing the file is the caller's. It returns the created group.

# Arguments
- `parent` — the open HDF5 file or group written into.
- `name` — the name of the group.
- `domain` — the `FixedDomain` written.
"""
function write_domain end

"""
    read_domain(parent, name; array_family = Array) -> FixedDomain

Rebuild the [`FixedDomain`](@ref) that [`write_domain`](@ref) wrote under `parent` as the group
`name`, through the ordinary constructor, on the storage backend `array_family`: the backend is
the reader's to name, so a file written on one loads on any other. A group that `write_domain` did
not write, or that a newer version of the package wrote, is refused with an `ArgumentError`.
It is available once the `HDF5` package is loaded.

# Arguments
- `parent` — the open HDF5 file or group read from.
- `name` — the name of the group.
- `array_family` — the storage backend the domain is built on, `Array` by default.
"""
function read_domain end

end # module SimulationDomain
