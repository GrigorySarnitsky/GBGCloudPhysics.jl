# To GBGStreamingStatistics: the histograms' short constructors are not inferred

Status: approved by the owner on 2026-12-21, sent to the GBGStreamingStatistics session the same day;
open. Found by GBGCloudPhysics' allocation audit after it moved to v0.1.1 (`14f6ae8`, which carries
the `density` fix of the earlier request); `src/Histograms.jl` is unchanged at the head of `master`.

## The problem

The constructors without an array family do not infer their storage types. `Base.return_types` at
v0.1.1:

| call | inferred |
|---|---|
| `Histogram1D(lo, hi, n)`, `lo, hi::Float64`, `n::Int` | `Histogram1D{Float64, C, M} where {C<:Vector, M<:Matrix}` |
| `Histogram1D(lo, hi, n; accumulator_type = Float64)` | the same |
| `Histogram2D(lo_x, hi_x, n_x, lo_y, hi_y, n_y)` | `Histogram2D{Float64, C, M} where {C<:Vector, M<:Matrix}` |
| `Histogram1D(Array, lo, hi, n)` | `Histogram1D{Float64, Vector{UInt64}, Matrix{Float64}}`, concrete |
| `_zeroed(Array, UInt64, (256,))` | `Vector{UInt64}`, concrete |

The array-family form and `_zeroed` infer; only the short form loses the types.

## Why

The short forms (`Histograms.jl:147` and `:357`) pass `accumulator_type` and `count_type` on to the
array-family form as keywords. These are typed `::Type{<:AbstractFloat}` and `::Type{<:Real}`, with
no type parameter of their own. Julia does not specialize a method on a `Type` argument unless the
signature binds it to a type parameter (`::Type{A} … where {A}`), so inside the short form's keyword
body their values are unknown, and so is the element type of the arrays `_zeroed` builds from them.

## What it costs a caller

A histogram of unknown concrete type makes every readout on it resolve at run time. In
GBGCloudPhysics the closure builds `Histogram1D(lo, hi, nbins)` and `Histogram2D(…)` once per estimate.
The bandwidth read off them is then inferred as `Any`, the phase's `density(…; h)` with it, and
its `conditional_mean(…; h)` as an abstract `Vector`. The loop that builds the rate tables from those readouts
(`src/Generator.jl:1367–1370`) allocates about 1,200 times per estimate, about 20 kB. Measured on
v0.1.0, with the same loop untyped: about 22 µs per estimate, roughly 1 % of its 1.78 ms. Not
re-measured on v0.1.1.

## Suggested fix

- Bind the type keywords to type parameters in both forms of both constructors, for example
  `accumulator_type::Type{A} = Float64, count_type::Type{C} = UInt64` with `where {A <: AbstractFloat, C <: Real}`,
  or have the short form call the array-family form positionally.
- Check it in the same commit: `@inferred` on every exported constructor, in the short form and the
  array-family form, with and without the type keywords. The new `test/inference.jl` covers the
  readouts but not the constructors.

No value changes.

## To reproduce

```julia
import GBGStreamingStatistics as SS
Base.return_types(SS.Histogram1D, (Float64, Float64, Int))          # not concrete
Base.return_types(SS.Histogram1D, (Type{Array}, Float64, Float64, Int))  # concrete
```

## What GBGCloudPhysics does when it lands

Nothing in its code. Once a release carries the fix, it lowers `KDE_ESTIMATE_BYTES` in
`test/allocations.jl` to the new measurement and raises its compatibility floor to that release.
