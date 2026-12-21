# To GBGStreamingStatistics: `density` is not inferred

Status: approved by the owner on 2026-12-21, sent to the GBGStreamingStatistics session the same day;
fixed there the same day at `ede6195` on `master` (`density` and its standard errors inferred in
every form, checked by its new `test/inference.jl`), not yet released: v0.1.0 does not carry it.
Open until GBGCloudPhysics moves to the release that does and lowers `KDE_ESTIMATE_BYTES` to the
new measurement; then this file is deleted. Found by GBGCloudPhysics' allocation audit (`test/allocations.jl`, RULE.TEST.ALLOC_ZERO) at
GBGStreamingStatistics v0.1.0 (the registry's release); the body of
`density(summary::Histogram1D, xs::AbstractVector; …)` is identical at the head of `master`, `1991059`.

## The problem

The compiler cannot infer what `density` returns. On a `Histogram1D{Float64, Vector{UInt64},
Matrix{Float64}}`, `Base.return_types` gives `Any` for every form tried:

| call | inferred |
|---|---|
| `density(h, xs; h = b)`, `xs` a `StepRangeLen{Float64}`, `b::Float64` | `Any` |
| `density(h, xs; h = b, normalize = false)` | `Any` |
| `density(h, xs)` | `Any` |
| `density(h, x::Float64; h = b)` | `Any` |
| `_normalization_constant(h; degree = 0, h = b, adaptive = false, …)` | `Any` |

The value returned is a `Vector{Float64}`; only its type is lost.

## Why

`code_warntype` on the vector form's body (`MarginalDensity.jl:576–630`) shows two causes:

1. **Boxed captures.** `n`, `hh`, `counts` and `centers` are assigned in three branches (the
   `start !== nothing` branch, the asymmetric-kernel branch, the main path) and captured by the
   comprehensions' closures (`[_kde_h(counts, centers, n, x, kernel, hh) for x in xs]`, …). A
   captured variable assigned more than once is put in a `Core.Box`, typed `Any`: the warntype lists
   `n@_28`, `hh@_27`, `counts@_26` as `Core.Box`, and `fxs`, `h_j`, `geometric_mean` as `Any`.
2. **The recursion of the `normalize` branch.** It calls `density` again, so `Z` and `fxs` there are
   `Any`, and with them the `fxs ./ Z` it returns.

## What it costs a caller

Every caller gets an `Any`, so whatever it does next with the result is resolved at run time. In
GBGCloudPhysics the conditional-rate closure builds its rate tables from three readouts in one loop
(`src/Generator.jl:1367–1370`, 64 query points, two phases per estimate). Measured on 2026-12-21:
that loop allocates about 10 kB per table, about 1,200 of the 3,413 allocations one closure estimate
makes. Rebuilt on its own, it takes 11 µs per table with the readouts untyped and 0.09 µs typed:
about 22 µs per estimate, roughly 1 % of the estimate's 1.78 ms.

SS's own allocation audit does not catch it: its bound for the readouts (3 KiB per query point plus
16 B per bin) admits the boxes.

## Suggested fix

- Give each branch its own function (or a `let` block), so no variable a comprehension captures is
  assigned after it, or more than once.
- Compute the `normalize` branch without calling `density` recursively, for example by evaluating
  the unnormalized readout in a separate function and dividing.
- A check in the same commit: `@inferred` on `density` in the forms above (and the other readouts,
  such as `conditional_mean`, whose inference GBGCloudPhysics did not check).

No value changes.

## To reproduce

```julia
import GBGStreamingStatistics as SS
h = SS.Histogram1D(-1.0, 1.0, 256); SS.observe!(h, randn(1000) ./ 4)
xs = range(-1.0, 1.0, length = 64)
Base.return_types((s, x, b) -> SS.density(s, x; h = b), (typeof(h), typeof(xs), Float64))   # Any[Any]
```

## Also observed, not requested

The rest of the closure's allocations (376 kB per estimate at 256 bins and 64 query points) are
fresh histograms and readout arrays, by design, and small arrays in `local_fit` at every query point
(`LocalPolynomial.jl:29`, `:51`, `:56`: the moments, the normal-equation matrix and its solve;
about 1,500 allocations per estimate). Their cost in GBGCloudPhysics is small (garbage collection
0–0.4 % of a step), and its audit bounds them at their measured size. This is not a request; it is
here only so SS can see what its readouts cost a caller.

## What GBGCloudPhysics does when it lands

Nothing to change in its code. Its allocation bound for one closure estimate
(`KDE_ESTIMATE_BYTES` in `test/allocations.jl`) is lowered to the new measured size, about 22 kB
smaller.
