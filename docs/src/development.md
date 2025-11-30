# Development tips

On this page, we provide tips and guidelines for developing `GBGCloudPhysics.jl`. They are meant to ensure long-term maintainability of the package. In the short term it is often better to keep moving and have something instead of nothing, but in the long term it is worthwhile to rewrite your code in a clear and standardized way.

For an in-depth view, see the [Julia style guide](https://docs.julialang.org/en/v1/manual/style-guide/).

```@contents
Pages = ["development.md"]
```

## General points

Aim for code that is self-explanatory without comments. To achieve this:

* Prefer full, descriptive names, especially in the public API; see [Naming and Unicode](@ref).
* Keep notation as close as possible to our notes and papers.
* Divide the code: prefer short, purpose-focused functions and modules.
* Write expressive, compact code that can be grasped at a glance.
* Avoid [side effects](https://en.wikipedia.org/wiki/Side_effect_(computer_science)) and [mutability](https://en.wikipedia.org/wiki/Immutable_object) in high-level logic. Local, controlled mutation is fine in performance-critical inner loops. Knowledge of [functional programming](https://en.wikipedia.org/wiki/Functional_programming) helps a lot in writing predictable and bug-free code.

## Formatting

* We use 2 spaces for indentation, even though the standard Julia style is 4 spaces.
* We work with long mathematical formulas and long descriptive names. This often results in long code lines. We generally prefer not to break them; wide monitors are common nowadays.

## Naming and Unicode

### General naming

* Functions, constants, and variables: `lowercase` or `lowercase_with_underscores`.
* Types and modules: `CamelCase`.
* Naming should be consistent across the package and follow the terminology of our notes and papers.
* Prefer full, descriptive names, especially in the public API. For example, `thermodynamic_parameters` instead of `thermo_prms`.
* Abbreviations in the public API are fine when they are standard (we use them in our papers), like `LWC` instead of `liquid_water_content`.
* Functions that mutate their arguments must be named with `!`, e.g. `iterate!(state)`, per the [Julia bang convention](https://docs.julialang.org/en/v1/manual/style-guide/#bang-convention).

### Unicode

Julia supports easy Unicode input via tab completion of LaTeX-like abbreviations. See the [Unicode input](https://docs.julialang.org/en/v1/manual/unicode-input/) documentation for the full list of supported symbols. General points:

* Use Unicode to mirror the notation we use in our notes and papers.
* Use Unicode for Greek letters, e.g. `κ` instead of `kappa`.
* We currently avoid using subscripts, e.g. we prefer `τ_u` instead of `τᵤ`. However, we do use superscripts for powers, e.g. `r²` instead of `r_squared` or `r2`.
* You can define identifiers with (almost) arbitrary names using [`var"name"`,](https://docs.julialang.org/en/v1/base/base/#var%22name%22) e.g. `var"⟨C_w ∣ s_w⟩"`. This style is helpful for mirroring notation, but is better reserved for internal code, not public API.

## Docstrings

We use [docstrings](https://docs.julialang.org/en/v1/manual/documentation/) to generate [API documentation](api.md) with [`Documenter.jl`](https://documenter.juliadocs.org/stable/):

* Every exported entity requires a docstring.
* Describe what the interface does and how to call it, not how it is implemented.
* For entities that implement a specific physical relation, include the corresponding formula in $\LaTeX$ (see [Documenter's LaTeX reference](https://documenter.juliadocs.org/stable/man/latex/#latex_syntax)) together with an appropriate literature reference with [DOI](https://en.wikipedia.org/wiki/Digital_object_identifier) link.

See [reference for Markdown](https://docs.julialang.org/en/v1/stdlib/Markdown/) used by `Documenter.jl`.

## Working with GitHub

The general workflow is as follows. From the root of your repository:

* Pull to synchronize with what other people did:
  ```console
  git pull
  ```
* Add all the changes you made, make a commit with your comment, and push the changes to GitHub:
  ```console
  git add -A && git commit -m "Your descriptive comment" && git push
  ```

If you are updating the documentation, it is useful first to check that it builds:

```console
julia docs/make.jl
```

Before running `julia docs/make.jl`, you might need to instantiate the environment. For that, in the `docs/` directory, launch `julia` and do

```julia
] activate .
] instantiate
```

## Using AI

Use AI wherever it helps, but always check its output. At the same time, consciously maintain and develop your own recognizable style, both for technical writing and for programming.

## Performance tips

As a rule of thumb, avoid [premature optimization](https://en.wikipedia.org/wiki/Program_optimization#When_to_optimize): first write something that works, and only then optimize what is actually needed.

Julia has a page on [its performance tips](https://docs.julialang.org/en/v1/manual/performance-tips/), but as a bare minimum we highlight two considerations (assuming you already write most of your code in small, [pure](https://en.wikipedia.org/wiki/Pure_function) functions):

* Do not use global variables; wrap your code inside functions. See also [“Write functions, not just scripts”](https://docs.julialang.org/en/v1/manual/style-guide/).
* Remember that Julia stores multidimensional arrays in column-major order. That means iterating over the first index is cache-friendly and therefore fastest.