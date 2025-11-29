# Development tips

On this page, we provide tips and guidelines for developing `GBGCloudPhysics.jl`. They are meant to ensure long-term maintainability of the package. Although in a short-term perspective it is better to keep moving and have something instead of nothing, it is worthwhile to eventually rewrite your code in a clear and standardized way.

For an in-depth view, see [Julia Style guide.](https://docs.julialang.org/en/v1/manual/style-guide/)

## General points

Aim for a code that is self-explanatory without comments. For that

* Prefer full, descriptive names, especially in the public API, see [Naming and Unicode](##Naming and Unicode).
* Keep notation as close as possible to our notes and papers.
* Divide the code: prefer short, purpose-focused functions and modules.
* Write expressive, compact code that can be grasped at a glance..
* Avoid [side-effects](https://en.wikipedia.org/wiki/Side_effect_(computer_science)) and [mutability.](https://en.wikipedia.org/wiki/Immutable_object) Knowledge of [functional programming](https://en.wikipedia.org/wiki/Functional_programming) helps a lot in writing predictable and bug-free code.


## Formatting

* I use 2 spaces for indentation. We can negotiate this, since standard Julia style is 4 spaces.
* We operate with long mathematical formulas and long descriptive names. This can often result in quite long code lines. I prefer not to break them, big monitors are quite cheap nowadays.


## Naming and Unicode

### General naming

* Functions, constants and variables: `lowercase` or `lowercase_with_underscores`.
* Types and modules: `CamelCase`.
* Naming should be consistent across the package and follow terminology of our notes and papers.
* Prefer full, descriptive names, especially in the public API. For example, `thermodynamic_parameters` instead of `thermo_prms`.
* Abbreviations in public API are fine when they are standard (we use them in our papers), like `LWC` instead of `liquid_water_content`.
* Functions that mutate their arguments must be named with `!`, `iterate!(state)`, per [Julia bang convention.](https://docs.julialang.org/en/v1/manual/style-guide/#bang-convention)

### Unicode

Julia allows for an easy Unicode input via tab completion of LaTeX-like abbreviations. See [Unicode Input](https://docs.julialang.org/en/v1/manual/unicode-input/) documentation for the full list of supported symbols. General points:

* Use Unicode to mirror the notation we use in our notes and papers.
* Use Unicode for Greek letters, e.g. `ϰ` instead of `kappa`.
* As of now, I avoid using subscripts, e.g. I prefer `τ_u` instead of `τᵤ`. However, I can use superscripts for powers `r²` instead of `r_squared` or `r2`.
* You can name a variable with any string if you use `var`, e.g. `var"⟨C_w ∣ s_w⟩"`.


## Docstrings

We use [docstrings](https://docs.julialang.org/en/v1/manual/documentation/) to generate [API documentation](api.md) with [`Documenter.jl`:](https://documenter.juliadocs.org/stable/)

* Every exported entity requires a docstring.
* Describe what the interface does and how to call it, not how it is implemented.

## Working with GitHub

The general workflow is the following. From the root of your repo:

* Pull to syncronize with what other people did
```console
git pull
```
* Add all the changes you made, make a commit with your comment and push the changes to GitHub:
```console
git add -A && git commit -m "You descriptive comment" && git push
```

If you are updating the documentation, it is useful first to see that it compiles fine:
```console
julia docs/make.jl
```
Before running `julia docs/make.jl`, you might need to instantiate the environment. For that in the `docs/` directory, launch `julia` and do

```julia
] activate .
] instantiate
```

## Using AI

Use AI for everything you can, but check its job. Further, you might want to consciously maintain and develop your own recognizable style both for technical writing and programming.

## Performance tips

As a rule of thumb, avoid [premature optimization:](https://en.wikipedia.org/wiki/Program_optimization#When_to_optimize) you should first write something that works, and only then optimize what is needed.

Julia has a page on [its performance tips,](https://docs.julialang.org/en/v1/manual/performance-tips/) but I would highlight two main considerations:

* Don't use global variables and [wrap your code inside functions.](https://docs.julialang.org/en/v1/manual/performance-tips/#Performance-critical-code-should-be-inside-a-function) [Write functions, not just scripts.](https://docs.julialang.org/en/v1/manual/style-guide/#Write-functions,-not-just-scripts)
* Don't forget that Julia stores multidimensional arrays in column-major order. That means [iterating over the first index is the fastest.](https://docs.julialang.org/en/v1/manual/performance-tips/#Memory-management-and-arrays)