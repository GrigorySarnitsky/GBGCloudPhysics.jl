# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

GBGCloudPhysics.jl is a Julia package for simulating mixed-phase cloud microphysics (coexisting
water droplets and ice particles), developed in Gothenburg. It grew out of the research code behind
Sarnitsky et al., *Phys. Rev. Fluids* **10**, 053803 (2025) and the mixed-phase chamber
intercomparison (arXiv:2512.09915). It offers a classic **parcel model** and a family of stochastic
**Langevin statistical models** that add turbulent supersaturation fluctuations on top of the parcel.

## Direction — refactor in progress

A substantial refactor is underway. **Read `docs/ARCHITECTURE.md` before any structural or design change** — it is the spec and carries the decision log.

Target architecture in one breath: two orthogonal axes — a **`System`** (the representation-independent physical scenario: phases, their constitutive laws, reference state, environment) and a **`Model`** (the level of description, one rung of the ladder: ParcelModel → SLM/nSLM → DNS → LES) — over a **shared, representation-independent constitutive core** (pure per-particle laws: growth + composable Köhler/Kelvin/kinetic corrections). Laws **query** an air/particle state interface (so richer state — `(q_v, T)` air, ice habit, charge, chemistry — slots in later); particle state is **SoA, population-typed**. DNS/LES build on GBGPeriodicFields (the condensation kernel G = `interpolate`/`anterpolate`).

Until each rung is ported onto this core, the current `ParcelModel` / `StatisticalModel` code described below is **retained as the validated regression oracle** — it is not the target shape.

## Commands

Julia ≥ 1.10 (currently developed on 1.12). `Manifest.toml` is gitignored, so instantiate first.

- **Instantiate the package env:** `julia --project=. -e 'using Pkg; Pkg.instantiate()'`
- **Use it interactively:** `julia --project=.` then `using GBGCloudPhysics` (or `]activate .` from the REPL).
- **Build docs** (the only CI check): instantiate the docs env once — from `docs/`, run `julia`, then `]activate .` and `]instantiate` — then build with `julia --project=docs docs/make.jl`. `make.jl` activates `docs/` itself and deletes stray `.ipynb_checkpoints` before building.
- **Tests:** there is no test suite yet (no `test/`, no test dependency). The docstring `# Example` blocks are plain ` ```julia ` blocks (not `jldoctest`), so the doc build does **not** execute them; they also rely on `Plots`, `PGFPlotsX`, `LaTeXStrings`, and `TerminalLoggers`, which are *not* package dependencies — add them to a scratch environment to run an example as a smoke test.

CI (`.github/workflows/docs.yml`) only builds and deploys the docs on push to `master` and on PRs.

## Architecture

_This section describes the current, pre-refactor code — the porting **oracle**. The target architecture is in `docs/ARCHITECTURE.md`._

One top-level module `GBGCloudPhysics` (`src/GBGCloudPhysics.jl`) that `include`s and re-exports three submodules:

- **`Thermodynamics`** (`src/Thermodynamics.jl`) — physical constants (`R_a`, `c_p`, `ρ_w`, …) and thermodynamic relations as small functions of `(p, T)` / `(q_v, p, T)`: saturation vapor pressures `p_v_w`/`p_v_i`, latent heats `L_w`/`L_i`, diffusivities `ν`/`ϰ`, the supersaturation-equation coefficients `A_1`, `A_2_w`, `A_2_i`, `A_3_w`, `A_3_i`, `A_4`, and supersaturation conversions `s_w`/`s_i`/`q_v`. `thermodynamic_parameters(p_0, T_0, s_w_0)` evaluates all of these at reference (domain-averaged Oberbeck–Boussinesq) values and returns them as a `NamedTuple` — this is the base parameter set every model builds on.
- **`ParcelModel`** (`src/ParcelModel.jl`) — the classic adiabatic parcel model (ODE).
- **`StatisticalModel`** (`src/StatisticalModel.jl`) — the **Stationary Langevin Model (SLM)** and **Nonstationary Langevin Model (nSLM)** (SDEs). The single file holds both; they share helpers.

The patterns below cut across modules and matter most when refactoring:

### Two-step API: `*_parameters(...)` then `simulate_*(...)`
Each model exposes exactly two public functions. `*_parameters(; …)` takes keyword arguments of *physical quantities* and returns a `NamedTuple`; `simulate_*(; parameters, …)` takes that tuple plus solver controls and returns a solution object. Keep new models to this shape.

### Parameters flow as one merged `NamedTuple` `p`
`*_parameters` calls `thermodynamic_parameters(...)` for the base tuple and `merge`s in model-specific fields. This single `p` is threaded into every right-hand-side function (`get_*`, `∂ₜ*`, `drift_*!`, `diffusion_*!`) as the SciML parameter object, so RHS functions read everything (constants, coefficients, `n_w`, `n_i`, `τ`s, `ln_r_min`, …) off `p.<field>`. Add derived/precomputed quantities here, not inside the RHS.

### Supersaturation is reconstructed, not integrated
The parameters constructor precomputes an invariant `s_w_inv` (the conserved combination of mean supersaturation and condensed water/ice). `get_s_w`/`get_mean_s_w` then reconstruct the mean supersaturation at time `t` analytically from `s_w_inv`, the forcing `A_1 g u_vert t`, and the current condensation terms; `get_s_i` follows via `A_4`. **This is why `s_w` is not a state variable** in the ODE/SDE — the supersaturation equation has been integrated in closed form. Preserve this elimination if you rework a RHS.

### Radii are integrated in log-space with an evaporation cutoff
State holds `ln_r`; outputs exponentiate it. Growth `∂ₜln_r = A_3 · s · exp(−2·ln_r)` is forced to `0` once `ln_r ≤ ln_r_min` (i.e. `r ≤ r_min`, default `1e-8` m) — droplets/ice are then treated as evaporated/sublimated. The parcel model additionally takes a `stop_condition`: `:glaciation` (default) attaches a `DiscreteCallback` that `terminate!`s when the droplet radius reaches the cutoff, vs `:t_max`.

### SDE state layout (`ArrayPartition`) and RHS split
The Langevin models pack state into a `RecursiveArrayTools.ArrayPartition`:
SLM `u.x = (ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i)`; nSLM appends `fluct_s_w` — "empty tracers" with no condensed phase that sample the Eulerian supersaturation PDF. `drift_*!`/`diffusion_*!` mutate `du.x[k]` in place. SLM's diffusion amplitude is constant (`√(2σ_s_w²/τ_s_w)`); nSLM's is **dynamic**, `√(2·var(tracers)/τ_s_w)`. The nSLM has two closures selected by the `fast_condensation_model` kwarg of `simulate_nonstationary_langevin_model`: the full `drift_nSLM!` (conditional condensation rates via a `KernelDensity` KDE estimate of `⟨r | s_w'⟩`) and the linearized `drift_nSLM_fast!` (`linear_conditional_condensation_rate_factors`, a Gaussian-closure `⟨C' s_w'⟩/⟨s_w'²⟩`).

### Callable solution structs
`ParcelModelSolution`, `StationaryLangevinModelSolution`, `NonStationaryLangevinModelSolution` each store post-processed time series (e.g. `t`, `s_w`/`mean_s_w`, `r_w`, `r_i`) **plus** the raw `ode_solution`/`sde_solution` and `parameters`. Their inner constructor takes `(raw_solution, parameters)` and does the post-processing. The structs are themselves callable: `sol(t)` interpolates through the underlying SciML solution and returns a `NamedTuple` of physical variables at `t`.

Solvers: parcel → `ROS34PW1a` (stiff, OrdinaryDiffEq, `reltol = 1e-8`); SLM → `SRA2`, nSLM → `SRIW1` (StochasticDiffEq); both SDE solvers use `saveat = dt_save` and an `adaptive`/`dt` switch.

## Conventions

`docs/src/development.md` is the authoritative style guide. The high-impact rules:

- **2-space indentation** — deliberately *not* Julia's standard 4.
- **Unicode mirrors the notation in our notes and papers.** Greek letters (`σ`, `τ`, `ϰ`, `ρ`, `ν`) and superscripts for powers (`r²`), but **no subscripts** (`τ_u`, not `τᵤ`). `var"…"` identifiers (e.g. `var"⟨C_w' | s_w'⟩"`) carry heavy math notation but are reserved for *internal* code — keep them out of the public API. Enter Unicode via LaTeX-like tab completion.
- **Names track the papers.** Full descriptive names in the public API (`thermodynamic_parameters`, not `thermo_prms`); standard abbreviations like `LWC` are fine. Types/modules `CamelCase`, everything else `lowercase_with_underscores`.
- **Long lines are fine** — do not wrap long mathematical formulas.
- **Mutating functions end in `!`** (Julia bang convention).
- **Every exported entity needs a docstring** that says what it does and how to call it (not how it's implemented), with the physical formula in LaTeX and a DOI link when it implements a specific relation. These docstrings are the published API reference.
- Prefer short, pure functions; avoid side effects and mutation in high-level logic (local mutation in hot inner loops is fine); no global variables.

## Reference material

`inspiration/` (gitignored, not on GitHub) holds papers, notes, and reference code that guide the
package's development — consult it for the intended physics and notation when designing or
refactoring. The two papers cited in `docs/src/index.md` define the models and the notation this code
mirrors.
