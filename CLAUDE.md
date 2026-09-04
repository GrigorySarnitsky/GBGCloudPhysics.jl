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

The 0-D rungs are now realized on this core: **`ParcelModel`**, **`StationaryLangevin`** and **`NonstationaryLangevin`** are all `simulate(model, system)` methods over the shared `Processes` (constitutive) + `Systems` (declarative) core; **DNS** and **LES** remain to be built. The old two-step `*_parameters` / `simulate_*` API has been retired; the regression oracle is now the captured **golden-master values + analytic oracles** in `test/`, not a parallel copy of the old code.

**A second refactor is under way (decision 15):** the numerics are being re-carved on GBGIsotropicTurbulence's pattern — `State` / `Generator` / `Observables` / `Propagator` as separate roles, the deposit-driven observables `Cache` as the exchange bus between them and the callback's reading surface (decision 16; enters with the first propagator), an observation-first run loop — and the four SciML dependencies are being replaced by the package's own integrators. Stage 1 (the `State`, `Observables`, `Generator` reification, SciML still stepping through a thin adapter) is done and verified bitwise; the `Propagator`, the parcel scheme, the run layer and the dependency retirement follow, in that order. The study behind it is `inspiration/IT-architecture-study.md` (gitignored). Until the propagators land, the rungs still call `solve`.

## Commands

Julia ≥ 1.10 (currently developed on 1.12). `Manifest.toml` is gitignored, so instantiate first.

- **Instantiate the package env:** `julia --project=. -e 'using Pkg; Pkg.instantiate()'`
- **Use it interactively:** `julia --project=.` then `using GBGCloudPhysics` (or `]activate .` from the REPL).
- **Run the tests:** `julia --project=. -e 'using Pkg; Pkg.test()'`. `test/runtests.jl` includes `parcelmodel.jl`, `statisticalmodel.jl`, `processes.jl`, `aqua.jl`. Golden-master *values* (solver/RNG-dependent) are skipped when the `CI` env var is set (`SKIP_GOLDEN`); the environment-robust oracles always run. The suite is small — to iterate on one file, just re-run `Pkg.test()`.
- **Build docs:** instantiate once with `julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'`, then build with `julia --project=docs docs/make.jl` (`make.jl` activates `docs/` itself and deletes stray `.ipynb_checkpoints`). `makedocs` is **strict** — undocumented exported symbols or broken `@ref`s fail the build, so a new module needs an `api/<Module>.md` page wired into `make.jl`. The docstring `# Example` blocks are plain ` ```julia ` blocks (not `jldoctest`), so the build does **not** execute them; some rely on `Plots`/`LaTeXStrings`, which are *not* package dependencies.

CI (cost policy, mirroring GBGPeriodicFields): to conserve GitHub Actions minutes, the test suite (`.github/workflows/CI.yml`, Julia 1.10 and 1) runs **only on `workflow_dispatch` + release tags**, never on push/PR — the suite is run locally before every push (`julia --project=. -e 'using Pkg; Pkg.test()'`), and a tagged release adds the one thing a local run cannot: a from-scratch clean-environment resolve. Docs (`.github/workflows/docs.yml`) build and deploy on push to `master`, on tags, and on manual dispatch (a concurrency group cancels superseded builds) — **not on PRs**. Net effect: PRs trigger no paid CI; verification is local and on merge to `master`.

## Architecture

_This describes the realized architecture for the 0-D rungs. The full spec (incl. DNS/LES) is in `docs/ARCHITECTURE.md`._

One top-level module `GBGCloudPhysics` (`src/GBGCloudPhysics.jl`) `include`s and re-exports the submodules, layered bottom-up:

- **`Thermodynamics`** (`src/Thermodynamics.jl`) — physical constants (`R_a`, `c_p`, `ρ_w`, …) and thermodynamic relations as small functions of `(p, T)` / `(q_v, p, T)`: saturation vapor pressures `p_v_w`/`p_v_i`, latent heats `L_w`/`L_i`, diffusivities `ν`/`ϰ`, the supersaturation-equation coefficients `A_1`, `A_2_w`, `A_2_i`, `A_3_w`, `A_3_i`, `A_4`, and supersaturation conversions `s_w`/`s_i`/`q_v`. `thermodynamic_parameters(p_0, T_0, s_w_0)` evaluates all of these at reference (domain-averaged Oberbeck–Boussinesq) values and returns them as a `NamedTuple` — the base parameter set every model builds on. (Untouched by the refactor; it is the oracle for the constitutive numbers.)
- **`Processes`** (`src/Processes.jl`) — the **representation-independent constitutive core**. `growth_rate(law, A_3, s, r)` is the pure, broadcastable per-particle growth law; `DiffusionalGrowth{E,K}` composes an optional `equilibrium` term (κ-Köhler/Kelvin via `KöhlerKelvin`) and `kinetic` term (`KineticCorrection`), each disabled by `nothing` (Nothing-dispatch, compile-time, zero cost). Bare `DiffusionalGrowth()` = `2·A_3·s`, matching the validated models. Called identically by every rung (parcel on means, SDE on per-particle arrays). The law is pure physics; the Damköhler knobs (`rate_scale`, `sink_scale`) live on the `Process` edge (see `Systems`), not on the law.
- **`Systems`** (`src/Systems.jl`) — the **declarative layer**, a phase/process **graph**. Phases (`Phase` supertype): `GasPhase(; s_w, u_vert)` (the continuous carrier — initial supersaturation and updraft forcing) and `CondensedPhase(; n, r)` (a dispersed particle phase). Processes (`Process` supertype): `Condensation`/`Deposition(src => tgt; law, rate_scale, sink_scale)` — the edges that exchange water, carrying the growth `law` and the two Damköhler knobs (`rate_scale` = particle-growth/`A_3` side, `sink_scale` = supersaturation-sink/`A_2` side). `CloudSystem(; reference_state, air, droplets, ice, processes, r_min)` holds the phases as a `NamedTuple` and the processes as a `Tuple` (defaulting to bare vapor→droplet condensation + vapor→ice deposition); the internal `process_onto(system, target)` finds the edge growing a given phase. A `CloudSystem` is the representation-independent physical scenario — it carries no notion of fidelity. Also defines the shared verb `function simulate end`, which each rung extends.
- **`State`** (`src/State.jl`) — the evolving state a rung advances, as a bare record with every operation external: `ParcelState(ln_r_w, ln_r_i)` for the parcel means; `EnsembleState(droplets, ice, tracers)` for the Langevin rungs, each condensed phase a `PhaseSamples(ln_r, fluct_s_w)` (SoA) and `tracers` a `TracerSamples(fluct_s_w)` or `nothing` (SLM). Only what is integrated lives here.
- **`Observables`** (`src/Observables.jl`) — pure functions of a state record: `mean_s_w(state, t, conditions)` reconstructs the parcel-mean supersaturation from the conserved invariant (see the pattern below), `mean_s_i(s_w, conditions)` the ice one, `mean_cubed_radius` ⟨r³⟩ for a scalar or a population.
- **`Generator`** (`src/Generator.jl`) — a `CloudSystem` compiled for one rung, reified: `ParcelGenerator(system)` and `LangevinGenerator(system, closure, r_w, r_i; σ_s_w, τ_s_w[, τ_ε_s_w])` hold the compiled `conditions` NamedTuple (thermodynamic coefficients, `s_w_inv`, concentrations, the growth laws and Damköhler knobs read off the edges via `process_onto`, the turbulence parameters). The Langevin closure types are `StationaryFluctuations` (SLM), `ConditionalRatesKDE` (nSLM full closure) and `ConditionalRatesLinear` (nSLM `fast_condensation_model`). The verb protocol a scheme consumes: `growth_rates(gen, ::ParcelState, s_w, s_i)` (pure, returns `(; droplets, ice)`), `growth_rhs!(d, gen, x::EnsembleState, s_w, s_i)`, `fluctuation_rhs!(d, gen, x, s_w, s_i)`, `relaxation_rate(gen)` (the exactly integrable linear part, −1/τ or −(1/τ + 1/τ_ε)), `noise_amplitude(gen, x)`. The KDE / linear conditional-rate estimators live here as internals.
- **`ParcelModels`** (`src/ParcelModel.jl`) — the 0-D parcel rung: `ParcelModel`, `ParcelSolution`, `simulate(::ParcelModel, ::CloudSystem; stop_condition, t_max)`. Today a thin SciML adapter: `parcel_rhs!(dln_r, ln_r, generator, t)` wraps the solver's vector in a `ParcelState` and calls the generator verbs; the generator is the ODE's parameter object.
- **`StatisticalModels`** (`src/StatisticalModel.jl`) — the Langevin rungs: `StationaryLangevin`, `NonstationaryLangevin`, their solution types, and `simulate(::StationaryLangevin | ::NonstationaryLangevin, ::CloudSystem; …)`. Today a thin SciML adapter: `ensemble_view(u::ArrayPartition)` is a zero-copy `EnsembleState` over the solver's partitions (4 for the SLM, 5 with the tracers), and `drift!` / `diffusion!` are the generator verbs applied to it.

(Note the file/module name mismatch: `ParcelModel.jl` → `module ParcelModels`, `StatisticalModel.jl` → `module StatisticalModels`. Include order: `Thermodynamics → Processes → Systems → State → Observables → Generator → ParcelModels → StatisticalModels`.)

The patterns below cut across rungs and matter most when refactoring:

### Headline API: build a `CloudSystem`, point a model at it
The user specifies one `CloudSystem`; every rung realizes it via `simulate(model, system)`. Pointing several models at the *same* `system` is the package's headline capability. Each rung samples its initial `State`, builds its `Generator` (which compiles the system — `thermodynamic_parameters` merged with the conserved invariant, concentrations, and the growth laws and Damköhler knobs read off the process edges via `process_onto` — into `generator.conditions`), and advances it. Keep new rungs to this shape (a `Model` type + a `simulate` method + a callable solution; a state record and a generator underneath).

### Conditions flow as one merged `NamedTuple`, `generator.conditions`
`Generator.compile_conditions(system)` builds the base tuple (thermodynamics + edges + graph); each generator constructor merges in the invariant `s_w_inv` and rung-specific fields (`σ_s_w`, `τ_s_w`, `τ_ε_s_w`, `r_w_initial`, …). This single tuple is what every verb reads (`p.<field>`) and what the solutions expose as `parameters`. Add derived/precomputed quantities here, not inside a verb.

### Supersaturation is reconstructed, not integrated
The generator constructor precomputes an invariant `s_w_inv` (the conserved combination of mean supersaturation and condensed water/ice). `Observables.mean_s_w(state, t, conditions)` then reconstructs the mean supersaturation at time `t` analytically from `s_w_inv`, the forcing `A_1 g u_vert t`, and the current condensation terms; `mean_s_i` follows via `A_4`. A scheme reconstructs the means **once per stage** and hands them to both `growth_rhs!` and `fluctuation_rhs!`. **This is why `s_w` is not a state variable** in the ODE/SDE — the supersaturation equation has been integrated in closed form. Preserve this elimination if you rework a RHS.

### Radii are integrated in log-space with an evaporation cutoff
State holds `ln_r`; outputs exponentiate it. Growth `∂ₜln_r = rate_scale · growth_rate(law, A_3, s, r) · exp(−2·ln_r) / 2` (with the edge's `rate_scale`, default `1`) is forced to `0` once `ln_r ≤ ln_r_min` (i.e. `r ≤ r_min`, default `1e-8` m) — droplets/ice are then treated as evaporated/sublimated. For the bare `DiffusionalGrowth()` with default knobs the `2·` inside `growth_rate` and this `/2` cancel **bitwise** (and `rate_scale = 1` is a no-op), so the refactor reproduces the old `A_3·s·exp(−2·ln_r)` exactly (this is what keeps the golden masters green). Two spellings of the same rate coexist deliberately until the parcel scheme is rewritten: `Generator.growth_rates` (parcel) divides by `2 r²`, `Generator.∂ₜln_r` (ensemble) multiplies by `exp(−2 ln r)/2` — unifying them would move the parcel goldens at roundoff, so it waits for the stage that moves them anyway. The parcel model additionally takes a `stop_condition`: `:glaciation` (default) attaches a `DiscreteCallback` that `terminate!`s when the droplet radius reaches the cutoff, vs `:t_max`.

### SDE state layout (`ArrayPartition` under an `EnsembleState` view), ensemble sampling, RHS split
The Langevin rungs still pack the solver state into a `RecursiveArrayTools.ArrayPartition` —
SLM `u.x = (ln_r_w, ln_r_i, fluct_s_w_w, fluct_s_w_i)`; nSLM appends `fluct_s_w`, the "empty tracers" with no condensed phase that sample the Eulerian supersaturation PDF — but the generator never sees it: `ensemble_view(u)` wraps the partitions in an `EnsembleState` (zero-copy) and the verbs read/write `x.droplets.ln_r`, `x.ice.fluct_s_w`, `x.tracers.fluct_s_w`. The particle ensemble is sampled **inside `simulate`** from the monodisperse `CondensedPhase` (radii via `fill`, initial `s_w'` via `σ_s_w·randn`), so the rungs draw from the global RNG — seed it (`Random.seed!`) before `simulate` for reproducible runs. SLM's noise amplitude is constant (`√(2σ_s_w²/τ_s_w)`); nSLM's is **dynamic**, `√(2·var(tracers)/τ_s_w)` — both are `Generator.noise_amplitude`. The nSLM's two closures are generator types selected by the `fast_condensation_model` kwarg of `simulate`: `ConditionalRatesKDE` (conditional condensation rates via a `KernelDensity` KDE estimate of `⟨r | s_w'⟩`) and `ConditionalRatesLinear` (a Gaussian-closure `⟨C' s_w'⟩/⟨s_w'²⟩`).

### Callable solution structs
`ParcelSolution`, `StationaryLangevinSolution`, `NonstationaryLangevinSolution` each store post-processed time series (e.g. `t`, `s_w`/`mean_s_w`, `r_w`, `r_i`) **plus** the raw `ode_solution`/`sde_solution` and `parameters`. Their inner constructor takes `(raw_solution, parameters)` and does the post-processing. The structs are themselves callable: `sol(t)` interpolates through the underlying SciML solution and returns a `NamedTuple` of physical variables at `t`.

Solvers: parcel → `ROS34PW1a` (stiff, OrdinaryDiffEq, `reltol = 1e-8`); SLM → `SRA2`, nSLM → `SRIW1` (StochasticDiffEq); both SDE solvers use `saveat = dt_save` and an `adaptive`/`dt` switch.

## Conventions

`docs/ARCHITECTURE.md` §3 (Conventions and documentation) is the authoritative source; the high-impact rules, mirrored here:

- **2-space indentation** — deliberately *not* Julia's standard 4.
- **Unicode mirrors the notation in our notes and papers.** Greek letters (`σ`, `τ`, `ϰ`, `ρ`, `ν`) and superscripts for powers (`r²`), but **no subscripts** (`τ_u`, not `τᵤ`). `var"…"` identifiers (e.g. `var"⟨C_w' | s_w'⟩"`) carry heavy math notation but are reserved for *internal* code — keep them out of the public API. Enter Unicode via LaTeX-like tab completion.
- **Names track the papers.** Full descriptive names in the public API (`thermodynamic_parameters`, not `thermo_prms`); standard abbreviations like `LWC` are fine. Types/modules `CamelCase`, everything else `lowercase_with_underscores`.
- **Long lines are fine** — do not wrap long mathematical formulas.
- **Mutating functions end in `!`** (Julia bang convention).
- **Every exported entity needs a docstring** that says what it does and how to call it (not how it's implemented), with the physical formula in LaTeX and a DOI link when it implements a specific relation. These docstrings are the published API reference.
- Prefer short, pure functions; avoid side effects and mutation in high-level logic (local mutation in hot inner loops is fine); no global variables.

**Editing the docs.** `docs/ARCHITECTURE.md` is rendered on the site and is the spec — edit it with care:

- Run the five-point check on every doc change: **Correct** (claims true and precise), **Self-contained** (every symbol introduced at first use), **Formatted** (math is rendered LaTeX, never Unicode-glyph or backtick; code identifiers always backticked), **Current** (matches the code's present state, and complete), **Cited** (author–year; full ref in `ARCHITECTURE.md` §14; never cite an inaccessible source — the gitignored notes stay private).
- A flagged defect is a *sample of a class* — fix the class across all doc surfaces, not just the line.
- **Verify a doc edit by building** (`julia --project=docs docs/make.jl`), not by eyeballing the diff — the strict build is the source of truth for broken `@ref`s and undocumented exports.
- Markdown tables must be top-level, never indented inside a list item (Documenter renders them as literal text otherwise).

**Definition of done** for a new rung or process: it ships a golden master plus, where a closed form exists, an independent analytic oracle (a new process: a cross-model reduction check); the suite stays green (`Pkg.test()`, goldens bitwise-unchanged for default knobs); and the docs are updated — `ARCHITECTURE.md` (a decision-log entry **and** the relevant section), the API page if it is a new module, and this file.

## Reference material

`inspiration/` (gitignored, not on GitHub) holds papers, notes, and reference code that guide the
package's development — consult it for the intended physics and notation when designing or
refactoring. The two papers cited in `docs/src/index.md` define the models and the notation this code
mirrors.
