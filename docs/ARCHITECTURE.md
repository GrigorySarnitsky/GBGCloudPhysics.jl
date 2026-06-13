# GBGCloudPhysics — Architecture and Rationale

This document records the architecture of GBGCloudPhysics and, more importantly, *why* it is the way
it is, so that future work (human or AI) extends the design instead of accidentally reverting it.
`CLAUDE.md` carries the operational summary; this file carries the reasoning and an append-only
decision log.

> **Status.** This describes the **target architecture** of an in-progress refactor. The pre-refactor
> code (the `ParcelModel` and `StatisticalModel` modules) is physically validated against our notes and
> is retained as the regression **oracle** until each rung is ported onto the new foundation, then
> retired. Read this file before any structural or design change; do not re-litigate recorded decisions
> without the user.

The physics and notation follow our notes in `inspiration/My cloud notes/` — *Supersaturation in
Mixed-Phase Clouds: Governing Equations* and *Parcel Theory for Mixed-Phase Clouds* — and the papers
behind them. Match that notation in code and docstrings.

## 1. Purpose and scope

GBGCloudPhysics simulates the microphysics of **mixed-phase clouds**: coexisting water droplets and ice
particles in a turbulent, moist air parcel (which may be sub- or supersaturated — typically
water-subsaturated while ice-supersaturated). Its defining ambition is **one physical system, many
models** — the *same* scenario studied at a hierarchy of **levels of description**, from fine to coarse:
a 3-D pseudospectral **DNS** (and, later, **LES**), through the stochastic (Langevin) models, down to
the 0-D parcel ODE. The field/DNS layer is built on
[GBGPeriodicFields.jl](https://github.com/GrigorySarnitsky/GBGPeriodicFields.jl) (§9).

## 2. The central principle: two orthogonal axes

![The ladder of models: one System, realized at every level of description.](architecture-ladder.svg)

Cloud modeling varies along two axes that must stay independent:

- **Level of description — the `Model`.** *How* the system is discretized and evolved. We picture the
  levels as a **ladder** standing on its microscopic foundation, and one **rung** of it is one level —
  one `Model`. From the foundation (bottom) upward — most-resolved to most-reduced — **DNS** (microscopic
  Navier–Stokes + resolved supersaturation field + Lagrangian particles), then **LES** (filtered),
  **nSLM / SLM** (parcel-averaged statistical models), up to **ParcelModel** (well-mixed, monodisperse
  ODEs) at the top. Each rung is reached from the one **below** it by a **closure** — climbing the ladder
  coarse-grains: spatial filtering (DNS → LES); a Langevin model of how supersaturation fluctuations mix
  and decorrelate along particle trajectories (→ the statistical models); the well-mixed and monodisperse
  assumptions (→ the parcel ODEs).
- **Physics — the processes.** *What* is being solved: which processes are active and how each is
  modeled. Droplet/ice growth with optional Köhler, Kelvin, kinetic/accommodation corrections; the
  supersaturation source from vertical motion; later sedimentation, collision–coalescence, charge,
  chemistry.

The architecture's whole job is to keep these independent. The enabling fact falls straight out of the
derivation ladder:

> **The per-particle constitutive laws are representation-independent; the closures and averaging are
> representation-specific.**

A droplet grows by the same law `dr²/dt = 2 A₃·a₃(r)·(s − s_K(r))` whether it sees a parcel mean ⟨s_w⟩, a
Langevin ⟨s_w⟩ + s_w′, or a DNS field s_w(x_α). What changes between rungs is only the closure wrapped
around that law. This yields the organizing split:

- A **`System`** is the representation-independent physical truth (phases, their constitutive laws, the
  reference thermodynamic state, the environment). It is what the user specifies.
- A **`Model`** is a lens that realizes a `System` at a chosen level of description.
- Both reuse a **shared constitutive core** of pure, representation-independent physical laws.

`simulate(model, system)` runs one scenario at one level of description; pointing several models at the
same `system` is the package's headline capability.

## 3. Layered structure

The package is four layers; each depends only on those above it in this table.

| Layer | Holds / role |
|---|---|
| **`Thermodynamics`** | Constants, relations, and reference-state coefficients (the A-parameters, …). |
| **`Processes`** (constitutive) | Representation-independent physical laws as composable types — diffusional growth + {Köhler, Kelvin, kinetic, …}; later sedimentation, collisions. Pure, broadcastable rate functions. |
| **`System`** | The declarative physical scenario: phases + their laws, reference state, environment. Representation-independent — what the user specifies. |
| **`Models`** | `ParcelModel`, `StationaryLangevin`, `NonstationaryLangevin`, `DNS`, `LES`. Each realizes a `System` at one level of description; owns its closure, state layout, and time-integration (§7). |

Cross-module access is through explicit `using ..Module: name` lists.

## 4. The constitutive core

Each physical effect is a small type; effects compose into a law; `Nothing` means "disabled," so the
compiler specializes the common path to zero overhead and the simple case stays clean.

```julia
equilibrium_supersaturation(::Nothing, r, args...) = zero(r)        # no curvature/solute
kinetic_factor(::Nothing, r, args...)              = one(r)         # continuum limit a₃ = 1

struct KöhlerKelvin end                                            # marker: which term is active
equilibrium_supersaturation(::KöhlerKelvin, r, κ, r_dry, r_σ) =
  (r^3 - r_dry^3) / (r^3 - r_dry^3 * (1 - κ)) * exp(r_σ / r) - 1

struct DiffusionalGrowth{E, K}
  equilibrium :: E    # Nothing | KöhlerKelvin
  kinetic     :: K    # Nothing | KineticCorrection
end

# the ONE representation-independent kernel — written per particle, run per population
growth_rate(g::DiffusionalGrowth, A₃, s, r, params) =
  2 * A₃ * kinetic_factor(g.kinetic, r, params) *
           (s - equilibrium_supersaturation(g.equilibrium, r, params))
```

(The signature is refined in §5 to *query* the state rather than take bare `(s, r)`.) Properties that
make this the right core:

- **Pure and broadcastable.** `growth_rate` is written for one particle's scalars and broadcast over the
  population's SoA arrays — the same kernel serves the parcel (means), the SDE rungs (per-particle
  arrays), and the DNS (per-particle at interpolated field values). Adding a process is **O(1)** across
  all models; adding a model is **O(1)** across all processes; never O(processes × models).
- **Mass via capacitance.** Growth is formulated as `dm/dt = 4π C A₃′ s`, with the spherical
  scalar-radius law the `C = r` (capacitance `c = 1`) special case (*Supersaturation Equations* note).
  This is what lets ice habit/shape slot in later without disturbing the sphere case.
- **Open to extension.** A user can define a new correction type implementing the interface; it composes
  without modifying the package (no type piracy).
- **Element-type generic.** The laws use `zero(r)` / `one(r)` and the arguments' types — never a
  hard-coded `Float64` — so they run in `Float32` or `Float64` unchanged (`Float32` for GPU throughput;
  see §6).

## 5. State as an interface

The most important robustness decision. The air description and the particle description will both grow
richer (two-field `(q_v, T)` air; ice habit; charge; chemistry). To survive that, **laws query the state
through a stable interface; they never assume its concrete shape.**

```julia
growth_rate(law, particle, air, thermo)
#   inside: s = supersaturation_over_ice(air);  c = capacitance(particle);  …
```

- **Air thermodynamic state — one object, several representations.** `supersaturation_over_water(air)` /
  `_ice` are queries; the underlying representation is a choice — `SingleSupersaturation` (the
  A-parameter linearization, current) or `VaporTemperature(q_v, T)` (the general two-field form). These
  are physically the same state in two descriptions: the single-supersaturation *reduction* vs the
  general form, both in the *Supersaturation Equations* note. Condensation feedback
  `apply_condensation!(air, …)` dispatches per representation (single-s folds it into A₂; `(q_v, T)`
  splits into a vapor sink + latent heating). This mirrors GBGPeriodicFields' "one object, two
  representations" — here it is physical truth, not borrowed genericity.
- **Particle state — an open attribute record.** Core: geometry (radius/mass + capacitance). Added as
  physics demands: charge, chemical composition, surface temperature. Laws read attributes via queries
  (`radius`, `capacitance`, `charge`, …).
- **Parameter locality — law TYPE vs per-particle VALUES.** A correction *type* (per population) marks
  *which* term is active; its *parameters* may be per-population (a field in the law struct) or
  **per-particle SoA attributes**. Heterogeneous CCN — NaCl, ammonium sulfate, dust, organics — is
  per-particle hygroscopicity κ + dry radius r_dry columns; κ-Köhler (Petters–Kreidenweis) collapses
  aerosol identity to a single per-particle κ, and per-particle r_dry sets each droplet's evaporation
  floor (replacing a global r_min). Distinct aerosol *modes* tracked separately → separate populations;
  genuinely different equilibrium *functional forms* → an `EquilibriumModel` seam (κ-Köhler the first
  implementation).

## 6. Data layout: SoA, population-typed

State is **Structure-of-Arrays**, held by a *population* type (e.g. `Droplets`), never an array of
per-droplet structs. A `Droplets` state carries per-attribute arrays (radii, and coordinates / charge /
κ / r_dry when the rung needs them) plus population scalars (concentration n_w, the growth law). The
constitutive law is *written* per-particle but *stored and run* per-population by broadcasting over the
columns — **write per-particle, store per-population**.

Why SoA: SIMD, cache efficiency, coalesced GPU access — and it is forced by the GBGPeriodicFields
integration, where the DNS-rung droplet state *is* a `PointSet` (positions, SoA) + `PointValues`
(radii, charge, …, SoA).

The **state shape is rung-dependent** (and so is which attributes are live):

- **ParcelModel** — degenerate to a single mean ⟨r_φ⟩ (monodisperse); no arrays, no positions.
- **SLM / nSLM** — arrays of radii + supersaturation fluctuations; no positions.
- **DNS / LES** — positions (`PointSet`) + radii + attributes.

A `System`-level `Droplets` is a small declarative spec (n_w, growth law, initial size/aerosol
distribution); the bulky SoA lives in the **Model's state container**, built at `simulate` time. For
AoS-style ergonomics over SoA storage, `StructArrays.jl` is available; on the DNS rung we use
GBGPeriodicFields' `PointSet`/`PointValues` directly.

**Element type is parametric — `Float32` and `Float64`.** All state arrays *and* the constitutive laws
are generic in the floating-point type `T <: AbstractFloat`; the type is chosen per run and preserved
end-to-end. `Float32` matters for GPU throughput and memory; `Float64` is the CPU reference accuracy.
Concretely: state containers are parameterized by `T` (matching the GBGPeriodicFields field /
`PointValues` types, which are likewise `T`-parametric); the rate functions avoid hard-coded `Float64`
(use `zero`/`one` and `T`-typed constants); and **element-type preservation is a tested invariant**, as
in the beacon's `eltype_genericity` test. A run is single-precision or double-precision throughout — we
do not mix precisions within a run.

## 7. The Model layer

Each `Model` maps a `System` to a solvable problem and owns the representation-specific physics — it is
not thin glue:

- **ParcelModel** → an `ODEProblem`. Well-mixed/monodisperse closure; reconstructs ⟨s_w⟩ from the
  conserved `s_w_inv` invariant rather than integrating it; evolves `ln r` for non-negativity. (These
  are the *Parcel Theory* "practical implementation" recommendations, and what the current code does.)
- **StationaryLangevin / NonstationaryLangevin** → `SDEProblem`s. Supersaturation fluctuations s_w′ along
  particle trajectories follow a **Langevin (Ornstein–Uhlenbeck) equation** — the turbulent-mixing
  closure (constant variance in the SLM; with the dissipation timescale τ_ε in the nSLM). The
  **conditional condensation rate** ⟨C_φ′ ∣ s_w′⟩ that feeds the nSLM is a *separate* ingredient,
  evaluated from the particle ensemble (a `KernelDensity` estimate of the size-conditioned statistics,
  or its Gaussian-linear simplification in the `fast` variant) — **not** part of the mixing closure.
  ⟨s_w′²⟩ is taken from the ensemble, not its own ODE, for non-negativity. (The full *mapping closure* —
  a nonlinear surrogate-field model of scalar mixing, in our notes — is a candidate future closure, not
  implemented.)
- **DNS / LES** → a field+particle system on GBGPeriodicFields: Navier–Stokes (vector field,
  `helmholtz_projection`, spectral derivatives, FFTs, `spectral_band` forcing, `spectral_cutoff`
  de-aliasing), the supersaturation field (advection–diffusion–reaction), and droplets/ice as
  `PointSet`s. The condensation kernel G is `interpolate` (gather fields → particles) +
  `anterpolate` (scatter condensation → grid) — see §9.

The contract a Model needs from a System is small: the per-particle `growth_rate`, the thermodynamic
coefficients, and the environmental forcing. Naming the models after the rungs keeps the abstraction
physical, not arbitrary. The derived-parameter precomputation (A-coefficients, `s_w_inv`, `ln_r_min`) is
an internal "compile the System for this Model" step; the user-facing System stays purely physical.

### Evaluation: compile → integrate → observe

`simulate(model, system; tspan, …)` runs in three stages.

1. **Compile.** `(System, Model)` lowers to an internal `Problem`: the concrete SoA state containers, the
   precomputed coefficients (A-parameters, `s_w_inv`, `ln_r_min`), and the right-hand side. The user
   never writes it.
2. **Integrate.** Time-stepping, by rung:
   - **0-D rungs** delegate to **SciML** — an `ODEProblem` (parcel; stiff solver + a glaciation
     `terminate!` callback) or `SDEProblem` (SLM/nSLM; SRA2 / SRIW1), with `saveat` and adaptivity.
   - **DNS / LES** run a **bespoke pseudospectral loop** on GBGPeriodicFields: an integrating factor
     `exp(−ν|k|²Δt)` for the linear term, a dealiased explicit Runge–Kutta for advection
     (`spectral_cutoff`), particle advection (`interpolate` u), and the two-way coupling (`anterpolate`
     condensation) each step. We deliberately do **not** force the field+particle PDE through SciML's
     vector-state integrator (decision 10); the rungs share only the `simulate` verb and the observer
     interface below.
3. **Observe.** Output is an **observer** layer: declared reductions of the state, evaluated during the
   run at a chosen cadence (with optional full snapshots). The *same* observer — mean radius, `τ_gl`,
   energy spectrum, ⟨s_w ∣ Δ_i⟩, RDF, … — runs on every rung, so cross-model outputs are directly
   comparable (§8). For the 0-D rungs the natural observer just records the small state each `saveat`,
   returned as a callable, interpolating `Solution` (today's pattern); for DNS the field history cannot
   be stored, so observers are how anything comes out at all.

   The *catalogue* of diagnostics and the (potentially advanced) statistics processing are **deferred to
   a separate module** — a `Diagnostics`/`Statistics` layer, specified later. The architecture fixes only
   the **hook**: the integrator exposes the current state at a cadence and observers consume it; *what*
   they compute is open (decision 11).

## 8. A design payoff: cross-model validation

Because every rung realizes the same `System`, the rungs are oracles for each other — simultaneously the
research program and the test strategy: the SLM should reduce to the parcel model in the appropriate
limit; the analytic glaciation-time formulas (Mazin, Korolev–Mazin, Pinsky–Khain–Korolev, ours) are
oracles for the parcel ODE; "run the statistical model for the present DNS" becomes a regression test.
The architecture makes cross-model comparison a built-in, not a separate study (and an `observer` (§7)
defined once runs on every rung, so the compared outputs are like-for-like).

## 9. Relationship to GBGPeriodicFields

GBGPeriodicFields is both the **field-layer dependency** for DNS/LES and the **craft beacon** for how
this package should be built (its `CLAUDE.md` / `ARCHITECTURE.md` / decision-log / testing discipline).
The boundary is firm and physical: GBGPeriodicFields is a *math backend* — domain-neutral, no concept of
time, no particles. GBGCloudPhysics is its *consumer*, where time, droplets/ice, named physical
quantities, and the physics formulas live. We borrow its **craft** (documentation tiers, testing rigor,
naming discipline, "the public API is the spec"), not its abstraction axis.

The bridge is exact: the condensation kernel G in our equations *is* the interpolate/anterpolate pair.
Gathering `u` and `s_w` to particle positions is `interpolate`; scattering each particle's condensation
`dr³/dt` (mass and latent heat) back onto the `s_w` and `T` fields is `anterpolate`, conserving because
the stencil weights form a partition of unity. The Lalescu/Catmull–Rom scheme in the *Parcel Theory*
interpolation appendix is the same scheme GBGPeriodicFields implements.

## 10. Considered and rejected

- **ModelingToolkit as the core.** A symbolic DSL would not span DNS/LES (PDE + particles on
  GBGPeriodicFields, not an MTK ODE system), so it would cover only the lower rungs and fragment the
  design; and the composition we need is per-particle constitutive laws, not a symbolic equation graph.
  We use plain typed structs + multiple dispatch + the SciML *problem* interface.

## 11. Roadmap (named — not built)

In rough order; each added when the physics demands it, behind interfaces designed (§5) but not yet
implemented:

1. Port the 0-D rungs (ParcelModel, SLM, nSLM) onto the new core, reproducing the current validated
   results.
2. DNS on GBGPeriodicFields (when it lands): NS + supersaturation field + Lagrangian droplets/ice +
   two-way coupling.
3. Two-field air `(q_v, T)` representation (explicit latent-heat feedback).
4. Ice habit/shape (capacitance-based deposition + shape evolution).
5. Charge (particle attribute + electric-potential field via `inverse_laplacian`; force and
   charge-density via interpolate/anterpolate; only on position-tracking rungs).
6. Cloud chemistry (likely a consumer sub-package; particle composition + gas-phase species fields +
   reaction networks; couples via composition → κ → Köhler).
7. LES.

Discipline: **wide interfaces, narrow implementations** — add an interface seam only where ≥2 concrete
implementations are named (decision 6). Water + ice stay explicit; no arbitrary-N-phase framework.

## 12. Decision log

*Chronological, append-only. Later entries supersede earlier "deferred" notes rather than contradicting
them.*

1. **Two-axis architecture.** `System` (representation-independent physical scenario) vs `Model`
   (a rung — one level of description — of the *Parcel Theory* ladder), over a shared
   representation-independent constitutive core. Rationale: keeps physics and level of description
   independent; O(P)+O(M), not O(P×M). (§2)
2. **Composable processes via `Nothing`-dispatch.** Each effect a type; absence is a type, compiled to
   zero cost. Growth on mass/capacitance, sphere the `c = 1` case. (§4)
3. **State as interface.** Laws query air/particle state; never assume concrete `(s_w, scalar r)`. Air
   has swappable representations (`SingleSupersaturation` now; `VaporTemperature` later). (§5)
4. **SoA, population-typed; no per-droplet AoS.** State shape rung-dependent; DNS rung uses
   GBGPeriodicFields `PointSet`/`PointValues`. (§6)
5. **Parameter locality.** Law type marks active terms (per population); parameters may be per-particle
   SoA attributes. Heterogeneous CCN → per-particle κ, r_dry; aerosol modes → separate populations;
   different equilibrium forms → an `EquilibriumModel` seam. (§5)
6. **Wide interfaces, narrow implementations; the ≥2-implementations litmus.** No premature generality;
   explicit water + ice. (§7, §11)
7. **Borrow GBGPeriodicFields' craft, not its abstraction axis.** This is a physics consumer; the
   condensation kernel G = interpolate/anterpolate. (§9)
8. **ModelingToolkit rejected as the core.** Plain typed structs + dispatch + SciML problem interface.
   (§10)
9. **Element type is parametric (`Float32` / `Float64`).** State and laws are generic in
   `T <: AbstractFloat`, chosen per run and preserved end-to-end — `Float32` for GPU throughput,
   `Float64` for CPU reference accuracy; no precision mixing within a run; element-type preservation is
   a tested invariant. (§4, §6)
10. **Evaluation pipeline: compile → integrate → observe.** 0-D rungs delegate to SciML; DNS/LES use a
    bespoke pseudospectral loop on GBGPeriodicFields, *not* forced through SciML's vector-state
    integrator. Rungs share only the `simulate` verb and the observer interface. (§7)
11. **Output via observers; statistics in a separate module (deferred).** Output is declared reductions
    accumulated during the run; the same observer runs on every rung (comparable cross-model outputs).
    The diagnostics catalogue + advanced statistics processing live in a separate module, specified
    later. (§7)
