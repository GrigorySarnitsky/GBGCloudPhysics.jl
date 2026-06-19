# GBGCloudPhysics — Architecture and Rationale

This document is the project's **entry point**. It is meant to be read on its own — *without* prior
knowledge of the source code or of the notation in our research notes — so it defines every physical
term and symbol it uses. It records the architecture and, above all, *why* it is the way it is, so that
future work (human or AI) extends the design instead of accidentally reverting it. `CLAUDE.md` carries
the terse operational summary; this file carries the reasoning and an append-only **decision log** (§13).

> **Status.** This describes the **target architecture** of an in-progress refactor. The pre-refactor
> code (the `ParcelModel` and `StatisticalModel` modules) is physically validated against our research
> notes and is kept as the regression **oracle** until each model is rebuilt on the new foundation, then
> retired. Read this file before any structural or design change; do not re-litigate recorded decisions
> without the user.

## 1. What this models, and the goal

**The physics in brief.** A *cloud parcel* is a small blob of cloudy air, uniform enough to describe by
a handful of bulk quantities. In a **mixed-phase cloud** (roughly $-38$ to $0 ^\circ\mathrm{C}$)
supercooled liquid **droplets** and **ice crystals** coexist. Particle growth is driven by the
**supersaturation** — the fractional excess of water vapor over its saturation value: positive
supersaturation grows particles, negative (subsaturation) evaporates them. We write it $s_\mathrm{w}$
relative to saturation over liquid **w**ater and $s_\mathrm{i}$ relative to saturation over **i**ce.
Because the saturation vapor pressure is lower over ice than over water, a typical mixed-phase parcel is
*subsaturated over water yet supersaturated over ice*: ice grows while droplets evaporate (the
**Wegener–Bergeron–Findeisen** process) until all liquid is gone — **glaciation**. Turbulence stirs the
vapor and temperature fields, so supersaturation fluctuates in space and time and modulates growth.

**The goal — one system, many models.** GBGCloudPhysics studies the *same* physical scenario with a
**hierarchy of models**, from fine-grained and costly to coarse and cheap:

- a 3-D **DNS** (*direct numerical simulation* — resolves every turbulent scale; the most detailed and
  expensive), and later **LES** (*large-eddy simulation* — resolves the large scales and models the
  small ones);
- **stochastic (Langevin) models** — an ensemble of particles driven by a *modeled* fluctuating
  supersaturation;
- a 0-D **parcel model** — bulk means evolved by a small system of ordinary differential equations.

The 3-D field/DNS layer is built on
[GBGPeriodicFields.jl](https://github.com/GrigorySarnitsky/GBGPeriodicFields.jl) (§9). The deeper
derivations live in our research notes (*Supersaturation in Mixed-Phase Clouds: Governing Equations*;
*Parcel Theory for Mixed-Phase Clouds*) — but you need not consult them to read this document.

## 2. The central principle: two orthogonal axes

![The ladder of models: one System, realized at every level of description.](architecture-ladder.svg)

Two things vary independently, and the architecture's whole job is to keep them independent:

- **Level of description — the `Model`.** *How* the system is discretized and evolved. We picture the
  levels as a **ladder** standing on its microscopic foundation; one **rung** is one level — one
  `Model`. From the foundation (bottom) upward, most-resolved to most-reduced: **DNS** → **LES** → the
  statistical models (a **Stationary** and a **Nonstationary Langevin Model**, SLM / nSLM) → the
  **parcel model**. Each rung is reached from the one below it by a **closure** — an assumption that
  trades resolved detail for a cheaper description. Climbing the ladder coarse-grains: spatial filtering
  (DNS → LES); a statistical model of how supersaturation fluctuations evolve along particle paths (→
  the Langevin models); the *well-mixed* and *monodisperse* assumptions (→ the parcel model).
- **Physics — the processes.** *What* is being solved: which processes act and how each is modeled —
  droplet and ice growth, with optional curvature, solute, and kinetic corrections (below); the change
  of mean supersaturation as the parcel rises or sinks; later sedimentation, droplet collisions,
  electric charge, chemistry.

The enabling fact — which follows from how the coarse models are *derived* from the fine ones — is:

> **The growth law of a single particle is the same at every level of description; only the closures
> and the averaging differ.**

A droplet's radius $r$ grows as vapor diffuses to its surface. To a good approximation

```math
\frac{\mathrm{d} r^{2}}{\mathrm{d}t}  =  2 A_{3} a_{3}(r) \bigl(s_\mathrm{w} - s_\mathrm{K}(r)\bigr),
```

where $A_{3}$ is a **growth coefficient** fixed by the vapor diffusivity, the latent heat, and the
reference temperature and pressure; $a_{3}(r)$ is a **kinetic correction** for small droplets (it tends
to $1$ for large ones); and $s_\mathrm{K}(r)$ is the droplet's **equilibrium supersaturation** — the
humidity at which it neither grows nor evaporates, *raised* by surface curvature (the **Kelvin** effect)
and *lowered* by dissolved solute (the **Köhler** effect). Ice obeys an analogous law. The crucial point:
this per-particle law is identical on every rung — what differs is only the supersaturation the particle
*sees*:

- the parcel mean $\langle s_\mathrm{w}\rangle$ (parcel model), where $\langle \cdot \rangle$ is an
  average over the parcel;
- the mean plus a fluctuation, $\langle s_\mathrm{w}\rangle + s_\mathrm{w}'$ (Langevin models);
- the fully resolved field value $s_\mathrm{w}(\mathbf{x}_\alpha)$ at particle $\alpha$'s location (DNS).

This gives the organizing split:

- A **`System`** is the representation-independent physical truth: the phases present, their growth
  laws, the reference thermodynamic state, and the environment (e.g. the parcel's vertical motion). It
  is what the user specifies. Structurally it is a small **graph** — the phases, joined by the processes
  that exchange water between them — an *open reaction network* in the sense of §12.
- A **`Model`** is a lens that realizes a `System` at a chosen level of description.
- Both reuse a **shared constitutive core** of pure, representation-independent physical laws (§4).

`simulate(model, system)` runs one scenario at one level of description; pointing several models at the
same `system` is the package's headline capability.

## 3. Layered structure

The package is four layers; each depends only on those above it in this table.

| Layer | Holds / role |
|---|---|
| **`Thermodynamics`** | Physical constants, thermodynamic relations, and the reference-state coefficients — a small set of constants (the $A$-parameters $A_1,\dots,A_4$, including the growth coefficient $A_3$ above) obtained by linearizing the governing equations about the reference state. |
| **`Processes`** (constitutive) | The representation-independent physical laws, as composable types — diffusional growth plus optional curvature/solute/kinetic corrections; later sedimentation, collisions. Pure, broadcastable rate functions. |
| **`System`** | The declarative physical scenario: the phases and their laws, the reference state, the environment. Representation-independent — what the user specifies. |
| **`Models`** | `ParcelModel`, `StationaryLangevin`, `NonstationaryLangevin`, `DNS`, `LES`. Each realizes a `System` at one level of description; owns its closure, state layout, and time-integration (§7). |

Cross-module access is through explicit `using ..Module: name` lists.

## 4. The constitutive core

Each physical effect is a small type; effects compose into a growth law; the *absence* of an effect is
the type `Nothing`, so the compiler specializes the common (no-correction) path to zero overhead and the
simple case stays clean.

```julia
equilibrium_supersaturation(::Nothing, r, args...) = zero(r)        # no curvature/solute
kinetic_factor(::Nothing, r, args...)              = one(r)         # continuum limit, a₃ = 1

struct KöhlerKelvin end                                            # marker: this term is active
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

(The signature is refined in §5 to *query* the state rather than take a bare supersaturation and
radius.) Properties that make this the right core:

- **Pure and broadcastable.** `growth_rate` is written for one particle's numbers and then broadcast
  over the whole population's arrays — the same kernel serves the parcel (means), the Langevin rungs
  (per-particle arrays), and the DNS (per-particle, at the field value interpolated to each particle).
  Adding a process is **O(1)** across all models; adding a model is **O(1)** across all processes; never
  O(processes × models).
- **Mass via capacitance.** Growth is written for the particle's **mass** $m$ through its
  **capacitance** $C$ — a geometric factor that equals the radius for a sphere ($C = r$) and generalizes
  to non-spherical ice: $\mathrm{d}m/\mathrm{d}t = 4\pi C A_{3}' s$. The spherical-radius law above is
  the special case; writing growth this way lets ice **habit** (crystal shape) enter later without
  disturbing it.
- **Open to extension.** A user can define a new correction type that implements the interface; it
  composes without modifying the package (no type piracy).
- **Element-type generic.** The laws use `zero(r)` / `one(r)` and the arguments' own types — never a
  hard-coded `Float64` — so the same code runs in single precision (`Float32`) or double (`Float64`)
  unchanged (`Float32` for GPU throughput; see §6).

## 5. State as an interface

The most important robustness decision. The air description and the particle description will both grow
richer over time. To survive that, **the laws query the state through a stable interface; they never
assume its concrete shape:**

```julia
growth_rate(law, particle, air, thermo)
#   inside: s = supersaturation_over_ice(air);  c = capacitance(particle);  …
```

- **Gas-phase thermodynamic state — one object, several representations.** A law asks the air for a derived
  quantity (`supersaturation_over_water(air)`, `supersaturation_over_ice(air)`, …); *how* the air stores
  its state is a separate choice. Today: a single supersaturation value (`SingleSupersaturation`, the
  linearized form the current code uses). Later: the vapor mixing ratio $q_\mathrm{v}$ (the mass of
  water vapor per unit mass of dry air) together with the temperature $T$ — `VaporTemperature`. These are
  the *same* physical state in two descriptions; the second resolves latent-heat feedback explicitly,
  the first folds it into the thermodynamic coefficients. A condensation event therefore updates the air
  through a method that dispatches on the representation. This mirrors GBGPeriodicFields' "one object,
  two representations" idea — here it is genuine physics, not borrowed genericity. Declaratively, the
  user specifies this vapor phase as the `GasPhase` component of a `CloudSystem` (§2) — its initial
  supersaturation `s_w` and the updraft forcing `u_vert` — which `compile` folds into the parameter set.
  (The supersaturation-sink Damköhler knob `sink_scale` lives on the condensation/deposition process, §12.)
- **Particle state — an open attribute record.** The core attribute is geometry (radius/mass and
  capacitance). Others are added only as the physics demands them: electric charge, chemical
  composition, surface temperature. Laws read what they need via queries (`radius`, `capacitance`,
  `charge`, …).
- **Parameter locality — law TYPE vs per-particle VALUES.** A correction *type* (one per population)
  marks *which* term is active; that term's *parameters* may live either on the law (one value for the
  whole population) or as **per-particle attributes** stored alongside the radii. This is what lets the
  population carry a *distribution* of cloud condensation nuclei: each droplet keeps its own
  **hygroscopicity** $\kappa$ (how strongly the aerosol's dissolved salt draws in water — high for sea
  salt, low for mineral dust) and **dry radius** $r_\mathrm{dry}$ (the size of the aerosol particle it
  formed on). The $\kappa$-Köhler model collapses the chemical identity of the aerosol (NaCl, ammonium
  sulfate, dust, organics, …) into that single number $\kappa$, and $r_\mathrm{dry}$ sets each droplet's
  smallest possible size (it cannot evaporate below its dry nucleus). Distinct aerosol *modes* tracked
  separately become separate populations; a genuinely different *form* of the equilibrium law (not just
  different numbers) earns its own `EquilibriumModel` type ($\kappa$-Köhler being the first one).

## 6. Data layout: SoA, population-typed

State is held as **Structure-of-Arrays (SoA)** — one array per attribute (all the radii together, all
the charges together) inside a *population* type (e.g. `Droplets`) — never as an Array-of-Structures
(one struct per droplet). A `Droplets` state carries the per-attribute arrays (radii; and positions,
charge, $\kappa$, $r_\mathrm{dry}$ when the rung needs them) plus the population scalars (the number
concentration $n_\mathrm{w}$ — droplets per unit volume — and the growth law). The constitutive law is
*written* per particle but *stored and run* per population by broadcasting over the columns —
**write per-particle, store per-population**.

Why SoA: contiguous per-attribute arrays give vectorization, cache efficiency, and coalesced GPU access
— and it is forced by the GBGPeriodicFields integration, where the DNS-rung droplet state *is* a
`PointSet` (positions) plus `PointValues` (radii, charge, …), both SoA.

The **state shape is rung-dependent** (as is which attributes are live):

- **parcel model** — collapses to a single mean radius $\langle r\rangle$ per phase (monodisperse); no
  arrays, no positions.
- **SLM / nSLM** — arrays of radii and supersaturation fluctuations; no positions.
- **DNS / LES** — positions (`PointSet`) plus radii plus attributes.

A `System`-level `Droplets` is a small declarative spec (concentration, growth law, initial
size/aerosol distribution); the bulky SoA lives in the **Model's state container**, built at `simulate`
time. For Array-of-Structures *ergonomics* over SoA *storage*, `StructArrays.jl` is available; on the
DNS rung we use GBGPeriodicFields' `PointSet`/`PointValues` directly.

**Element type is parametric — `Float32` and `Float64`.** All state arrays *and* the constitutive laws
are generic in the floating-point type `T <: AbstractFloat`, chosen per run and preserved end to end.
Single precision (`Float32`) matters for GPU throughput and memory; double (`Float64`) is the
reference accuracy on the CPU. Concretely: state containers are parameterized by `T` (matching the
GBGPeriodicFields field / `PointValues` types, which are likewise `T`-parametric); the rate functions
avoid hard-coded `Float64`; and **element-type preservation is a tested invariant**. A run is single- or
double-precision throughout — precisions are never mixed within a run.

## 7. The Model layer

Each `Model` maps a `System` to something solvable and owns the representation-specific physics — it is
not thin glue:

- **`ParcelModel`** → an `ODEProblem`. Uses the *well-mixed* and *monodisperse* closures; reconstructs
  the mean supersaturation $\langle s_\mathrm{w}\rangle$ from a conserved quantity (a fixed combination
  of the mean supersaturation and the condensed-water mass that does not change as the parcel evolves)
  rather than integrating it; and evolves $\ln r$ so the radius can never go negative. (These are the
  *Parcel Theory* "practical implementation" recommendations, and what the current code does.)
- **`StationaryLangevin` / `NonstationaryLangevin`** → `SDEProblem`s (stochastic differential
  equations). The supersaturation fluctuation $s_\mathrm{w}'$ along each particle's path follows a
  **Langevin (Ornstein–Uhlenbeck) equation** — relaxation toward the mean plus white-noise forcing — with
  a constant fluctuation variance in the SLM and an extra dissipation timescale $\tau_\varepsilon$ (how
  fast fluctuations decay) in the nSLM. The **conditional condensation rate**
  $\langle C_\phi' \mid s_\mathrm{w}'\rangle$ — the average rate at which phase $\phi$ exchanges vapor,
  among the particles currently seeing fluctuation $s_\mathrm{w}'$ — is a *separate* ingredient,
  estimated from the particle ensemble (a kernel-density estimate of the size-versus-supersaturation
  statistics, or a Gaussian-linear simplification in the `fast` variant). It is **not** part of the
  mixing model. The fluctuation variance is read from the ensemble, not integrated, to keep it
  non-negative. (The full *mapping closure* — a more elaborate model of turbulent scalar mixing in our
  notes — is a candidate future closure, not yet implemented.)
- **`DNS` / `LES`** → a field + particle system on GBGPeriodicFields: the incompressible Navier–Stokes
  equations for the turbulent velocity (using the projection that enforces incompressibility, spectral
  derivatives, FFTs, a band-limited forcing to sustain turbulence, and a spectral cutoff for
  de-aliasing), an advection–diffusion–reaction equation for the supersaturation field, and droplets/ice
  carried as point sets. The exchange of vapor between particles and fields is the
  interpolate/anterpolate pair of §9.

The contract a Model needs from a System is small: the per-particle `growth_rate`, the thermodynamic
coefficients, and the environmental forcing. Naming the models after the rungs keeps the abstraction
physical, not arbitrary. The precomputation of derived coefficients is an internal "compile the System
for this Model" step; the user-facing System stays purely physical.

### Evaluation: compile → integrate → observe

`simulate(model, system; tspan, …)` runs in three stages.

1. **Compile.** `(System, Model)` lowers to an internal `Problem`: the concrete SoA state containers, the
   precomputed coefficients, and the right-hand side. The user never writes it.
2. **Integrate.** Time-stepping, by rung:
   - **0-D rungs** delegate to **SciML** — an `ODEProblem` (parcel; a stiff solver plus a callback that
     stops the run at glaciation) or an `SDEProblem` (SLM/nSLM), with output saved at a chosen interval
     and adaptive steps.
   - **DNS / LES** run a **bespoke pseudospectral loop** on GBGPeriodicFields: the linear diffusion term
     is advanced exactly by an integrating factor $\exp(-\nu |\mathbf{k}|^{2} \Delta t)$ (with $\nu$ the
     viscosity, $\mathbf{k}$ the spatial wavenumber, $\Delta t$ the step), the nonlinear advection by an
     explicit, de-aliased Runge–Kutta step, the particles by advecting them along the interpolated
     velocity, and the two-way vapor exchange by scattering condensation back to the fields, each step.
     We deliberately do **not** force the field + particle problem through SciML's vector-state
     integrator (decision 10); the rungs share only the `simulate` verb and the observer interface below.
3. **Observe.** Output is an **observer** layer: declared reductions of the state, evaluated during the
   run at a chosen cadence (with optional full snapshots). The *same* observer — mean radius, the
   **glaciation time** $\tau_\mathrm{gl}$ (when the parcel finishes freezing), the turbulent energy
   spectrum, the mean supersaturation at a given distance from an ice particle, the radial distribution
   function (a measure of particle clustering), … — runs on every rung, so cross-model outputs are
   directly comparable (§8). For the 0-D rungs the natural observer simply records the small state at
   each save, returned as a callable, interpolating `Solution`; for the DNS the full field history
   cannot be stored, so observers are the only way anything comes out.

   The *catalogue* of diagnostics and the (potentially advanced) statistics processing are **deferred to
   a separate module**, specified later. The architecture fixes only the **hook**: the integrator
   exposes the current state at a cadence and observers consume it; *what* they compute is open
   (decision 11).

## 8. A design payoff: cross-model validation

Because every rung realizes the same `System`, the rungs are oracles for one another — which is at once
the research program and the test strategy. The Langevin model should reduce to the parcel model in the
appropriate limit; the warm (no-ice) parcel has a known closed-form analytical solution — an *exact*
oracle for the single-phase ODE; published analytic glaciation-time formulas are independent oracles for
the mixed-phase parcel ODE; and "run the statistical model for the conditions of a given DNS" becomes a
regression test. The architecture makes cross-model
comparison a built-in, not a separate study — and an observer defined once (§7) runs on every rung, so
the compared outputs are like-for-like.

## 9. Relationship to GBGPeriodicFields

[GBGPeriodicFields.jl](https://github.com/GrigorySarnitsky/GBGPeriodicFields.jl) is both the **field-layer
dependency** for DNS/LES and the **craft beacon** for how this package should be built (its own
`CLAUDE.md`, architecture document, decision log, and testing discipline). The boundary is firm and
physical: GBGPeriodicFields is a *mathematics backend* — domain-neutral, with no concept of time and no
notion of particles. GBGCloudPhysics is its *consumer*, where time, droplets and ice, named physical
quantities, and the physics formulas live. We borrow its **craft** (documentation tiers, testing rigor,
naming discipline, "the public interface is the specification"), not its abstraction axis.

The bridge between the two is exact. In the resolved equations, the rate at which a particle exchanges
vapor with its surroundings is distributed to the nearby grid points; reading a field value *at* a
particle's off-grid position is **interpolation**, and depositing the particle's condensation (the rate
of change of its volume, $\mathrm{d}r^{3}/\mathrm{d}t$, carrying both mass and latent heat) back onto the
supersaturation and temperature fields is its adjoint, **anterpolation**. Anterpolation conserves the
deposited total because the two share the same stencil weights (a partition of unity). The local spline
scheme in the *Parcel Theory* interpolation appendix is exactly the scheme GBGPeriodicFields implements.

## 10. Considered and rejected

- **ModelingToolkit as the core.** A symbolic equation-DSL would not span DNS/LES (a partial
  differential equation plus particles on GBGPeriodicFields, not a symbolic ODE system), so it would
  cover only the lower rungs and fragment the design; and what we actually need to share is a
  per-particle constitutive law, not a symbolic equation graph. We use plain typed structs, multiple
  dispatch, and the SciML *problem* interface instead.
- **A reaction-network / Petri-net library as the engine** (Catalyst.jl; AlgebraicJulia's
  AlgebraicPetri / Catlab). These generate dynamics under *mass-action kinetics* over *well-mixed scalar
  species*, which matches none of our case — size-resolved per-particle populations, a supersaturation
  reconstructed from a conserved invariant rather than integrated, and non-mass-action growth laws (§12)
  — and they add a heavy symbolic/categorical dependency to a package we keep lean. The reasoning is the
  ModelingToolkit one again: what we share across rungs is a per-particle constitutive law, not a
  symbolic equation graph. We keep the open-reaction-network picture as the **mental model** (§12) and
  build it from our own light `Phase` / `Process` structs.

## 11. Roadmap (named — not built)

In rough order; each is added when the physics demands it, behind interfaces designed (§5) but not yet
implemented:

1. Rebuild the 0-D rungs (parcel model, SLM, nSLM) on the new core, reproducing the current validated
   results.
2. DNS on GBGPeriodicFields (when it lands): turbulent velocity + supersaturation field + Lagrangian
   droplets/ice + two-way vapor exchange.
3. The two-field air representation — vapor mixing ratio $q_\mathrm{v}$ and temperature $T$ — making
   latent-heat feedback explicit.
4. Ice **habit** (crystal shape): capacitance-based growth and shape evolution.
5. Electric **charge**: a per-particle attribute, an electric-potential field (a Poisson solve on the
   grid), and the resulting forces and charge density (carried by the interpolate/anterpolate pair);
   only on the rungs that track particle positions.
6. Cloud **chemistry** (likely a consumer sub-package): per-particle chemical composition, gas-phase
   species fields, and reaction networks; it couples back to growth by making the hygroscopicity
   $\kappa$ a function of composition.
7. LES.

Discipline: **wide interfaces, narrow implementations** — introduce an interface seam only where at
least two concrete implementations are actually named (decision 6). Water and ice stay explicit; there
is no framework for an arbitrary number of phases — though the *processes* that exchange water between
the fixed phases become first-class (§12).

## 12. The System as a process graph

The `System` of §2 has a structure worth stating outright — it governs how new physics enters, and the
0-D rungs are now built on it. A `CloudSystem` is a small **graph**: the **phases** are its
nodes, and the **processes** that exchange water between phases are its edges.

- **Phases (nodes).** The phases share a common supertype `Phase`. The vapor phase is the carrier,
  `GasPhase` — the continuum supersaturation field of §5, holding the initial $s_\mathrm{w}$ and the
  updraft forcing; droplets and ice are `CondensedPhase`s — each a number concentration and a
  representative size (§6). `GasPhase` and a `CondensedPhase` have *disjoint* state (one continuum field
  versus a size-resolved particle ensemble), so they are distinct `Phase` subtypes rather than one type:
  there is exactly one carrier and, today, two particle populations.
- **Processes (edges).** A `Process` joins two phases and carries the constitutive rate law of §4 that
  moves water along the edge, together with the two dimensionless Damköhler knobs that scale it —
  `rate_scale` (the particle-growth side) and `sink_scale` (the supersaturation-sink side), co-located
  on the edge they parameterize. The two present edges are **condensation/evaporation**
  (`Condensation`, vapor ↔ liquid) and **deposition/sublimation** (`Deposition`, vapor ↔ ice). Making
  the process first-class is precisely what lets *condensed-to-condensed* processes enter later —
  **freezing**, **melting**, **riming** (ice growing by collecting droplets) — which the present
  vapor-centric wiring cannot express at all. The Wegener–Bergeron–Findeisen transfer (§1) is *not* such
  an edge: it is the emergent competition of the two vapor edges through the shared vapor node, and the
  graph captures it as exactly that, with no special case.

**Mass is conserved by construction.** Every edge takes the *same* conserved stuff — water — out of one
phase and puts it into another; summed over the edges, total water is invariant by the shape of the
graph alone, independent of the rate laws. That is the structural payoff: a new process is a new edge
with a balanced pair of endpoints, so conservation is automatic rather than something each `compile`
re-derives.

### The mental model: an open reaction network (applied category theory)

This object is exactly what **applied category theory** calls an **open reaction network** — equivalently
a rate-decorated **Petri net**: *species* (here the phases) joined by *reactions* / *transitions* (here
the processes) that consume and produce a conserved quantity with a fixed **stoichiometry** (here the
mass balance on each edge), the network left **open** at its boundary so that networks compose (the
compositional framework of Baez & Pollard, 2017; Petri nets after Petri, 1962). We take this as the
**mental model**: it certifies that the graph is principled, names the conservation guarantee, and
supplies a composition story (gluing a warm subnetwork onto an ice subnetwork) for if we ever need it.

We adopt the **concept, not the machinery**. The standard reaction-network tooling generates dynamics
under **mass-action kinetics** — a reaction's rate is a rate constant times the product of its reactant
amounts — over **well-mixed scalar species**. Neither premise holds here: our species are *size-resolved
per-particle ensembles*, not scalar pools; the supersaturation is *reconstructed from a conserved
invariant, not integrated* as a species (§7); and our rates are the §4 diffusional-growth laws, *not*
mass-action. An off-the-shelf reaction-network engine would therefore work against the architecture, so
we keep the implementation light — our own `Phase` and `Process` structs — and use the categorical
picture only to think with. The library rejection is recorded in §10.

### Shape and the implementation path

A `CloudSystem` holds its phases as a `NamedTuple` (so a process names its endpoints) and its processes
as a `Tuple` — heterogeneous yet type-stable, never an abstractly-typed vector (which would allocate and
de-specialize the per-step hot loop, §6). Each rung's `compile` reads each phase's growth law and
Damköhler knobs off the edge that grows it (`process_onto`); for now the 0-D `compile`/RHS stay
specialized to the two known edges, and eventually `compile` becomes a full reduction over the process
tuple (step 2 below). With the two current edges and the default knobs this reproduces the validated
models **bitwise** — the graph re-expresses the same arithmetic, it is not new physics.

This **refines decision 6** ("water and ice stay explicit; no framework for an arbitrary number of
phases"): we make *processes* first-class — justified by the concrete need for condensed-to-condensed
processes, with the two-implementations rule (decision 6) already met by condensation and deposition —
while keeping the *phases* concrete (vapor, liquid, ice). It is not generality for its own sake; it is
the structure the mixed-phase physics already has.

The step is incremental:

1. **Done.** The `Phase` supertype and a `processes` field (defaulting to the two implied edges) are
   realized: `GasPhase`/`CondensedPhase` are `Phase`s, `Condensation`/`Deposition` are `Process`es
   carrying the growth law and the `rate_scale`/`sink_scale` knobs, and each rung's `compile` reads them
   off the edges (`process_onto`) while staying specialized to the two known edges. Default knobs
   reproduce the golden masters bitwise.
2. Convert `compile` to the type-stable reduction over the process tuple only once a third process
   (freezing, riming) or a new rung makes the hardcoding a genuine constraint.

## 13. Decision log

*Chronological, append-only. Later entries supersede earlier "deferred" notes rather than contradicting
them.*

1. **Two-axis architecture.** `System` (representation-independent physical scenario) vs `Model` (a rung
   — one level of description — of the model ladder), over a shared representation-independent
   constitutive core. Rationale: keeps physics and level of description independent; O(processes) +
   O(models), not their product. (§2)
2. **Composable processes via `Nothing`-dispatch.** Each effect is a type; its absence is a type,
   compiled to zero cost. Growth is written through mass and capacitance, the sphere being the $C = r$
   case. (§4)
3. **State as an interface.** Laws query the air and particle state; they never assume a concrete shape.
   The air has swappable representations (single supersaturation now; vapor-and-temperature later). (§5)
4. **SoA, population-typed; no per-droplet structs.** State shape is rung-dependent; the DNS rung uses
   GBGPeriodicFields' `PointSet`/`PointValues`. (§6)
5. **Parameter locality.** A law type marks the active terms (per population); the parameters may be
   per-particle attributes. Heterogeneous nuclei → per-particle $\kappa$ and $r_\mathrm{dry}$; distinct
   aerosol modes → separate populations; a different equilibrium *form* → an `EquilibriumModel` type.
   (§5)
6. **Wide interfaces, narrow implementations; the two-implementations rule.** No premature generality;
   water and ice stay explicit. (§7, §11)
7. **Borrow GBGPeriodicFields' craft, not its abstraction axis.** This is a physics consumer; the
   particle–field vapor exchange is the interpolate/anterpolate pair. (§9)
8. **ModelingToolkit rejected as the core.** Plain typed structs, dispatch, and the SciML problem
   interface. (§10)
9. **Element type is parametric (`Float32` / `Float64`).** State and laws are generic in
   `T <: AbstractFloat`, chosen per run and preserved end to end — single precision for GPU throughput,
   double for reference accuracy; no mixing within a run; element-type preservation is a tested
   invariant. (§4, §6)
10. **Evaluation pipeline: compile → integrate → observe.** 0-D rungs delegate to SciML; DNS/LES use a
    bespoke pseudospectral loop on GBGPeriodicFields, *not* forced through SciML's vector-state
    integrator. The rungs share only the `simulate` verb and the observer interface. (§7)
11. **Output via observers; statistics in a separate module (deferred).** Output is a set of declared
    reductions accumulated during the run; the same observer runs on every rung (comparable cross-model
    outputs). The diagnostics catalogue and any advanced statistics live in a separate module, specified
    later. (§7)
12. **Explicit vapor phase + Damköhler knobs.** The `System` carries an explicit `GasPhase` component
    (the vapor phase: initial supersaturation `s_w` and updraft forcing `u_vert`), restoring symmetry
    with the `CondensedPhase`s and giving the supersaturation equation a declarative home — `GasPhase`
    is a continuum field, *not* a `CondensedPhase`. Two dimensionless similarity knobs tune the Damköhler
    numbers without disturbing the reference state: a particle-growth knob (the $A_3$ side) and a
    supersaturation-sink knob (the $A_2$ side). Both default to 1, bitwise-identical to the unscaled
    model; together they let one study larger systems / higher-Damköhler regimes otherwise out of
    computational reach. (Both knobs were later co-located on the condensation/deposition process as
    `rate_scale` / `sink_scale` — decision 13.) (§2, §5)
13. **The System is an open reaction network; processes become first-class (the target structure).** A
    `CloudSystem` is a graph — `Phase` nodes (the carrier `GasPhase`; the `CondensedPhase`s) joined by
    `Process` edges (`Condensation`, `Deposition`; later `Freezing` / `Melting` / `Riming`) that move
    conserved water with a fixed stoichiometry, so **mass conservation is structural**. We adopt applied
    category theory's **open-reaction-network / Petri-net picture as the mental model** (the conservation
    guarantee, plus a composition story) but the **concept, not the machinery**: our species are
    size-resolved per-particle ensembles, supersaturation is reconstructed not integrated (§7), and the
    rates are the §4 diffusional-growth laws, not mass-action — so a reaction-network library (Catalyst,
    AlgebraicPetri) is rejected (§10) and we use our own light `Phase` / `Process` structs. This refines
    decision 6: *processes* are first-class (justified by condensed-to-condensed processes; the
    two-implementations rule met by condensation + deposition), while *phases* stay concrete (vapor,
    liquid, ice) — not arbitrary-$N$ generality. Default knobs reproduce today's results bitwise.
    Implementation is incremental — the `Phase` / `processes` data model first (0-D `compile` still
    hardcoded), then the type-stable reduction over the process tuple when a third process needs it.
    (§12, §10, §6)
14. **Phases named by thermodynamic role: `GasPhase` / `CondensedPhase`.** The carrier is `GasPhase`
    (the vapor); droplets and ice are `CondensedPhase`s — the native mixed-phase carving (gas vs
    condensed), self-documenting and same-register, superseding the earlier `Air` / `Population`. The
    condensed phases share one concrete `CondensedPhase` type today (droplets and ice differ only by
    their process edge and parameters); when ice **habit** (§11) gives ice shape state droplets lack,
    `CondensedPhase` lifts to an abstract supertype over concrete liquid/ice types (decision 6's
    two-implementations rule), hosting the shared particle-population interface (concentration,
    sampling, the supersaturation-sink contribution). `GasPhase` stays a one-off concrete type — there
    is only ever one carrier. (§5, §12)
