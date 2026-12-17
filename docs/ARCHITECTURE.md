# GBGCloudPhysics — Architecture and Rationale

This document is the project's **entry point**. It is meant to be read on its own — *without* prior
knowledge of the source code or of the notation in our research notes — so it defines every physical
term and symbol it uses. It records the architecture and, above all, *why* it is the way it is, so that
future work (human or AI) extends the design instead of accidentally reverting it. `CLAUDE.md` carries
the terse operational summary; this file carries the reasoning and an append-only **decision log** (§13).

> **Status.** The 0-D rungs — `ParcelModel`, `StationaryLangevin`, `NonstationaryLangevin` — are realized
> on this architecture, on the package's own numerics: the state, generator, observables, cache and
> propagator are separate roles (the carving of the sibling package GBGHomogeneousTurbulence, decisions
> 15–19), the schemes are the package's own (`IFHeun` / `IFEuler` for the Langevin
> rungs, `RosenbrockW34` under step control for the parcel), and the only dependencies are
> `GBGStreamingStatistics`, `Random` and `Statistics`. **DNS** and **LES** remain to be built (§12). Sections
> 1–12 describe the present state; §13 is the append-only record of *why* it is so. Read this file
> before any structural or design change, and do not re-litigate a recorded decision without the
> user.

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
[GBGPeriodicFields.jl](https://github.com/GrigorySarnitsky/GBGPeriodicFields.jl) (§11). The deeper
derivations live in our research notes, which you need not consult to read this document.

## 2. System and Model: the two orthogonal axes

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
  laws, the reference thermodynamic state, and the environment — the parcel's vertical motion, and
  the turbulence of the air stated as the statistics of its supersaturation fluctuations (decision
  40). It is what the user specifies. Structurally it is a small **graph** — the phases, joined by the processes
  that exchange water between them — an *open reaction network* in the sense of §5.
- A **`Model`** is a lens that realizes a `System` at a chosen level of description.
- Both reuse a **shared constitutive core** of pure, representation-independent physical laws (§6).

`Simulation(model; conditions, …)`, driven by `run!`, runs one scenario at one level of description; pointing several models at the
same `system` is the package's headline capability.

### Invariants — do not break

A few constraints are load-bearing: the package's correctness and its oracles rest on
them. Change one only deliberately, with the user.

- **The per-particle growth law is identical on every rung** (the enabling fact above). A rung differs
  only in the supersaturation each particle sees and in how the ensemble is averaged — never in the law
  (§6).
- **Supersaturation is reconstructed, not integrated.** Each rung's `compile` precomputes a conserved
  invariant; the mean supersaturation is recovered from it analytically, so $s_\mathrm{w}$ is *not* a
  state variable (§9). Preserve this elimination when reworking a right-hand side.
- **The radius is the state; the working variable belongs to the scheme; there is no cutoff
  radius.** State holds $r$ — the quantity every observable and every constitutive law already
  speaks — and a scheme integrates it through whatever function of it its own arithmetic wants;
  `Propagator` works in $r^2$, in which diffusional growth is linear and carries no stiffness. A
  particle that evaporates completely reaches $r = 0$ exactly and stays there: a step that would
  carry $r^2$ below zero lands on zero, and the one guard, $r > 0$, is a modelling statement (nothing
  is left to grow on), not a length. No length scale of the numerics enters the scenario (§9;
  decisions 22, 23).
- **Default knobs reproduce the validated models.** With `rate_scale = sink_scale = 1` the growth
  arithmetic is identical to the unscaled law to the last bit, and the schemes reproduce the solutions
  the models were validated with to their tolerance — the parcel's glaciation to $10^{-10}$, the
  Langevin ensembles within the sampling error of the retired solvers (decisions 17–18) — which the
  oracles (§10) pin. A change that moves an oracle's tolerance or a witness must be justified as
  physics or as a recorded change of scheme, never tolerated as drift.
- **Element type is preserved end to end** — a run is `Float32` or `Float64` throughout, never mixed:
  the element type of the system's reference state is the element type of every state, condition,
  cached observable, recorded series and interpolated value; only the clock is `Float64`, as HT
  keeps time. Tested on every rung over both types (§8; decision 27).
- **Water and ice stay explicit** — there is no framework for an arbitrary number of phases; only the
  *processes* between the fixed phases are first-class (§5; decision 6).

## 3. Conventions and documentation

Conventions track the notes and papers, and the rendered documentation is part of the public interface —
these are design choices, not incidental style.

**Naming.** Types and modules `CamelCase`; everything else `lowercase_with_underscores`. Names follow
the terminology of our notes and papers — full and descriptive in the public API
(`thermodynamic_parameters`, not `thermo_prms`); standard abbreviations (`LWC`) are fine. A function that
mutates an argument ends in `!`.

**Notation.** Unicode mirrors the notation in the notes and papers: Greek letters (`σ`, `τ`, `ϰ`, `ρ`,
`ν`) and superscripts for powers (`r²`), but **no subscripts** (`τ_u`, not `τᵤ`). `var"…"` identifiers
carry heavy math notation (`var"⟨C_w' | s_w'⟩"`) but are reserved for *internal* code — never the public
API. Enter Unicode by LaTeX-like tab completion.

**Code.** Short, pure, purpose-focused functions; no global variables; avoid side effects and mutation
in high-level logic (local mutation in a hot inner loop is fine). 2-space indentation (deliberately
*not* Julia's standard 4). Long mathematical formulas and descriptive names are not wrapped.

**Documentation policy.** Every exported entity carries a docstring saying *what it does and how to call
it* (not how it is implemented), with the physical formula in LaTeX and a DOI for a relation it
implements — **these docstrings are the published API reference**. Across docstrings and doc pages:

- **Math is rendered LaTeX** (``$…$`` / ```` ```math ````), never Unicode-glyph or backtick
  approximations; **code identifiers are always in backticks**, never bare. Bind each code object to its
  math symbol on first mention.
- The document **reads self-contained**: introduce every symbol in plain language at first use (this
  file is the reference for that bar).
- **One concept, one home; everywhere else links** — explain an idea once, in the section that owns it;
  elsewhere a one-line hook plus a cross-reference.

**Citations.** Context-standard author–year; name up to three authors, *First et al.* for four or more;
the full reference lives once in §14. **Never cite an inaccessible source** — our gitignored notes and
any unpublished result stay private and out of every committed surface.

**Docstrings are the published API reference, and they follow one template** (GBGHomogeneousTurbulence's,
adopted in decision 30; the build checks what it can):

- the first line is the signature, indented; the first paragraph says *what* and *how to call*,
  never how it is implemented; a mutator without a return arrow ends with "Returns x.";
- a function documenting three or more arguments, or any keyword, lists them under
  "The arguments are:" after the lead paragraph;
- **no dead references on the user-facing surface**: no `§n`, no "decision n", no repo path — a
  docstring is read at the REPL, where those point at nothing; pointers into this document belong
  in `#` comments. `docs/make.jl` refuses a docstring that carries one;
- **an example is code the site draws in a box, and the box scrolls rather than wraps** — a line
  past the readable width is present but unread. The width follows from the theme (an article of
  52rem, less its padding and the docstring section's, at 14px monospace) and is 88 characters;
  design to 84. Align within a group of comparable names and never pad a group to an outlier;
  bind a long constructor to a local rather than wrapping it; keep a trailing comment only where
  it *translates* a value (`20e6` → `20 cm⁻³`) or labels an output, never as a second column of
  restated code. One scenario has one spelling wherever it appears. `docs/make.jl` checks the
  width and the spelling;
- **the reader is a cloud physicist, not a contributor** — someone who knows thermodynamics,
  turbulence and ODE/SDE integration, has never opened this document, and wants to call the
  function. So a docstring speaks physics and numerical analysis and nothing else. The words this
  package coined for its own structure ("rung", "knob", "edge", "the run layer", "slot") and the
  metaphors borrowed from software and startups ("front door", "sugar", "ledger", "witness",
  "register") say nothing a user can act on; neither does any statement about which module owns
  what, what sits below what, or why a function lives where it does. All of it is correct *here*
  and in `#` comments, and belongs in neither a docstring nor a documentation page. Say the physics
  or the mechanics, not the design. `docs/make.jl` refuses a docstring carrying the coined words;
- a paragraph stays under 120 words; a citation is a linked *title* with journal, volume and pages,
  not a DOI as link text; the examples section is `# Examples`;
- every exported name is documented (`checkdocs = :exports` fails the build otherwise) and the API
  pages are hand-written `@docs` lists, never `@autodocs` — a page says what it presents;
- a module docstring is its name as the signature, an identity paragraph, and a linked contents list.

Two HT pages this package does not have yet — a notation glossary and a validation page against an
external code — are deferred, not omitted by oversight: the notation is the papers', and there is
no second implementation of the Langevin models to validate against.

## 4. Module layout

The package is one dependency chain; each module depends only on those above it in this table.

| Layer | Holds / role |
|---|---|
| **`Thermodynamics`** | Physical constants, thermodynamic relations, and the reference-state coefficients — a small set of constants (the $A$-parameters $A_1,\dots,A_4$, including the growth coefficient $A_3$ above) obtained by linearizing the governing equations about the reference state. |
| **`Processes`** (constitutive) | The representation-independent physical laws, as composable types — diffusional growth plus optional curvature/solute/kinetic corrections; later sedimentation, collisions. Pure, broadcastable rate functions. |
| **`Systems`** | The declarative physical scenario: the phases and the processes that exchange water between them, the reference state, the environment. Representation-independent — what the user specifies. |
| **`SimulationDomain`** | The discretized periodic box of the DNS (`FixedDomain`: a cube of side $L$, with the grid, the transform plans, the spectral multipliers and the dealias kernel, reusable and read-only), the dealiasing strategies and the field allocators; HT's module of the same name (decisions 42, 46). |
| **`Observables`** | The measured functions of the state: the parcel-mean supersaturation `mean_s_w`, *reconstructed* from the conserved invariant rather than integrated (§9) — `mean_water_supersaturation(s_w_inv, q_w, q_i, h, conditions)` from the mixing ratios and the height $h$ risen, `supersaturation_invariant` its inverse — and `mean_ice_supersaturation(s_w, A_4)`; the water the phases hold, `liquid_water_mixing_ratio(n_w, r_w, conditions)`, `ice_water_mixing_ratio`, `water_content(q, ρ_0)`, `ice_fraction(q_w, q_i)` (decision 46, stage 2(b)). On the DNS, the measured functions of the resolved fields: kinetic energy, dissipation, scalar variance, the spectrum, the scales (HT's `Observables`, decision 46). Before `State`, whose seeders rescale by them. |
| **`State`** | The evolving state a rung advances, as a bare struct with every operation external: the mutable `ParcelState(s_w, r_w, r_i, h, n_w, n_i, u_vert)` (the mean supersaturation, the parcel-mean radii, the height risen, the concentrations, the updraft; decision 46, stage 3) and the mutable `LangevinState(droplets, ice, tracers, mean_s_w, h, u_vert)` (the SoA particle ensemble of the Langevin rungs, one `PhaseSample(r, fluct_s_w, n)` per condensed phase plus the air's optional `PhaseSample` of empty tracers (`r = n = nothing`), with the mean, the height and the updraft as on the parcel). What is integrated and the concentrations of the phases, nothing derived (§8, §9). On the DNS, the mutable `DNSState`, flat: the velocity and the supersaturation's fluctuation in spectral representation (its mean mode zero), the forcings' states, three `PhaseParticles(positions, r, n)` — the droplets, the ice and the empty tracers (`r = n = nothing`), each `nothing` when absent — and the mean, the height and the updraft as on the parcel (decision 46, stage 3), with `ParticleTrail` and `ParticleTraversal`, and the seeders of the fields (decision 46; `ResolvedFields` went with decision 62). |
| **`Cache`** | The observables cache of a run (`LangevinCache`, `ParcelCache`): the dated slots an iteration deposits into at its end what the next step's first stage reads, and nothing the state holds (decision 65) — on the parcel the growth rates and their Jacobian; on the Langevin models the per-particle growth rates and, under a nonstationary closure, the conditional condensation and deposition rates at every particle. Dated storage **below the generator** that never computes (decision 24): a constructor allocates slots at "never deposited", producers fill them through stampers, `deposit!` — the closing verb — lives with the producer in `Generator`, and the run seeds a fresh cache with it. A read serves the deposited value or throws; the contents follow the scheme's schedule (decision 16). The exchange bus between the generator, the propagator, the run loop and a callback (§9). On the DNS, `DNSCache`: the fields in physical representation, one trail of the velocity at each set of particles and one of the supersaturation over water at the droplets and the ice, under a fields counter and one particles counter (decisions 46, 57). |
| **`Forcing`** | The forcing strategies of the resolved flow (`VarianceController`, `ConstantPower`, `Linear`, `VarianceRescaling`, `StochasticOU`, `NoForcing`) and the four points of the step they act through; HT's module of the same name, before `Generator`, whose `FlowConditions` holds them (decision 46). |
| **`Generator`** | A `System` compiled for one rung into the right-hand side its time-stepping advances — `ParcelGenerator`, `LangevinGenerator` with a fluctuation closure (`StationaryFluctuations`, `ConditionalRatesKDE`, `ConditionalRatesLinear`) — behind a small verb protocol that takes a state and returns the whole right-hand side there — the growth of the radii at the state's mean supersaturation and the sink on the fluctuations, the closure estimated inside — plus the closed-form mean at a state (`mean_water_supersaturation(generator, x)`, with which the schemes complete every stage and new state) and the fluctuations' exact transition over a step, read off the state's tracers (decision 46, stage 3). A scheme does stage arithmetic over these verbs, never holds a mean supersaturation, and never assembles the physics itself (§9; decision 25). Also home of `deposit!`, the verb that closes an iteration by evaluating the generator at the new state into the cache below (decision 24). On the DNS, the `DNS` model type and `DNSGenerator`, into which HT's `FlowConditions` and `ResolvedGenerator` are merged (decision 62), behind HT's six-verb protocol, the cloud's `Conditions`, the multiplicities deduced from the particles' concentrations, the invariant `s_w_inv` (computed by `Simulation`), and the coupling's verbs — the growth rates at a stage, the water taken between two stages scattered into the step's supersaturation depletion, and the depletion's linear term (decisions 46, 57). |
| **`Propagator`** | The interchangeable time-stepping schemes as stateless tags, with per-scheme registers built exactly by `allocate_buffers` (no fallback). For the Langevin rungs `IFHeun` (default) and `IFEuler`, dispatched by `step!`: the fluctuations' linear relaxation is advanced exactly through its flow map and the matching Gaussian increment, only the growth and the sink are explicit. For the parcel `RosenbrockW34`, dispatched by `step!` on the mutable state, its start kept in `ParcelBuffers` so a rejected step is undone by `copyto!`: the linearly-implicit ROS34PW1a with the generator's Jacobian, under the embedded-error `StepController` (§9; decision 46, stage 3). On the DNS, the integrating-factor Runge–Kutta schemes of the fields (`IFLowStorageRK3` default), the Adams–Bashforth scheme of the particle paths (`AB(k)`, default `AB(3)`, its first steps shortened while the trails fill; `advect!`; decision 56), and the DNS `step!` with its `DNSBuffers` and `PhaseBuffers`: the particles extrapolated along their trails, the radii riding the field scheme's stages, the step's supersaturation depletion (decisions 46, 57). |
| **`ParcelModels`, `StochasticModels`** | `ParcelModel`, `StationaryLangevin`, `NonstationaryLangevin` — the rung types, the nonstationary one carrying its closure; the DNS model type is in `Generator` (decision 46), the LES rung is unbuilt (§12). A rung owns its closure and state layout; how it is *run* is the layer below (§9). |
| **`SimulationRun`** | The run layer: `Simulation(model, system; …)` assembles a rung's state, generator, cache, scheme with registers, step control or fixed step, random stream and clock; `advance!` owns one iteration (the parcel's accept/reject and event location, the Langevin step), closing it with the deposit; `run!(callback, sim)` is the observation-first loop — the callback reads `sim.state` and `sim.cache` after every iteration and once at the start, and its return decides continuation; `GlaciationCriterion` is the packaged observation, valid on every rung, and `every_steps` / `every_time` the cadence tests; there are no records and no `simulate`: what a run produces is what its callback collects (§9, decision 58). The DNS run is in the same module. The checkpoint, `write_simulation` / `read_simulation`, is declared here and written in the HDF5 extension (decision 60). |
| **`GBGCloudPhysicsHDF5Ext`** (`ext/`) | Loaded with the `HDF5` package: the methods of the HDF5 pairs declared in the modules above — the domain's, the forcings', the states', and the run's checkpoint — HT's extension merged for the domain, forcing and trail machinery (decision 60). |

Cross-module access is through explicit `using ..Module: name` lists.

## 5. The System: a phase/process graph

The `System` of §2 has a structure worth stating outright — it governs how new physics enters, and the
0-D rungs are now built on it. A `CloudSystem` is a small **graph**: the **phases** are its
nodes, and the **processes** that exchange water between phases are its edges.

- **Phases (nodes).** The phases share a common supertype `Phase`. The vapor phase is the carrier,
  `GasPhase` — the continuum supersaturation field of §7, holding the initial $s_\mathrm{w}$ and the
  updraft forcing; droplets and ice are `CondensedPhase`s — each a number concentration and a
  representative size (§8). `GasPhase` and a `CondensedPhase` have *disjoint* state (one continuum field
  versus a size-resolved particle ensemble), so they are distinct `Phase` subtypes rather than one type:
  there is exactly one carrier and, today, two particle populations.
- **The turbulence (a property of the carrier).** `SupersaturationFluctuations` states the
  turbulence of the air as a chamber reports it — the standard deviation $\sigma_{s_\mathrm{w}}$
  of the supersaturation fluctuations, their Lagrangian autocorrelation time
  $\tau_{s_\mathrm{w}}$, and the time $\tau_{\varepsilon_{s_\mathrm{w}}}$ over which turbulence
  dissipates their variance ($\infty$ by default: a forced field). It is given to the `GasPhase`
  as `turbulence` beside the mean `s_w` it is the spread of and the updraft it is the other motion
  of the air beside, `nothing` for quiescent air, and each model takes from it what its
  level of description can use: the parcel nothing, the stationary Langevin model $\sigma$ and
  $\tau$, the nonstationary one all three, a DNS (to come) a target its forcing realizes
  (decision 40).
- **Processes (edges).** A `Process` joins two phases and carries the constitutive rate law of §6 that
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
invariant, not integrated* as a species (§9); and our rates are the §6 diffusional-growth laws, *not*
mass-action. An off-the-shelf reaction-network engine would therefore work against the architecture, so
we keep the implementation light — our own `Phase` and `Process` structs — and use the categorical
picture only to think with. The rejected library alternatives are recorded in the decision log
(decisions 8 and 13).

### Shape and the implementation path

A `CloudSystem` holds its phases as a `NamedTuple` (so a process names its endpoints) and its processes
as a `Tuple` — heterogeneous yet type-stable, never an abstractly-typed vector (which would allocate and
de-specialize the per-step hot loop, §8). Each rung's `compile` reads each phase's growth law and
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
   reproduce the unscaled law bitwise.
2. Convert `compile` to the type-stable reduction over the process tuple only once a third process
   (freezing, riming) or a new rung makes the hardcoding a genuine constraint.

## 6. The constitutive core

Each physical effect is a small type; effects compose into a growth law; the *absence* of an effect is
the type `Nothing`, so the compiler specializes the common (no-correction) path to zero overhead and the
simple case stays clean.

```julia
equilibrium_supersaturation(::Nothing, r, args...) = zero(r)   # no curvature/solute
accommodation_factor(::Nothing, r, args...)        = one(r)    # the continuum limit

struct KöhlerKelvin end                                        # this term is active
equilibrium_supersaturation(::KöhlerKelvin, r, κ, r_dry, r_σ) =
  (r^3 - r_dry^3) / (r^3 - r_dry^3 * (1 - κ)) * exp(r_σ / r) - 1

struct DiffusionalGrowth{E, A}
  equilibrium_supersaturation :: E    # Nothing | KöhlerKelvin
  accommodation_factor        :: A    # Nothing | AccommodationCorrection
end

# the ONE representation-independent kernel — written per particle, run per population
growth_rate(g::DiffusionalGrowth, A₃, s, r, params) =
  2 * A₃ * accommodation_factor(g.accommodation_factor, r, params) *
           (s - equilibrium_supersaturation(g.equilibrium_supersaturation, r, params))
```

(The signature is refined in §7 to *query* the state rather than take a bare supersaturation and
radius.) Properties that make this the right core:

- **Pure and broadcastable.** `growth_rate` is written for one particle's numbers and then broadcast
  over the whole population's arrays — the same kernel serves the parcel (means), the Langevin rungs
  (per-particle arrays), and the DNS (per-particle, at the supersaturation extrapolated along each particle's trail).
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
  unchanged (`Float32` for GPU throughput; see §8).

## 7. State as an interface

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
  (The supersaturation-sink Damköhler knob `sink_scale` lives on the condensation/deposition process, §5.)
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

## 8. Data layout: SoA, population-typed

State is held as **Structure-of-Arrays (SoA)** — one array per attribute (all the radii together, all
the charges together) inside a *population* type — never as an Array-of-Structures (one struct per
droplet). A condensed-phase state carries the per-attribute arrays (radii; and positions, charge,
$\kappa$, $r_\mathrm{dry}$ when the rung needs them) plus the population scalars (the number
concentration $n_\mathrm{w}$ — droplets per unit volume) and the growth law of its edge. The
constitutive law is *written* per particle but *stored and run* per population by broadcasting over the
columns — **write per-particle, store per-population**.

Why SoA: contiguous per-attribute arrays give vectorization, cache efficiency, and coalesced GPU access
— and it is forced by the GBGPeriodicFields integration, where the DNS-rung droplet state *is* a
`PointSet` (positions) plus `PointValues` (radii, charge, …), both SoA.

The **state shape is rung-dependent** (as is which attributes are live):

- **parcel model** — collapses to a single mean radius $\langle r\rangle$ per phase (monodisperse); no
  arrays, no positions.
- **SLM / nSLM** — arrays of radii and supersaturation fluctuations; no positions.
- **DNS / LES** — positions (`PointSet`) plus radii plus attributes.

A `System`-level `CondensedPhase` is a small declarative spec (concentration, initial size/aerosol
distribution); the bulky SoA lives in the **Model's state container**, built when `Simulation` is. For
Array-of-Structures *ergonomics* over SoA *storage*, `StructArrays.jl` is available; on the DNS rung we
use GBGPeriodicFields' `PointSet`/`PointValues` directly.

**The precision is a setting of the run — `Float32` or `Float64`.** All state arrays *and* the constitutive laws
are generic in the floating-point type `T <: AbstractFloat`, chosen per run and preserved end to end.
Single precision (`Float32`) matters for GPU throughput and memory; double (`Float64`) is the
reference accuracy on the CPU. Concretely: `T` enters once, as the model's `element_type`
(decision 46, stage 4; before it the run's `precision`, decision 41; the scenario is written once,
in whatever type its numbers come in) — HT's `FixedDomain` role, which the DNS rung's domain will share by
taking its element type from the run — and flows from there: the `Conditions` are `Float64` whatever the run's type,
and a verb converts each coefficient to the state's type where it meets the state (decision 46, stage 2(b)); the
concentrations are the state's, in its type; the system's turbulence is converted to `T`; the
ensemble is sampled in it, the ROS34PW1a tableau is converted to it in the step, the run's clock
(`Float64`) meets a state quantity at exactly one point (the forcing term of the reconstruction,
cast there). State containers
match the GBGPeriodicFields field / `PointValues` types, which are likewise `T`-parametric. Two rules
the code follows because `Float64` literals and `Int * π` promote silently: multiply `π` onto a
value of the conditions' type, never onto an integer; and never hold a state quantity in a
`Float64`-typed field. **Precision preservation is a tested invariant** (`test/precision.jl`:
every rung over both types, the two precisions agreeing to Float32's accuracy). A run is single- or
double-precision throughout — precisions are never mixed within a run.

## 9. The Model layer

Each `Model` maps a `System` to something solvable and owns the representation-specific physics — it is
not thin glue:

- **`ParcelModel`** → two ordinary differential equations for the parcel-mean radii. Uses the
  *well-mixed* and *monodisperse* closures; reconstructs the mean supersaturation
  $\langle s_\mathrm{w}\rangle$ from a conserved quantity (a fixed combination of the mean
  supersaturation and the condensed-water mass that does not change as the parcel evolves) rather than
  integrating it. (These are the *Parcel Theory* "practical implementation" recommendations, and what
  the code does.) Its state is the mutable `ParcelState`, holding the mean supersaturation, the two
  radii, the height risen and the updraft — the mean is never stepped: every step completes it with
  the closed form at the new radii and height; the scheme steps
  in $r^2$, where the bare law reduces to $\mathrm{d}r^2/\mathrm{d}t = 2 A_3 s$ — a right-hand side
  independent of the radius, so the Jacobian is the phase relaxation alone and the problem is not
  stiff. The implicit scheme below is kept for the stiffness the Kelvin term brings near activation,
  which is physical and survives any change of variable (decision 22).
- **`StationaryLangevin` / `NonstationaryLangevin`** → an ensemble of stochastic differential
  equations, one particle each (the `LangevinState`, §8). The supersaturation fluctuation $s_\mathrm{w}'$ along each particle's path follows a
  **Langevin (Ornstein–Uhlenbeck) equation** — relaxation toward the mean plus white-noise forcing — with
  a constant fluctuation variance in the SLM and an extra dissipation timescale $\tau_\varepsilon$ (how
  fast fluctuations decay) in the nSLM. The **conditional condensation rate**
  $\langle C_\phi' \mid s_\mathrm{w}'\rangle$ — the average rate at which phase $\phi$ exchanges vapor,
  among the particles currently seeing fluctuation $s_\mathrm{w}'$ — is a *separate* ingredient,
  estimated from the particle ensemble (a kernel-density estimate of the size-versus-supersaturation
  statistics, or a Gaussian-linear simplification, `ConditionalRatesLinear`). It is **not** part of the
  mixing model. The fluctuation variance is read from the ensemble, not integrated, to keep it
  non-negative. (The full *mapping closure* — a more elaborate model of turbulent scalar mixing in our
  notes — is a candidate future closure, not yet implemented.)
- **`DNS`** (decision 42) → a field + particle system on GBGPeriodicFields: the incompressible
  Navier–Stokes equations for the turbulent velocity (the Leray projection enforcing
  incompressibility, spectral derivatives, FFTs, a band-limited forcing holding the kinetic energy
  the scenario's `ForcedTurbulence` states, and the dealiasing of the `FixedDomain`), the
  advection–diffusion–reaction equation for the supersaturation's fluctuation with the water the
  particles take scattered from them, its mean removed (the mean is the state's, the closed form
  of the budget at the particles' radii and the height risen, the updraft driving it through the
  height), and every droplet and ice particle
  followed as a Lagrangian point carrying a radius — grown by the same `growth_rate` as the other
  rungs at the supersaturation extrapolated along its trail, on the field scheme's own Runge–Kutta
  stages, and the water it takes returned to the field over the step (decision 57). Its state is `DNSState` (flat: the two
  spectral fields, the forcings' states, one `PhaseParticles` each for the droplets, the ice and
  the empty tracers, and the mean, the height and the updraft), its generator `DNSGenerator` (the cloud's `Conditions`, whose viscosity and diffusivity the
  resolved flow takes, the model with its forcings, the right-hand side's working storage, the
  interpolation scheme and the multiplicities), its step the lifted low-storage
  Runge–Kutta with the radii riding along. The exchange of vapor between particles and fields is
  the interpolate/anterpolate pair of §11, with the conserved supersaturation combination of the
  whole box (the mean-field invariant) holding exactly through it — the DNS's first oracle.
- **`LES`** → unbuilt: the DNS's fields filtered, with a model for the subgrid fluctuations.

The contract a Model needs from a System is small: the per-particle `growth_rate`, the thermodynamic
coefficients, and the environmental forcing. Naming the models after the rungs keeps the abstraction
physical, not arbitrary. The precomputation of derived coefficients is an internal "compile the System
for this Model" step; the user-facing System stays purely physical.

### Evaluation: compile → integrate → observe

A run — `Simulation(model; conditions, …)` driven by `run!` —
proceeds in three stages, and the three are three modules' business, not one function's.

1. **Compile.** `Simulation` lowers `(System, Model)` to a `State` struct — the concrete SoA
   containers of the rung's initial condition, sampled from the populations at the run's sample
   sizes with the run's random stream — and a **generator** (`Generator`): the `System` compiled
   into the rung's `conditions` — one validated `Conditions` struct of the scenario alone, every
   number `Float64`: the reference state, the coefficients evaluated there, the growth laws and the
   multipliers λ read off the process edges (decision 46, stage 2(b)) — with the
   conserved invariant the run fixes from its initial state and, on the Langevin rungs, the
   system's turbulence as the generator's own fields behind the verb protocol of §4 — on the Langevin rungs `rhs!(d, generator,
   state, t)`, the whole right-hand side at a stage, and `fluctuation_transition`; on the parcel
   `growth_rates`, `stage_growth_rates` and `growth_jacobian`, each of `(generator, state, t)`. The
   user never writes either. The generator is reified so that a scheme can only *consume* the
   physics through the protocol, handing in a stage state and its time and getting back everything
   it may advance with — the means reconstructed there, the closure estimated there; it can never
   pair a stage with means from another, nor assemble a right-hand side from a mismatched
   intermediate (decision 25). The run's
   construction ends with the **seeding deposit** — `deposit!`, the generator's closing verb, into
   a freshly allocated `Cache` — so the first observation finds the initial instant's observables.
2. **Integrate.** Time-stepping, by rung:
   - **The Langevin rungs** advance with a `Propagator` scheme of the **exponential family**
     (decision 17): the fluctuations' linear relaxation at rate $\lambda < 0$ — an Ornstein–Uhlenbeck
     process — is integrated *exactly*, through its flow map $\alpha = \mathrm{e}^{\lambda\,\Delta t}$ and the
     matching Gaussian increment of standard deviation $b\sqrt{(\alpha^2 - 1)/(2\lambda)}$, so it carries
     no stability restriction and, on the stationary rung, no error at all; only the growth of the
     radii and the conditional-rate sink are explicit, by a Heun predictor–corrector
     (`IFHeun`, second order in that part) or an Euler step (`IFEuler`, first
     order). Each iteration is `step!` then the closing `deposit!` into the `Cache`, from which the
     next step's first stage reads the growth rates and, on the nonstationary rung, the conditional
     rates it forms the sink from (the means and the tracers' variance are read off the state); the
     step is fixed (`dt`).
   - **The parcel** advances with the linearly-implicit `RosenbrockW34` (decision 18): each of the
     four stages solves a $2\times2$ system with the generator's Jacobian
     (`growth_jacobian` — exact in the supersaturation coupling, which is where the stiffness lives),
     under the embedded-error `StepController` (the Hairer–Nørsett–Wanner norm over the two radii,
     a PI controller, the Hairer initial step). Both families advance the growth in $r^2$; the
     parcel keeps a linearly-implicit scheme for the Kelvin stiffness of a corrected law, and the
     Langevin rungs an exponential one for the exactly-integrable relaxation of the fluctuations.
     Complete evaporation is an **event**: a step reports its working variable $r^2$ before landing,
     so a crossing carries a sign, and `Propagator`'s `land_on_crossing` finds the step length at
     which $r^2 = 0$ by a bracketed secant whose first chord is the closed form
     $\tau^{*} = -r_n^2/(\mathrm{d}r^2/\mathrm{d}t)_n$ — exact for the bare law at frozen
     supersaturation, six evaluations on the coupled glaciation crossing (decision 26); the trial
     stages take the law continued through zero, so the step has no kink. Glaciation is located,
     not step-resolved; the vanished phase stays at zero. The iteration stops when its bracket is
     below $10^{-12}\,\Delta t$ or its ends are adjacent numbers of the state's type, and throws if
     neither happens in 64 trials (decision 47).
     A callback sees every accepted instant; a run reaches a chosen instant exactly by a step given
     by hand onto it (`advance!(sim; dt)`), which for the bare law at constant supersaturation is
     exact, the scheme stepping in $r^2$.
   - **DNS / LES** run a **bespoke pseudospectral loop** on GBGPeriodicFields: the linear diffusion term
     is advanced exactly by an integrating factor $\exp(-\nu |\mathbf{k}|^{2} \Delta t)$ (with $\nu$ the
     viscosity, $\mathbf{k}$ the spatial wavenumber, $\Delta t$ the step), the nonlinear advection by an
     explicit, de-aliased Runge–Kutta step, the particles by advecting them along the interpolated
     velocity, and the two-way vapor exchange by scattering condensation back to the fields, each step.
     It will lift GBGHomogeneousTurbulence's `Propagator` designs — the integrating-factor Runge–Kutta
     schemes, the per-scheme registers, the field-side cache — onto the same `State` / `Generator` /
     `Cache` carving the 0-D rungs already run on, and share the run layer below.
3. **Observe.** The loop is **observation-first** (`SimulationRun`, decision 19): a `Simulation`
   bundles what one iteration advances and reads; `advance!` owns the iteration and closes it with
   the deposit into the cache; `run!(callback, sim)` calls the caller's callback after every
   iteration and once at the initial instant — ``n`` iterations, ``n + 1`` observations — and the
   callback's `Bool` return decides whether the run continues. An observation reads the state
   through `sim.state` (the means among it) and the deposited observables through `sim.cache` (the
   growth rates, the conditional rates, …) and records what it wants; **stopping is the caller's
   decision on observables, never a run option** — a time budget compares `current_time` against
   a target (the run stops at the first instant at or past it, at most one step beyond), a step budget compares `current_step`,
   glaciation is tested by the packaged `GlaciationCriterion(; ice_fraction)`, the *same* test on
   every rung, read off each rung's own state: `true` once no liquid water is left or the ice holds
   at least `ice_fraction` of the condensed water (decision 52), so a run to glaciation is
   `run!(sim) do sim; !glaciated(sim) end`. There are no records, no solution objects and no
   `simulate` (decision 58, as HT ships none): what a run produces is what its callback collects,
   at the cadence `every_steps` or `every_time` sets. The *same* observation — mean radius, the
   **glaciation time** $\tau_\mathrm{gl}$ (when the parcel finishes freezing), and later the
   turbulent energy spectrum, the mean supersaturation at a given distance from an ice particle,
   the radial distribution function — runs on every rung, so cross-model outputs are directly
   comparable (§10); for the DNS the full field history cannot be stored, so observations are the
   only way anything comes out.

   The *catalogue* of diagnostics and the (potentially advanced) statistics processing are **deferred to
   a separate module**, specified later. The architecture fixes only the **hook**: the integrator
   exposes the current state at a cadence and observers consume it; *what* they compute is open
   (decision 11).

## 10. Validation and testing

Because every rung realizes the same `System`, the rungs are oracles for one another — at once the
research program and the test strategy. Correctness rests on three kinds of check:

- **Analytic oracles** — independently-derived expected values, environment-robust, and run everywhere
  (including CI). The warm (no-ice) parcel has a closed-form trajectory (Pinsky et al., 2016) — an
  *exact* oracle for the single-phase ODE; the mixed-phase parcel conserves a $\Delta r^2$ combination
  of the droplet and ice areas (an independent invariant); the equilibrium radius the droplets relax to
  is fixed by the conserved supersaturation invariant. The Langevin fluctuation channel has its own:
  the SLM fluctuation is a stationary Ornstein–Uhlenbeck process (variance $\sigma^2$, correlation
  $\exp(-\Delta/\tau)$), and without particles the nSLM tracer variance decays as
  $\sigma^2 \exp(-2t/\tau_\varepsilon)$ — statistical oracles whose tolerances are set by the
  ensemble's sampling noise, not by the solver, so they survive a change of scheme. The sharpest of
  all is the **$r^2$ law**: with $n_\mathrm{w} = n_\mathrm{i} = 0$ there is no supersaturation sink
  and no updraft forcing, so $\langle s_\mathrm{w}\rangle$ is constant to the last bit and
  $r^2(t) = r_0^2 + 2 A_3 s t$ holds exactly — reproduced to machine precision by the parcel
  (at every accepted instant, in a handful of steps) and by both Langevin schemes at *any* step size,
  which is the property the move to an $r^2$ working variable bought (decision 22). It is exact,
  environment-robust and unit-free. The glaciation time itself has no closed form yet — a published
  analytic glaciation formula would be an independent oracle for it; until then it is pinned only
  indirectly, by the $\Delta r^2$ invariant along the run and by `bench/parcel.jl`, which prints it
  beside the cost figures as the ledger a change is compared against.
- **Regression witnesses** — `test/regressions/`, one file per confirmed defect, as HT keeps them:
  the executable form of a bug, asserting the correct behaviour it was observed to violate, named
  by the date of its discovery and standalone-runnable. The first two are the Langevin reconstruction
  that cubed log-radii (the audit of 2026-09-04; its interpolant went with the records, and the witness now pins the reconstruction from the state) and the parcel's step control creeping to zero at
  a trial-stage kink (decision 23). A witness states its invariant without prescribing the
  mechanism, so it survives a change of scheme. There are **no golden-master values** (decision 34):
  a captured number proves only that the answer has not changed, depends on the resolved
  environment and the random stream, and so had to be skipped on CI; everything above runs
  everywhere.
- **Cross-model** — a coarse rung should reduce to a finer one in the appropriate limit (the Langevin
  model to the parcel mean: with $\sigma = 0$ the SLM ensemble means reproduce the parcel trajectory at
  every stored instant, tested), and "run the statistical model for the conditions of a given DNS" is
  a regression test. An observer defined once (§9) runs on every rung, so the compared outputs are
  like-for-like.

**Coverage contract.** A new rung ships, wherever a closed form exists, an independent analytic
oracle, and a cross-model check against the rung below it; a new process ships a cross-model reduction check; a new **scheme** ships
an order test (Cauchy self-convergence, with the step triple shown to lie in the asymptotic regime —
decision 17's $0.4/0.2/0.1$ s triple measured the pre-asymptotic transient, not the order) and an
allocation guard on its step, and a change to the parcel's loop or scheme is benchmarked against the
previous commit (decision 18: the parcel is run by the million). A confirmed defect is promoted to
`test/regressions/` as a witness. Shape, positivity, and seed-reproducibility always run.

**Known gaps.** DNS/LES are unbuilt, so their cross-model checks against the 0-D rungs do not yet exist;
the conditional-condensation closures of the nSLM are guarded by the retired solvers' ensemble
statistics but lack an independent analytic oracle (the tracer-variance oracle above tests the variance equation with the sink switched
off, not the closure that supplies the sink).

## 11. Relationship to GBGPeriodicFields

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

## 12. Roadmap

In rough order; each is added when the physics demands it, behind interfaces designed (§7) but not yet
implemented:

0. One loose end left by decision 22. The Langevin rungs' default $\Delta t = 10^{-2}\,\mathrm{s}$
   was chosen under the log-radius formulation, where the smallest droplet in the ensemble set it;
   nothing pins it there now. Decision 29 removed the one first-order term in the transition, so a
   convergence study against $\tau_{s_\mathrm{w}}$ and $\tau_\mathrm{phase}$ can now set a new
   default — worth doing before the nonstationary closure's cost is optimised, since it multiplies
   every step. (The other loose end — the crossing located by bisection — closed with decision 26.)
1. DNS on GBGPeriodicFields — **landed, decision 42**: turbulent velocity + supersaturation field
   + Lagrangian droplets/ice + two-way vapor exchange, GBGHomogeneousTurbulence's solver lifted file
   by file into `src/dns/` (since decision 46 merged into the role modules) and the cloud's coupling written on it. It brought the one structural
   object the 0-D rungs have no use for — the **`FixedDomain`**: the discretized periodic box, carrying
   the grid, the real–Fourier layout, the transform plans, the spectral multipliers, the dealias
   kernel and the storage family, reusable and read-only, as `SimulationDomain` is in
   GBGHomogeneousTurbulence. Three things about it were settled in advance, and held; what remains
   open is listed at the end of this item.

   **The grid is the run's; the box is the scenario's.** Two DNS runs of one scenario at different
   resolutions are the same physics at different accuracy, so the grid, the transform plans, the
   dealias kernel and the storage backend are numerical settings of the run —
   `Simulation(DNS(), system; domain, dt)` — exactly as $\Delta t$ is for the Langevin rungs, the
   sample sizes are since decision 40, and the tolerances are for the parcel. The box is not: two
   runs in boxes of different size or shape are two different clouds — the largest eddy, the
   Lagrangian decorrelation, every two-point statistic and the volume in which $n$ means something
   all follow from the box — so its size and shape belong to the `CloudSystem`, beside the
   turbulence whose stated $\sigma$ and $\tau$ a DNS realizes through its forcing *and* its box,
   and the resolution is checked against it: the integer constraint below becomes a compatibility
   check of the same shape as `initial_radii` checking a sample count against given radii. A
   `CloudSystem` carries no notion of fidelity (§5), and a grid is nothing else; a box is not
   fidelity. Neither has a place on the 0-D rungs: a model with no space has nothing for a grid to
   describe, and giving it one would be imitation of GBGHomogeneousTurbulence rather than fidelity to
   it — that package can make the domain universal because it has exactly one level of
   description.

   **Precision and storage family are the run's, and enter through the domain.** GBGHomogeneousTurbulence lets
   both enter through the domain ("precision and backend enter here and flow everywhere from here"),
   and since decision 41 so does this package: the precision is the run's `precision` keyword on
   every model, and on the DNS the domain is built in it — one source of truth, the run. The backend
   is the same kind of thing: which array family the fields live in is a discretization concern with
   no meaning for a 0-D rung, and it belongs to the domain alone.

   **The box is a cube** (decision 55, reversing decision 42's cuboid of cubic cells, which is
   kept in the decision log): GBGHomogeneousTurbulence's `FixedDomain(; grid_points_per_axis,
   side_length, dealiasing, element_type, array_family)`, every keyword naming the box required,
   the grid $(N,N,N)$ on $(L,L,L)$. The cuboid's reason, decorrelating Lagrangian signals along an
   elongated direction (Chouippe & Uhlmann 2015, whose particles settle), needs particles that
   cross the long side, by settling or by a mean flow, and the package has neither.

   **Still open after decision 42.** (a) Withdrawn with the cuboid (decision 55). (b) The lifted docstrings were swept word by word into the house voice and
   pass the vocabulary lint, but read as a translation: a prose pass is owed. (c) The
   GPU lane is untested from this package (the domain takes an `array_family`; the field library's
   CUDA and ROCm lanes exist); the reference case of the first paper (192³, 138 s) is a GPU job.
   (d) A spin-up: the velocity is seeded at the stated kinetic energy and the particles are present
   from the start; a run in developed turbulence adopts a velocity field through `velocity`
   (`Simulation(DNS(), …; velocity)`), from a run of a particle-free scenario. (e) The
   variance-dissipation time $\tau_{\varepsilon_{s_\mathrm{w}}}$ is not measured from a record.
   (f) The phase-shift and Hou–Li dealiasing on the DNS step,
   which takes the two low-storage schemes only (checkpointing landed with decision 60). (g) The sync with HT is a merge, not a sweep (decision 45): HT's StochasticOU returned as a coarse companion field and its stationary-state
   model (`kinetic_energy_in_box_units`, `predicted_stationary_state` on HT's run) are lifted but unused here — the cloud's forcings are
   feedback controllers on the lowest shells — and `test/dns_fields.jl` exercises what HT's own oracles cover, not those additions.
2. The two-field air representation — vapor mixing ratio $q_\mathrm{v}$ and temperature $T$ — making
   latent-heat feedback explicit.
3. Ice **habit** (crystal shape): capacitance-based growth and shape evolution.
4. Electric **charge**: a per-particle attribute, an electric-potential field (a Poisson solve on the
   grid), and the resulting forces and charge density (carried by the interpolate/anterpolate pair);
   only on the rungs that track particle positions.
5. Cloud **chemistry** (likely a consumer sub-package): per-particle chemical composition, gas-phase
   species fields, and reaction networks; it couples back to growth by making the hygroscopicity
   $\kappa$ a function of composition.
6. LES.
7. Initial data beyond a single radius (decision 39): a supersaturation *field*, lowered to every
   model, once GBGPeriodicFields arrives with the DNS rung; a size *distribution*, once its third
   moment is stated rather than drawn.
8. Rethink `thermodynamic_parameters` — **how it is called, what it returns, and what it takes**.
   It waits on no physics and could be done at any time; it is listed last only to leave the
   numbering above untouched. What is true of it today, and prompts the question: it has exactly
   **one** call site in the package (until decision 46's stage 2(b) removed it: `Conditions` now evaluates the relations itself, and `thermodynamic_parameters` stays for users), `Conditions(system; precision)`, which immediately unpacks its
   result field by field into a typed struct; it returns a flat `NamedTuple` of eighteen numbers,
   the shape the retired two-step API consumed (decision 32 removed the merges, not the tuple); it
   takes three bare positional numbers, untyped and unvalidated, where the same three arrive at
   every other front door inside a `ReferenceThermodynamicState` that has already checked them; the
   run's precision reaches it only because its caller converts the arguments first, so "the
   precision is a keyword of the run" (decision 41) holds here by convention rather than by
   signature; and nothing in `test/` calls it, although §10 and `CLAUDE.md` both call it the oracle
   for the constitutive numbers — it is exercised solely through whatever `Conditions` does with
   it. The questions to settle together, since the answers constrain each other: does it take the
   reference state rather than three loose numbers, and a `precision` keyword rather than
   pre-converted arguments? Does it return the typed record the caller wants, leaving `Conditions`
   to add only what the scenario contributes, or does the flat tuple earn its place as the one
   surface where every coefficient is visible at once? Is it public API at all — it is exported,
   documented and on an API page — or an internal of the compilation step, with the *relations*
   (`p_v_w`, `A_3_w`, …) remaining the public surface they already are? And whichever way those go,
   what pins its numbers directly rather than through a run.

Discipline: **wide interfaces, narrow implementations** — introduce an interface seam only where at
least two concrete implementations are actually named (decision 6). Water and ice stay explicit; there
is no framework for an arbitrary number of phases — though the *processes* that exchange water between
the fixed phases become first-class (§5).

## 13. Decision log

*Chronological, append-only, each entry dated (year-month) from its commit. Later entries supersede earlier
"deferred" notes rather than contradicting them — a superseded claim gets a bracketed note, never a rewrite.*

1. **Two-axis architecture.** *(2026-06)* `System` (representation-independent physical scenario) vs `Model` (a rung
   — one level of description — of the model ladder), over a shared representation-independent
   constitutive core. Rationale: keeps physics and level of description independent; O(processes) +
   O(models), not their product. (§2)
2. **Composable processes via `Nothing`-dispatch.** *(2026-06)* Each effect is a type; its absence is a type,
   compiled to zero cost. Growth is written through mass and capacitance, the sphere being the $C = r$
   case. (§6)
3. **State as an interface.** *(2026-06)* Laws query the air and particle state; they never assume a concrete shape.
   The air has swappable representations (single supersaturation now; vapor-and-temperature later). (§7)
4. **SoA, population-typed; no per-droplet structs.** *(2026-06)* State shape is rung-dependent; the DNS rung uses
   GBGPeriodicFields' `PointSet`/`PointValues`. (§8)
5. **Parameter locality.** *(2026-06)* A law type marks the active terms (per population); the parameters may be
   per-particle attributes. Heterogeneous nuclei → per-particle $\kappa$ and $r_\mathrm{dry}$; distinct
   aerosol modes → separate populations; a different equilibrium *form* → an `EquilibriumModel` type.
   (§7)
6. **Wide interfaces, narrow implementations; the two-implementations rule.** *(2026-06)* No premature generality;
   water and ice stay explicit. (§9, §12)
7. **Borrow GBGPeriodicFields' craft, not its abstraction axis.** *(2026-06)* This is a physics consumer; the
   particle–field vapor exchange is the interpolate/anterpolate pair. (§11)
8. **ModelingToolkit rejected as the core.** *(2026-06)* A symbolic equation-DSL spans only the 0-D rungs — DNS/LES
   are a PDE plus particles on GBGPeriodicFields, not a symbolic ODE system — and what we share across
   rungs is a per-particle constitutive law, not a symbolic equation graph. Plain typed structs, multiple
   dispatch, and the SciML *problem* interface instead. *(The SciML half is superseded: decisions
   15–19 replaced the solvers by the package's own schemes; the rejection of a symbolic DSL stands.)*
9. **Element type is parametric (`Float32` / `Float64`).** *(2026-06)* State and laws are generic in
   `T <: AbstractFloat`, chosen per run and preserved end to end — single precision for GPU throughput,
   double for reference accuracy; no mixing within a run; element-type preservation is a tested
   invariant. (§6, §8)
10. **Evaluation pipeline: compile → integrate → observe.** *(2026-06)* 0-D rungs delegate to SciML; DNS/LES use a
    bespoke pseudospectral loop on GBGPeriodicFields, *not* forced through SciML's vector-state
    integrator. The rungs share only the `simulate` verb and the observer interface. (§9) *(Superseded
    by decisions 15–19: every rung now runs on the package's own schemes under one run layer, and
    the three stages are the `Generator`, `Propagator` and `SimulationRun` modules.)*
11. **Output via observers; statistics in a separate module (deferred).** *(2026-06)* Output is a set of declared
    reductions accumulated during the run; the same observer runs on every rung (comparable cross-model
    outputs). The diagnostics catalogue and any advanced statistics live in a separate module, specified
    later. (§9)
12. **Explicit vapor phase + Damköhler knobs.** *(2026-06)* The `System` carries an explicit `GasPhase` component
    (the vapor phase: initial supersaturation `s_w` and updraft forcing `u_vert`), restoring symmetry
    with the `CondensedPhase`s and giving the supersaturation equation a declarative home — `GasPhase`
    is a continuum field, *not* a `CondensedPhase`. Two dimensionless similarity knobs tune the Damköhler
    numbers without disturbing the reference state: a particle-growth knob (the $A_3$ side) and a
    supersaturation-sink knob (the $A_2$ side). Both default to 1, bitwise-identical to the unscaled
    model; together they let one study larger systems / higher-Damköhler regimes otherwise out of
    computational reach. (Both knobs were later co-located on the condensation/deposition process as
    `rate_scale` / `sink_scale` — decision 13.) (§2, §7)
13. **The System is an open reaction network; processes become first-class.** *(2026-06)* A
    `CloudSystem` is a graph — `Phase` nodes (the carrier `GasPhase`; the `CondensedPhase`s) joined by
    `Process` edges (`Condensation`, `Deposition`; later `Freezing` / `Melting` / `Riming`) that move
    conserved water with a fixed stoichiometry, so **mass conservation is structural**. We adopt applied
    category theory's **open-reaction-network / Petri-net picture as the mental model** (the conservation
    guarantee, plus a composition story) but the **concept, not the machinery**: our species are
    size-resolved per-particle ensembles, supersaturation is reconstructed not integrated (§9), and the
    rates are the §6 diffusional-growth laws, not mass-action — so a reaction-network library (Catalyst,
    AlgebraicPetri) is rejected and we use our own light `Phase` / `Process` structs. This refines
    decision 6: *processes* are first-class (justified by condensed-to-condensed processes; the
    two-implementations rule met by condensation + deposition), while *phases* stay concrete (vapor,
    liquid, ice) — not arbitrary-$N$ generality. Default knobs reproduce today's results bitwise.
    Implementation is incremental — the `Phase` / `processes` data model first (0-D `compile` still
    hardcoded), then the type-stable reduction over the process tuple when a third process needs it.
    (§5, §8)
14. **Phases named by thermodynamic role: `GasPhase` / `CondensedPhase`.** *(2026-06)* The carrier is `GasPhase`
    (the vapor); droplets and ice are `CondensedPhase`s — the native mixed-phase carving (gas vs
    condensed), self-documenting and same-register, superseding the earlier `Air` / `Population`. The
    condensed phases share one concrete `CondensedPhase` type today (droplets and ice differ only by
    their process edge and parameters); when ice **habit** (§12) gives ice shape state droplets lack,
    `CondensedPhase` lifts to an abstract supertype over concrete liquid/ice types (decision 6's
    two-implementations rule), hosting the shared particle-population interface (concentration,
    sampling, the supersaturation-sink contribution). `GasPhase` stays a one-off concrete type — there
    is only ever one carrier. (§5, §7)
15. **Re-carve the numerics on GBGHomogeneousTurbulence's pattern and retire the SciML solvers.** *(2026-09)* The
    sibling package GBGHomogeneousTurbulence (HT) — thin fixed physics over rich, interchangeable numerics,
    the inverse of this package's rich physics over a thin numerical core — carries a numerics discipline
    worth having here too: the Mori–Zwanzig roles **State** (a bare struct, every operation external),
    **Generator** (the right-hand side reified with its conditions and scratch behind a fixed verb
    protocol, so a scheme can only consume the physics), **Observables** (pure functions of the state)
    and **Propagator** (stateless scheme tags; per-scheme registers allocated exactly, with no abstract
    fallback; `step!` doing stage arithmetic only), under an observation-first run loop in which
    stopping is the caller's decision, never a run option. A role wears its role name (`State`,
    `Generator`, `Observables`, `Propagator`); a concrete mechanism wears its job (`Processes`,
    `Systems`). The second half of the decision is to **drop the four SciML dependencies**
    (`OrdinaryDiffEq`, `StochasticDiffEq`, `SciMLBase`, `RecursiveArrayTools`) and write the
    integrators the rungs need: the Langevin fluctuation is an Ornstein–Uhlenbeck relaxation whose
    linear part is *exactly* integrable (the flow map over a step is $\exp(-\lambda\,\Delta t)$ with the
    matching exact Gaussian increment — HT's integrating-factor split applied to an SDE), combined with
    a Heun stage on the growth; the parcel's evaporation stiffness is nonlinear, so it takes a
    linearly-implicit (Rosenbrock) scheme with an analytic $2\times2$ Jacobian as a generator verb and
    an embedded-error step controller — the temporal-accuracy control HT deferred because a DNS is
    stability-limited, which the accuracy-limited parcel needs. The work is staged so each stage is
    verified against the previous one: (0) environment-robust oracles for the fluctuation channel
    first (§10), since the seed-pinned goldens cannot survive a change of scheme; (1) the `State`,
    `Observables` and `Generator` reification with SciML still stepping through a thin adapter —
    **verified bitwise** on the parcel, the SLM, the nSLM under both closures, and the adaptive-SDE
    path; (2) the `Propagator` for the Langevin rungs, with order measured by self-convergence and
    statistical agreement with the retired solvers as the transitional oracle; (3) the parcel scheme
    and controller; (4) the run layer (`Simulation`, `advance!`, `run!`, a glaciation criterion), with
    `simulate` kept as the front door; (5) the dependencies retired and the goldens re-baselined in one
    commit. One of HT's mechanisms is deliberately *not* imported: dimensionless control (this
    package is SI). *(The entry originally also excluded HT's deposit-driven observables cache,
    "since recovery costs nothing in 0-D" — a judgment on the one axis the cache is designed to be
    free on, and wrong; decision 16 reverses it and derives the cache for this package.)* The study
    behind the decision, with the module map and the integrator designs, is
    `inspiration/IT-architecture-study.md` (gitignored). (§4, §9, §10)

16. **The observables cache is adopted, and it enters with the propagator (stage 2).** *(2026-09)* HT's
    `ObservablesCache` is not a memoization for speed — by construction it adds nothing to what an
    iteration computes, moves, or stores — but the run's **data-flow contract**: the state holds only
    what is integrated; every value one component computes for another is deposited into a dated
    **slot** at the iteration's end, from the state just produced; a slot *is* the register its
    producer computed it in (taken as scratch mid-iteration, its epoch says so and a read throws);
    nothing is ever recomputed on a read; the observation (the caller's callback) reads through the
    same door; and the **contents are derived from the schedule**, not declared — an observable is
    cached exactly when it is a function of the state at one $t_n$, some component computes it anyway,
    it is materialized whole, and it survives to the iteration's end in a register the iteration
    already owns. So the contents follow the solver options, and a storage decision in a scheme can
    add or remove a slot. Decision 15 excluded this on a cost argument that does not apply; it is
    reversed here, and the reason it was not part of stage 1 is only that the contents are derived
    from the *propagator's* schedule, which in stage 1 was still SciML's. Derived for this package by
    the four tests, under the planned schemes: **cached** — the parcel-mean supersaturations
    $\langle s_\mathrm{w}\rangle$, $\langle s_\mathrm{i}\rangle$ and the mean cubed radii
    $\langle r^3\rangle$ (the closing reconstruction — the next first stage's work moved earlier;
    read by both right-hand-side verbs, the callback, and the recorded solution), the per-particle
    growth rates $\mathrm{d}r/\mathrm{d}t$ (the Heun scheme's first-stage register, deposited at the
    close — the per-particle condensation rates), and their maximum (the one number the
    physics-derived step choice reads, scalar arithmetic and no pass — HT's `max_speed` pattern)
    *(superseded: the maximum was never built — decision 19 dropped the physics-derived step, and no
    slot holds it)*;
    **depends on the configuration** — the tracer variance and mean (nSLM, formed in `prepare!` for
    the noise amplitude) *(superseded: there is no `prepare!`; the variance is formed in the closing
    deposit, and no mean is cached)*, the conditional-rate closure itself (the fitted densities and moments under
    `ConditionalRatesKDE`, the regression slopes under `ConditionalRatesLinear`: built at the closing
    deposit into the generator's closure register *(superseded: the estimate is a cache slot the
    deposit replaces, the generator owning no register — decision 24 and the audit's H8)*, read by
    stage 1, taken as scratch by stage 2 — so
    the closure, the research question, is readable at every instant), and the parcel's $2\times2$
    Jacobian (a Rosenbrock scheme forms it, an explicit one never would); **never** — the exact
    relaxation factor $\exp(-\lambda\,\Delta t)$, the noise increments, the predictor states, the
    embedded error estimate and the controller's next step, which carry $\Delta t$, the scheme's
    coefficients, or the noise and are functions of the state at no instant. One epoch per dynamical
    factor: the Langevin rungs have one (the whole ensemble, empty tracers included, advances in one
    step); the DNS rung will have fields and particles, as HT does. The solution objects `simulate`
    returns become what a *recording* callback accumulates from the cache, so the post-processing of a
    solver's `u` history disappears with the solvers. The cache is the exchange bus the propagator, the
    generator and the run layer are built around, so it is designed and lands **in stage 2**, with the
    first scheme. (§9, §10)
17. **The Langevin rungs step on the package's own exponential schemes; the SDE solvers are
    retired (decision 15, stage 2).** The `Propagator` and `Cache` modules land together, as decision
    16 required. The schemes are `ExponentialHeun` (default) and `ExponentialEuler`: the
    fluctuations' relaxation $\lambda s'$ is advanced exactly by its flow map
    $\alpha = \mathrm{e}^{\lambda\Delta t}$ with the exact Gaussian increment
    $b\sqrt{(\alpha^2-1)/(2\lambda)}\,\xi$ — HT's integrating-factor split applied to the SDE, and
    the very update HT's own stochastic forcing uses — while the growth and the conditional-rate sink
    take a Heun predictor–corrector (one shared increment, HT's `IFHeun` shape) or an Euler step. A
    scheme does stage arithmetic only: its first stage reads the deposited observables from the cache,
    its second reconstructs the means and re-estimates the closure at the predictor (taking the
    closure and sink slots as scratch), and the closing deposit refills every slot from the new state.
    Registers are per scheme and exact (`allocate_buffers`, no fallback): a predictor state for Heun,
    noise registers for Euler. Measured, not asserted: the relaxation is exact at steps of $2\tau$
    (variance within 2 % of $\sigma^2$ over five such steps, $N = 20\,000$); the deterministic
    ($\sigma = 0$) Cauchy ratios are 3.96 (Heun) and 2.02 (Euler) at $\Delta t = 0.02/0.01/0.005$ s —
    a triple starting at $0.4$ s measures the pre-asymptotic transient of the initial ice growth
    (rate $\sim 7\ \mathrm{s^{-1}}$), not the order; against the parcel model at $\Delta t = 0.05$ s
    Heun is at $2\times10^{-5}$ relative, Euler at $2\times10^{-3}$; the ensemble means reproduce the
    retired `SRA2` / `SRIW1` integrations within $|z| \le 1.8$ (SLM, $N = 20\,000$) and $|z| \le 0.3$
    (nSLM, both closures) of the combined sampling error — the transitional oracle, now a test; and a
    stationary step allocates below one ensemble array (the KDE closure allocates, as `KernelDensity`
    does — the recorded reason to raise it to GBGStreamingStatistics). The stepping is $\sim 25\times$
    faster than the fixed-step SDE solvers it replaces. Consequences: `simulate` takes a fixed `dt`
    (`t_max` a multiple of `dt_save`, itself a multiple of `dt`), a `scheme`, and an `rng`; the
    `adaptive` / `progress` keywords are gone (an accuracy-adaptive step over an ensemble is not
    meaningful — the fastest particle would govern — and a *stability* bound from the cached growth
    rates is the run layer's business); the solution objects hold the recorded series and interpolate
    **linearly** between stored instants (the run has no state between them; the SciML dense output
    is gone); the SDE goldens are re-baselined in this same commit; `StochasticDiffEq` and
    `RecursiveArrayTools` leave the dependencies. Along the way the fixed-step `SRA2` reference was
    found to blow up at $\Delta t = 0.2$ s on the standard case (the initial ice growth), which the
    exponential schemes survive at every step size for the fluctuations and at $\Delta t \lesssim 0.1$ s
    for the growth. (§4, §9, §10)
18. **The parcel steps on the package's own Rosenbrock-W scheme; the last SciML dependencies are
    retired (decision 15, stage 3).** `RosenbrockW34` is the ROS34PW1a tableau of Rang & Angermann
    (2005) — the very method the parcel was validated with — in the Rodas form and with the step
    conventions of the SciML implementation it replaces (the tolerance-weighted norm, the PI
    controller with $\beta_1 = 7/(10p)$, $\beta_2 = 2/(5p)$, safety $0.9$, growth bounds $[0.2, 10]$,
    the $[1, 1.2]$ steady band, the Hairer initial step), so that a run reproduces the solutions the
    goldens were captured from. The Jacobian is a generator verb, `growth_jacobian`: the coupling
    through the reconstructed supersaturation is analytic, the law's $s$-derivative exact (the law
    is linear in $s$), and its $r$-derivative at fixed $s$ exactly zero for the bare law and a central
    difference under corrections — a W-method keeps its order with an inexact Jacobian. The parcel
    gets a `ParcelCache` (means, growth rates — the FSAL first stage and the interpolation
    derivatives — and the Jacobian, all deposited at the close) and a pure `step` on its immutable
    two-number struct, the run loop advancing the epoch on acceptance so a rejected step leaves the
    cache current at $t_n$. A cutoff crossing is located by bisecting the crossing step (a few dozen
    $2\times2$ solves once per crossing); `stop_condition = :glaciation` stops there, `:t_max` lands
    and continues with the phase's growth frozen; both are bounded by `t_max`. Measured: glaciation
    at $t = 137.7050961499$ s against the retired solver's step-resolved $137.7050961740$ s
    ($\Delta t = -2.4\times10^{-8}$ s), the ice radius there within $8\times10^{-11}$ relative,
    1839 accepted steps against 1842 — the goldens pass unchanged; the warm-cloud closed form is
    reproduced to $2\times10^{-7}$ relative through the solution's cubic Hermite interpolation (the
    SciML dense output is gone); the fixed-step Cauchy ratio is 8.07 at $\Delta t = 0.05/0.025/0.0125$ s
    (order 3), and the Jacobian matches central differences to $10^{-6}$. **Performance, since the
    parcel is run by the million:** a glaciation run takes $0.41$ ms and allocates $0.26$ MiB
    against the retired solver's $2.4$ ms and $1.5$ MiB — $6\times$ faster — and the suite guards the
    allocation. The first version measured $28$ ms: a closure over the loop's reassigned state and a
    stage tuple rebound inside generator expressions were boxed by the compiler, a $12\times$ slowdown
    from type instability alone; the loop is now its own function with explicit arguments and the
    four stages are written out. `OrdinaryDiffEq` and `SciMLBase` leave the dependencies: the
    package now depends on `KernelDensity`, `Random` and `Statistics` only. Decision 15's stages 1–3 are complete; the run layer (stage 4) and the docs
    sweep remain. (§4, §9, §10)
19. **The run layer: `Simulation`, `advance!`, the observation-first `run!`, and `simulate` as
    sugar (decision 15, stage 4).** HT's §4.7 carried over: a `Simulation` is a **container, not a
    reading surface** — the state is read through `sim.state`, the observables through
    `sim.cache`, each with the accessor that owns it, and the layer adds no forwarding methods;
    `advance!(sim; dt, t_stop)` owns one iteration — on the parcel the step control's next accepted
    step with its rejections and the event location, on a Langevin rung one fixed step — closed by
    the deposit and its completeness check, a hand-fixed `dt` taken as given (no control) and
    `t_stop` clipping the step so a run lands on a time exactly; `run!(callback, sim)` observes
    $n + 1$ instants for $n$ iterations and stops only when the callback says so, any non-`Bool`
    return refused. `GlaciationCriterion(; t_max)` is the packaged observation and it is **one
    criterion on every rung** — glaciation is the liquid being gone, which the parcel reads off its
    mean droplet and a Langevin rung off every sampled droplet (a deterministic $\sigma = 0$
    ensemble glaciates at the parcel's time; a stochastic one keeps the droplets that see positive
    fluctuations alive much longer, which is the physics; both tested). The rungs' `simulate`
    methods move into this layer as sugar: a recording observation — the parcel's records every
    accepted instant and its deposited growth rates, the Langevin's a snapshot every `dt_save` —
    over the same `run!`; they reproduce a hand-run loop **bitwise** and the goldens unchanged. The
    model modules keep only the rung and solution types (and the parcel's event location), which
    is the honest reading of "a rung owns its closure and state layout": how it is run is not the
    rung's. The recorders are plain callable structs, never closures over loop locals, for the
    reason decision 18 records. Two things are deliberately *not* here: an adaptive step for the
    Langevin rungs — the cached growth rates would let one bound the step by the fastest particle,
    but a growth-rate bound degenerates at the cutoff (the frozen particles have rate zero while
    the approaching ones diverge), so an ensemble step governed by its fastest particle is not
    meaningful and a fixed `dt` chosen by the user stays — and a spin-up criterion, the parcel
    having no stationary state to detect. (§4, §9)
20. **The docs sweep closes decision 15 (stage 5).** *(2026-09)* Every surface was swept for the retired
    vocabulary and re-read whole: the status, §2's invariant (the bitwise claim now stated for what
    it covers — the knobs — with the schemes' agreement stated for what it is), §9 rewritten as one
    piece from the run layer down, §10's coverage contract extended to schemes (an order test in a
    measured asymptotic regime, an allocation guard, a benchmark against the previous commit for the
    parcel), §12 opened with the estimator raise to GBGStreamingStatistics, decisions 8 and 10 marked
    superseded in place, and the references completed. One duplication was retired with it: the
    parcel's growth kernel now *is* the ensemble's `∂ₜln_r` (the `/(2r^2)` spelling is gone) — a
    single kernel that decision 22 later rewrote in $r^2$ as `∂ₜr²`, keeping the sharing — which
    moved the parcel goldens at roundoff only — the two spellings had been kept apart for the bitwise
    stage, whose reason ended with the scheme change. The `README` and the docs' front page gain the
    run layer's example. Decision 15 is complete. (§1–§12)

21. **The nonstationary closure is estimated by GBGStreamingStatistics; the statistical models stay
    on the CPU.** The conditional condensation rates $\langle C_\phi' \mid s_\mathrm{w}'\rangle$ — the
    nSLM's research question — were a `KernelDensity` fit at a default bandwidth with no error
    control. They are now read from the sibling package's binned summaries: at every stage state
    the three fluctuation populations are folded into one `Histogram1D` each over a common box and
    the (fluctuation, radius) pairs of the two condensed phases into one `Histogram2D` each; the
    marginal densities and the conditional mean radii are read out post hoc at each summary's
    normal-reference bandwidth (local-linear) on a query grid, and the rates are tabulated there
    for $O(1)$ linear interpolation to the particles. The estimate object carries the summaries, so
    a standard error or any other SS readout is one call away: the closure has become an
    *inspectable* estimate. Owner-ruled with it: **the statistical models stay on the CPU** — SS's
    CPU path is used as such, no array-type genericity enters the Langevin rungs, and the GPU story
    belongs to the DNS rung. Both closures' estimators now reduce in one fused pass with no
    temporaries (the linear closure is bitwise unchanged and allocation-free). The package's floor
    rises to **Julia 1.12** — the fleet's (GBGPeriodicFields and GBGHomogeneousTurbulence are at 1.12,
    SS at 1.11) — and SS, unregistered, is declared through the `[sources]` section of
    `Project.toml`, the Manifest staying out of git (HT commits its Manifest instead; the docs
    workflow adds SS by URL). Measured: the SS closure reproduces the `KernelDensity` one to
    $0.08\,\%$ on the golden run (re-baselined) and stays within $|z| \le 0.3$ of the retired `SRIW1`
    reference; with no particles the two closures still coincide bitwise. **The cost is recorded
    honestly, and it is a request on SS:** a readout there costs one pass over the bins *and an
    allocation per query point* (`local_fit` builds its weights and design matrix afresh each time
    — about 0.2 ms and 450 KiB per query at 1024 bins), so the closure's cost is set by the readouts,
    not the ensemble: on the defaults (256 bins, 64 query points, chosen so the bin width stays a
    fifth of the bandwidth at $10^4$ particles) a step costs about 22 ms and 37 MiB at $10^3$ particles and 27 ms at $10^4$, against 1.5 ms
    and 7 ms with `KernelDensity` at those sizes with `KernelDensity` (which evaluates
    its FFT-binned estimate on a grid once); the first defaults, 1024 bins and 256 points, cost
    257 ms. A vectorized, preallocated fit over a query grid in SS — one pass over the bins per
    query with no allocation — would bring the readouts to well under a millisecond, and belongs
    there (the "raise, don't reimplement" rule), not as a reimplementation here. Until it lands, a
    long nonstationary run is minutes rather than a minute, which is accepted for the closure's
    inspectability; `bins` and `query_points` are keywords of `ConditionalRatesKDE` for a run that
    wants a different trade. `KernelDensity` leaves the dependencies: the package depends on
    `GBGStreamingStatistics`, `Random` and `Statistics`. Roadmap item 0 is closed. (§4, §9, §12)

22. **The state becomes the radius; the schemes step in $r^2$.** *(2026-09)* The state structs held $\ln r$ and
    every rung exponentiated it — the constitutive core, the observables and the closure estimators
    all speak $r$, so the state was the only layer in a different variable, and each crossing of
    that boundary cost a transcendental. Worse, the coordinate *manufactured* the stiffness the
    numerics were built around: the growth $\mathrm{d}\ln r/\mathrm{d}t = A_3 s\, \mathrm{e}^{-2\ln r}$
    has $\partial f/\partial \ln r = -2f = -2 A_3 s / r^2$, which at the cutoff
    $r_\mathrm{min} = 10^{-8}\,\mathrm{m}$ is $2.6 \times 10^{4}\,\mathrm{s^{-1}}$ — while the same
    problem written in $y = r^2$ has

    ```math
    \frac{\partial}{\partial y}\frac{\mathrm{d}y}{\mathrm{d}t}
      = -4\pi \frac{\rho_\mathrm{w}}{\rho_0} A_{2,\mathrm{w}} A_{3,\mathrm{w}} n_\mathrm{w} r
      = -\frac{1}{\tau_\mathrm{phase}} \approx -3.4 \times 10^{-2}\,\mathrm{s^{-1}},
    ```

    *decreasing* as a droplet shrinks. Six orders of magnitude of stiffness, none of it physical:
    for the bare law $\mathrm{d}r^2/\mathrm{d}t = 2 A_3 s$ does not depend on the radius at all, so
    at constant supersaturation $r^2$ is linear in $t$ — the $r^2$ law every cloud-physics text
    writes the solution as. The evidence was measured before the change: the parcel's accepted step
    tracked $r^2$ across five decades of radius (median $\Delta t$ from $7.3\,\mu\mathrm{s}$ at
    $10\,\mathrm{nm}$ to $9.3 \times 10^{-2}\,\mathrm{s}$ at $1\,\mu\mathrm{m}$, a ratio of
    $1.1 \times 10^{9}$ within one run), spending $21\,\%$ of its steps below $0.1\,\mu\mathrm{m}$
    where a droplet is dying and nothing physical happens; and the fixed-step Langevin rungs, which
    adaptivity cannot rescue, left evaporating droplets at $r \sim 10^{-49}\,\mathrm{m}$ at the
    default $\Delta t = 10^{-2}\,\mathrm{s}$ and produced `NaN` at $\Delta t = 1\,\mathrm{s}$.

    **The change.** `ParcelState` holds `r_w`, `r_i` and `PhaseSamples` holds `r`; the growth kernel
    is `∂ₜr²(law, rate_scale, A_3, s, r, r_min)` — the constitutive law itself, with no division —
    and `∂ₜr` beside it for the derivative of the state, which the cache deposits and a solution
    interpolates with *(decision 23 removed `r_min` from the kernel and retired `∂ₜr`: the cache
    now deposits $\mathrm{d}r^2/\mathrm{d}t$)*. Every scheme squares on entry and takes the root on exit: `ExponentialHeun`
    and `ExponentialEuler` advance $r^2$ by their stage combination while the fluctuations keep
    their exact Ornstein–Uhlenbeck flow map, and `RosenbrockW34` runs its four stages on
    $(r_\mathrm{w}^2, r_\mathrm{i}^2)$ with `growth_jacobian` taken in that variable, carrying its
    embedded error back to the state as $e_r = e_{r^2}/(2r)$. A step that would take a radius below
    $r_\mathrm{min}$ **lands on it** in one comparison — the evaporation event, not an excursion to
    absorb.

    **`error_norm` is corrected with it.** Weighting `reltol` by $\lvert \ln r \rvert$ was not
    unit-covariant: the logarithm of a dimensional quantity is $\approx 12$ in metres and
    $\approx 1.6$ in microns, so the same physical run was accepted on different criteria — and
    against `abstol = 1e-6` the relative term never governed at all, leaving the knob dead. The norm
    now weighs `abstol + |r| * reltol` in metres, and the defaults are restated in those units:
    `reltol = 1e-6`, `abstol = 1e-12`, which reproduce the old effective accuracy on a micron-scale
    droplet and deliberately relax it toward the cutoff, where nothing downstream can use the
    precision.

    **Measured.** The parcel glaciation run: **343 accepted steps, 0.067 ms, 35.9 KiB** against
    1838 steps, 0.41 ms and 266 KiB on the log-radius state — $5.4\times$ fewer steps and
    $6\times$ faster — *and* more accurate at the defaults (relative error $2.9 \times 10^{-8}$ in
    the glaciation time against a converged reference, versus $4.5 \times 10^{-8}$ before). The
    growth kernel over $10^4$ particles falls from $3.28$ to $0.18\,\mathrm{ns}$ per particle
    ($18\times$; a hardware `sqrt` replacing `exp`). The Langevin rungs land every evaporating
    droplet exactly on $r_\mathrm{min}$ at every step size tried, up to $\Delta t = 1\,\mathrm{s}$,
    with no `NaN` — their $\Delta t$ is no longer pinned by the smallest droplet in the ensemble but
    by the accuracy of the coupling, against $\tau_{s_\mathrm{w}} = 60\,\mathrm{s}$ and
    $\tau_\mathrm{phase} = 29\,\mathrm{s}$.

    **What is kept.** `RosenbrockW34` stays: the Kelvin term $\propto a/r$ near activation is
    genuinely stiff in every variable, and a W-method keeps its order under the inexact Jacobian a
    corrected law's finite-difference $r$-derivative gives. The physics is unchanged — the parcel's
    golden masters, the warm-cloud closed-form trajectory, the $\Delta r^2$ conservation invariant,
    the $\sigma \to 0$ cross-model reduction and the retired solvers' ensemble statistics all pass
    untouched; the Langevin golden *values* are re-baselined, a change of scheme being exactly what
    they are allowed to move for. **A new exact oracle** replaces what they pinned: with
    $n_\mathrm{w} = n_\mathrm{i} = 0$ there is no supersaturation sink and no forcing, so
    $\langle s_\mathrm{w}\rangle$ is constant to the last bit and
    $r^2(t) = r_0^2 + 2 A_3 s t$ holds exactly — reproduced to machine precision by the parcel
    (through its interpolant), and by both Langevin schemes at every step size including
    $\Delta t = 50\,\mathrm{s}$. It is exact, environment-robust and unit-free, a sharper regression
    net than the values it replaces. (§2, §8, §9, §10)

23. **The cutoff radius $r_\mathrm{min}$ is removed; a particle evaporates to exactly zero.** *(2026-09)*
    $r_\mathrm{min} = 10^{-8}\,\mathrm{m}$ entered as a numerical artefact of the log-radius state —
    $\ln 0$ is undefined — and decision 22 removed the coordinate but kept the guard. In $r^2$
    nothing is singular at $r = 0$: the bare law's rate $2 A_3 s$ does not depend on the radius, the
    reconstruction sees $r^3 = 0$, and complete evaporation is a *transversal* crossing of zero —
    more exactly locatable than a crossing of $10^{-8}$. Of the four jobs the constant was quietly
    doing, two dissolve (the closure estimators' "an evaporated particle contributes nothing" guards
    — at $r = 0$, $C \propto r$ is zero by itself — and the landing floor), one survives
    parameter-free (the glaciation event is $r_\mathrm{w}$ reaching zero), and one survives as the
    modelling statement it always was: a vanished particle does not grow again, `r > 0 ? rate : 0`,
    with no length in it. `CloudSystem` loses the field; no length scale of the numerics enters the
    scenario.

    **Two things had to change with it.** The cache deposited $\mathrm{d}r/\mathrm{d}t = (\mathrm{d}r^2/\mathrm{d}t)/(2r)$,
    which the cutoff was bounding and which is genuinely infinite as $r \to 0$, while
    $\mathrm{d}r^2/\mathrm{d}t$ is finite and, for the bare law, constant through the crossing. The
    deposited growth is now $\mathrm{d}r^2/\mathrm{d}t$ — the variable every scheme consumes (the
    audit of 2026-09-04 asked for exactly this) — so there is one growth verb where there were two,
    the division is gone, and the parcel's Hermite interpolant takes the deposited value directly.
    And the parcel's trial stages must **continue the law through zero**: a stage that overshoots
    $r^2 < 0$ read as a vanished particle gave a rate of zero — a kink inside the step — and the
    controller, seeing it in the embedded error, rejected and shortened its way toward zero
    geometrically instead of landing on it: measured, 42 of 362 accepted steps below
    $10\,\mathrm{nm}$, 26 of them in the last nanometre at $\Delta t \approx 10^{-8}\,\mathrm{s}$. The
    cutoff had hidden the same kink at $10^{-8}\,\mathrm{m}$. `stage_growth_rates(generator, stage,
    start, s_w, s_i)` is the generator verb for a trial stage: a phase present at the start of the
    step keeps its law through the stage (the linear continuation of $r^2(t)$ the event location
    needs), a phase already at zero stays frozen. The Langevin schemes, at a fixed step with no
    controller, are unchanged.

    **Measured.** The parcel glaciation run: **297 accepted steps, 0.050 ms, 35.2 KiB** against
    343 steps, 0.067 ms and 35.9 KiB before — $13\,\%$ fewer steps, $25\,\%$ faster — with no
    accepted step below $100\,\mathrm{nm}$ at all: the droplet goes from there to zero in the one
    located step. The glaciation time moves by $+2.3 \times 10^{-4}\,\mathrm{s}$ on $137.7\,\mathrm{s}$,
    exactly the time the last $10^{-16}\,\mathrm{m}^2$ of $r^2$ take at the glaciation
    supersaturation: the crossing now reaches zero rather than stopping short of it. The Langevin
    golden means move by $0.1\,\%$ for a real reason: the old landing froze any droplet whose $r^2$
    dipped below $10^{-16}\,\mathrm{m}^2$ although it had not evaporated, and such a droplet now lives
    and can regrow — the cutoff was killing droplets. Every analytic oracle passes untouched (the
    $r^2$ law, the warm-cloud closed form, the $\Delta r^2$ invariant, the $\sigma \to 0$ reduction,
    the retired solvers' statistics); the goldens are re-baselined.

    **What this does not decide.** Whether a completely evaporated droplet may re-form when the
    supersaturation turns positive again — the model carries a fixed $n_\mathrm{w}$, which reads as
    a persistent nucleus population — is a physics question the guard `r > 0` answers *no* to, as the
    cutoff always did. It is now visible as one line and should get its own decision when a warm
    oscillating case needs it. And when Köhler / kinetic corrections are composed in, the Kelvin
    term's $a/r$ singularity is physics, regularized by physics — the kinetic factor $r/(r + \ell)$
    and the dry core — never by a numerical length: $r_\mathrm{min}$ must not come back under a new
    name. (§2, §5, §9, §12)

24. **The cache moves below the generator; `deposit!` moves to the producer.** *(2026-09)* HT's `Cache` is
    dated storage that imports nothing above `Observables`; the verb that fills it, `deposit!`,
    lives with the producer (`Propagator`, since it needs the scheme's scratch); the constructor
    allocates slots at "never deposited" and `Simulation` seeds. CP's `Cache` had `using`ed
    `Generator`, evaluated the right-hand side and the closure inside its own `deposit!`, and
    deposited from its constructors — the cache was a producer sitting *above* the generator, the
    include order inverted against HT's, and the study's claim "include order mirrors [HT]'s" false
    (the fidelity audit of 2026-09-04, theme T3: findings H1, R-C, P7, C3, C15).

    **The change.** `Cache` is included before `Generator` and names nothing of it — the include
    order itself now makes a cache that computes unwritable, and a test pins it. `ParcelCache(state)`
    and `StochasticModelCache(state; closure)` allocate every slot at "never deposited"; `closure` is a
    prototype value that types the closure slot (`empty_closure(generator, state)` builds an empty
    estimate of exactly the type `estimate_closure` returns — unit boxes, zero tables, computed from
    nothing). Producers fill slots through unexported stampers — `take_growth!` / `deposit_growth!`,
    `deposit_numbers!`, `deposit_closure!`, `take_drift!` / `deposit_drift!`, `deposit_jacobian!` —
    each dating its slot at the current epoch, on HT's `take_*!` / `deposit_*!` pattern. `deposit!`
    — the one orchestration of those, at an iteration's close — lives in `Generator`: the producer
    of everything deposited (the means through `Observables`, the rates, the Jacobian, the closure,
    the sink). It needs no scheme scratch here, so it sits one module below HT's home for it, with
    the same rationale: with the producer, never in the store. `Simulation` makes the seeding
    deposit (`deposit!(StochasticModelCache(state; closure = empty_closure(…)), state, generator, 0.0)`); a
    read before it throws "never deposited", which is now a state a cache can actually be in. The
    shared generics `growth_rates` / `growth_jacobian` — one name reading the deposited value off a
    cache or evaluating it on a state through a generator — are homed in `Cache`, the lower module,
    and extended by `Generator`: HT's one-generic rule (its decision 46) with the generic where HT
    puts it. The double evaluation `ParcelCache`'s constructor did (means and Jacobian computed, then
    the deposit computing them again) is gone with the constructor's work.

    **Measured.** No cost: the parcel glaciation run is 297 accepted steps, 0.050 ms, 35.2 KiB — the
    figures of decision 23 to the digit — and every golden and oracle passes unchanged; the change is
    a boundary, not an algorithm. Include order: `Thermodynamics → Processes → Systems → State →
    Observables → Cache → Generator → Propagator → ParcelModels → StochasticModels → SimulationRun`.

    **What it does not do.** The closure estimate is still allocated afresh at every stage
    (`estimate_closure` returns a new object), so the closure slot is a value the deposit replaces
    rather than a register the producer computes into — the audit's H8, waiting on resettable
    summaries in GBGStreamingStatistics. And the scheme still reconstructs the mean supersaturations
    itself at its later stages (audit theme T2), which the whole-RHS protocol will absorb next.
    (§4, §9)

25. **The whole-right-hand-side protocol: a scheme hands in a state and a time, never a mean.** *(2026-09)*
    HT's decision 31 — "both schemes now contain no physics: no viscosity, no forcing calls, no
    conditions" — exists because a scheme that assembles the right-hand side from parts can pair a
    stage with the wrong intermediate, which is how HT's decision-29 bug silently dropped an order.
    CP's schemes were doing exactly that: `Propagator` imported `mean_s_w` / `mean_s_i`, reconstructed
    the parcel means at every stage itself and threaded them into `growth_rhs!`, `estimate_closure`
    and `fluctuation_sink!`; derived the Ornstein–Uhlenbeck flow map and increment from a bare
    `relaxation_rate`; and dispatched on the generator's closure type to find the noise amplitude
    (the fidelity audit's theme T2: H2, P3, P4, P5, P10, R§1–2). Decision 23 had already taken
    `r_min` and the cutoff landing out of the scheme.

    **The change.** Every verb a scheme consumes takes `(state, t)`. On the Langevin rungs
    `rhs!(d, generator, x, t)` is the whole right-hand side at a stage: the means reconstructed from
    `x` at `t`, the growth of every radius into `d`'s radius slots, the closure estimated from the
    ensemble, the sink on every fluctuation into `d`'s fluctuation slots — once, together — returning
    the reconstruction and the closure for the deposit to store. On the parcel, `growth_rates`,
    `stage_growth_rates` and `growth_jacobian` each take `(generator, state, t)` and reconstruct the
    means inside. `fluctuation_transition(generator, tracer_variance, dt)` hands the scheme the exact
    Ornstein–Uhlenbeck transition as `(; decay, noise)`; the scheme applies it and computes nothing
    about it — where HT's factor verbs return the flow map's parameters over a substep. The stationary
    rung's constant amplitude is reached by passing `nothing` for the variance, a branch on the
    *state's* shape (does it carry tracers?), so the scheme dispatches on no generator type. The Heun
    corrector's growth register moves into `IntegratorBuffers` (`rhs`), so the right-hand side is no
    longer formed over the predictor state's own radius arrays — the aliasing `growth_rhs!(x★, …, x★, …)`
    that a docstring licensed and HT's `_consumed` convention would have named is gone (P4); the sink
    part still lands in the cache's drift slots taken as scratch, HT's take/deposit pattern. `deposit!`
    is `rhs!` into the cache's registers plus the stampers: one evaluation of the physics per closing
    deposit, the same one the scheme's corrector makes. `Propagator` now imports from `Generator` only
    `stage_growth_rates`, `rhs!` and `fluctuation_transition`, nothing from `Observables`, reads no
    `generator.conditions`, and a test pins all of it. The parts — `growth_rhs!`, `estimate_closure`,
    `fluctuation_sink!`, `conditional_sink` — remain readable on their own, for tests and observation;
    no scheme calls them.

    **Measured.** No cost: 297 accepted steps, 0.052 ms, 35.2 KiB on the parcel (0.050 before — each
    parcel verb now reconstructs its own two means, scalar arithmetic); every golden and oracle passes
    unchanged; the stationary step still allocates nothing at the ensemble's scale. 247 tests.

    **What remains of T2.** Nothing in the scheme. What the audit called the mismatched-intermediate
    class is now unrepresentable in the same sense as HT's: a stage's `t` and its state enter one
    verb together. (§4, §9)

26. **The event location moves beside the step and lands on the closed-form crossing.** *(2026-09)* The
    parcel's crossing of complete evaporation was found by bisecting the step length — up to sixty-four
    Rosenbrock steps per crossing, about forty in practice — from `_crosses` / `_land_on_crossing`
    homed in `ParcelModels`, a module whose docstring said "types", which had to import
    `Propagator.step` to do it, and which the run layer reached through underscore-private names (the
    fidelity audit's H7, R-J, L12: a mechanism wearing a types module, against HT's "a mechanism
    wears its job"). It bisected because `step` returned only the landed, clamped radius: the sign
    that locates the crossing was discarded inside the scheme.

    **The change.** `step` returns a third value, the scheme's working variable $r^2$ at the end of
    the step *before* landing — negative where a phase was carried past zero. `crosses(start,
    squared_radii)` and `land_on_crossing(scheme, state, generator, buffers, cache, t, dt, proposal,
    squared_radii)` live in `Propagator`, beside the step they drive, exported and documented;
    `ParcelModels` holds types only and imports nothing from the numerics. The landing is the Illinois
    iteration — a bracketed secant on $r^2(\tau)$ over the step length, the bracket $(0, r_n^2)$ and
    $(\Delta t, r^2(\Delta t) \le 0)$, to a bracket width of $10^{-12}\,\Delta t$, the bisection's
    tolerance. Its first chord is the closed-form crossing of the bare law at frozen supersaturation,

    ```math
    \tau^{*} = -\frac{r_n^2}{(\mathrm{d}r^2/\mathrm{d}t)_n},
    ```

    exact there because $r^2$ is linear in $t$ and the scheme integrates a constant right-hand side
    exactly — roadmap item 0's second loose end. With the supersaturation varying over the step the
    secant adds evaluations superlinearly. The returned step is always a crossing one, so the landed
    phase is at exactly zero.

    **Measured.** On the coupled glaciation crossing of the reference run, **six** scheme
    evaluations inside the landing (a counting wrapper scheme, from the state at $t = 137.70\,\mathrm{s}$
    with a $0.5\,\mathrm{s}$ step) against about forty for the bisection; on the frozen-supersaturation
    oracle, one. The glaciation time of the reference run is decision 23's golden to the last digit,
    $137.70532408654208\,\mathrm{s}$; the run is 297 accepted steps, $0.050\,\mathrm{ms}$. Two new exact
    oracles: with $n_\mathrm{w} = n_\mathrm{i} = 0$ and $s_\mathrm{w} < 0$ a droplet vanishes at
    $t^{*} = r_0^2 / (2 A_3 \lvert s \rvert)$, and both `land_on_crossing` on one step and the
    glaciation run reproduce it to $10^{-12}$. (§4, §9, §12)

27. **The element-type invariant is made true, and tested.** *(2026-09)* §2 and §8 asserted that a run is
    `Float32` or `Float64` throughout and that this was tested; the fidelity audit found it neither
    held nor tested above `growth_rate` (R-A, H4, C16): `thermodynamic_parameters` returned `Float64`
    constants whatever the reference state, the ensemble was sampled with `randn` in `Float64` beside
    `T` radii, the ROS34PW1a tableau promoted every parcel stage, the recorders and all three solution
    types were hard `Float64`, and a `Float32` parcel run failed at `sim.state = proposal`.

    **The change.** `T` enters once, as the element type of the `ReferenceThermodynamicState`
    (`element_type(system)`), and flows: `thermodynamic_parameters` returns every number in the
    type of its arguments; `compile_conditions` converts the phases' numbers and the Damköhler knobs
    to it and `LangevinGenerator` the turbulence parameters; the ensemble is sampled with
    `randn(rng, T, N)`; the step converts the tableau to `T` (`_tableau(T)`, the identity for
    `Float64`); the clock — `Float64` on every rung, as HT keeps time — meets a state quantity at
    exactly one point, the forcing term of the reconstruction, and is cast there; `ParcelRecord`,
    `StochasticModelRecord`, `ParcelSolution` and both Langevin solutions are parametric in `T`, their `t`
    series `Float64`, their interpolants formed in `T`. Three prefactors of the form `2π · …` /
    `4π · …` were `Float64` before meeting anything (`Int * π` promotes) — the linear closure's was
    the one that broke a `Float32` run outright, returning `LinearConditionalRates{Float64}` into a
    `Float32` slot; all three now multiply `π` last. `test/element_type.jl` pins, over
    `(Float32, Float64)`, the conditions, the state, the cache slots, the Jacobian, the transition, the
    recorded series, the interpolants and the closure estimates of every rung, and that the two
    precisions' glaciation times agree to `1e-5` (measured `1.5e-7`, Float32's own accuracy).

    **Measured.** `Float64` is untouched: 297 steps, 0.050 ms, every golden and oracle to the digit.
    A `Float32` parcel run at the default tolerances takes the same 297 steps and lands at
    $137.70534\,\mathrm{s}$ against $137.70532\,\mathrm{s}$; the `Float32` KDE closure runs through
    GBGStreamingStatistics unchanged. What this does not do: the DNS rung will need a frame
    (`SimulationDomain`'s role) carrying the storage backend as well as `T`; the reference state is
    that frame's element-type half until then. (§2, §8)

28. **The hygiene pass: guards HT has, stale surfaces, and three run-layer semantics.** *(2026-09)* The
    fidelity audit's themes T7, T9 and T10, closed together (2026-09-07).

    *Stale surfaces (T7).* Decision 16 advertised three things never built — a cached growth-rate
    maximum, a `prepare!` verb, a generator closure register — and now carries *(superseded)* notes
    at each, the log being append-only. The §4 table named a `Models` module that does not exist and
    listed `DNS` / `LES` types that are unbuilt; it now names `ParcelModels` / `StochasticModels` and
    points at the roadmap. `CLAUDE.md`'s CI matrix line and `test/runtests.jl`'s header were rewritten
    to what the workflow and the suite are.

    *Guards (T9), each in HT's register — the argument, its value, the remedy.* The front door
    validates and nothing below it guesses: `ReferenceThermodynamicState` (positive, finite $p_0$, $T_0$),
    `GasPhase` and `CondensedPhase` (finite; $n, r \ge 0$), the Langevin model types ($N \ge 1$, a
    tracer count of at least two, $\sigma \ge 0$, $\tau, \tau_\varepsilon > 0$), the parcel's
    `reltol` / `abstol` (positive, finite), a Langevin `dt` (positive, finite — `Inf` used to pass
    `dt > 0`). `LangevinGenerator` takes its turbulence parameters as named keywords rather than a
    splat, so a misspelt one is refused by the language instead of merged into the conditions and
    missed later as an absent field. `RosenbrockW34` declares `order(::RosenbrockW34) = 3` and the
    controller and initial step take it from the scheme — no fallback, a second parcel scheme cannot
    silently inherit another's exponents (HT's rule for `recommended_cfl`). A step that leaves a
    non-finite state is an error on both rungs, raised *after* the closing deposit so the cache
    stands at the last finite instant (HT's post-deposit blow-up guard). `step!` refuses another
    scheme's `IntegratorBuffers`; `deposit!` refuses a tracer-carrying state into a cache built
    without drift slots. What is *not* added: a physical bound on the Langevin `Δt` — that is the
    convergence study of roadmap item 0, a defaults decision, not a guard; decision 29 measures what
    bounds it.

    *Run-layer semantics (T10).* A time budget composes with a criterion: `run!(…; t_stop = T)` now
    lands on `T` and **stops there** whatever the callback would say next, where before the next
    `advance!` threw; stopping is still the observation's — the budget is a landing that ends the
    loop, and a hand-run `advance!` at the budget still refuses. `GlaciationCriterion` **warns**
    when it gives up at `t_max` with droplets still present, as HT's `StationarityCriterion` does at
    its cap. A hand-fixed `dt` on the parcel takes the step as given and touches no controller memory
    (`step_factor!` used to run anyway). `StochasticModelRecord` records the clock as it ran, not a nominal
    $j \cdot \Delta t_\mathrm{save}$ — the stored `t` is now the instant the stored mean was
    reconstructed at. Two run-level forms HT has and CP lacked: `deposit!(sim)` and
    `state_modified!(sim)`, the latter re-depositing and, on the parcel, forgetting the controller's
    memory (`restart!`) and proposing a fresh first step — a hand-written radius no longer leaves
    `sim.dt` stale. The module docstring no longer claims the layer holds no numerics: it holds the
    parcel's acceptance policy and the event-location orchestration. The nonstationary rung's
    "`simulate` reproduces a hand-run loop bitwise" is now tested (it was tested on the other two).
    The injection door (adopt a caller's state at construction) stays deferred: the generator is
    baked to the sample through $s_{\mathrm{w},\mathrm{inv}}$, so adopting a state means rebuilding
    the generator, a design of its own. (§4, §9)

29. **The nonstationary transition carries the variance exactly; the frozen amplitude was first
    order.** The fidelity audit's T12 (R-H): the nSLM's noise amplitude $b = \sqrt{2\langle s'^2\rangle/\tau}$
    is state-dependent and was frozen over the step from the deposited tracer variance — the
    left-endpoint rule HT's decision 58 warns can collapse an order — and decision 17's Cauchy
    ratios were measured at $\sigma = 0$, so its order had never been measured.

    **Measured (2026-09-07).** Iterating the scheme's own transition as the mean-field variance
    recursion $v \to \texttt{decay}^2 v + \texttt{noise}^2$ with no particles, against the variance
    equation's closed form $v_0\, \mathrm{e}^{-2T/\tau_\varepsilon}$ ($\tau = \tau_\varepsilon = 60\,\mathrm{s}$,
    $T = 60\,\mathrm{s}$): the frozen amplitude drifts by $+2.7\,\%$, $+1.34\,\%$, $+0.67\,\%$,
    $+0.33\,\%$, $+0.17\,\%$ at $\Delta t = 0.8, 0.4, 0.2, 0.1, 0.05\,\mathrm{s}$ — a ratio of $2.0$
    per halving, **first order** — with the coefficient derived by hand,

    ```math
    \frac{v(T)}{v_0\,\mathrm{e}^{-2T/\tau_\varepsilon}} - 1 \approx \frac{2\,T\,\Delta t}{\tau\,\tau_\varepsilon},
    ```

    ($0.0133$ predicted, $0.0134$ measured at $\Delta t = 0.4$). A Monte Carlo of $10^5$ tracers
    confirms it: $+1.3\,\% \pm 0.45\,\%$ at $\Delta t = 0.5$, noise-level at $0.05$. Over the
    reference run's $350\,\mathrm{s}$ that is $0.2\,\%$ at the default $\Delta t = 0.01$ and $10\,\%$
    at $\Delta t = 0.5$ — the bound roadmap item 0's convergence study would have run into.

    **The change.** `fluctuation_transition` on the nonstationary closures now sets the increment's
    scale from the variance the step must carry,

    ```math
    \texttt{noise}^2 = \langle s'^2\rangle \bigl(\mathrm{e}^{-2\Delta t/\tau_\varepsilon} - \mathrm{e}^{2\lambda\Delta t}\bigr),
    ```

    which makes the mean-field recursion exact for any step — the same principle as decision 17's
    exact relaxation, applied to the one coefficient that was still explicit. It agrees with the
    frozen amplitude to first order in $\Delta t$ (so a run at the default step is unchanged to
    $0.2\,\%$ in the variance), and on the stationary rung the transition is unchanged (there the
    amplitude is a constant and $\sigma^2(1 - \texttt{decay}^2)$ was already exact). The continuous-time
    coefficient `noise_amplitude` stays, as the SDE's $b$; the transition no longer freezes it. The
    conditional-rate sink is still integrated explicitly by the scheme's stage combination — the
    variance carried exactly is the sink-free part, as before.

    **Verified.** The recursion test reproduces $v_0 \mathrm{e}^{-2T/\tau_\varepsilon}$ to $10^{-12}$
    at $\Delta t = 0.8$ and $0.05$; the Monte Carlo oracle now passes at $\Delta t = 0.5$ where the
    frozen amplitude sat $1.7\,\%$ high; the nSLM goldens are re-baselined (the default-step values
    move at the $10^{-4}$ level, as the first-order agreement predicts); every other oracle is
    untouched. (§9)

30. **Documentation craft, adopted from GBGHomogeneousTurbulence with its checks.** *(2026-09)* The
    fidelity audit's T8 and T13. The findings were a list of habits HT has and this package had not
    adopted, and the one it had stated and broken — 37 identifiers with subscripts against its own
    §3 rule.

    *Code level (`fc08786`).* File names match module names (`ParcelModels.jl`,
    `StochasticModels.jl`); the umbrella exports the whole hand-run protocol, as HT does, all but
    `Thermodynamics`' constants; the pure parcel step is `propose` (it shadowed `Base.step`); the
    subscripted identifiers are gone (`dr²dt`, `∂s_growth_rate`, `f1`, `d0`, …); every test file is
    a module of its own and standalone-runnable, with its own `SKIP_GOLDEN`; `bench/parcel.jl` is
    the benchmark harness the definition of done had no harness for.

    *Docs level.* Every docstring follows HT's template — signature line, what-not-how, "The
    arguments are:" for three or more arguments (28 docstrings gained one), `# Examples`, a
    120-word paragraph cap (five split), citations as linked titles with journal, volume and pages
    (all nine converted, §14's incomplete entries completed) — and **no dead references** on the
    user-facing surface: seventeen docstring lines cited `§n` or "decision n", which read as
    nothing at the REPL; they are gone, the pointers moved to `#` comments where they earn their
    place, and `docs/make.jl` now refuses a docstring that carries one (`lint_dead_references`),
    lists every module, and sets `checkdocs = :exports` — the strictness `CLAUDE.md` claimed was
    now pinned in the file. The five `@autodocs` API pages are hand-written `@docs` lists and the
    umbrella page carries an `@index`; every module docstring has its signature line and a linked
    contents list; the umbrella docstring is an identity paragraph rather than "our very own
    package". The decision log is dated from its commits. §3 states the template and its checks
    together, HT's rule-plus-check pairing, and names the two HT pages (notation, validation) this
    package defers. `CLAUDE.md` gains the docstring rules, a Notation point in its five-point
    check, working agreements, and a self-guards section written from this week's misses.

    What is not adopted: HT's `docstring_shape.csv` ratchet (a per-docstring baseline that fails the
    build if a docstring grows) and its notation-variant lint — the paragraph cap and the
    dead-reference lint are the two checks that would have caught this package's actual defects,
    and the rest can follow when a defect they would catch appears. (§3)

31. **Four decisions the audit found undocumented, now recorded.** *(2026-09)* The fidelity
    audit's T11 and the questions decisions 23 and 30 surfaced. None changes code.

    *The solution types are a deliberate divergence from HT.* HT returns no solution object — a
    run's output is what an observation recorded, and its fields are too large to keep. This
    package's `ParcelSolution`, `StationaryLangevinSolution` and `NonstationaryLangevinSolution`
    are kept on purpose: a 0-D rung's whole output *is* a trajectory of a few numbers per instant,
    the callable interpolant is what the analytic oracles, the cross-model reduction and the papers'
    figures consume, and the parcel's Hermite interpolant in $r^2$ is exact for the bare law — a
    property no observer could offer. They are built by the observation-first loop (a recording
    callback), so the run layer is HT's; the divergence is in what `simulate` hands back. The DNS
    rung will follow HT: observers, no solution object. *(Withdrawn by decision 33: the solution
    objects were inherited, not chosen; the recorders now offer the interpolant themselves.)*

    *The turbulence parameters live on the Model, not the System.* $\sigma_{s_\mathrm{w}}$,
    $\tau_{s_\mathrm{w}}$ and $\tau_{\varepsilon_{s_\mathrm{w}}}$ describe turbulence a Langevin
    rung *does not resolve* and must assume; they are the closure's parameters, and the DNS rung will
    *compute* them from the resolved flow rather than take them as inputs. The `System` carries what
    every rung shares — the reference state, the phases, the exchange processes — and these are not
    shared across the ladder, so §2's "the System carries the environment" is read as "the
    environment every rung sees". A scenario that *prescribes* turbulence statistics as physics
    (a chamber with measured $\sigma$, $\tau$) would argue the other way; if one arrives, a
    `Turbulence` component on the `GasPhase` is the shape, and the Langevin rungs would read it
    instead of their own fields. *(Reversed by decision 40: the chamber is this package's own
    second reference, and the turbulence is now `SupersaturationFluctuations` on the `GasPhase`.)*

    *A completely evaporated droplet does not re-form.* The guard `r > 0 ? rate : 0` in the growth
    kernel — all that is left of $r_\mathrm{min}$ — says that a phase at zero has nothing to grow
    on. The model's fixed $n_\mathrm{w}$ reads as a persistent nucleus population, which would argue
    that a vanished droplet should re-activate when the supersaturation turns positive. For the
    glaciation problem the two agree (the supersaturation never turns positive again); for a warm
    oscillating parcel they do not. Recorded as irreversible, the behaviour the validated models
    always had, until Köhler physics gives a droplet a dry core to sit on — at which point the
    question dissolves: the particle never reaches zero.

    *`Processes` holds the laws, `Systems.Process` the processes.* The module was named before
    decision 13 made the phase-graph edge first-class and took the word "process" for it; the module
    holds the constitutive rate laws those edges carry (diffusional growth today; collection kernels
    later), and its docstring now says so in its first line. The name stays — the two meanings are
    one sentence apart and every reference site reads correctly — and would become
    `ConstitutiveLaws` if a third kind of law made the overload confusing. Sedimentation, a
    transport law rather than an exchange, belongs to the position-carrying rungs' particle motion,
    not to this module; chemistry stays a consumer sub-package (§12).

    With this entry every theme of the fidelity audit of 2026-09-04 is closed — decisions 23 to 31
    — except the audit's H8 (the closure estimate as a register the producer computes into), which
    waits on resettable summaries in GBGStreamingStatistics. (§2, §5, §6, §9)

32. **The conditions are one typed struct; a run's facts are the generator's own fields.** *(2026-09)*
    Asked what this package's analogue of HT's `FlowConditions` was, the honest answer was
    "`generator.conditions`, a `NamedTuple`, and it is the least [HT]-shaped object in the package":
    untyped and unnamed, validated only upstream, and mixing three kinds of numbers — the conditions
    proper, the scenario's phase data, and facts derived from the initial state ($s_{\mathrm{w},\mathrm{inv}}$,
    the initial radii) that made the generator "baked to the sample". At the bottom of it was the
    oldest preserved thing in the package: `thermodynamic_parameters` returning the flat tuple the
    pre-refactor `simulate_*` functions took, carried up through `compile_conditions` unchanged.

    **The change.** `Conditions{T, LW, LI}` is a struct — the thermodynamic coefficients in the
    run's element type, the phases' numbers, the edges' laws and knobs with the sink knobs folded
    into $A_2$, and the turbulence parameters ($\sigma$, $\tau$, $\tau_\varepsilon$; `NaN` where a
    rung has none, $\tau_\varepsilon = \infty$ on the stationary rung, which lets one relaxation
    formula serve both — *the turbulence left the struct with decision 40; the relaxation formula
    had a separate stationary method all along*) — with an inner constructor that refuses a non-finite or negative number,
    naming the field and the value, so a hand-built generator is guarded at its own boundary, not
    only at the front door. `Conditions(system; …)` is the compiler; `compile_conditions` and the
    tuple merges are gone. The generators keep the record as a field, as `ResolvedGenerator` keeps
    `FlowConditions`, and carry the facts a run fixes from its initial state as **named fields of
    their own** — `s_w_inv` on both, `r_w_initial` / `r_i_initial` on the parcel's (*the latter two,
    read by nothing, deleted by decision 40*). The observables
    take the invariant as an explicit argument, `mean_s_w(state, t, conditions, s_w_inv)`: nothing
    state-derived hides in a condition any more, and the generator's state-dependence is written
    where it can be seen — which is what an injection door would have to rebuild. Every verb still
    reads `p.A_3_w` as before: the field names are the tuple's, so the change is a type and a
    boundary, not a vocabulary. `thermodynamic_parameters` stays as the record's thermodynamic half
    and the oracle for the constitutive numbers.

    The solutions carry `parameters::Conditions` and an `s_w_inv` of their own for now; both go with
    the solutions in decision 33. (§4, §9)

33. **No solution objects: the recorders are the result, `simulate` is one line of sugar.** *(2026-09)*
    Asked why the package returned `ParcelSolution`, `StationaryLangevinSolution` and
    `NonstationaryLangevinSolution` when HT returns nothing of the kind, the honest answer was that
    they were the pre-refactor `simulate_*` functions' return values, carried through decisions 15–20
    unexamined and then rationalized as a divergence (decision 31). With them came a train of small
    preserved choices: the `stop_condition::Symbol` and `t_max` keywords, the `fast_condensation_model::Bool`
    selecting a closure the generator already had a type for, `dt_save` as a `simulate` argument
    rather than the recorder's, the solutions' `parameters` field, and `simulate` itself as a verb
    with a docstring per rung — a second front door beside `Simulation` + `run!`.

    **The change.** The three solution types are gone; `ParcelModels` and `StochasticModels`
    hold the rung types only. The recorders are public and are the result: `ParcelRecord(sim)`
    and `StochasticModelRecord(sim; t_stop, dt_save)` are the packaged recording observations —
    callbacks of `run!` that write the series from the cache and the state (the parcel's every
    accepted instant with its deposited means and growth rates; a Langevin snapshot every `dt_save`,
    the tracers' column `nothing` on the stationary rung, as the cache's slots follow the
    configuration) — and afterwards the recording, readable as series and callable at a time for
    the interpolated state (Hermite in $r^2$; linear between snapshots). A recorder keeps the run's
    generator for the reconstruction, so `parameters` is `record.generator.conditions` and the
    invariant `record.generator.s_w_inv` — the same objects a hand loop reads. The nonstationary
    rung's closure is the **model's**: `NonstationaryLangevin(…; closure = ConditionalRatesKDE())`,
    `ConditionalRatesLinear()` for the former `fast_condensation_model` — a modelling choice, so it
    lives with the rung, not the run. `simulate(model, system; …)` is one method per rung and one
    line each: assemble a `Simulation` with the rung's keywords, record it, hand the recorder back —
    the parcel under `stop = GlaciationCriterion()` (`nothing` for none) to `t_stop = Inf`, a
    Langevin rung to `t_stop` with `dt_save`. `t_max` is gone from every signature but the
    criterion's give-up budget.

    **The witness.** Every golden value and analytic oracle passed unchanged through the new path,
    and the "reproduces a hand-run loop bitwise" tests hold on every rung: the recorders are the
    same observations the loop made before, with the copy into a second object removed. The parcel
    benchmark is unchanged. Decision 31's "solution objects as a deliberate divergence" is
    withdrawn: the divergence was inherited, not chosen. (§4, §9)

34. **No golden-master values; regression witnesses instead.** *(2026-09)* The captured values
    — the parcel's glaciation time and final radii, the Langevin ensembles' final mean radii —
    were the refactor's anchor from decision 15 on, and they did their last job in decision 33,
    witnessing bitwise that the recorders reproduce what the solutions used to hold. What they
    could never do is say whether an answer is *right*: a golden proves the answer has not changed,
    depends on the resolved environment and the random stream, and so was skipped on CI —
    the one place a from-scratch resolve happens. HT keeps none.

    **The change.** The goldens and `SKIP_GOLDEN` are gone; the whole suite runs everywhere. What
    pins the package is what already pinned it more sharply: the $r^2$ law, the warm-cloud closed
    form, the $\Delta r^2$ invariant, the equilibrium radius, the OU statistics, the $\sigma \to 0$
    reduction to the parcel, the retired solvers' ensemble statistics, the tracer-variance decay,
    and the element-type and structural tests. `bench/parcel.jl` is the cost ledger and prints the
    glaciation time beside the cost figures. And `test/regressions/` is opened, as HT's: one
    standalone file per confirmed defect, named by the date of its discovery, asserting the
    invariant the defect violated without prescribing the mechanism — the Langevin interpolant
    that cubed log-radii (the audit of 2026-09-04, promoted from `stochasticmodel.jl`) and the
    parcel's step control creeping to zero at a trial-stage kink (decision 23: no accepted instant
    below 10 nm, the last steps of the same order as those before). A confirmed defect is promoted
    there as part of its fix. The definition of done loses "ships a golden master" and gains
    "ships an oracle or a cross-model check". (§3, §5, §10)

35. **The published docstrings speak physics, not architecture.** *(2026-09)* Read as a user
    rather than as its author, the API reference turned out to be written in this package's own
    dialect. Across the docstrings: 87 uses of "rung", 21 of "slot", 11 each of "register" and
    "edge", 8 of "bare law", 7 of "the run layer", plus "knob", "front door", "sugar", "stamper",
    "hand-run", "observation-first", "reified", "bitwise", "SoA", one "ladder" and one comparison
    to a sibling package by name — words a cloud physicist cannot look up, wrapped around
    statements about module ownership, layering and data-flow contracts that no user can act on.
    The error messages were the same: `"must be a non-negative, finite knob"`, `"the cache has no
    drift slots"`, `"the observation callback must return a Bool"`, `"undeposited — a scheduling
    bug"`. A docstring is read at the REPL by someone who will never open this document; all of
    that belongs *here*, and in `#` comments.

    **The change.** Every docstring in `src/`, and every documentation page except this one, was
    rewritten for one reader: a cloud physicist who knows thermodynamics, turbulence and ODE/SDE
    integration, has never seen the design record, and wants to call the function. Standard
    vocabulary of physics and numerical analysis is untouched — closure, sink, Damköhler, tracer,
    Ornstein–Uhlenbeck, Rosenbrock-W, embedded error, PI control, Hermite interpolation, stage,
    predictor. What went is the coined half: "rung" became *model*, "edge" *process*, "knob" *the
    dimensionless factor that multiplies …* (said explicitly of $A_2$ and $A_3$, which are now
    introduced where they are first used), "register" *workspace*, "slot" *entry*, "sugar"
    *convenience function*, "front door" the plain statement of what the constructor rejects. §3
    gains the rule, and `docs/make.jl` gains `lint_in_house_vocabulary`, which fails the build on a
    docstring carrying any of the coined words — the rule-plus-check pairing, since a rule without
    a check is a wish. The residue after the pass is one word in one docstring, from 176. One
    public name changed with the vocabulary: `closure_slot` became `empty_closure`, an exported
    name being the one place on the user-facing surface no rewriting could reach — and with it
    "slot" is gone from every name in the package, not only from its prose. `ReferenceState`
    became `ReferenceThermodynamicState` (and its keyword `reference_thermodynamic_state`) in the
    same spirit: it holds exactly the three numbers `thermodynamic_parameters` takes, it is the
    basis on which the *ice* coefficients are evaluated as much as the water ones — so it is not
    the air's state — and under the old name it read as a member of the `State` family, which is
    the evolving state a model integrates and the opposite kind of object.

    **What reading it as a user found.** The rewrite was audited by adversarial readers, and the
    audit was worth more than the rewrite. Documentation defects: `NonstationaryLangevin` told the
    reader to pass `τ_ε_s_w = Inf` for a forced field, which its constructor rejects — following
    the documentation raised an error on the flagship model; `propose`'s signature line promised
    two return values where the code returns three; `growth_rates(cache)` was documented as
    returning arrays, true of the ensemble and false of the parcel's two means; the three cache
    accessors that `Simulation` and the `run!` example instruct users to call had no docstrings at
    all; `σ_{s_\text{w}} = \langle s_\text{w}'^2 \rangle` set a standard deviation equal to a
    variance; the SLM and nSLM growth equations still branched on `r > r_min`, a cutoff radius
    decision 23 deleted; `Processes` claimed a DNS that does not exist; `docs/src/index.md` linked
    two API pages by names no file has; `allocate_buffers` claimed a strictness the parcel scheme
    does not have; and `README.md` and the front page both stated the `run!` contract without the
    initial-instant call, so their own examples collect $n+1$ values, not $n$. The entry point of
    the package, `CloudSystem`, had no example at all, and every downstream example opened with an
    undefined `system`; it now carries a runnable one. (§3)

36. **A forced fluctuation field is admissible: `NonstationaryLangevin` accepts `τ_ε_s_w = Inf`.** *(2026-09)*
    The nonstationary rung's constructor demanded a *finite* dissipation time, while `Conditions`
    demanded only a positive one and explicitly allowed `Inf` — and the internals depend on that
    allowance, since `LangevinGenerator` encodes the stationary model's absent dissipation as
    $\tau_\varepsilon = \infty$ so that one relaxation formula, $\lambda = -(1/\tau + 1/\tau_\varepsilon)$,
    serves both. The two doors disagreed, and the documentation followed the permissive one: three
    docstrings advertised `Inf` for a forced field, and the constructor threw. Decision 35's reading
    pass found it.

    **The resolution is to relax the constructor, not the documentation.** $\tau_\varepsilon = \infty$
    is a physically meaningful configuration the machinery already computes correctly — the
    relaxation rate collapses to $-1/\tau_{s_\mathrm{w}}$ and the variance transition's carried
    factor $e^{-2\Delta t/\tau_\varepsilon}$ to one, both finite and both distinct from the
    finite-$\tau_\varepsilon$ case. It is **not** the stationary model: there the variance is held
    fixed by construction, whereas here it is free to move and only the turbulent drain is switched
    off, so the growing particles still deplete it through the conditional sink. That isolates
    particle-driven depletion from turbulent decay, which no other configuration does.

    The guard is now `τ_ε_s_w > 0`, matching `Conditions`, and a new oracle pins the limit: without
    particles the tracer variance is *conserved* at $\tau_\varepsilon = \infty$, the
    $\sigma^2 e^{-2t/\tau_\varepsilon}$ oracle of decision 29 at its infinite-time limit. Front-door
    validation (decision 28) is unchanged in principle — a door still refuses what it cannot run;
    this door was refusing something it could. (§7, §10)

37. **The examples are laid out for the box they are drawn in, and the units are stated first.** *(2026-09)*
    Decision 35 fixed the *words* of the documentation and left its *shape* alone; the
    `ReferenceThermodynamicState` rename of decision 35 then pushed the front page's example to 109
    characters. Documenter's code boxes scroll rather than wrap — `.content pre` is `overflow-x:
    auto` with `white-space: pre` — so the tail of every line sat off-screen behind a scrollbar:
    `s_w_0` cut mid-token and every trailing comment truncated. The readable width follows from the
    theme and is about 88 characters.

    **The layout.** Three designers worked the problem independently and converged on the same
    lever: a 29-character keyword inline is 99 characters before any indent or alignment, so the
    reference state must be *bound to a local*, and the model with it — which is also the package's
    own idiom, one reference state or one model serving several runs. From there: align `air`,
    `droplets` and `ice` to each other and never to the outlier; keep the trailing comments, but
    only as translations (`20e6` → `20 cm⁻³`) at a column the code leaves room for; put the
    scenario's physical description on a comment line above the numbers it describes rather than
    beside a variable name; and give the two `0.0`s their distinguishing glosses, since
    `s_w_0` on the reference state and `s_w` on the air are the front page's most confusable pair.
    The widest surface, the two plotting examples, split into a runnable core and a figure recipe —
    which also fixed a block that could not run at all, calling `PGFPlotsX.CUSTOM_PREAMBLE` after
    `using Plots` alone.

    **The units.** Every quantity in the package is SI, and nothing said so before the reader met
    `p_0 = 700e2`. The statement now opens the front page, the README and the package docstring,
    with the four translations that decode the first example, and says the supersaturations are
    dimensionless *fractions*, so `σ_s_w = 0.02` is 2 %.

    **The checks.** `docs/make.jl` gained `lint_example_width` (fenced blocks and the signature
    block that opens a docstring, over every module and every rendered page including this one) and
    `lint_one_scenario`, which compares every copy of the `CloudSystem` call byte for byte,
    delimiting it by balancing parentheses and treating a surface that has *lost* its copy as an
    offender — a check that passes when the thing it checks is gone is a wish. Both were written
    wrong first and corrected by review: the width lint initially measured prose (admonition bodies
    and list continuations are four-space indented too) and carried a false claim that Documenter
    clips; the scenario lint compared only the first copy per file and passed silently on a deleted
    or malformed one, which a mutation test now pins. (§3)

38. **The records are named for the level of description they record: `ParcelRecord`, `StochasticModelRecord`.** *(2026-09)*
    `ParcelRecorder` and `EnsembleRecorder` were not a pair — one named a model, the other a data
    structure — and the second was the wrong data structure: in this package's own papers an
    *ensemble* is the ensemble of flow realizations ("a single realization of a statistical
    ensemble of similar flows"), and in the Julia ecosystem every `Ensemble*` type means many
    repeated solves. Both reader communities arrived at the same wrong reading. The REPL printed
    the contradiction on every result, `EnsembleRecorder{…, LangevinGenerator{…}}`. And
    `Recorder` named only the first of the object's two roles: it is the callback while the run
    proceeds and the result afterwards, and *record* is the one word that is a verb in the first
    role and a noun in the second — `record(sim)` records the run, `record(t)` is the record at `t`.

    **The stem.** Three naming studies converged on the model axis: the system is shared across
    rungs by design, so it cannot distinguish result types, and the model is the only free
    variable — which is what makes the axis total as the ladder grows (`DNSRecord`, `LESRecord`).
    Between `Langevin`, the papers' word for the two present models, and `StochasticModel`, the
    level of description, the owner chose the level: a mapping-closure model would be a stochastic
    model that is not a Langevin equation and yet yields the same record. `StochasticModel` was
    the closer contender — the intercomparison's own table row — and lost as vaguer. The state and
    the cache follow, `StochasticModelState` and `StochasticModelCache`, so a level reads the same
    at every layer; `LangevinGenerator` and the `LangevinModel` union keep their name, being
    genuinely Langevin-specific. `PhaseSamples` and `TracerSamples` stay: they name parts of a
    state, where contents is the right axis. The example variables became `parcel_record` and
    `langevin_record` — the type names the level, the variable the model actually run.

    **Two riders.** The word *record* had been this document's word for a plain struct ("a bare
    record", "one typed record"); those became *struct*, so `ParcelRecord` does not compete with
    `ParcelState`. And both records gained a `Base.show`: the name had been the first token of a
    47,005-character dump at the REPL. (§4, §9)

39. **The initial data live in the system, at whatever detail the user has; each model lowers them
    to its own state.** *(2026-09)* `CloudSystem` and `State` felt overlapping, and the overlap was
    exactly one thing: the initial condition. `CondensedPhase(n, r)` states the cloud at the start;
    `ParcelState` and `StochasticModelState` hold it at $t = 0$ — the same numbers in two encodings.
    Everything else in the system (the reference conditions, the concentrations, the forcing, the
    laws) never appears in a state. The question was whether to decouple an initial condition from
    the system, and the answer is no, for two reasons. The system states the initial cloud in terms
    no model owns — a population, not a mean radius and not `N` samples — and that is what lets one
    specification feed every model; an initial condition written per representation would break
    the package's one capability. And the line between a fixed parameter and an initial condition
    moves with the physics: today $n$ is fixed, and the day collisions land it evolves, at which
    point a decoupled design would have to migrate $n$ across an API boundary. Under "the system
    is the cloud at the start and the laws it evolves under", nothing moves.

    **The rule, then: initial data in the system, realizations in the model, checkpoints
    elsewhere.** A datum can be given at any level of detail — a number, a distribution, the
    values themselves, a field — and each model *lowers* it: a coarser model discards detail, a
    finer one realizes what the data leave open (which particle got which fluctuation, positions,
    random phases). What the system never holds is a realization in a model's variables: a
    `StochasticModelState` with its particular draw is a checkpoint, restored through a different
    door. The turbulence parameters stay on the models by the same test — an input at one level
    and an outcome at the next is a closure parameter, not scenario data. *(Reversed by decision
    40: that test detects level of detail, which this very rule answers by lowering, not closure
    parameters.)*

    **What landed.** `CondensedPhase.r` accepts the radii themselves, one per particle, beside the
    single radius it always took (the monodisperse form is unchanged and remains the default way to
    write a scenario). The lowering has a name, `initial_state(model, system; rng)`, one method per
    model, replacing the sampling that was inlined in each `Simulation` constructor: the parcel
    reduces a population to the radius of the same water content, $\langle r^3\rangle^{1/3}$ (the
    single-radius path is kept bitwise — `parcel_radius`); a Langevin model takes the radii as given
    or draws `N_w` copies of the one radius, so `N_w`/`N_i` are optional and consulted only for a
    single radius, and a count that disagrees with the data is refused (`initial_radii`) — the
    counts moved from the models to the run with decision 40. A uniform
    vector reproduces the single radius to the last bit of a run — tested. **Reserved:** a
    supersaturation *field* as initial data, which lowers to every model (its mean for the parcel,
    sampled at random positions for the Langevin models, interpolated to the domain for a DNS) —
    when GBGPeriodicFields arrives with the DNS rung, since a field is its type; and a size
    *distribution*, which needs a stated third moment for the parcel's reduction, not a draw.
    (§5, §9, §12)

40. **The turbulence is the cloud's; the sample sizes are the run's.** *(2026-09)* "Still
    something is off with the whole organization and what goes where." Three adversarial
    redesigners — one arguing from the physics alone, one auditing the two axes, one walking the
    user's path — converged on one principle and two misplacements. The principle sorts every
    number a simulation takes by three questions, in order. *Could an instrument in the cloud
    measure it?* Then it is scenario data and belongs to the `System`. *Does the answer stop
    depending on it as it is refined?* Then it is an accuracy setting and belongs to the run,
    beside $\Delta t$. Neither? Then it is an assumption about how the cloud is described, and
    belongs to the `Model`. The rule decides the DNS case as well (§12).

    **The turbulence.** $\sigma_{s_\mathrm{w}}$, $\tau_{s_\mathrm{w}}$ and
    $\tau_{\varepsilon_{s_\mathrm{w}}}$ are what a chamber reports — this package's own second
    reference is a chamber intercomparison — and they sat on `StationaryLangevin` and
    `NonstationaryLangevin`. Decision 39's defence, "an input at one level and an outcome at the
    next is a closure parameter", does not survive its own examples: by that test the initial mean
    supersaturation is a closure parameter of the parcel, since a DNS computes it as the mean of a
    field — and decision 39 rules the other way, reserving the field for the system and lowering
    it. The test detects *level of detail*, and the answer to level of detail is decision 39's own:
    state the datum in the system and let each model lower it. The parcel discards the turbulence
    (well mixed *is* the closure that throws it away); the stationary model consumes $\sigma$ and
    $\tau$; the nonstationary one $\tau$ and $\tau_\varepsilon$, with $\sigma$ as the initial
    draw; a DNS will realize a stated $\sigma$, $\tau$ through its forcing, or refuse. Three
    symptoms in the code said the same. `Conditions` was `NaN`-padded for the parcel, its
    validation weakened to let `NaN` through; it was the one object compiled from *both* axes; and
    on the nonstationary model `σ_s_w` was read nowhere but the initial draw — an initial condition
    of the air, which decision 39 places in the system. The front page's "the same `system` at two
    levels of description" was, moreover, false: one run was a quiescent cloud, the other a
    turbulent one, and the difference sat in the line that chose the model.

    *Landed:* `SupersaturationFluctuations(; σ_s_w, τ_s_w, τ_ε_s_w = Inf)` in `Systems`, given to
    the `GasPhase` as `turbulence` — `nothing`, the default, is quiescent air, which only the parcel
    can simulate; a Langevin model on it is refused at the front door with the remedy named. (It
    landed first as a top-level field of `CloudSystem`, for a future DNS forcing to share; the
    owner asked why the fluctuations of the air's supersaturation were not the air's, and they
    are: the spread belongs beside the mean it is the spread of, and the turbulent motion beside
    the updraft, the air's other motion — which is where decision 31 had already said it would go.)
    `Conditions(system)` takes no keywords and holds no turbulence; `LangevinGenerator(system,
    closure, r_w, r_i)` reads the system's and keeps it, in the run's element type, as its own
    field `turbulence` beside `s_w_inv` — no `NaN` anywhere, and the stationary rung's
    $\tau_\varepsilon = \infty$ is gone with it, its `relaxation_rate` method never having read
    $\tau_\varepsilon$. The parcel generator's `r_w_initial`/`r_i_initial`, read by nothing but
    two tests, are deleted. The model types are now exactly their assumptions and nothing else:
    `ParcelModel()`, `StationaryLangevin()`, `NonstationaryLangevin(; closure)`.

    **The sample sizes.** `N_w`, `N_i` and the tracer count were on the models, and the docstring
    said what they are: "`N_w` and `N_i` only set how well the size distributions are sampled" —
    the convergence test passing out loud. Since decision 39 the model types even changed shape
    (`Union{Int, Nothing}`) with the *format* of the initial data. They are run keywords now —
    `Simulation(model, system; dt, N_w, N_i[, N_tracers])`, forwarded by `simulate` — and
    `initial_state(model, system; N_w, N_i, N_tracers, rng)` reads the data from the system and
    the resolution from the run, which is what lowering is. The tracer count is `N_tracers`: a
    bare `N` beside `N_w` and `N_i` named nothing.

    **Knowing exceptions.** `bins` and `query_points` on `ConditionalRatesKDE` are accuracy numbers
    that parameterize one estimator rather than the run; they stay on the closure type and are not
    the precedent the DNS grid follows. The floating-point type stays on
    `ReferenceThermodynamicState` (decision 27): by the rule it is a run setting, and moving it is
    the review's one open item — large, since `element_type(system)` is consulted everywhere, and
    to be done before the DNS lands rather than after *(done: decision 41)*. Agreed sound and untouched: the two
    supersaturations of the scenario (the linearization point and the initial condition are
    different physical objects), the invariant on the generator, the closure choice on the model,
    the tracers in the state, and $\Delta t$, the tolerances and the random stream on the run.
    (§2, §5, §9, §12)

41. **The precision is the run's.** *(2026-09)* Decision 40's rule sorted the floating-point type as
    an accuracy setting — refine it and the answer stops depending on it — and left it on
    `ReferenceThermodynamicState` as the one open item, to be moved before the DNS lands because
    the DNS domain would otherwise be written twice (once taking its element type from the system,
    once from the run). Moved, as stage 0 of the DNS plan: `precision = Float64` is a keyword of
    `Simulation`, `simulate` and `initial_state` on every model, `Conditions(system; precision)`
    converts the reference state before `thermodynamic_parameters` evaluates it, and
    `ParcelGenerator(system; precision)` follows; `LangevinGenerator` reads the precision off the
    radii it is handed. The scenario is written once, in whatever type its numbers come in — a
    scenario given in `Float32` runs in `Float64` unless the run says otherwise, and a `Float64`
    scenario runs in `Float32` on request. `element_type(system)` is gone; `test/precision.jl`
    (was `test/element_type.jl`) pins every rung over both types with the scenario held fixed. §8
    and §12 amended. (§8, §12)

42. **The DNS lands in stages; this entry grows with them.** *(2026-09)* The owner: "are you ready
    to wire in DNS, following [HT] as an example? … the idea would be to almost copy-paste its
    code here." The plan, approved: lift GBGHomogeneousTurbulence's velocity solver file by file
    onto this package's generics, add the supersaturation field, the particles with radii and the
    two-way coupling, then the `DNS` model and its record, verifying each stage before the next.

    **Stage 0 — decision 41** (the precision to the run), so the domain is written once.

    **Stage 1 — the velocity solver, the scalar and the tracers.** `src/dns/` holds HT's
    `SimulationDomain`, `Observables`, `State`, `Cache`, `Forcing`, `Generator`, `Propagator` and
    `Particles` as `FieldDomain`, `FieldObservables`, `FieldState`, `FieldCache`, `FieldForcing`,
    `FieldGenerator`, `FieldPropagator` and `Particles` — the bodies verbatim, the module headers
    changed, and these named modifications (the systematic ones are now rules in
    `src/dns/UPSTREAM.toml`, decision 45): the domain is `Domain(box::PeriodicBox;
    grid_points_per_axis, dealiasing, precision, array_family)`, a cuboid of cubic cells whose
    Nyquist wavenumber $\pi/\Delta$ is the same on every axis (refused otherwise), with the
    scenario's new `PeriodicBox` (§5, §12) as its extent; the forcing band is in units of the
    shortest side's fundamental and the spectrum's shells in the longest's; `FlowConditions`
    takes a `diffusivity` in place of a Schmidt number (the cloud's $\varkappa$ is its own number,
    not $\nu/\mathrm{Sc}$); the schemes subtype this package's `AbstractIntegrator` and extend
    its `step!`, `allocate_buffers` and `deposit!`; the particle scheme `Heun` is `TrajectoryHeun`,
    beside `ExponentialHeun`; the HDF5 pairs, `Phenomenology` and HT's keyword `Simulation` are
    not lifted (the run layer is this package's, stage 6). `test/dns_fields.jl` runs HT's own
    oracles under the new names on a hand-assembled run — the temporal order of all four schemes,
    the forced-run invariants and allocation bound, the scalar's exact diffusion, coupled order
    and mean conservation, the tracers' exactness, order, wrapping and allocation — and the
    cuboid's own: refusal of an anisotropic cell, the isotropic retained band, a forced cuboid
    run. The lifted docstrings were then swept word by word into this package's voice — a "slot"
    is a cached value, "scratch" working storage, a "register" a stage array, the sibling package
    is named as such — and the vocabulary lint covers them like every other module.

    **Stages 2–6 — the cloud on the resolved flow** (`src/dns/CloudDNS.jl`, `src/dns/DNSRun.jl`).
    *The scenario* gained two things by decision 40's rule: `PeriodicBox` (the parcel's extent, a
    property of the cloud — §5, §12) and a second representation of the air's turbulence,
    `ForcedTurbulence(; kinetic_energy, σ_s_w = 0, gain = 1)` — what a DNS sustains: the kinetic
    energy held by `VarianceController` on the lowest shells, and, when $\sigma_{s_\mathrm{w}}$ is
    stated, the supersaturation variance held likewise (the paper's "forced $\sigma$" runs). A DNS
    refuses `SupersaturationFluctuations` (it cannot impose an autocorrelation time) and a Langevin
    model refuses `ForcedTurbulence`, each naming the remedy; `nothing` is still air, which the DNS
    simulates with a zero velocity and no forcing. The bridge is measurement:
    `SupersaturationFluctuations(record::DNSRecord)` gives $\sigma_{s_\mathrm{w}}$ from the
    field's variance and $\tau_{s_\mathrm{w}}$ from the Lagrangian autocorrelation along the empty
    tracers, integrated to its first zero crossing — the paper's own workflow, in one line.
    *The particles* are one set: droplets, ice and empty tracers share one `Tracers` (one point set,
    one interpolation scheme, one advection) and one radius array, indexed by population, each
    computational particle carrying a multiplicity $n V / M$ so that a subsample depletes the
    supersaturation as the whole population would; the numbers default to the physical $n V$.
    *The step* is the lifted low-storage Runge–Kutta with the radii riding its stages: at every
    stage the supersaturation is interpolated to the particles, each radius takes its growth
    (`dr²dt`, the one growth kernel, landing on zero), and the condensation
    $-A_2 (4/3)\pi (\rho_\phi/\rho_0) \cdot \mathrm{multiplicity} \cdot \mathrm{d}r^3/\mathrm{d}t / V_\mathrm{cell}$
    is scattered (`anterpolate!`, the adjoint of the gather, weights summing to one) with the
    uniform updraft drive $A_1 g u_\mathrm{vert}$, transformed, dealiased and added to the
    scalar's right-hand side at that stage — in-stage coupling, the alternative (pushed after the
    step) being first order, which HT measured and rejected for its scalar. The positions move
    after the step on the two endpoint velocities, as HT's tracers do. *The run* is this package's
    `Simulation`: `state` a `DNSState`, `generator` a `DNSGenerator` holding the domain, `buffers`
    a `DNSBuffers`, `controller` the advective-CFL step (bounded also by the longest mode's
    diffusive time and by the fastest growth: no squared radius changes by more than half in a
    step), `rng`; `advance!` steps, deposits the fields, advects, deposits the velocity at the
    particles; `initial_state(DNS(), system; domain, …)` lowers the scenario (velocity seeded at
    the stated $k$ or adopted, supersaturation uniform at the air's `s_w` with fluctuations of the
    stated spread, particles uniform in the box at the radii the populations give); `DNSRecord`
    stores a snapshot at every multiple of `dt_save` the adaptive step crosses (the field means,
    the mean cubed radii, $k$, $\varepsilon$, the supersaturation variance, the supersaturation at
    the tracers, and optionally every particle's radius); `GlaciationCriterion` works unchanged.
    *The oracles* (`test/dns.jl`): the conserved supersaturation combination of the whole box holds
    to $10^{-7}$ through the coupling (the scatter's weights sum to one and the mean sink is exactly
    the mean-field one; the residual is the $r^2$-versus-$r^3$ nonlinearity across a stage); in
    still uniform air the DNS reduces to the parcel model (droplet radius to $10^{-4}$, the ice's
    within a few percent while the field is inhomogeneous around the few ice particles); a forced
    run holds $k$ to 5 % and $\sigma_{s_\mathrm{w}}$ to 10 % and yields measured statistics of the
    right magnitude, which then drive a stationary Langevin run of the same cloud; a subsample's
    multiplicity, the updraft drive, the landing on zero and glaciation, a cuboid, `Float32`, and
    every refusal. Suite 531/531; the parcel is untouched (297 steps, 0.053 ms).

    **The one defect this shipped, and its check.** `GBGPeriodicFields` reached `Project.toml`'s
    `[sources]` and the docs environment, but not the install instructions — and `[sources]` is
    honoured only for the *active* project, which the local suite, the docs build and CI all are.
    The reader's path is the single one none of them takes, so `]add GBGCloudPhysics` failed for
    six days with "`GBGPeriodicFields` has no known versions!" while everything here stayed green.
    Fixed by naming both sibling packages in the front page's and the README's install blocks,
    before the package itself, and pinned by `lint_install_instructions` in `docs/make.jl`: it
    reads `[sources]` and refuses a build whose install blocks omit a dependency or add one after
    the package that needs it (mutation-tested both ways, and refusing to pass on an empty parse).
    (§5, §9, §12)

43. **Every record carries the water the cloud holds.** *(2026-09)* A run's result told how large
    the particles were and how supersaturated the air was, but not the quantity the measurements
    and the figures are stated in: how much water the cloud holds in each phase. The three records
    now carry `LWC`, `IWC` and `ice_fraction` beside their radii,

    ```math
    \mathrm{LWC} = \tfrac{4}{3}\pi \rho_\mathrm{w} \langle n_\mathrm{w}\rangle \langle r_\mathrm{w}^3\rangle,
    \qquad
    \mathrm{IWC} = \tfrac{4}{3}\pi \rho_\mathrm{i} \langle n_\mathrm{i}\rangle \langle r_\mathrm{i}^3\rangle,
    \qquad
    f_\mathrm{i} = \frac{\mathrm{IWC}}{\mathrm{LWC} + \mathrm{IWC}},
    ```

    in kilograms per cubic metre, SI as everything else is, where the figures of the papers are
    drawn in grams per cubic metre. Ice is counted as spheres of density $\rho_\mathrm{i}$, the
    approximation its growth law already makes. Four choices worth recording. The formulas live in
    `Observables` as pure functions of a mean cubed radius and the conditions, one home for three
    records rather than three copies. The records *store* the series rather than computing them on
    read: on the Langevin models the mean cubed radius is the one the iteration already deposited,
    so a stored series costs nothing and a computed one would sweep the ensemble again. A record's
    interpolant `record(t)` recomputes them from the interpolated radii, as it already does the
    supersaturations, rather than interpolating the stored series — the contents follow the cube of
    a radius the parcel's interpolant carries in its square. And air with nothing condensed in it
    has no ice fraction: the plain formula yields `NaN` there, which is the truth, where a zero
    would assert "no ice" of a cloud that has no water either.

    **The oracle is the package's own conservation law.** The combination the supersaturation
    equation conserves counts exactly this water, so at every recorded instant of every model

    ```math
    \langle s_\mathrm{w}\rangle + A_{2,\mathrm{w}} \frac{\mathrm{LWC}}{\rho_0}
      + A_{2,\mathrm{i}} \frac{\mathrm{IWC}}{\rho_0}
      = s_{\mathrm{w},\mathrm{inv}} + A_1 g u_\mathrm{vert} t,
    ```

    which `test/water_content.jl` checks to $10^{-12}$ on the parcel and the Langevin models and to
    $10^{-6}$ on the DNS, alongside the two contents against numbers formed by hand from the
    densities of water and ice. A missing $\tfrac{4}{3}\pi$, a radius read as a diameter, or the
    wrong density breaks it at once. The parcel's cost is unchanged at its benchmark. (§9)

44. **The dependencies are taken at their releases, from the fleet's registry.** *(2026-10)* On
    2026-10-21/22 the sibling packages went public and released — GBGPeriodicFields 0.1.1,
    GBGStreamingStatistics 0.1.0, GBGHomogeneousTurbulence 0.1.0 — through a registry of their
    own, [GBGRegistry](https://github.com/GrigorySarnitsky/GBGRegistry), written only by
    GBGCodingTools' `gbg release`. Until then this package took PF and SS from `[sources]` by URL,
    so every local run, docs build and CI job tested against their newest commits — code a reader
    installing the package never gets, the case GBGCodingTools 2.4.0 names when its release verb
    refuses such a dependency. `[sources]` now holds nothing in `Project.toml` and only the
    package's own path in `docs/Project.toml`; both environments resolve PF and SS from the
    registry, and the workflows add it to the runner (`julia-buildpkg`'s `localregistry`,
    `Pkg.Registry.add` before the docs instantiate) in place of the private-dependency token every
    repository being public made pointless. The reader's path changed with it — add `General` and
    the GBG registry, then this package by its repository, it being unreleased — and
    `lint_install_instructions` was rewritten for that path, deriving what it checks from
    `Project.toml` rather than from the old `[sources]`: it refuses a `[sources]` dependency, reads
    the `GBG*` names from `[deps]`, and fails the build on an install block without the registry,
    with the registry after the package, or with a dependency added by URL; an empty read is an
    error. All five refusals mutation-tested. Against the released versions the 0-D rungs passed
    untouched, SS 0.1.0 included (its `5881305` closed decision 21's request: the closure's cost was
    per-bin dynamic dispatch on an unspecialized kernel and a summary copy per readout, 10–25×
    gone; the nSLM step is to be re-measured and `ConditionalRatesKDE`'s defaults restored to
    1024/256 if it is back near 1.5–7 ms); the DNS did not, which decision 45 takes. (§3, §9)

45. **The lifted DNS solver is synchronized with HT by a three-way merge over a recorded base and a
    substitution table.** *(2026-10; retired by decision 46)* Decision 42 lifted eight of HT's files "verbatim, with named
    modifications" and ruled "sync them from HT when HT moves" — but recorded neither the commit
    they were lifted at nor the modifications as anything a program could reapply, so the first
    sync began by rediscovering both: the base is HT `ce1f4d8c` (2026-09-05; found as the commit
    our files are closest to), and a token-level diff of our files against it showed the
    modifications to be overwhelmingly systematic — 135 × `FixedDomain → Domain`, 25 × `Heun →
    TrajectoryHeun`, ~90 `@ref` paths re-pointed from HT's modules to ours (three of them to this
    package's own `deposit!`, `step!` and `allocate_buffers`), `schmidt → diffusivity`, and the
    vocabulary sweep — with the hand-made part (the cuboid `Domain(box::PeriodicBox; …)`, the
    forcing band in units of the shortest side, the schemes subtyping this package's
    `AbstractIntegrator`) confined to a few dozen lines. `src/dns/UPSTREAM.toml` now records the
    HT commit, the file map and that table, each rule with a scope — raw text, prose (docstring
    lines and comment tails) or code — so a swept word never touches an identifier; and
    `tools/sync_from_ht.jl` passes HT's text at the base and at the target through the table and
    merges it onto ours with `git merge-file`, so that only a hand-made edit of ours can collide
    with a change of HT's. The first sync took 330 HT commits (its decisions 89–116 and PF's API
    rounds, +2,310/−1,410 lines in the eight files): 174 conflicts raw, 64 after the table, each
    then decided — HT's rewritten docstrings taken, its HDF5 persistence pairs and `@extref` links
    dropped by rule (we run no InterLinks), its new observables (`integral_length`, the Kolmogorov
    and Taylor scales, the two Reynolds numbers) and the returned `StochasticOU` taken, its
    `array_type → array_family` adopted on our `Domain` since PF and HT both say so now, and the
    shortest-side band unit carried into HT's refactored `_shell_band`, the turnover-time default
    and the stochastic forcing's companion grid, which on a cuboid is a cuboid of cubic cells in
    the ratio of the sides. HT's own oracles pass 53/53 on the result, the cloud's 105/105, the
    suite 584/584, the strict docs build clean. Two defects of the tool's own surfaced on the way
    and are now rules: `\b` after `!` never matches before `)`, and a line-anchored pattern needs
    its scope, not `^`. (§9, §12)

46. **The target architecture lands in stages; this entry grows with them.** *(2026-12)* The owner settled a
    new architecture (HT-shaped, one physics package with HT's code merged into its role modules, a run
    started from descriptions of the air and the phases, the numerical settings on the model values) and
    approved its staged migration (2026-12-17: "Yes, I approve the order. Implement"). The design is kept
    outside the repository; each stage lands here with its check.
    - *Stage 1: `Observables` before `State`*, HT's order (HT's seeders rescale by the observables). The
      state-typed methods of `mean_s_w` move into `State`, which imports the generic from `Observables`;
      the generic and its docstring stay. Check: the suite 584/584 and every series of a fixed set of
      parcel, Langevin and DNS runs bitwise against the previous commit.
    - *Stage 0, first part: the lifted solver at HT's head, and the announcement verbs gone.* The
      files in `src/dns/` were merged three-way from HT `3bfaf887` to its committed head `e11008fb`
      (HT's decisions 117–121: the velocity at the particles kept as a trail of time-labelled samples,
      `ParticleTrail`, the Adams family `AB(k)`/`ABM(k)` with `TrajectoryHeun = ABM(1)`, the particle
      schemes owning no storage, the seed counted by its peak shell). Of 42 conflicts, the
      cloud's own modifications were kept (the cuboid box and its band, the diffusivity in place of
      HT's Schmidt number, the low-storage tableau's `Tuple` signature) and HT's text taken
      elsewhere; `Particles.jl` and the new `ParticlePropagator.jl` are HT's, with the cuboid's
      seeding restored. The cloud's run takes the new particle protocol (`advect!` reading the
      cache, `deposit!` with the sample's time, no particle buffers), and seeds at
      `peak_shell = √2` (the old envelope, up to one rounding of its rate). HT 0.2.0's removal of the
      announcement verbs is taken on every model: `state_modified!` (cache and run forms) and
      `deposit!(sim)` go, with their tests; a run is changed by building a new one from its state,
      which the models gain in stage 4. Check: the suite 578/578 (HT's oracles ported to the new
      particle API in `test/dns_fields.jl`, the removed route's tests deleted); the parcel and
      Langevin runs bitwise; the still and rising DNS runs bitwise; the forced DNS run to round-off
      (largest normwise difference 3e-13, in the mean supersaturation of a fluctuating field).
    - *Stage 0, second part: `src/dns/` dissolved into the role modules.* HT's code sits in the
      module of its role, in that module's own file, beside the cloud's: `FieldDomain` became
      `SimulationDomain` and `FieldForcing` became `Forcing`, two modules of their own in HT's places;
      `FieldObservables` merged into `Observables`; `FieldState`, `Particles` and the cloud's
      `CloudParticles` and `DNSState` into `State`; `FieldCache` into `Cache` (one `NEVER_DEPOSITED`
      and `SCRATCH`); `FieldGenerator`, the `DNS` model type, `DNSGenerator` and the coupling's
      right-hand side into `Generator`; `FieldPropagator`, `ParticlePropagator`, `DNSBuffers` and the
      DNS step into `Propagator`; `DNSRun.jl` inlined into `SimulationRun`. The one name two of them
      declared, the field scheme's `IntegratorBuffers`, takes `FieldIntegratorBuffers`, the name the
      package already exported it under, so no public name changes; the Langevin
      `IntegratorBuffers` keeps its own until its rename. `src/dns/UPSTREAM.toml` and
      `tools/sync_from_ht.jl` go (decision 45 is retired): HT's later changes are followed by hand.
      The particle docstrings taken whole from HT's head in the first part lost the package's
      adaptations, and HT's head added references to its own run (`ParticleTracking`, `warmup!`,
      `PassiveScalar`); both are restored to what this package's run does (`particle_scheme`,
      `ordered_interpolation`, `sim.buffers.traversal`, `sim.state.particles.tracers`), the
      `rebuild_traversal!(sim)` form no method had is no longer documented, and HT's Schmidt
      number is gone from the docstrings, the package taking the diffusivity itself. Check: the
      suite 578/578; every series of the fixed parcel, Langevin and DNS runs bitwise against the
      first part; the strict docs build.
    - *Stage 2(a): the DNS's particles split into three sets, the state made flat.* Today's one
      `CloudParticles` (one `Tracers` set holding droplets, ice and empty tracers, one radius array
      indexed by population ranges) is three `PhaseParticles(positions, r, unwrapped_positions)` —
      `droplets`, `ice`, `tracers` (`r = nothing`) — fields of a flat
      `DNSState(velocity_spectral, scalar_spectral, velocity_forcing_state, scalar_forcing_state, droplets, ice, tracers)`; a set
      with no particle is `nothing`. HT's `Tracers` goes: the positions and the unwrapped positions are
      the state's, the interpolation scheme the generator's (`DNSGenerator.interpolation_scheme`), the
      multiplicities the generator's until the concentrations reach the state (stage 2(b)). The cache
      keeps one trail per set (`velocity_at_droplets_trail`, `velocity_at_ice_trail`,
      `velocity_at_tracers_trail`) under one particles epoch;
      `advect!(scheme, state, generator, domain, cache, dt; droplet_traversal, ice_traversal, tracer_traversal)` moves every set and
      advances the epoch once, and the particle `deposit!(cache, state, generator, t; …)` samples every
      set and stamps once; the traversals are one per set; the coupling gathers and scatters at the
      droplets and the ice only (the tracers' zero condensation was scattered before). The field names
      `scalar_spectral`, `scalar_forcing_state` stay HT's until the field holds the fluctuation (stage
      3), so HT's `prepare!`, `finalize!` and field `deposit!` read the state unchanged. The
      positions of the three sets are still one draw, split by rows. The unused checkpoint helpers of
      the trail and `trail_between_iterations` go. Check: with `ordered_interpolation = false` the
      three fixed DNS runs (every series, the tracers' supersaturation included) bitwise against
      stage 0; with the ordered traversal they differ at round-off (relative 1.6e-13 at worst, on a
      mean supersaturation near zero), the per-set order summing the scatter differently; the suite.
    - *Stage 2(b): the conditions from the system's numbers, the concentrations into the states.*
      `Conditions{DG, IG}` is built through its positional constructor
      `Conditions(p_0, T_0, s_w_0, droplet_growth, ice_growth, λ_3_w, λ_3_i, λ_2_w, λ_2_i, u_vert)` (the internal lowering
      `_conditions(system)` reads the reference state, the processes' laws and `rate_scale` → $\lambda_3$,
      `sink_scale` → $\lambda_2$, and the updraft; `u_vert` leaves at stage 3, the keyword constructor
      arrives at stage 4). Every number is `Float64` with no element type; the coefficients are
      evaluated from the relations of `Thermodynamics` at the reference state, so
      `thermodynamic_parameters` has no call site in the package and stays for users; the
      multipliers are stored and multiplied in where a coefficient is used, never folded into
      $A_2$ or $A_3$; `q_v_0`, `R_a`, `R_v` go. A verb converts the conditions to the state's
      element type where it meets the state. The concentrations leave the conditions for the
      states — `ParcelState(r_w, r_i, n_w, n_i)`, `PhaseSamples(r, fluct_s_w, n)`,
      `PhaseParticles(positions, r, n)` (the tracers' `n` and a rate's `n` are `nothing`) — and the
      DNS's multiplicities are deduced from the particles' `n`. In the same change the water
      observables take the concentrations as arguments:
      `liquid_water_mixing_ratio(n_w, r_w, conditions)`, `ice_water_mixing_ratio`, `water_content(q, ρ_0)`, `ice_fraction(q_w, q_i)`,
      `mean_water_supersaturation(s_w_inv, q_w, q_i, t, conditions)` and its inverse
      `supersaturation_invariant(s_w, q_w, q_i, t, conditions)` (both with `t` until stage 3), and
      `mean_ice_supersaturation(s_w, A_4)`; `mean_s_w_from_cubed_radii`, `liquid_water_content`,
      `ice_water_content` go. The records keep the run's concentrations (`n_w`, `n_i`) for their
      interpolants until they go (stage 7); the DNS record interpolates its water contents, linear in
      the cubed radii. `simulate`'s generic moves from `Systems` to `SimulationRun`. Check: every
      coefficient bitwise against `thermodynamic_parameters` at the same reference state in
      `Float64` (four reference states, integer arguments included); the DNS runs bitwise; the
      Langevin runs at round-off (relative 1.6e-15 at worst) and the parcel runs within 2.5e-10
      relative at the same step counts, the reconstruction's products regrouped as $\lambda_2 A_2 q$;
      a `Float32` run moves in its last bits, its coefficients now rounded from `Float64` (the
      Langevin series by 5e-6 relative, the parcel by one step, 297 → 298, its glaciation time
      137.70542 → 137.70537 s against 137.70532 s in `Float64`); the parcel benchmark unchanged
      (297 steps, 0.055 ms/run, 60.7 → 60.3 KiB/run); the suite.
    - **Stage 3(a), the parcel.** The parcel state becomes the mutable
      `ParcelState(s_w, r_w, r_i, h, n_w, n_i, u_vert)` — the mean supersaturation, the radii, the
      height risen since the run's start, the concentrations (`const`) and the updraft — and its
      scheme the in-place
      `step!(scheme, state, generator, buffers, cache, dt) -> (error, squared_radii)`, its start
      kept in `ParcelBuffers(start, stage, landed)`: a rejected step is
      undone by `copyto!(state, buffers.start)`, the crossing landed by
      `land_on_crossing(scheme, state, generator, buffers, cache, dt, squared_radii)`, which leaves
      the state at the landed trial and returns the step taken. The mean is never stepped: every
      stage and every new state is completed by `mean_water_supersaturation(generator, x)`, the
      closed form at the state's radii, concentrations and height. The verbs take no time
      (`growth_rates(generator, state)`, `stage_growth_rates(generator, stage, start)`,
      `growth_jacobian(generator, state)`, `deposit!(cache, state, generator)`, `initial_step`);
      the Jacobian's time column becomes the height column, $\partial f / \partial h$, which the
      scheme multiplies by the updraft; `mean_water_supersaturation` and
      `supersaturation_invariant` take the height in place of the time.
      `ParcelGenerator(conditions, s_w_inv)` is built by `Simulation`, which fixes the invariant from the initial state at
      $h = 0$ and sets the state's mean to the closed form. `ParcelRecord` records `h`, and
      `record(t)` interpolates it linearly (exact for a steady updraft). `Conditions` keeps
      `u_vert` until the Langevin and DNS states hold it. Check: every case of the parcel's time
      column study (bare and Kelvin, updrafts −0.5 to 5 m/s) against stage 2(b) — bitwise where the
      updraft is a power of two, within 1.2e-11 relative otherwise, every step count unchanged at
      the default tolerances (at $10^{-9}$ one Kelvin case moves 26572 → 26230, its values within
      4e-13); the fingerprint and the `Float32` runs bitwise; the parcel benchmark unchanged in time
      (297 steps, 0.055 ms/run), 60.3 → 67.0 KiB/run, the recorded height column; a parcel step
      allocates nothing, before and after, now pinned by a test, and the run-total guard raised from
      64 to 80 KiB for the column; the Jacobian's height column against a finite difference; the
      suite.
    - **Stage 3(b), the Langevin models.** The state becomes the mutable
      `StochasticModelState(droplets, ice, tracers, mean_s_w, h, u_vert)`, the three sets `const`;
      a step lifts `h` by $u_\mathrm{vert} \Delta t$ and completes the mean of the predictor and of
      the new state by `mean_water_supersaturation(generator, x)`. `rhs!(d, generator, x)` and
      `deposit!(cache, state, generator)` take no time, `rhs!` reading the state's mean; its
      derivatives are the named tuple `(; droplets, ice, tracers)`, which carries no mean.
      `fluctuation_transition(generator, x, t, dt)` reads the tracers' variance off the state at the
      step's start (`var`, as the cache stored it).
      `LangevinGenerator(conditions, turbulence, closure, s_w_inv)` is built by `Simulation`, the
      invariant from the initial state at $h = 0$.
      The run owns its random stream, a `Random.Xoshiro`: a given one is used and advanced, by
      default a fresh one is seeded from one draw of `Random.default_rng()`, and any other stream is
      refused; `step!` requires `rng`. `StochasticModelRecord` records `h`; the Observables method
      `mean_s_w(state, t, conditions, s_w_inv)` goes, a state holding its own mean. Check: with the
      same explicit `Xoshiro`, the fingerprint's Langevin runs bitwise in still air and within
      1.2e-14 relative at $u_\mathrm{vert} = 1$ m/s (the accumulated height against
      $u_\mathrm{vert} t$ from the clock); the `Float32` runs bitwise; the suite. Measured: in
      `Float32` the accumulated height drifts, 6.2e-5 relative after 30 000 steps (6.9 mm in 111 m),
      moving the mean supersaturation by at most 8.4e-7 against the previous commit.
    - **Stage 3(c), the DNS.** `DNSState` becomes mutable, its fields and sets `const`, with
      `mean_s_w`, `h` and `u_vert` beside them. The supersaturation field holds the fluctuation
      $s_\mathrm{w}'$, its mean (zero) mode zero: it is seeded without a mean, the condensation
      sink loses its mean coefficient before it enters the field's right-hand side, and the uniform
      drive $A_1 g u_\mathrm{vert}$ is no longer added to it. The mean is the closed form
      `mean_water_supersaturation(generator, x)` at the stage's radii and height
      $h_n + c_i u_\mathrm{vert} \Delta t$ (the stage fractions $c_{i+1} = c_i + d_i$ of the
      low-storage tableau) and at the step's end at $h_n + u_\mathrm{vert} \Delta t$; a particle
      sees the mean plus the fluctuation interpolated to it. The DNS `step!` takes no time; the
      particle `deposit!` keeps `t`, which labels the trails' samples, until the trails are reworked
      (stage 6). `Simulation` computes `s_w_inv` at $h = 0$, as on the other models, and the run owns
      its `Xoshiro` (the DNS draws from it at the seeding only). `u_vert` leaves `Conditions`, whose
      positional constructor loses its tenth argument; nothing in the package reads the updraft from
      the conditions any more. `DNSRecord` records `h`, the box's mean from the state and the
      fluctuation's variance from the field (no mean left to subtract); the supersaturation recorded
      at a particle is the mean plus the fluctuation there. Fixes a defect of the supersaturation
      forcing, found while specifying this decision (the scalar `VarianceController` held $\langle s \rangle^2 + \langle s'^2 \rangle$): at
      $\langle s \rangle = 0.05$ the spread now settles at 0.0199 like at zero mean, witness
      `test/regressions/2026-12-17-dns-variance-controller-holds-the-fluctuation.jl`. Check: after
      every step the state's mean equals the closed form bitwise and the field's mean mode is exactly
      zero (`test/dns.jl`); the budget's residual below $100\,\varepsilon$ in `Float64` and
      `Float32` (measured 5e-18 over 60 steps at $u_\mathrm{vert} = 1$ m/s, previously held to
      1e-7 by the scheme's order); against the previous commit with the same explicit `Xoshiro`, the
      mean differs by 9e-9 in still and rising air and 2.4e-12 in forced air at zero mean (the
      zero-mode integration against the closed form), the fluctuation's variance by up to 23 % in
      forced, rising air started at a mean of 0.01 (the controller's fix); still air against the parcel as before; the suite.
    - **Stage 4, the renames that change no behaviour**, each its own change: `DiffusionalGrowth`'s
      fields `equilibrium`, `kinetic` become `equilibrium_supersaturation`, `accommodation_factor`
      (the quantities they model), `kinetic_factor` becomes `accommodation_factor`, and
      `KineticCorrection(r_A3)` becomes `AccommodationCorrection(r_A_3)`, after the notes'
      condensation accommodation correction and their length $r_{A_3}$. `Thermodynamics`' 25 names
      are declared `public` and no longer exported (called qualified); `thermodynamic_parameters`
      takes its three arguments as required keywords, stays exported at the top level for the user,
      and is pinned equal to `Conditions` on every coefficient the two share. `StochasticModelState`,
      `StochasticModelCache`, `StochasticModelRecord` become `LangevinState`, `LangevinCache`,
      `LangevinRecord`, one prefix per model as `Parcel*` and `DNS*` (reversing decision 38's
      names), and the Langevin schemes' `IntegratorBuffers` become `LangevinBuffers`. HT's field schemes
      `IFSSPRK3` and `IFHeun` are removed with their stage arrays (`FieldIntegratorBuffers` keeps
      `stage1`, `nonlinear`, `scalar`): the DNS steps with the two low-storage schemes alone, and
      the name `IFHeun` is freed for the Langevin models' scheme. The Langevin schemes
      `ExponentialHeun`, `ExponentialEuler` become `IFHeun`, `IFEuler`, the integrating-factor
      names for the same form: the linear relaxation advanced by its exact flow, the rest explicit. `PhaseSamples` becomes
      `PhaseSample` (one sample of one phase) and `TracerSamples` is folded into it, the air's
      sample having `r = n = nothing`; `LangevinState`'s type parameters put the tracers' first,
      so that `LangevinState{Nothing}` names the stationary model's state. The DNS's frame
      `Domain` takes HT's name `FixedDomain`, and its `precision` keyword HT's `element_type`.
    - **Stage 4, the front.** A run is set up from three things the user writes, and the scenario
      object goes. `Systems` is deleted — `CloudSystem`, `ReferenceThermodynamicState`, `Phase`,
      `Process`, `Condensation`, `Deposition`, `ForcedTurbulence`, the `SupersaturationFluctuations`
      type, `initial_radii` — and so are `ParcelModels`, `StochasticModels`, `initial_state` and
      the closure type `StationaryFluctuations`. *The conditions*: `Conditions(; p_0, T_0, s_w_0,
      droplet_growth, ice_growth, λ_3_w, λ_3_i, λ_2_w, λ_2_i)`, the keyword form of the positional
      struct. *The descriptions*, in `State` beside the states they seed:
      `GasPhase(; s_w, u_vert, h, var_s_w, fluct_s_w, number_of_tracers)`,
      `CondensedPhase(; n, r, fluct_s_w, positions, number_of_particles)` and
      `Tracers(; positions, number_of_particles)`, with the seeding constructors
      `PhaseSample(phase; var_s_w, fluct_s_w, rng, element_type)` and
      `PhaseParticles(domain, phase; unwrapped, rng)`; a present phase has $n > 0$, and the counts
      live in the descriptions. *The model*, in `Generator`, holding its assumptions and its
      numerical settings: `ParcelModel(; integration_scheme, reltol, abstol, element_type)`,
      `StationaryLangevin(; var_s_w, τ_s_w, dt, integration_scheme, element_type)`,
      `NonstationaryLangevin(; τ_s_w, τ_ε_s_w, closure, dt, integration_scheme, element_type)`, and
      `DNS(domain; velocity_forcing, supersaturation_forcing, k, ε, var_s_w,
      field_integration_scheme, cfl, max_dt, particle_integration_scheme, interpolation_scheme,
      traversal_mode, unwrapped)` with the form `DNS(; grid_points_per_axis, side_length, …)` that
      builds the domain; every generator holds its model. The run is
      `Simulation(model; conditions, state, air, droplets, ice[, tracers], rng)`, immutable, its
      step chosen by a `step_policy` — `StepController(reltol, abstol)` holding the proposed step,
      `FixedStep(dt)`, `CFLStep(cfl, max_dt)` — so there is no `sim.dt`; a given state continues a
      run and is checked (type, grid, tracers against the model, the $n$/$r$ rule), and on the DNS
      descriptions beside a state replace or add its parts. The DNS's levels $k$, $\varepsilon$
      and the variance are the model's; HT's `predicted_stationary_state` is taken (adapted to the
      conditions' $\nu$) and completes a deferred forcing; a forced field is seeded at HT's peak
      shell 2 at the level its forcing holds, an unforced one starts at rest; a run without the
      supersaturation and without particles carries the velocity alone, the warm-up a cloud is
      later added to. `PeriodicBox` moves to `SimulationDomain`; `SupersaturationFluctuations(record)`
      returns `(; var_s_w, τ_s_w)` for `StationaryLangevin` until stage 5 removes it. Found on the
      way: the previous change's keyword rename was missed in the stochastic forcing's companion
      grid, so any `StochasticOU` threw a `MethodError`; no test reached it, and one does now.
      Check: the 0-D fingerprints (four parcel runs, the stationary model, both nonstationary
      closures, at $u_\mathrm{vert} = 0$ and 1 m/s) and the `Float32` runs bitwise against stage 3;
      the DNS continued from stage 3's initial states under ready-built controllers bitwise in four
      cases (still, rising, forced, forced and rising); the parcel benchmark 297 steps, the
      glaciation time unchanged, 0.057 against 0.055–0.057 ms/run; the suite; the docs build.
    - **Stage 4, a phase absent on the Langevin models.** As on the parcel and the DNS, a phase
      left out of the descriptions is `nothing` wherever it would have storage: in the
      `LangevinState`, the cache's growth rates and drift, the schemes' arrays and the kernel
      closure's summaries. A verb given `nothing` skips the phase: the mixing ratio of an absent
      phase is zero, its mean cubed radius is not read (the cache refuses it), its conditional rate
      is zero on the kernel grid and its slope zero in the linear closure, and its rows in
      `LangevinRecord` are none, at a concentration of zero. With no droplets every droplet has
      evaporated, so the glaciation criterion stops at once. The random draws keep their order,
      droplets, ice, tracers, an absent phase drawing nothing. Check: the 0-D fingerprints and the
      `Float32` runs bitwise against the front's change; a Langevin step allocates nothing with
      either phase absent; every model, scheme and closure with the droplets, the ice or both
      absent, the supersaturation budget closed to $10^{-15}$; at a negligible variance the stationary
      model with the ice absent against the parcel with the droplets alone, to $10^{-7}$ relative
      at 20 s; the suite; the docs build.
    - **Stage 5, the 0-D numerics**, one decision each: 47 (the parcel's landing), 48 (the
      tracers' mean fluctuation held at zero), 49 (the Langevin predictor's landing), 50 (the noise
      correction), 51 (the closures' composed law), 52 (the glaciation test), 53 (the DNS-to-Langevin
      estimator deleted); stage 6, the DNS numerics: 54 (the traversal from the current positions);
      the tracers drawn independently of the cloud's particles needed no change (since stage 4 the
      fields are seeded first and each set is drawn on its own, the tracers last; `test/dns.jl`
      pins that adding tracers leaves the fields and the droplets' and ice's positions bitwise);
      55 (the cube). The parcel's
      guard against endless rejection, which once raised a `MethodError` because a local named
      `error` shadowed the function, was already fixed by stage 3(a)'s loop; it is now witnessed
      (`test/regressions/2026-12-17-parcel-rejection-guard-raises-its-message.jl`: a parcel
      continued past glaciation with no stop reaches $5.4 \times 10^{307}$ s and ends with the
      guard's own message).

47. **The parcel's landing stops on its own type, and throws when it cannot close.** *(2026-12-17;
    decision 46, stage 5)* The Illinois iteration of `land_on_crossing` stopped on a bracket of
    $10^{-12}\,\Delta t$ in the `Float64` step length. A `Float32` state does not resolve that: the
    step converts its length to the state's type, so the last trials repeated one step, and a
    landing took up to 29 of them. After 64 trials the iteration stopped silently wherever it stood.
    It now stops also when the bracket's ends are adjacent numbers of the state's type, and an
    iteration that has done neither in 64 trials throws an `ErrorException` naming the bracket.
    Check: on 72 parcel runs (initial supersaturation 0 to −0.3, updraft −0.5 to 0.5 m/s, two droplet
    and two ice radii, 84 landings) the `Float32` trials fell from at most 29 (median 5) to at most 8
    (median 4), the `Float64` trials unchanged (at most 6, median 5); the 0-D fingerprints and the
    `Float32` runs bitwise; the witness
    `test/regressions/2026-12-17-parcel-landing-stops-on-its-own-type.jl`, failing before the change
    on both counts.

48. **The nonstationary model's tracers keep a mean fluctuation of zero.** *(2026-12-17; decision 46,
    stage 5)* The tracers sample the air's fluctuation $s'$ about the mean supersaturation the
    state holds, so their mean $\langle s' \rangle$ is zero by definition (owner, 2026-11-07: a
    nonzero mean is "a hard error", for the tracers of the stochastic models and the field of the
    DNS; a droplet's or an ice particle's own $s'$ is not constrained). The conditional sink was
    applied to them as sampled and the noise drawn uncentred, so $\langle s' \rangle$ wandered: at
    64 tracers it reached $1.4 \times 10^{-3}$ under the linear closure and
    $1.7 \times 10^{-3}$ under the kernel closure within 100 s, 7–9 % of the initial spread of 0.02;
    at 256 tracers over 200 s, 0.18 and 0.48 of the tracers' own spread. Now, at every stage, the
    tracers' sink (`fluctuation_sink!`) and their Gaussian increments (drawn by the schemes) enter
    with their sample means over the tracers removed (owner, 2026-12-11: "Yes, per-stage removal.",
    over an end-of-step projection, which would leave the predictor's tracers off-centre where the
    closure is estimated). Centring the increments leaves their sample variance, with $N - 1$ in
    the denominator, unbiased, so the transition still carries the sink-free variance exactly. The
    stationary model has no tracers and is unchanged. Check: $|\langle s' \rangle| \le 2.5 \times
    10^{-18}$ after every step of 4 000 (both closures, both schemes, 256 tracers); the witness
    `test/regressions/2026-12-17-nslm-tracers-mean-fluctuation-held-at-zero.jl`, failing before the
    change; the parcel and stationary fingerprints and their `Float32` runs bitwise; under the linear
    closure the droplets and the ice move at round-off (relative $4 \times 10^{-15}$), its sink being
    linear in $s'$, and the tracers by the centring (1.4 %). Under the kernel closure the result
    moves beyond the sampling noise: on 8 seeds (256 particles per set, rising at 1 m/s), the mean
    supersaturation at 200 s went from $0.00898 \pm 0.00035$ to $0.00787 \pm 0.00134$ (mean ±
    seed-to-seed standard deviation). The wider spread comes from two seeds. In one of them the
    tracers' spread fell to $10^{-4}$, below the droplets' $2.3 \times 10^{-4}$, at 80 s, and by
    100 s both had grown back, the droplets' to 0.031, above where they started. In the
    previous code the same seed's tracers did not fall below $1.2 \times 10^{-3}$. That the
    kernel closure's ratio of particle to tracer density, large in the tracers' tails once the
    particles are spread wider, drives the growth is a hypothesis, not checked.

49. **A Langevin particle whose predictor reaches zero ends the step at zero.** *(2026-12-17; decision
    46, stage 5)* `IFHeun` landed a particle's $r^2$ on zero at the predictor, where the law gives a
    rate of zero, and the trapezoid then revived it, $r_n^2 + \tfrac{\Delta t}{2}(F_n + 0)$
    being positive whenever $r_n^2 > -F_n \Delta t/2$: an evaporating particle survived one step
    more, landing on average a whole step after its crossing, against half a step for `IFEuler`
    (setting a rate to zero abruptly inside a step is the kink this package's own self-guards warn
    against). The propagator knows one thing valid under any growth law, $r^2 \ge 0$: a particle
    whose predictor reaches zero now ends the step there, and one whose corrected $r^2$ would pass zero
    lands on it, as before (owner, 2026-12-15: "Yes."). A particle predicted to vanish that would
    have survived, its supersaturation turning positive within the step, is removed: the cost of the
    rule. Check: dilute droplets at a frozen supersaturation (a constant rate, the exact crossing
    $t^* = r_0^2/|F|$, 500 random starts) now land in $[0, 1)\,\Delta t$ after $t^*$, mean
    $0.50\,\Delta t$, under both schemes (`IFHeun` was in $[0.5, 1.5]\,\Delta t$, mean
    $1.00\,\Delta t$), in `test/propagator.jl`; the order tests unchanged (Heun's Cauchy ratio in
    $(3, 6)$, Euler's in $(1.5, 3)$); the parcel fingerprints bitwise; the Langevin fingerprints move
    only where a droplet evaporates (the radii by up to 1.7 %, 1.9 % in the `Float32` run, the mean
    supersaturation by at most $4 \times 10^{-6}$ relative); the suite.

50. **The Heun corrector rescales the noise for the variance the sink drains within the step.** *(2026-12-17;
    decision 46, stage 5)* The nonstationary model's increment is scaled by the tracers' variance
    $V_n$ at the step's start, carried exactly across the step without the sink (decision 29). The
    conditional sink drains the variance within the step, and a scale frozen at the start made
    `IFHeun` first order in the variance. `noise_correction(generator, state, drift, t, dt)` gives the
    factor $c = \sqrt{1 + \kappa/2}$, $\kappa = \mathrm{E}[V^*]/(V_n \mathrm{e}^{-2\Delta t/\tau_\varepsilon}) - 1$,
    $\mathrm{E}[V^*] = \operatorname{var}(\alpha(s' + \Delta t\, G)) + \texttt{noise}^2$ the
    predictor's expected variance over the tracers given the step's start, and the corrector's
    increment is $c\,\eta$ in place of the predictor's $\eta$ ($c = 1$ on the stationary model, with
    no sink, and with $V_n = 0$). `IFHeun` keeps its increments in the workspace's `noise` arrays, which
    it now allocates too. Two other forms were measured and excluded in the design: normalizing by the
    predictor's sample variance converges to the Stratonovich process, inflating the variance at any
    step, and normalizing by $V_n$ alone counts the $\tau_\varepsilon$ decay twice. Check: the expected
    variance recursion of a linear sink $G = -k s'$ on 16 tracers ($\tau = \tau_\varepsilon = 1$ s,
    $k = 0.5$ s$^{-1}$, $T = 2$ s), its closed form $\mathrm{e}^{-2(k + 1/\tau_\varepsilon)T}$, fed the
    package's $\alpha$, noise and $c$: errors 0.1006, 0.0287, 0.0077, 0.0020 at
    $\Delta t = 0.2 \dots 0.025$ s (orders 1.81, 1.90, 1.94), against first order frozen at $c = 1$; no
    sink gives $c = 1$ to round-off, $V_n = 0$ exactly (all in `test/propagator.jl`). On the package's own
    step with the linear closure and coupled noise (12 seeds, a strong sink: 50 droplets per cm³,
    $\tau = 10$ s), the Cauchy differences of the tracers' variance at 16 s fell from 27 %, 12 %, 5.6 %,
    2.7 %, 1.3 % of it (ratios 2.1) to 2.9 %, 0.48 %, 0.15 % (ratios 6.0, 3.2), below that within the
    seeds' noise. The parcel and stationary fingerprints and their `Float32` runs bitwise; the
    nonstationary ones move by up to $10^{-3}$ relative (`Float32`: $7 \times 10^{-4}$); a step allocates
    nothing; the suite.

51. **The nonstationary closures are built from the law the particles grow by.** *(2026-12-17;
    decision 46, stage 5)* Both closures built the condensation rate from the uncorrected law,
    $4\pi (\rho_\phi/\rho_0) A_3 n r (\langle s \rangle + s')$: the multiplier $\lambda_3$ and any
    composed law (an accommodation or Köhler correction) were dropped, so the sink on the
    fluctuations disagreed with what the particles took from the vapour (at $\lambda_3 = 2.5$ the
    linear slope was $1/2.5$ of it). A particle's condensation rate is now its own mass rate,
    $C_\phi = 2\pi (\rho_\phi/\rho_0) n_\phi\, r\, \mathrm{d}r^2/\mathrm{d}t$, with
    $\mathrm{d}r^2/\mathrm{d}t$ the generator's composed, scaled law at the supersaturation the
    particle sees. The linear closure regresses these rates on the fluctuations; the kernel closure
    accumulates the (fluctuation, rate) pairs in its joint histograms, in place of the (fluctuation,
    radius) pairs, and takes
    $\langle C_\phi' \mid s' \rangle = (f_\phi/f) \langle C_\phi \mid s' \rangle - \langle C_\phi \rangle$.
    That last is a choice: a composed law is not linear in $s$, so the
    conditional mean radius times the law at the query point, the previous form, has no
    counterpart; the conditional mean of the rates is exact for any law in the histogram's power
    sums, and differs from the previous form under the uncorrected law at the order of the kernel's
    smoothing in $s'$. Check: the witness
    `test/regressions/2026-12-17-nslm-closures-use-the-particles-own-law.jl` (the uncorrected law at
    $\lambda_3 = 1$ and $2.5$, an accommodation law at $2.5$; the linear slope equal to the
    regression of the particles' own rates to $10^{-12}$, the kernel estimate within 2 % of that line
    in the bulk), 10 of its 15 checks failing before the change; the parcel and stationary
    fingerprints bitwise; under the linear closure the uncorrected law moves at round-off
    ($3.5 \times 10^{-15}$); under the kernel closure the fingerprints' mean supersaturation by up to
    1.4 %; the suite.

52. **`GlaciationCriterion` tests glaciation and returns `true` when the cloud is glaciated.**
    *(2026-12-17; decision 46, stage 5; owner, 2026-12-16: "let it return true when it is
    glaciated.")* `GlaciationCriterion(; ice_fraction)` (required, in $(0, 1]$) replaces
    `GlaciationCriterion(; t_max)`: `glaciated(sim)` is `true` once no liquid water is left or the
    ice fraction $\mathrm{IWC}/(\mathrm{LWC} + \mathrm{IWC})$ has reached the threshold, and a run to
    glaciation is `run!(sim) do sim; !glaciated(sim) end`. The test was a callback returning `true`
    to continue, and it gave up with a warning at `t_max`; neither remains. No liquid left is
    glaciation with ice present and complete evaporation with none (the ice gone first, or absent),
    so a run under the test always ends — the case that a criterion on the ice fraction alone would
    never stop. On the parcel `ice_fraction = 1` is the located crossing of the droplets; on the
    stochastic models and the DNS a threshold below 1 converges with the sample size, the last
    droplet does not. A run without droplets refuses the test (it would hold from the start). Two
    choices of mine: `run!(criterion, sim)` — the old idiom, which would now stop a run at its first
    observation without a word — is refused with the new idiom in the message; and `simulate`'s
    parcel `stop` now returns `true` to stop, as its name says (default
    `GlaciationCriterion(; ice_fraction = 1)`), until stage 7 removes `simulate`. Check: the
    fingerprints bitwise (the parcel's glaciation times in Float64 and Float32 among them); the
    benchmark's glaciation time unchanged (137.7053240865416 s, 297 steps, 0.056 ms/run); in the
    suite, a threshold of 0.9 stopping the parcel earlier with the ice fraction at or above it, the
    ice-subsaturated parcel (the ice sublimating first) stopping at complete evaporation with both
    radii zero, the refusals (a threshold outside $(0, 1]$, a run without droplets, the criterion
    passed to `run!`).

53. **`SupersaturationFluctuations(record)` is deleted, whole.** *(2026-12-17; decision 46,
    stage 5; owner, 2026-11-07: "Delete it. I didn't ask for it, that's you invention.")* The
    function read a variance and an autocorrelation time off a DNS record for a
    `StationaryLangevin`; it was an estimator of a model's parameters the owner never asked for
    (decision 42 introduced it). It goes with its autocorrelation estimator, not moved anywhere; the
    DNS record still carries the field's variance and the supersaturation along the tracers, from
    which a user measures what they choose. The front page's DNS example, whose last line called it
    (and would have refused, the example's supersaturation being unforced), now reads the recorded
    variance. Check: no name left in the code, the tests, the API pages, the front page and
    `CLAUDE.md`; the suite; the docs build.

54. **The DNS's traversal order is rebuilt from the particles' current positions.** *(2026-12-17;
    decision 46, stage 6)* `advance!` rebuilt each set's order before `advect!`, from the positions
    the step had started at, so the field step of the next iteration scattered the sinks in an order
    built from positions one step old. A run continued from a state builds its orders from the
    current positions, and the scatter's sums depend on the order (an atomic accumulation, its
    sequence the order's), so a continued run could not repeat the original to the last bit. The
    orders are now rebuilt right after `advect!`, before the particle deposit: the deposit and the
    next step share one order, a function of the state alone. `traversal_mode = :manual` gives that
    up, as its docstring says. The values move at round-off (the scatter's summation order). Check:
    `test/dns.jl`, "the particles' order is a function of the state": twelve steps of a forced run
    with polydisperse droplets, with and without a rebuild from the current positions before the
    seventh, bitwise equal in the supersaturation field, the radii, the positions and the mean;
    the scalar field differing on the previous commit (with monodisperse droplets the deposits are
    too alike for a changed order to show in the bits, which is why the test is polydisperse); the
    suite; the docs build.

55. **The box is HT's cube.** *(2026-12-17; decision 46, stage 6; owner, 2026-11-06: "let's do
    just cube, to be the closest to current HT so borrowing the code is the most straightforward.")*
    Decision 42's cuboid of cubic cells is reversed. `PeriodicBox` goes, and `FixedDomain` is
    GBGHomogeneousTurbulence 0.2.0's, `FixedDomain(; grid_points_per_axis, side_length, dealiasing,
    element_type, array_family, fft_flags = nothing, fft_timelimit = Inf)`, every keyword naming the
    box required (the `DNS(; grid_points_per_axis, side_length, …)` constructor keeps its defaults).
    The six cuboid modifications of HT's code go back to HT's form: the constructor and its cell
    check; the dealias cutoff and the two band limits, $f\,(N/2)(2\pi/L)$ in place of
    $f\,\pi/\Delta$; the uniform seeding of positions, one side for every axis; the forcing band in
    units of $2\pi/L$, not the shortest side's; the stochastic forcing's companion grid, a cube;
    $\varepsilon$'s $L$ and the spectrum's shell width $2\pi/L$. HT's other changes since the
    lift are not part of this decision. One check is mine and not HT's: a side length that is not
    positive and finite, or a grid count below one, is refused, as `PeriodicBox` refused them.
    Check: the cuboid's capability tests removed (the cuboid testset of `test/dns_fields.jl`, its
    seeding check, the tall-box run of `test/dns.jl`, whose Float32 half stays); the rest of the
    DNS tests, already on cubes, pass unchanged (`dns_fields.jl` 45, `dns.jl` 166,
    `initial_data.jl` 47); the suite; the docs build.

56. **The particles move by Adams–Bashforth alone, `AB(3)` by default, their first steps shortened.**
    *(2026-12-17; decision 46, stage 6; owner, 2026-12-13: `AB(k)` only, superseding 2026-12-12's
    Heun; 2026-12-14: the default one fixed value, `AB(3)`, and `shortened_first_steps = true`, a
    hand-given `dt` refused only while the trails fill.)* `TrajectoryHeun` and `ABM(k)` go: a
    corrected step interpolates at predicted positions, which the coupling of the radii on the
    field's stages (stage 6's next change) does not see; every set of particles, the tracers
    included, moves by `AB(k)` (HT's, as at its commit 4b446c57). Short of samples the step is
    `AB(j)` on the $j$ samples present, uncorrected (before, the start was corrected by `ABM(j)`).
    Forward Euler's first step then makes a local error of second order, and full steps from the
    start leave a global error of second order whatever $k$. The `DNS` model's
    `shortened_first_steps` (HT's setting and bound, `_startup_bound` at its commit 1d7dc35d,
    adapted) takes the first step as $\tau(\Delta t/\tau)^{q/2}$, with $\Delta t$ the step the other
    bounds give and $q = \min(k, p, m + 2)$ ($p$ the field scheme's order, now declared by
    `order(IFLowStorageRK3) = 3` and `order(IFLowStorageRK4) = 4`, $m$ the interpolant's
    smoothness), then lets each step grow by HT's factor (2 through order 5) over the one before,
    read off the trail's own times. Three points depart from HT, each forced by the scheme: the
    exponent $q/2$, not HT's $p/3$, which assumes a corrected first step of local error of third
    order; the default `true`, as the start's error enters the coupled state; $\tau$ the smaller of
    the Kolmogorov time $\sqrt{\nu/\varepsilon}$ and the phase relaxation time of the mean
    supersaturation, which still sets a time in air at rest (this choice of $\tau$ is mine and
    unmeasured). A hand-given `dt` is refused while the trails hold fewer than $k$ samples and taken
    as given afterwards (HT refuses it for the whole run). The values move: the DNS runs take
    different steps and different positions. Check: `test/dns_fields.jl`, the tracers' oracles for
    `AB(1)`–`AB(4)` (exact uniform advection) and the order in an oscillating uniform flow whose
    acceleration is not zero at the start: full steps from the start converge at second order for
    `AB(3)` and `AB(4)` (ratios 3.5–4.5 per halving), the shortened start at third and fourth
    (measured slopes 3.1 and 4.0 from 16 to 512 steps); `test/dns.jl`, the first step against
    $\tau(\Delta t/\tau)^{3/2}$ with the phase relaxation time from an independent central difference
    of the liquid and ice water, the doubling, the refusal and the acceptance of a hand step; the
    suite; the docs build.

57. **The DNS coupling: the particles extrapolated along their trails, the radii on the field's
    stages, the step's supersaturation depletion.** *(2026-12-17; decision 46, stage 6; the scheme is
    the owner's, 2026-12-13, amended 2026-12-15: "We use AB for particles and have trails for
    velocity and supersaturation. So during the RK stages of the fields the particles evolution is
    treated as known from extrapolation from the trail"; "put the radii on the same RK3 stepping as
    the fields"; "Shall we put C_w and C_i out of the RK scheme and fill them by whatever the cubed
    radii changes are computed by RK stages."; the midpoint placement, "Yes.")* Until now each stage
    interpolated the supersaturation fluctuation at the particles, grew them there and scattered
    their condensation as a sink into the stage's right-hand side. Now nothing is interpolated in
    the step. The cache keeps, beside the velocity, the trail of the supersaturation over water at
    each droplet and ice particle (`water_supersaturation_at_droplets_trail`,
    `water_supersaturation_at_ice_trail`; the mean plus the fluctuation, sampled with the velocity
    by the particle deposit). Through a step $t_n \to t_n + \Delta t$: (1) the velocity and $s_\text{w}$
    at a particle are the polynomials through its last $J = \min(k, \text{samples})$ samples; (2) the
    squared radii ride the field scheme's 2N recursion with its $(a_i, b_i)$, at the $s_\text{w}$
    extrapolated to each stage's time (`particle_growth_rates!`), and a stage value that would pass
    zero lands on zero with its accumulator entry cleared; (3) between consecutive stages each
    particle's $\lambda_2 A_2 \tfrac{4}{3}\pi(\rho/\rho_0)\,m\,\Delta(r^3)$ is scattered at the midpoint of
    its two extrapolated positions and summed into the step's depletion $D$
    (`add_supersaturation_depletion!`, the cache's scalar array as its working storage); the scheme
    advances $s' + D$, whose equation carries no condensation term but the explicit
    $(\varkappa\kappa^2 - A)\hat D$ (`add_depletion_linear_term!`), and the fluctuation at a stage and at
    the end is the sum less $D$; (4) `advect!` moves the positions by AB(k), the end of the same
    extrapolation; (5) the deposit samples the new fields at the new positions. Over a step the
    field loses exactly the water the particles gained. The generator holds no per-particle
    storage (`s_at_particles`, `growth_rates`, `condensation` and the sink field go, and with them
    `supersaturation_at_particles`); the buffers hold `PhaseBuffers` per phase and the two spectral
    fields. The step's bound loses the per-particle cap (half a squared radius per step) and gains
    the phase relaxation term: $\Delta t$ times the phase relaxation rate of the mean at most $z_k$, the
    length of AB(k)'s stability interval on the negative real axis (2, 1, 6/11, 3/10 for $k$ = 1–4;
    computed for 5–8). Two choices are mine: the verb `add_supersaturation_depletion!` takes, beyond
    the target's signature, the per-particle working storage of the scattered weights (the
    buffers' `growth_rate`, free once consumed) and the two field arrays it works in, as keywords;
    the traversals stay in `DNSBuffers` (the target moves them to the `Simulation`, a separate
    change). The values move: every DNS run with particles. Measured on a forced 16³ case (2 cm,
    $k = 4\times10^{-3}$ m²/s², 160 droplets, 4 ice particles, self-convergence at $t = 0.12$ s against
    $\Delta t/64$, CFL 0.06–0.5): AB(1) first order in every quantity; AB(2) second; AB(3) with
    `IFLowStorageRK3` and `CatmullRom` 2.8–3.0 in $r^2$, positions, $\hat s'$ and the mean; AB(4) with
    `IFLowStorageRK4` and `LalescuSpline(6)` 3.8–4.1 in $r^2$ and 3.4–3.8 in the positions, $\hat s'$ 3.9 falling to 3.1
    at the finest step (the midpoint placement's second order, as the toy showed below CFL about
    0.05); AB(3) with the $C^0$ `LagrangeSpline(4)` 2.7–3 falling to 2.05 in the positions at the
    finest step (its cap $m + 2 = 2$). In still air at the default step (the diffusive bound, 0.5 s
    on the 2 cm box) the supersaturation at an ice particle is $-5.6\times10^{-4}$ against a converged
    $-9.5\times10^{-5}$, and a droplet far from the ice grows where it should shrink: the modes between
    close particles, which the target leaves to `max_dt`; at `max_dt` = 20 ms it is within 0.3 %,
    and both couplings converge to the same values (to $10^{-4}$ at 5 ms). Check: `test/dns.jl` —
    without the sink ($\lambda_2 = 0$) the closed form $r^2 = r_0^2 + 2A_3 s t$ at every $k$ to
    $10^{-12}$; a stage's depletion whose box mean is $\lambda_2 A_2\,\Delta q$ of the mixing ratios to
    $10^{-12}$, with seven particles vanishing, its mean dropped; the linear term against the
    Laplacian; each stored $z_k$ checked on the scheme's recurrence; AB(3) converging at third order
    (ratios 7.9 per halving in $r^2$ and $\hat s'$) and AB(1) at first (2.4); the subsample test at
    `max_dt` = 20 ms; the rest of the DNS tests unchanged; the suite; the docs build.

58. **No records and no `simulate`: a run produces what its callback collects; `t_stop` leaves
    `advance!` and `run!`; HT's `every_steps` and `every_time` come in.** *(2026-12-17; the target
    architecture, stage 7)* Following HT, which ships no records ("Let's drop the records completely
    and follow HT", owner, 2026-11-10), `ParcelRecord`, `LangevinRecord`, `DNSRecord` and every
    `simulate` method go, and with them the interpolants `record(t)` (Hermite in $r^2$ on the
    parcel, linear between snapshots elsewhere). Only the callback stops a run (owner, 2026-11-10:
    "No warmup, no t\_stop, user stops it himself."): `advance!(sim; dt)` and `run!(callback, sim; dt)`
    lose `t_stop`, and a run stopped on its clock stops at the first instant at or past the time,
    at most one step beyond it (owner, 2026-12-16). An instant is reached exactly by a step given
    by hand onto it, which the suite does where it compares models at a time. `every_steps(n)` and
    `every_time(period)` are taken from HT `e11008fb` (`src/SimulationRun.jl:1287`, `:1323`)
    with their docstrings rewritten for the cloud; `every_time` also refuses an infinite period
    (mine: it would fire once and never again). The front page, the docstring examples and
    `bench/parcel.jl` drive their runs with callbacks; the scenario stanza moved from `simulate`'s
    docstring to `Simulation`'s. In the suite every test that read a record collects the same
    series in its callback (bitwise against the record before it went: the parcel's and both
    Langevin models' series, and the DNS's but for the test's own ⟨r³⟩, summed in another order,
    $2\times10^{-32}$); the tests of the interpolants went with them, the comparisons at a time
    landing the parcel on it by hand, and the 2026-09-04 witness now pins the reconstruction of the
    mean from the state's radii. What moved: no run's numbers. The bench: 296 steps (the "297"
    quoted since decision 23 counted the record's observations, one more than the steps),
    0.057 → 0.048 ms/run, 65.6 → 0.6 KiB/run, the glaciation time $\tau_\mathrm{gl}$ = 137.7053240865416 s unchanged.
    Check: the suite; the docs build; the front page run (the parcel's glaciation at 137.7 s; 0.476
    and 0.123 of the droplets growing at 0 and 100 s; the resumed run to glaciation; the DNS block
    at 16³ for 0.5 s). A finding for the owner, not acted on: `cfl_timestep`'s bound
    $z_k \tau_\mathrm{phase}$ (decision 57) is not a stability bound in still air — a hand step of
    $0.6\,z_k \tau_\mathrm{phase}$ is unstable at 16³ with AB(1), and $0.8$ with AB(3), while 8³ is
    stable to $0.8$; the grid, not the particles per cell, moves the threshold, which points at the
    explicit linear term of the depletion at $\varkappa \kappa_\mathrm{max}^2 \Delta t \gg 1$.

59. **The traversals are the run's.** *(2026-12-17; the target architecture, §1 SimulationRun,
    a stage 4 choice of mine undone)* The `ParticleTraversal` of each set of particles moves from
    `DNSBuffers` to the `Simulation`, as HT's `particle_traversal` is its run's: `sim.traversals`,
    `(; droplets, ice, tracers)`, `nothing` on the 0-D models. The DNS `step!` and the
    five-argument `deposit!` take the orders as keywords, as `advect!` and the particle deposit
    already did; `allocate_buffers` takes none. The field name `traversals` is mine (HT names its
    one traversal `particle_traversal`; here there is one per point set). What moved: nothing
    numerical. Check: two DNS runs (forced; still air with an updraft, polydisperse droplets,
    tracers), 40 steps, every field, radius, position, the mean, `h` and the clock bitwise against
    the commit before; the DNS tests; the suite; the docs build.

60. **The checkpoint: `write_simulation` and `read_simulation`, an HDF5 extension.**
    *(2026-12-17; the target architecture, §1 SimulationRun and stage 7)* HDF5 becomes a weak
    dependency; `ext/GBGCloudPhysicsHDF5Ext.jl` holds the methods of four pairs whose generics and
    docstrings are in the modules they serve: `write_domain`/`read_domain` (`SimulationDomain`) and
    `write_forcing`/`read_forcing` (`Forcing`), HT's (its extension at HT `e11008fb`, merged); the
    state pair, HT's adapted to the three states (`read_state(parent, name)` for the parcel's and
    the Langevin models', `read_state(parent, name, domain)` for the DNS's); and
    `write_simulation(parent, name, sim)` / `read_simulation(parent, name; array_family = Array)`,
    the cloud's own, HT's signatures less `traversal_mode`. The file holds what the spec lists and
    nothing derivable: the model value (schemes, tolerances, `dt`, the closure; on the DNS the
    domain, the built forcings, the particle scheme, the interpolation scheme), the inputs of the
    `Conditions` (the coefficients evaluated again), the state, `s_w_inv`, the clock, on the parcel
    the step controller's memory (`qold`, `q11`, the proposed step), the run's `Xoshiro` words, and
    on the DNS the earlier samples of the five trails (the newest is deposited again at the stored
    positions). A restore assembles the run through the same internal `_assemble` the start and the
    continuation use, with the stored `s_w_inv` and clock (the owner, 2026-11-07: "yes, store the
    invariant in hdf5."). Since the spec has the generator hold the model value as built, the DNS's
    `generator.model` now holds its forcings built on the domain with their seeds drawn, a level the
    built forcing states as its own target dropped beside it; on a run without the supersaturation
    its forcing stays as named, so that one model value still serves the warm-up and the cloud
    after it, and a deferred forcing is written by its keywords (HT refuses one). Mine, unreviewed:
    the internal pairs for the conditions and the model values (no public names); the tracer and
    trail pairs of HT not taken as public pairs (the particle sets are written inside the state,
    the trails inside the run); ASCII attribute names (`kappa`, `lambda_3_w`, `tau_s_w`); the
    parcel and the Langevin models refusing an `array_family` other than `Array`. What moved: no
    run's numbers (two DNS fingerprints bitwise before and after the assembly was factored out).
    Check: `test/checkpoint.jl`, a run written and restored mid-way continues to the bit — the
    state, the clock, the random stream — on the parcel (Float64 and Float32, the bare and a
    composed law, through to the glaciation time), the four Langevin variants (SLM in Float64 and
    in Float32 under `IFEuler`, the nSLM under each closure) and four DNS runs (forced on both
    fields with unwrapped positions, mid start-up and with full trails; a `StochasticOU` velocity
    forcing under `AB(2)` and a Lagrange spline without traversal; still air under
    `IFLowStorageRK4`); a velocity-only run restored adds the cloud exactly as the stated model
    does; the pairs read back what they wrote; foreign groups are refused. Suite 1030/1030.

61. **A supersaturation forcing that states no variance seeds at `var_s_w`.** *(2026-12-17; a
    defect, witnessed)* A `ConstantPower` supersaturation forcing with its injection rate stated
    could not be used: the `DNS` model value read any strength a forcing states as the variance it
    holds, so `var_s_w` beside it was refused as given twice, and without `var_s_w` the seeding
    read the variance off the forcing's stated dissipation and died with a `FieldError`. The spec's
    rule (a supersaturation forcing that holds no whole-field variance states its own strength, and
    `var_s_w` is then only the level the field is seeded at) is now read through
    `Forcing._stated_variance`, by the model value, the seeding and the built model of decision 60.
    What moved: nothing that ran before. Check: the witness
    `test/regressions/2026-12-17-dns-constant-power-supersaturation-forcing-seeds-at-var-s-w.jl`,
    failing on the commit before (the `FieldError`) and passing now; the suite.

62. **`FlowConditions` and `ResolvedGenerator` merged into `DNSGenerator`.** *(2026-12-17; the spec's
    module list, owner, 2026-12-12: "Yes, merge into DNSGenerator.")* The DNS's generator was two
    records deep: HT's `FlowConditions` (the viscosity, the diffusivity, the two forcings) inside
    HT's `ResolvedGenerator` (the working storage, the steady rates, the forcing states) inside our
    `DNSGenerator`, which repeated the domain beside them and held the cell volume. It is one
    mutable `DNSGenerator(conditions, model, domain, droplets, ice, s_w_inv)` now: ν and ϰ are read
    off the `Conditions`, the forcings off the model, the domain is the model's; its fields are
    `conditions`, `model`, `s_w_inv`, `droplet_multiplicity`, `ice_multiplicity` (`nothing` for an
    absent phase, which had been zero), `interpolation_scheme`, `product_spectral`, `phase_shift`,
    `velocity_linear_forcing_rate`, `supersaturation_linear_forcing_rate` and, for the step, HT's
    three untyped fields with the scalar's forcing state renamed `supersaturation_forcing_state`.
    The verbs `scalar_rhs!` and `scalar_integrating_factor` are `supersaturation_rhs!` and
    `supersaturation_integrating_factor`; `prepare!`, `velocity_rhs!`, `velocity_integrating_factor`
    and `finalize!` keep HT's names. HT's two guards on the pair of forcings (one mutable strategy
    driving both fields; a `VarianceController` whose settling time was derived from the
    kinetic-energy law, bound to the supersaturation) moved with them into the constructor, checked
    when the run carries the supersaturation; the guards on a positive viscosity and diffusivity
    went, the `Conditions` computing both from a validated reference state. `ResolvedFields` and
    the field-only `step!` methods on it went too: the DNS step is the only field step. HT's
    oracles in `test/dns_fields.jl` now drive the `DNS` model through `Simulation` continued from a
    state, at the air's viscosity by similarity (HT's box of side 2π at ν_HT becomes the box of
    side 2πλ, λ = √(ν/ν_HT), velocities ×λ, energies and targets ×λ², times and rates kept); HT's
    test of a conserved nonzero mean became the zero mean kept exactly, a state with a mean being
    refused. What moved: no run's numbers — five DNS fingerprints bitwise before and after (the
    forced and still cases; `PhaseShift` with `VarianceController` on both fields; `HouLi` with
    `Linear` on both, the steady-rate route; `StochasticOU` with `ConstantPower` under
    `IFLowStorageRK4`). Check: those fingerprints; `test/dns_fields.jl` 48/48; the suite.

63. **The supersaturation's fields named for what they hold.** *(2026-12-17; the spec's names
    table, owner, 2026-11-08: "Rename both."; 2026-11-10: "Yes, keep water. No misreads.";
    2026-12-12: "Yes, let's rename scalar_forcing into supersaturation_forcing and so on.")* HT's
    scalar is the supersaturation's fluctuation wherever the DNS holds it, so its names say so:
    `DNSState`'s `scalar_spectral` and `scalar_forcing_state` are `fluct_s_w_spectral` and
    `supersaturation_forcing_state`; the cache's `scalar_physical` is `fluct_s_w_physical`, its
    keyword `scalar` is `fluct_s_w`, and its checked read `scalar_physical(cache)` is
    `water_supersaturation_fluctuation_physical(cache)` (the internal stampers and epoch follow the
    field). What knows only a scalar keeps the word: the forcings (the owner's rule), the field
    reductions (`scalar_variance`, `scalar_dissipation`), the seeder `random_scalar_spectral!` and
    the field scheme's `FieldIntegratorBuffers.scalar` with its `allocate_buffers(…; scalar)`. The
    checkpoint's group names were already the new ones. What moved: no run's numbers (the five DNS
    fingerprints of decision 62, bitwise). Check: those fingerprints; the suite; the docs build.

64. **A composed growth law keeps the element type.** *(2026-12-17; a defect, witnessed)*
    `KöhlerKelvin` and `AccommodationCorrection` hold their parameters as given, `Float64` from a
    literal, and the law's arithmetic promoted: at `Float32` arguments `growth_rate` returned
    `Float64`. A Float32 nonstationary Langevin run with either correction threw under both closures
    (the closure estimate, typed by the run, met rates in `Float64`); the Float32 parcel and
    stationary runs evaluated the law in `Float64` and rounded the rate. The law now takes its
    parameters in the radius's type (`oftype(r, …)`), as `_typed` takes the coefficients in the
    state's type (decision 27). What moved: no `Float64` run (parcel, both laws; the four Langevin
    variants, with and without ice: bitwise); a `Float32` run with a composed law now evaluates the law
    in `Float32` — the stationary model's radii move by ≈ 2e-6 relative after 400 steps, and on the
    parcel's haze case (droplets at their Köhler equilibrium, where s − s_K is a difference of nearly
    equal numbers) the distance of the `Float32` run from the `Float64` one at t = 1000 s goes from
    1.6e-4 to 1.5e-3 relative in ⟨s_w⟩ (3e-5 absolute), in 683 steps against 748. Check: the witness
    `test/regressions/2026-12-17-composed-law-keeps-the-element-type.jl`, failing on the commit
    before (five failures and the throw) and passing now; the suite; `bench/parcel.jl` unchanged
    (296 steps, 0.048 ms/run).

65. **The 0-D caches hold what the next step reads.** *(2026-12-17; the target's cache)* The
    `LangevinCache` held, beside the growth rates, the mean supersaturations, the mean cubed radii,
    the tracers' variance, the closure estimate and the per-particle sink; the `ParcelCache` the
    mean supersaturations beside the rates and their Jacobian. The means are the state's (decision
    46, stage 3) and the rest is a function of the state, so the caches now hold only what the next
    step's first stage reads: the parcel its growth rates and their Jacobian; the Langevin models the
    growth rates and, on the nonstationary model, the conditional condensation and deposition rates
    $\langle C_\text{w}' \mid s_\text{w}' \rangle$, $\langle C_\text{i}' \mid s_\text{w}' \rangle$
    at every droplet, ice particle and tracer, unweighted, from one closure estimate at the deposited
    state (`conditional_condensation_rate_at_droplets(cache)` and its five siblings; an absent phase's
    rate is zero, the estimate's). The step forms the sink
    $-\lambda_{2,\text{w}} A_{2,\text{w}} \langle C_\text{w}' \mid s_\text{w}' \rangle - \lambda_{2,\text{i}} A_{2,\text{i}} \langle C_\text{i}' \mid s_\text{w}' \rangle$
    from them with `fluctuation_sink!(d, generator, condensation_rates, deposition_rates)` into a new
    `sink` array of `LangevinBuffers`, and `rhs!` (now returning `nothing`) forms the predictor's sink
    by the same expression. The estimates carry no coefficients: `KDEConditionalRates` and
    `LinearConditionalRates` lose `A_2_w`, `A_2_i` (the conditions' $\lambda_2 A_2$), `conditional_sink`
    gives way to the two rates `conditional_condensation_rate(closure, s)` and
    `conditional_deposition_rate(closure, s)`, and `empty_closure` goes with the cache's closure
    entry. Removed from the API: `mean_s_w(cache)`, `mean_s_i(cache)`, `mean_cubed_radius(cache, set)`,
    `tracer_variance`, `fluctuation_drift`, `conditional_rates`, `conditional_sink`, `empty_closure`.
    What moved: no parcel run, no stationary run, no run under the kernel closure (bitwise, `Float64`
    and `Float32`, with and without ice); under the linear closure the sink is now the sum of
    $\lambda_2 A_2 \cdot (\text{slope} \cdot s)$ where it was $(\sum \lambda_2 A_2\,\text{slope}) \cdot s$, the
    same number in another order: after 400 steps the states differ by at most 1.7e-15 relative in
    `Float64`, 9.4e-7 in `Float32`. Check: the 0-D fingerprint against decision 64's tree; the suite;
    `bench/parcel.jl` (296 steps, t_glaciation bitwise, 0.5 KiB/run against 0.6: the parcel's deposit
    no longer stores the means); the docs build.

66. **The DNS's cache is `DNSCache`.** *(2026-12-17; the target's name)* The cache of a direct
    numerical simulation kept HT's name, `ObservablesCache`, though it holds the cloud's values
    beside HT's (the trails of s_w at the droplets and the ice, decision 57) and sits beside
    `ParcelCache` and `LangevinCache`, each named for its model. It is now `DNSCache`, built by
    `DNSCache(domain; fluct_s_w, droplets, ice, tracers, particle_integration_scheme)`; HT's own
    cache keeps its name. Nothing else changes, the checkpoint included (it writes no type name).
    What moved: nothing. Check: the suite; the docs build.

67. **`mean_cubed_radius` is internal.** *(2026-12-17; the target's export rule)* The cloud's
    observables are exported, `mean_cubed_radius` excepted, as the target states it (its
    Observables and its export rule); the package exported it. It is now called qualified
    (`GBGCloudPhysics.Observables.mean_cubed_radius`), no longer listed on the API page; the
    `run!` example averages the cubes itself. What moved: nothing. Check: the suite; the docs build.

68. **The DNS's cache holds what the next step reads.** *(2026-12-17; owner's ruling)* The target
    listed five more cached values for a direct numerical simulation: the supersaturation fluctuation
    $s'$ at the droplets, the ice and the tracers, and the growth rates of the droplets and the ice.
    None is added. The newest sample of a trail of $s_w$ (decision 57) is the fluctuation interpolated
    at the particle plus the state's mean, so $s'$ there would repeat it; no step reads the growth
    rates; $s'$ at the tracers is `interpolate_at_particles!` on
    `water_supersaturation_fluctuation_physical(cache)`, as the `ParticleTrail` example does. The rule
    is decision 65's: a cache holds what the next step reads and nothing the state holds. The owner
    chose this over storing the tracers' $s'$ alone (one more interpolation per step on every run with
    tracers) or all five. What moved: nothing; the code had none of them. Check: the docs build.

## 14. References

The works this package implements or pins to (cited short in the text above; full references here).

- G. Sarnitsky et al., [*Phys. Rev. Fluids* **10**, 053803](https://doi.org/10.1103/PhysRevFluids.10.053803)
  (2025) — the parcel and Langevin models this package implements.
- The mixed-phase chamber intercomparison, [arXiv:2512.09915](https://arxiv.org/abs/2512.09915) — the
  intercomparison the models were validated against.
- M. D. Petters & S. M. Kreidenweis, [*A single parameter representation of hygroscopic growth and
  cloud condensation nucleus activity*](https://doi.org/10.5194/acp-7-1961-2007), *Atmos. Chem. Phys.*
  **7**, 1961–1971 (2007) — the $\kappa$-Köhler model of equilibrium supersaturation (§6).
- A. Chouippe & M. Uhlmann, [*Forcing homogeneous turbulence in direct numerical simulation of
  particulate flow with interface resolution and gravity*](https://doi.org/10.1063/1.4936274),
  *Phys. Fluids* **27**, 123301 (2015) — forcing homogeneous turbulence in an elongated cuboidal
  box on an isotropic wavenumber sub-lattice (§12).
- M. Pinsky, A. Khain, A. Korolev & L. Magaritz-Ronen, [*Theoretical investigation of mixing in warm
  clouds – Part 2: Homogeneous mixing*](https://doi.org/10.5194/acp-16-9255-2016), *Atmos. Chem. Phys.*
  **16**, 9255–9272 (2016) — the homogeneous-mixing closed-form warm-cloud trajectory used as an
  analytic oracle (§10).
- J. C. Baez & B. S. Pollard, [*A compositional framework for reaction networks*](https://doi.org/10.1142/S0129055X17500283),
  *Rev. Math. Phys.* **29**, 1750028 (2017) — the open-reaction-network mental model (§5).
- C. A. Petri, *Kommunikation mit Automaten*, Ph.D. thesis, Univ. Bonn (1962) — Petri nets (§5).
- J. Rang & L. Angermann, [*New Rosenbrock W-methods of order 3 for partial differential algebraic
  equations of index 1*](https://doi.org/10.1007/s10543-005-0035-y), *BIT Numer. Math.* **45**, 761–787
  (2005) — the Rosenbrock-W method ROS34PW1a the parcel steps on (`RosenbrockW34`, §9, decision 18).
- E. Hairer, S. P. Nørsett & G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff
  Problems*, 2nd ed., Springer (1993), §II.4 — the embedded-error norm, the step controller's form,
  and the initial-step estimate (`StepController`, `initial_step`, §9).
- G. Sarnitsky, *GBGHomogeneousTurbulence.jl* (2026),
  [github.com/GrigorySarnitsky/GBGHomogeneousTurbulence.jl](https://github.com/GrigorySarnitsky/GBGHomogeneousTurbulence.jl)
  — the sibling DNS package whose carving (state, generator, observables, cache, propagator, the
  observation-first run layer) this package adopted (decisions 15–19).
