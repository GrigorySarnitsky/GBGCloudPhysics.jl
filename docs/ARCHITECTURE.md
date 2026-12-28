# GBGCloudPhysics — Architecture and Rationale

!!! info "Written by AI, not regularly reviewed"
    This page is written by AI and is not reviewed regularly by a human.

This document is the project's *entry point*. It is meant to be read on its own, without the
source code or our research notes at hand, so it defines every physical term and symbol it uses.
It records how the package is built and, above all, *why*, so that later work extends the design
instead of reverting it by accident. `CLAUDE.md` carries the terse operational summary.

Sections 1–12 describe the package as it is. §13 is the append-only *decision log*: the history
of how it got here, each entry as it was written, its section numbers those of the document at
the time. §14 lists the references. Read this file before any structural or design change, and do
not reopen a recorded decision without the package's owner.

> **Status.** Four models are built on one set of roles: the parcel model, the stationary and the
> nonstationary Langevin models (SLM, nSLM), and the direct numerical simulation (DNS). Large-eddy
> simulation (LES) is not built. The template is the sibling package [GBGHomogeneousTurbulence](https://grigorysarnitsky.github.io/GBGHomogeneousTurbulence.jl/) (HT
> below, §11): its carving into state (the variables), generator (right-hand side), observables, cache (stored values) and propagator (scheme), its run
> layer, and, for the DNS, its code, merged into the modules here (decision 46). The dependencies
> are [GBGPeriodicFields](https://grigorysarnitsky.github.io/GBGPeriodicFields.jl/) (the fields), [GBGStreamingStatistics](https://grigorysarnitsky.github.io/GBGStreamingStatistics.jl/) (the nSLM's closure), `Random` and
> `Statistics`; `HDF5` is a weak dependency, for the checkpoint.

## 1. What this models

**The physics in brief.** In a *mixed-phase cloud* (roughly ``-38`` to ``0\,^\circ\mathrm{C}``)
supercooled liquid *droplets* and *ice* particles coexist in moist air. They grow or evaporate
by diffusion of water vapor, driven by the *supersaturation*: the fractional excess of the vapor
pressure over its saturation value, ``s_\mathrm{w}`` over liquid water and ``s_\mathrm{i}`` over ice.
Saturation over ice is lower than over water, so the two are related by

```math
s_\mathrm{i} = A_4 (1 + s_\mathrm{w}) - 1, \qquad s_\mathrm{i}' = A_4 s_\mathrm{w}',
```

with ``A_4 > 1`` below freezing, the second relation holding for a fluctuation ``s'`` about the mean.
Air can therefore be subsaturated over water and supersaturated over ice at once: the ice grows
while the droplets evaporate (the *Wegener–Bergeron–Findeisen* process) until the liquid is gone,
*glaciation*. Turbulence stirs the vapor and the temperature, so the supersaturation fluctuates
in space and time and modulates the growth.

**One particle.** A particle of phase ``\varphi`` (``\mathrm{w}`` for the droplets, ``\mathrm{i}`` for the
ice) of radius ``r`` grows as

```math
\frac{\mathrm{d} r^{2}}{\mathrm{d}t} = \lambda_{3,\varphi} 2 A_{3,\varphi} a_3(r) \bigl(s_\varphi - s_\mathrm{K}(r)\bigr),
```

where ``A_{3,\varphi}`` is the growth coefficient (set by the vapor diffusivity, the latent heat and
the reference temperature and pressure), ``a_3(r)`` an accommodation correction for small particles
(tending to one for large ones), ``s_\mathrm{K}(r)`` the equilibrium supersaturation of the
Köhler–Kelvin theory (raised by curvature, lowered by dissolved solute), and ``\lambda_{3,\varphi}`` a
dimensionless multiplier, one for the physical rate. The bare law, without the two corrections, is
``\mathrm{d}r^2/\mathrm{d}t = \lambda_{3,\varphi} 2 A_{3,\varphi} s_\varphi``. A *growth rate* in this
package is always ``\mathrm{d}r^2/\mathrm{d}t``, in ``\mathrm{m^2/s}``, never ``\mathrm{d}r/\mathrm{d}t``. At
``r = 0`` the rate is zero: a particle that has evaporated completely stays at zero (the law has no
reactivation).

**The mean budget.** The condensation rate of phase ``\varphi``, the tendency of the mixing ratio of
its water, is

```math
C_\varphi = \frac{4}{3}\pi \frac{\rho_\varphi}{\rho_0} n_\varphi \frac{\mathrm{d}\langle r_\varphi^3\rangle}{\mathrm{d}t} \quad [\mathrm{kg/kg/s}],
```

with ``\rho_\varphi`` the density of water or ice, ``\rho_0`` the reference density of dry air, ``n_\varphi``
the number concentration and ``\langle\cdot\rangle`` the mean over the phase's particles. The mean
supersaturation over water, ``\langle s_\mathrm{w}\rangle`` (written ``s_\mathrm{w}`` where only the mean
is meant), obeys the same budget in every model:

```math
\frac{\mathrm{d}s_\mathrm{w}}{\mathrm{d}t} = A_1 g u_\mathrm{vert} - \lambda_{2,\mathrm{w}} A_{2,\mathrm{w}} C_\mathrm{w} - \lambda_{2,\mathrm{i}} A_{2,\mathrm{i}} C_\mathrm{i}, \qquad \frac{\mathrm{d}h}{\mathrm{d}t} = u_\mathrm{vert},
```

where ``u_\mathrm{vert}`` is the updraft velocity, ``h`` the height the air has risen from the
reference level (where it has the reference state), ``g`` the gravitational acceleration, ``A_1`` the
coefficient of the adiabatic production of supersaturation, ``A_{2,\varphi}`` the coefficient that
converts a condensation rate into a rate of change of ``s_\mathrm{w}`` (vapor withdrawn and latent heat
released), and ``\lambda_{2,\varphi}`` its multiplier. Integrated, the budget conserves

```math
s_{\mathrm{w,inv}} = s_\mathrm{w} + \lambda_{2,\mathrm{w}} A_{2,\mathrm{w}} q_\mathrm{w} + \lambda_{2,\mathrm{i}} A_{2,\mathrm{i}} q_\mathrm{i} - A_1 g h, \qquad q_\varphi = \frac{4}{3}\pi \frac{\rho_\varphi}{\rho_0} n_\varphi \langle r_\varphi^3\rangle,
```

``q_\mathrm{w}``, ``q_\mathrm{i}`` being the mixing ratios of liquid water and ice (the liquid and ice
water contents divided by ``\rho_0``). At ``\lambda = 1`` this is the linearized conservation of total
water and of heat, written in ``s_\mathrm{w}``. The equations are autonomous in ``(s_\mathrm{w}, r, h)``:
the time appears nowhere.

**Assumptions every model shares.**
- The coefficients ``A_1, \dots, A_4``, ``\rho_0``, the viscosity ``\nu`` and the supersaturation diffusivity
  ``\varkappa`` are evaluated once at the reference state ``(p_0, T_0, s_{\mathrm{w},0})`` and not
  re-evaluated along the ascent; the changes of temperature and pressure enter linearly, through
  ``A_1 g u_\mathrm{vert}`` and ``A_2``. This is the linearized Oberbeck–Boussinesq treatment, valid
  while ``h`` is small against the scale over which the coefficients vary.
- One supersaturation scalar: the vapor mixing ratio and the temperature collapse onto ``s`` (the
  DNS diffuses it with ``\varkappa = \sqrt{\varkappa_T \varkappa_{q_\mathrm{v}}}``).
- Constant concentrations ``n_\mathrm{w}``, ``n_\mathrm{i}``, counting the particles evaporated to
  ``r = 0``: no activation, nucleation, collisions or sedimentation.
- Spherical particles, a closed parcel, a constant ``u_\mathrm{vert}``.
- No production of supersaturation fluctuations by vertical-velocity fluctuations inside the
  parcel.

**The models, finest first.** They differ in the fluctuation ``s'`` each particle sees on top of the
mean, and in how the population behind ``\langle r^3\rangle`` is represented.
- **DNS**: the incompressible velocity and the supersaturation fluctuation ``s'`` on a periodic cube
  of side ``L``, pseudospectral and dealiased; the mean ``s_\mathrm{w}`` is carried beside the field, and
  a particle at ``\boldsymbol{x}`` sees ``s_\mathrm{w} + s'(\boldsymbol{x})``. The velocity, and optionally ``s'``, are
  sustained by band forcings. The fluctuation ``s'`` does not act on the flow (no buoyancy). The particles are points,
  advected passively (no inertia, no settling), each phase represented by ``N`` computational
  particles of one multiplicity ``n V/N``, ``V = L^3``; they grow on the supersaturation at their
  position and take their water from the field there.
- **nSLM**: each particle carries ``(r, s')``, and ``s'`` follows the mixing model

  ```math
  \mathrm{d}s' = -\Bigl(\frac{1}{\tau_{s_\mathrm{w}}} + \frac{1}{\tau_{\varepsilon_{s_\mathrm{w}}}}\Bigr) s'\,\mathrm{d}t - \lambda_{2,\mathrm{w}} A_{2,\mathrm{w}} \langle C_\mathrm{w}' \mid s'\rangle\,\mathrm{d}t - \lambda_{2,\mathrm{i}} A_{2,\mathrm{i}} \langle C_\mathrm{i}' \mid s'\rangle\,\mathrm{d}t + \sqrt{\frac{2\langle s'^2\rangle}{\tau_{s_\mathrm{w}}}}\,\mathrm{d}W,
  ```

  one equation for the droplets, the ice and a sample of *tracers*, fluid particles that carry
  ``s'`` and stand for the air's one-point distribution. The time ``\tau_{s_\mathrm{w}}`` is the Lagrangian
  correlation time of ``s'``, ``\tau_{\varepsilon_{s_\mathrm{w}}}`` the net time over which its variance
  decays (infinite for a forced field), ``\langle C_\varphi' \mid s'\rangle`` the mean of the condensation
  rate's fluctuation conditional on ``s'`` (the conditional sink, estimated from the ensemble by a
  closure, §7), ``\langle s'^2\rangle`` the tracers' sample variance and ``W`` a Wiener process. The
  tracers' mean ``\langle s'\rangle`` is zero by definition, and the model holds it at zero exactly
  (decision 48). Without the sink the variance decays as
  ``\mathrm{d}\langle s'^2\rangle/\mathrm{d}t = -2\langle s'^2\rangle/\tau_{\varepsilon_{s_\mathrm{w}}}``.
- **SLM**: ``\mathrm{d}s' = -s'/\tau_{s_\mathrm{w}}\,\mathrm{d}t + \sqrt{2\sigma_{s_\mathrm{w}}^2/\tau_{s_\mathrm{w}}}\,\mathrm{d}W``,
  an Ornstein–Uhlenbeck process at a fixed variance ``\sigma_{s_\mathrm{w}}^2``: no conditional sink,
  no feedback of the growth on the fluctuations.
- **Parcel**: well mixed and monodisperse, one radius per phase, every particle seeing the mean.

The relaxation and the noise of the mixing model are the Langevin models' equation of motion, part
of their generator, never a forcing. Their parameters, ``\sigma_{s_\mathrm{w}}``, ``\tau_{s_\mathrm{w}}`` and
``\tau_{\varepsilon_{s_\mathrm{w}}}``, are given by the user; the package estimates none of them and
calibrates no model from another (decision 53). The papers behind the models are Sarnitsky et al.
(2025) and the chamber intercomparison of Wang et al. (2026) (§14).

## 2. A run: the conditions, the descriptions, the model

There is no object for "the system": a model is its state, its generator and its propagator, and
each model has its own set (decision 46). What a user writes is three things.

- **The conditions**, `Conditions(; p_0, T_0, s_w_0, droplet_growth, ice_growth, λ_3_w, λ_3_i,
  λ_2_w, λ_2_i)`: the reference state, the coefficients evaluated there, the two growth laws and
  the four multipliers. They say how things evolve, and every model's equations share them.
- **The descriptions** of what there is at the start: the air, `GasPhase(; s_w, u_vert, h,
  var_s_w, fluct_s_w, number_of_tracers)`; the droplets and the ice, each a `CondensedPhase(; n, r,
  fluct_s_w, positions, number_of_particles)` or `nothing`; on the DNS the tracers, `Tracers(; positions)`
  or `Tracers(; number_of_particles)`. A description is statistics to draw from or the data itself,
  plain numbers and arrays, and holds its own counts.
- **The model value**, the level of description with its assumptions and how it is computed:
  `ParcelModel(; …)`, `StationaryLangevin(; var_s_w, τ_s_w, dt, …)`,
  `NonstationaryLangevin(; τ_s_w, τ_ε_s_w, closure, dt, …)`, `DNS(domain; velocity_forcing,
  supersaturation_forcing, k, var_s_w, …)` (or `ε` in place of `k`). Its numerical settings (scheme, tolerances, step,
  element type, on the DNS the grid) are its keywords.

`Simulation(model; conditions, air, droplets, ice)` (on the DNS also `tracers`) starts a run from
the descriptions; `Simulation(model; conditions, state)` continues one from a state. A state never
starts a run, and a description never continues one, except on the DNS, where descriptions given
beside a state replace or add parts of it (the warm-up of the velocity, then the cloud, §9). The
same conditions and descriptions run under every model, each lowering them to its own
representation: one radius per phase; a sample; a field and computational particles. A model
refuses what it cannot hold and drops nothing unsaid (§9), so two models of different detail may
need two descriptions, their difference written in the script.

The pieces by model:

| | Parcel | SLM | nSLM | DNS |
|---|---|---|---|---|
| model value | `ParcelModel` | `StationaryLangevin` | `NonstationaryLangevin` | `DNS` |
| state | `ParcelState` | `LangevinState`, no tracers | `LangevinState` with tracers | `DNSState` |
| generator | `ParcelGenerator` | `LangevinGenerator` | `LangevinGenerator` | `DNSGenerator` |
| scheme | `RosenbrockW34` + event location | `IFHeun` or `IFEuler` | `IFHeun` or `IFEuler` | `IFLowStorageRK3` or `IFLowStorageRK4`; particles `AB(k)` |
| step policy | `StepController` | `FixedStep` | `FixedStep` | `CFLStep` |
| buffers | `ParcelBuffers` | `LangevinBuffers` | `LangevinBuffers` | `DNSBuffers` |
| cache | `ParcelCache` | `LangevinCache` | `LangevinCache` (+ the conditional rates) | `DNSCache` |
| domain | — | — | — | `FixedDomain` (a cube) |
| randomness after the start | none | Wiener increments from the run's `Xoshiro` | the same | a `StochasticOU` forcing's own, if used |

**Terms used below.**
- ``s_{\mathrm{w,inv}}``, the field `s_w_inv`: the supersaturation invariant of §1. It is how the solver
  integrates the mean budget, a device of the solution as an integrating factor is, not a variable
  of the physics: every state holds the physical mean and ``h``, every generator holds
  ``s_{\mathrm{w,inv}}`` as a constant fixed once per run.
- The multipliers ``\lambda_{3,\mathrm{w}}``, ``\lambda_{3,\mathrm{i}}`` (the droplet and ice growth
  multipliers) scale ``A_{3,\varphi}`` in the particles' growth; ``\lambda_{2,\mathrm{w}}``,
  ``\lambda_{2,\mathrm{i}}`` (the condensation and deposition rate multipliers) scale ``A_{2,\varphi}`` in
  the supersaturation sink. They are dimensionless, one being physical, and folded into no
  coefficient: `conditions.A_2_w` is always the thermodynamic ``A_{2,\mathrm{w}}``. There is no
  multiplier on the concentrations, which the user gives directly.
- A phase is *absent* when it is `nothing` (on the parcel: ``n = 0`` with ``r = 0``); a present phase
  has ``n > 0`` and at least one particle. The tracers carry neither radii nor a concentration, and
  on the DNS the supersaturation's fluctuation and its mean are present together. A `Simulation`
  given a state refuses one that breaks any of this.

## 3. Conventions and documentation

Conventions track the papers, and the rendered documentation is part of the public interface —
these are design choices, not incidental style.

**Naming.** Types and modules `CamelCase`; everything else `lowercase_with_underscores`. A function that
mutates an argument ends in `!`. The names follow one policy (decision 46): a name reached only
through a qualifier — a field (`x.s_w`), a keyword (`f(; p_0)`), a function called qualified
(`Thermodynamics.A_2_w`) — takes no name from the user, so it is the quantity's symbol where it
has one (`s_w`, `fluct_s_w`, `var_s_w`, `λ_2_w`, `s_w_inv`); a name the user meets unqualified, an
exported function or type, is a word (`mean_water_supersaturation`,
`liquid_water_mixing_ratio`), which leaves the short names to the user. A verb's arguments are
symbols, and a constructor's arguments are its fields' names. Where the quantity has no symbol, or
its symbol means another quantity here, the name stays a word (`droplet_growth_rate`,
`number_of_particles`). The prefix `mean_` marks a mean held beside each particle's own value. A value at a
set of particles is the quantity's name with `_at_` and the set (`velocity_at_ice_trail`,
`conditional_condensation_rate_at_tracers`). Standard abbreviations (`LWC`) are fine. Every name of a
module's interface that is a word is exported from `using GBGCloudPhysics`, a name that is a
symbol is declared `public` and called qualified, and helpers are internal.

**Notation.** Unicode mirrors the notation of the papers: Greek letters (`σ`, `τ`, `ϰ`, `ρ`,
`ν`) and superscripts for powers (`r²`), but *no subscripts* (`τ_u`, not `τᵤ`). `var"…"` identifiers
carry heavy math notation (`var"⟨C_w' | s_w'⟩"`) but are reserved for *internal* code — never the public
API. Enter Unicode by LaTeX-like tab completion.

**Code.** Short, pure, purpose-focused functions; no global variables; avoid side effects and mutation
in high-level logic (local mutation in a hot inner loop is fine). 2-space indentation (deliberately
*not* Julia's standard 4). Long mathematical formulas and descriptive names are not wrapped.

**Documentation policy.** Every exported entity carries a docstring saying *what it does and how to call
it* (not how it is implemented), with the physical formula in LaTeX and a DOI for a relation it
implements — *these docstrings are the published API reference*. Across docstrings and doc pages:

- **Math is rendered LaTeX**, written between double backticks inline (``` ``…`` ```) and in
  a ````` ```math ````` fence for display, never between dollar signs and never as Unicode-glyph
  approximations; *code identifiers are always in backticks*, never bare. Bind each code object to its
  math symbol on first mention.
- The document *reads self-contained*: introduce every symbol in plain language at first use (this
  file is the reference for that bar).
- **One concept, one home; everywhere else links** — explain an idea once, in the section that owns it;
  elsewhere a one-line hook plus a cross-reference.

**Citations.** Context-standard author–year; name up to three authors, *First et al.* for four or more;
the full reference is in §14 and, for a work a docstring cites, under that docstring's
`# References` as well, identical to §14's entry in title and DOI. *Never cite an inaccessible source* — our gitignored notes and
any unpublished result stay private and out of every committed surface.

**Docstrings are the published API reference, and they follow one template** (GBGHomogeneousTurbulence's,
adopted in decision 30; the build checks what it can):

- the first line is the signature, indented; the first paragraph says *what* and *how to call*,
  never how it is implemented; a mutator without a return arrow ends with "Returns x.";
- a function of three or more arguments, or of any keyword, lists every argument as a bullet under
  an `# Arguments` heading; one of two or fewer binds them in running prose ("The arguments are
  `a`, the first, and `b`, the second."); a method that takes another's arguments may say "As
  for" that function instead;
- the documentation rules are the rulebook's, in `.gbg/policy/`, at the version of
  [GBGCodingTools](https://grigorysarnitsky.github.io/GBGCodingTools.jl/) `docs/Project.toml` pins;
- **the reader is a cloud physicist, not a contributor** — someone who knows thermodynamics,
  turbulence and ODE/SDE integration, has never opened this document, and wants to call the
  function. So a docstring speaks physics and numerical analysis and nothing else. The words this
  package coined for its own structure ("rung", "knob", "edge", "the run layer", "slot") and the
  metaphors borrowed from software and startups ("front door", "sugar", "ledger", "witness",
  "register") say nothing a user can act on; neither does any statement about which module owns
  what, what sits below what, or why a function lives where it does. All of it is correct *here*
  and in `#` comments, and belongs in neither a docstring nor a documentation page. Say the physics
  or the mechanics, not the design. The docs build refuses a docstring carrying the coined words;
- a paragraph stays under 120 words; a citation is a linked *title* with journal, volume and pages,
  not a DOI as link text; the examples section is `# Examples`;
- every exported name is documented (`checkdocs = :exports` fails the build otherwise) and the API
  pages are hand-written `@docs` lists, never `@autodocs` — a page says what it presents;
- a module docstring is its name as the signature, an identity paragraph, and a linked contents list.

The notation has its page, as HT's has. HT's validation page against an external code has no
counterpart here yet, deferred, not omitted by oversight: there is no second implementation of the
Langevin models to validate against.

## 4. The modules, and GBGHomogeneousTurbulence's code

The package is one module, `GBGCloudPhysics`, including its submodules in one dependency order;
each depends only on those before it, through explicit `using ..Module: name` lists:

`Thermodynamics → Processes → SimulationDomain → Observables → State → Cache → Forcing → Generator → Propagator → SimulationRun`

This is HT's order, HT's `Particles` module left out (its reason, that particles are instruments
and not a second physics, fails for droplets and ice, so its contents went to the modules of their
roles) and the cloud's two physics modules put first. The extension `GBGCloudPhysicsHDF5Ext`
(`ext/`), loaded with `HDF5`, holds the methods of the checkpoint (§9).

**HT's code is merged, not depended on.** What the cloud uses of HT is copied into the module of
its role, in that module's own file, beside the cloud's code, and adapted where it meets the
cloud's types; there is no folder of HT's files and no synchronization tool (decision 46). HT's later changes are followed by hand (decisions 77, 83, 84). Every departure from HT's
behaviour or API is stated with its reason where made. Taken: the domain, the dealiasing, the
field allocators, the field observables and seeders, the forcings, HT's five field verbs (merged
into the DNS generator), the integrating-factor low-storage Runge–Kutta schemes, the Adams–Bashforth
particle scheme `AB(k)`, the trails (each particle's last samples), the traversal order (the order, by grid cell, in which particles are visited), `advect!`, the cache's machinery, the
cadence predicates, HT's stationary-state prediction and the HDF5 pairs of the domain, the forcings
and the trails. Not taken: HT's `ResolvedFields` (the cloud's `DNSState` stands in its place), HT's
field `step!` (the cloud's DNS step advances the radii too), the field method of `IFHeun`,
`IFSSPRK3`, HT's particle schemes `Heun` and `ABM(k)`, HT's `Tracers` type, and HT's
`write_simulation` / `read_simulation`. HT's `FlowConditions` and `ResolvedGenerator` are merged
into `DNSGenerator` (decision 62), HT's `IntegratorBuffers` into `DNSBuffers`, HT's
`ObservablesCache` into `DNSCache` (decision 66).

The physics modules and the frame:

- **`Thermodynamics`** — the physical constants and the relations of moist air as functions of
  ``(p, T)``: the saturation vapor pressures, the latent heats, ``\nu``, ``\varkappa``, the coefficients
  ``A_1``, ``A_{2,\varphi}``, ``A_{3,\varphi}``, ``A_4``, and the conversions between ``s_\mathrm{w}``, ``s_\mathrm{i}``
  and the vapor mixing ratio. All are declared `public` and not exported: called qualified
  (`GBGCloudPhysics.Thermodynamics.A_3_w(p, T)`) or imported by name. `thermodynamic_parameters(;
  p_0, T_0, s_w_0)`, exported, evaluates them all at a reference state for the user; the package
  itself never calls it (`Conditions` evaluates the relations itself), and a test keeps the two
  equal.
- **`Processes`** — the growth laws: `growth_rate(law, A_3, s, r)`, pure and broadcastable, written
  for one particle and run on a whole population; `DiffusionalGrowth(; equilibrium_supersaturation,
  accommodation_factor)` composes the optional terms, `KöhlerKelvin` (the ``\kappa``-Köhler model of
  Petters & Kreidenweis, 2007) for ``s_\mathrm{K}(r)`` and `AccommodationCorrection(r_A_3)` for
  ``a_3(r) = r/(r + r_{A_3})``, each absent as `nothing`, which the compiler removes. Bare
  `DiffusionalGrowth()` is ``2 A_3 s``. The law is the same in every model; the multipliers are the
  conditions', not the law's. What a law does near its lower end is its own: the accommodation
  factor takes the rate to zero with ``r``, and under `KöhlerKelvin` with a soluble core the rate at
  the dry radius is positive.
- **`SimulationDomain`** — the frame of the DNS: `FixedDomain(; grid_points_per_axis,
  side_length, dealiasing, element_type, array_family)`, HT's, every keyword naming the box
  required, a cube of side ``L`` with ``N^3`` points (decision 55: HT's cube, the cuboid's reason,
  decorrelating Lagrangian signals along an elongated side as in Chouippe & Uhlmann (2015), needing
  particles that cross the long side, by settling or a mean flow, which the package has neither
  of); the dealiasing strategies (`TwoThirds`, `HouLi`, `PhaseShift`) and the field allocators. ``L``
  is physics, the DNS's averaging volume and with the forcing band its integral scale; the grid is
  the fields' accuracy setting. The element type and the array family enter here and flow
  everywhere from here. Only the DNS has a frame.
- **`Observables`** — pure functions of bare values, the conditions and, on the DNS, the frame;
  never of a generator or a run. The closed form of the budget,
  `mean_water_supersaturation(s_w_inv, q_w, q_i, h, conditions)`
  ``= s_{\mathrm{w,inv}} + A_1 g h - \lambda_{2,\mathrm{w}} A_{2,\mathrm{w}} q_\mathrm{w} - \lambda_{2,\mathrm{i}} A_{2,\mathrm{i}} q_\mathrm{i}``,
  and its inverse `supersaturation_invariant(s_w, q_w, q_i, h, conditions)`;
  `mean_ice_supersaturation(s_w, A_4)`; the water the phases hold, the mixing ratios
  `liquid_water_mixing_ratio(n_w, r_w, conditions)` and `ice_water_mixing_ratio(n_i, r_i,
  conditions)` (`r` one radius or the radii of a sample), the content per volume `water_content(q,
  ρ_0)` ``= \rho_0 q`` and `ice_fraction(q_w, q_i)` ``= q_\mathrm{i}/(q_\mathrm{w} + q_\mathrm{i})``, `NaN`
  with nothing condensed. The mean cubed radius they reduce with is internal (decision 67). The
  package has no variance estimator of its own (the tracers' ``\langle s'^2\rangle`` is
  `Statistics.var`). On the DNS, HT's reductions of the fields: kinetic energy, dissipation, scalar
  variance and dissipation, the spectrum, the scales, the maximum speed, the vorticity. With the
  mean outside the field, HT's `scalar_variance` is the fluctuation's variance. `Observables` comes
  before `State` because the field seeders rescale by these reductions.
- **`Forcing`** — HT's forcings of the velocity and of the supersaturation fluctuation, each for
  either field: `NoForcing`, `ConstantPower`, `VarianceController`, `VarianceRescaling`,
  `StochasticOU`, `Linear`, and their keyword forms, `DeferredForcing`s named before a domain exists
  and built by `Simulation` on the model's domain at the conditions' ``\nu``. A forcing that leaves its
  strength out takes it from the level the model states (§7). Nothing else is here: the updraft is
  the air's, and the Langevin mixing model is the Langevin generator's own equation. On a
  particle-laden field a variance controller counts the diffusive dissipation ``\chi`` but not the
  particles' sink ``S``, so it holds ``\sigma_*^2 - S t_\ell/G`` rather than its target ``\sigma_*^2``
  (``t_\ell`` the turnover time, ``G`` the gain); the gain and the turnover time are numerical settings
  only while ``t_\ell/G \ll \tau_\mathrm{phase}/2``, ``\tau_\mathrm{phase}`` the phase relaxation time.

The roles — `State`, `Cache`, `Generator`, `Propagator`, `SimulationRun` — have a section each.

## 5. State: what there is

A state holds what there is: the variables a model evolves and the concentrations of its phases, as
bare mutable structs with every operation external, the single source of truth, with no buffers and
no numerical setting. The radii are held as ``r``, the quantity every observable and every law
speaks; the working variable ``r^2`` is the schemes' business (decision 22).

- `ParcelState(s_w, r_w, r_i, h, n_w, n_i, u_vert)`: the mean supersaturation, the two radii, the
  height, the two concentrations (`const`) and the updraft.
- `LangevinState(droplets, ice, tracers, mean_s_w, h, u_vert)`, typed `LangevinState{Tr, W, I}` with
  the tracers' type first, so that `LangevinState{Nothing}` is the SLM's state and
  `LangevinState{<:PhaseSample}` the nSLM's. Each set is a `PhaseSample(r, fluct_s_w, n)`, one type
  for every phase, SoA (one array per attribute): the radii, each particle's ``s'``, and the phase's
  concentration; the tracers are a `PhaseSample` with `r = n = nothing`, and an absent phase is
  `nothing`.
- `DNSState(velocity_spectral, fluct_s_w_spectral, velocity_forcing_state,
  supersaturation_forcing_state, droplets, ice, tracers, mean_s_w, h, u_vert)`, flat: the velocity
  and the supersaturation fluctuation in spectral representation (the fluctuation's zero mode
  exactly zero), the evolving states of the two forcings (or `nothing`), three
  `PhaseParticles(positions, r, n, unwrapped_positions)` — the droplets, the ice, the tracers with
  `r = n = nothing`, each `nothing` when absent — and the mean, the height and the updraft. The
  positions are a GBGPeriodicFields `PointSet`; the unwrapped positions are kept only when the
  model asks for them. Without the supersaturation (the warm-up of the velocity) the field, the
  mean, the height and the updraft are `nothing` together, and a phase without the supersaturation
  is refused, the particles growing in it.

Which parts are present is in the types, so a verb dispatches on it: a phase absent has `nothing`
wherever it would have storage (its part of the state, its arrays in the cache and the buffers, its
trails, its traversal, its multiplicity), and the verbs skip it.

**The state holds the mean, which is never stepped.** Given the generator, ``s_\mathrm{w}`` is a
function of ``(r, h)``: every scheme writes it from the closed form at each stage, predictor and new
state, `mean_water_supersaturation(generator, x)`, and never integrates it. A state therefore holds
a value its generator could derive, which HT's state never does; the reason is that the state is
the physics and the invariant the solver's. The two cannot disagree: the state's mean is the closed
form at the state, bitwise. On the DNS the field holds the fluctuation, its zero mode zero, and the
mean is the state's: the budget is exact by construction, and the field is the zero-mean quantity
HT's variance machinery is built for. The invariant is fixed once per run, not re-derived each step,
because re-deriving it accumulates round-off under an updraft. The equations being autonomous, a
state is complete without a time: the clock is the run's.

**The descriptions** live here too, beside the states they seed, because the states' constructors
take them:

- `CondensedPhase(; n, r, fluct_s_w = nothing, positions = nothing, number_of_particles = nothing)`:
  a population of droplets or ice. `n > 0`; `r` one radius for every particle or the radii
  themselves (each ``\ge 0``); `positions` a `PointSet`, `nothing` for uniform in the box (DNS);
  `fluct_s_w`, the ``s'`` each particle starts in, always an array, paired with the radii particle by
  particle (Langevin models): it is how a start is given in which the particles do not sit at random
  in the air, two parcels being mixed, or a fluctuation tied to the radius; `number_of_particles`,
  the count the run represents the phase by, refused unless it equals the number of radii,
  fluctuations or positions given. Not stated, the count is ``\mathrm{round}(nV)`` on the DNS and a
  refusal on the Langevin models; the parcel does not use it.
- `GasPhase(; s_w, u_vert = 0, h = 0, var_s_w = nothing, fluct_s_w = nothing, number_of_tracers =
  nothing)`: the air, with its mean supersaturation, its updraft and its starting height; on the
  nSLM the spread its sample is drawn at, `var_s_w`, or the sample itself, `fluct_s_w`, a vector
  (how a start that is not Gaussian is given), at most one of the two, and the sample's size
  `number_of_tracers`; on the DNS `fluct_s_w` is a `ScalarFieldPhysical` on the model's grid, a given
  profile the run transforms and truncates to the retained band. A given fluctuation whose mean is
  not zero to round-off is refused (its mean is the description's `s_w`).
- `Tracers(; positions)` or `Tracers(; number_of_particles)`: the DNS's tracers, exactly one of the two.

The seeding is the constructors', HT's pattern: `PhaseSample(phase; var_s_w, fluct_s_w, rng,
element_type)` copies the phase's radius `number_of_particles` times or takes its radii, and takes
the phase's own fluctuations, or draws them Gaussian at `var_s_w`, or picks them from the air's
sample (each particle one entry, independently and with equal probability); `PhaseSample(air;
rng, element_type)` is the nSLM's air sample, drawn at `var_s_w` and centred or taken as given, so
that ``\langle s'\rangle = 0`` holds from the start. `PhaseParticles(domain, phase; unwrapped, rng)`
places the particles at the given positions or uniformly in the box. The fields are seeded by HT's
`random_solenoidal_velocity_spectral!` and `random_scalar_spectral!` at HT's peak shell 2, at the
level the model's forcing holds; an unforced field starts at rest. Each set draws from the run's
stream on its own (droplets, then ice, then the air), so adding tracers moves no droplet.

## 6. Cache: what the next step reads

The cache holds the observables deposited at the close of an iteration, dated by an epoch (a count of
iterations), and never computes: a read serves the deposited value or throws, whether stale, taken as working
storage or never deposited, and nothing is recomputed on a read (decisions 16, 24). It sits below
the generator: the constructors allocate every cached value at "never deposited", and the closing
verb `deposit!` lives with the schemes, in `Propagator`, for every model, as HT's (decision 76). A generic with
only a cached value (`growth_rates`, `growth_jacobian`) is declared here and extended by its producer, as in HT: one
declaration, in the lowest module. Completeness is checked after each iteration by `check_deposits`.

**A cache holds what the next step reads and nothing the state holds** (decisions 65, 68). Means,
mixing ratios, the tracers' variance and closure estimates are intermediates of an evaluation or the
state's, and a callback reads them off the state.

- `ParcelCache(state)`: `growth_rates(cache)` (the first stage of the next step, and the
  interpolation derivatives) and the derivatives of those rates, `growth_jacobian(cache)` ``= (\partial f/\partial r^2`` over the two
  phases, and the height column ``\partial f/\partial h = \partial f/\partial s \cdot A_1 g)``, which the
  scheme multiplies by ``u_\mathrm{vert}``.
- `LangevinCache(state)`: `growth_rates(cache)`, ``\mathrm{d}r^2/\mathrm{d}t`` per particle, and on the
  nSLM the conditional rates at every particle's own ``s'``, unweighted, one array per set:
  `conditional_condensation_rate_at_droplets(cache)` (and `_at_ice`, `_at_tracers`)
  ``= \langle C_\mathrm{w}' \mid s'\rangle`` and `conditional_deposition_rate_at_droplets(cache)` (likewise)
  ``= \langle C_\mathrm{i}' \mid s'\rangle``, named for where the rate is evaluated, not whose rate it is.
  An absent phase's rate is stored as zeros on the sets present; the accessors throw on the SLM
  and for an absent set. The step forms the sink from them (§8).
- `DNSCache(domain; fluct_s_w, droplets, ice, tracers, particle_integration_scheme)`: HT's fields
  in physical representation (`velocity_physical`, `vorticity_physical`,
  `water_supersaturation_fluctuation_physical`, the maximum speed), under a fields epoch; one
  trail of the velocity at each set of particles (`velocity_at_droplets_trail`, `…_at_ice_trail`,
  `…_at_tracers_trail`) and one of ``s_\mathrm{w}`` at the growing particles
  (`water_supersaturation_at_droplets_trail`, `…_at_ice_trail`; the tracers have none, nothing
  growing on them), under one particles epoch. A trail (HT's `ParticleTrail`) holds the last few
  time-labelled samples, `trail[0]` the newest, `trail[:middle]` the middle one; a multistep scheme
  integrates over them and the coupling extrapolates from them. A trail of ``s_\mathrm{w}`` holds the
  full supersaturation, mean included, never a growth rate, which jumps to zero where a particle
  vanishes (decision 57). The supersaturation fluctuation at a particle is not stored: at the
  droplets and the ice it is the trail's newest sample less the state's mean, at the tracers the
  field interpolated there with `interpolate_at_particles!` (decision 68).

Some cached arrays double as the scheme's working storage: a step takes the values it consumes
before overwriting them, and the deposit refills them. There is no announcement verb: a run is
changed by building a new one that adopts its state (§9), as in HT since its 0.2.0, which removed
its own.

## 7. Generator: the equations

The generator is a model's right-hand side on its state space, reified: a scheme consumes the
physics only through its verbs, handing in a state or a stage and getting back everything it may
advance with, so that it can never pair a stage with means from another or assemble a right-hand
side from mismatched pieces (decision 25). Its constructor's fields are constant; nothing is carried
in a generator from one iteration to the next.

**`Conditions`** — `Conditions(p_0, T_0, s_w_0, droplet_growth, ice_growth, λ_3_w, λ_3_i, λ_2_w,
λ_2_i)`, every argument required, and the keyword form with the defaults
`droplet_growth = ice_growth = DiffusionalGrowth()` and every multiplier one. It stores its inputs
and the coefficients it evaluates from `Thermodynamics` at the reference state (``A_1``, ``A_{2,\varphi}``,
``A_{3,\varphi}``, ``A_4``, ``\rho_0``, ``\nu``, ``\varkappa``, ``\rho_\mathrm{w}``, ``\rho_\mathrm{i}``, ``g``), every
number `Float64`, as HT's `FlowConditions` holds its numbers: the element type is a choice of
backend, carried by the state and on the DNS by the domain, and a verb converts a coefficient to the
state's type where it meets the state. The laws are typed by their own parameters, so a law is
dispatched at compile time. Immutable, validated in its inner constructor. It holds no
concentration (the state's) and no updraft (the air's).

**The model values** hold the level of description and how it is computed, so that `Simulation`
takes only what there is:
- `ParcelModel(; integration_scheme = RosenbrockW34(), reltol = 1e-6, abstol = 1e-12, element_type
  = Float64)`, `abstol` in metres. "Model" stays in its name because "Parcel" alone names the air.
- `StationaryLangevin(; var_s_w, τ_s_w, dt, integration_scheme = IFHeun(), element_type)` and
  `NonstationaryLangevin(; τ_s_w, τ_ε_s_w, closure, dt, integration_scheme = IFHeun(),
  element_type)`; the parameters and the closure have no canonical value and are required,
  ``\tau_{\varepsilon_{s_\mathrm{w}}} = \infty`` included as a stated value. On the nSLM the variance is no
  parameter but the initial spread, the air's. `dt` is required: no default step has been studied
  yet (§12).
- `DNS(domain; velocity_forcing, supersaturation_forcing, k, ε, var_s_w, field_integration_scheme =
  IFLowStorageRK3(), cfl, max_dt = Inf, particle_integration_scheme = AB(3), shortened_first_steps
  = true, interpolation_scheme = LalescuSpline(6), traversal_mode = :automatic, unwrapped = false)`, and
  `DNS(; grid_points_per_axis, side_length, dealiasing, element_type, array_family, …)` building the
  domain. The model value holds the domain, so `Simulation` has one shape for every model and a
  continued run cannot lose its domain. The two forcings are required and are terms of the DNS's own
  equations. The levels they hold are the model's: `k` or `ε`, the stationary state the velocity
  forcing holds (at most one; neither when the forcing states its own target; the other predicted
  by HT's `predicted_stationary_state` at the conditions' ``\nu``), and `var_s_w`, the variance a
  whole-field supersaturation forcing holds, or only the seed level of one that states its own
  strength. A forced field with no source for its level is refused, and so is a level beside
  `NoForcing()`. The levels are the model's, not the run's, because the forcing acts at every step
  of every run, a continued one included. `cfl` defaults to `recommended_cfl` of the field scheme.

**The closures**, the nSLM's evaluation of the conditional sink, the model's `closure`:
`ConditionalRatesLinear()` assumes ``\langle C' \mid s'\rangle`` linear in ``s'`` (the result of the
mapping closure for a Gaussian distribution), exact for the bare law when the mean radius given
``s'`` does not depend on ``s'``; `ConditionalRatesKDE(; bins = 256, query_points = 64)` estimates the
conditional mean without that assumption from GBGStreamingStatistics summaries (a histogram per
fluctuation population over a common box, a joint histogram of fluctuation and condensation rate per
condensed phase), read out on a query grid and tabulated for an O(1) interpolation per particle.
Both build the rate of a particle, ``2\pi(\rho_\varphi/\rho_0) n_\varphi r\, \mathrm{d}r^2/\mathrm{d}t``, from
the law it grows by, composed and multiplied (decision 51). The kernel estimate sets the rate to
zero where the tracers' density is below ``10^{-2}``, a cut in the tails that does not vanish as the
sample grows (§12). An estimate, `estimate_closure(generator, x, s_w, s_i)`, is a value built per
evaluation and evaluated by `conditional_condensation_rate(estimate, s)` and
`conditional_deposition_rate(estimate, s)`; it carries no coefficient.

**The generators.** Each holds the conditions, its model value and the invariant `s_w_inv` as
constant fields; `Simulation` computes the invariant once from the state it seeded or adopted, and
`read_simulation` restores the stored one. A generator is then a function of its constructor
arguments alone, as HT's is of its conditions and domain. Every generator answers
`mean_water_supersaturation(generator, x)`, the closed form at a state or stage `x` (its own mean
not read).
- `ParcelGenerator(conditions, model, s_w_inv)`, pure verbs: `growth_rates(generator, state)`,
  ``(\mathrm{d}r_\mathrm{w}^2/\mathrm{d}t, \mathrm{d}r_\mathrm{i}^2/\mathrm{d}t)`` at the state's ``s_\mathrm{w}``;
  `stage_growth_rates(generator, stage, start)`, the same at a trial stage of the step, a phase with
  ``r > 0`` at the step's start taking the law's rate for ``r > 0`` there, so that the trial ``r^2`` passes
  through zero smoothly and its root is the crossing; `growth_jacobian(generator, state)` with the
  height column. Without the height column the embedded error estimate degrades to second order
  under any updraft or downdraft.
- `LangevinGenerator(conditions, model, s_w_inv)` for both Langevin models, the drift and the
  diffusion of the SDE; the mixing model's parameters are read off the model.
  `rhs!(d, generator, x)` writes the nonlinear part of the drift at a state into `d`: the growth of
  every droplet at ``\langle s_\mathrm{w}\rangle + s'`` and every ice particle at
  ``\langle s_\mathrm{i}\rangle + A_4 s'``, and on the nSLM the conditional sink
  ``-\lambda_{2,\mathrm{w}} A_{2,\mathrm{w}} \langle C_\mathrm{w}' \mid s'\rangle - \lambda_{2,\mathrm{i}} A_{2,\mathrm{i}} \langle C_\mathrm{i}' \mid s'\rangle``,
  the closure estimated there, the tracers' sink entering with its sample mean removed, so that the
  sink moves no mean; it returns `nothing`. `fluctuation_sink!(d, generator, condensation_rates,
  deposition_rates)` forms the same sink from the rates the cache stored at the step's start, which
  the scheme reads through the accessors and passes, so that what a step reads is visible in the
  step (a no-op on the SLM). `fluctuation_transition(generator, x, t, dt)` returns `(; decay, noise)`,
  the exact transition of the linear part (§8), and `noise_correction(generator, x, G, t, dt)` the
  corrector's factor (§8); these two take the time because the mixing parameters may one day depend
  on it, every other verb being autonomous. `growth_and_conditional_rates!(growth, rates,
  generator, x)` writes what the deposit stores at a new state: the growth rate of every particle,
  and on the nSLM the two conditional rates at every particle from one closure estimate. The parts,
  `growth_rhs!`, `estimate_closure`, `relaxation_rate`, `noise_amplitude`, stay readable on their own.
- `DNSGenerator(conditions, model, domain, droplets, ice, s_w_inv)`, mutable as HT's generator is:
  HT's `ResolvedGenerator` and `FlowConditions` merged (decision 62), reading ``\nu`` and ``\varkappa`` off
  the conditions (where HT holds a Schmidt number) and the forcings off the model. Its constant
  fields are the conditions, the model as built (forcings on the domain, seeds drawn), `s_w_inv`
  (`nothing` without the supersaturation), the multiplicities ``nV/N`` per phase deduced from the
  particles' concentrations and counts (`nothing` for an absent phase), the interpolation scheme,
  and HT's working storage and the steady rates of a linear forcing; its non-constant fields are
  HT's references to the forcings' states, refreshed by `prepare!`. The interpolation scheme is the
  generator's because it is the discretization of the kernel through which a particle sees ``s'`` and
  returns its water: it is in the equations of motion. HT's five verbs are its methods: `prepare!`,
  `rhs!`, `velocity_integrating_factor`,
  `supersaturation_integrating_factor`, `finalize!` (one renamed because this generator knows its
  scalar is ``s'``; HT's generic code keeps "scalar"). The coupling adds three verbs, the arrays they
  write first, the per-phase arrays as keywords `droplet_…`, `ice_…` so that a droplet array
  cannot silently stand where an ice array belongs, both phases in one call because they meet in one
  field:
  - `particle_growth_rates!(droplet_growth_rate, ice_growth_rate, generator; droplet_s_w, ice_s_w,
    droplet_r², ice_r²)`: the law's rate at the supersaturation given per particle and the stage
    ``r^2``; no field, no positions, nothing interpolated;
  - `scatter_supersaturation_depletion!(depletion, generator, domain; …)`: the water a step takes,
    ``\lambda_2 A_2 \tfrac{4\pi}{3} (\rho/\rho_0) m \Delta(r^3)/V_\mathrm{cell}`` per particle, ``m`` the
    multiplicity, ``\rho`` the phase's density, ``V_\mathrm{cell}`` a grid cell's volume, scattered by
    `anterpolate!`, transformed, its zero mode dropped (the mean is the state's), dealiased;
  - `remove_supersaturation_depletion!(fluct_s_w_spectral, generator, domain, depletion, fraction,
    δt)`: takes a stage's part of it from the fluctuation, weighted by ``\varphi_1`` (§8, step 3).

**The condition at ``r = 0``** has two parts, kept apart. The propagator knows one thing, valid under
any law: ``r^2 \ge 0``; a step that would carry a particle's ``r^2`` below zero ends for it at zero, and
where it reaches zero is the propagator's to find. The law states the rest: its rate for ``r > 0``,
and what a particle at ``r = 0`` does (ours stays there; a law with reactivation would be another law,
and no scheme would change). No state holds a negative ``r^2``, and nothing holds a flag of whether a
particle is present: that is ``r > 0`` in the state.

## 8. Propagator: the schemes

A scheme is a stateless tag; its stage arrays are built exactly by `allocate_buffers(scheme,
state)`, with no fallback. Its `step!` does stage arithmetic only, consuming the generator through its
verbs and the cache through its reads, its takes and its epoch advance; it never reads the conditions and
dispatches on no closure (a test pins that it cannot reach the closure estimate or the parts of the
right-hand side, only the whole-right-hand-side verbs). The interface
is one for every model, HT's: `step!(scheme, state, generator, buffers, cache, dt)`, and beyond it
only what a model's equations force: the time and the run's `rng` on the Langevin models, and the
traversals of the particles on the DNS, whose domain is the model's and read off the generator. The step policies live here too: `StepController(reltol, abstol)`, the parcel's
proportional–integral controller with its memory; `FixedStep(dt)`, the Langevin models';
`CFLStep(cfl, max_dt)`, the DNS's. The closing `deposit!` is here for every model, as HT's: on the
parcel it stores `growth_rates(generator, state)` and `growth_jacobian(generator, state)`, on the
Langevin models what `growth_and_conditional_rates!` writes, on the DNS the fields recovered in
physical representation and sampled at the particles; it evaluates nothing itself (decision 76). The models' keyword constructors are defined here because their
defaults are this module's schemes.

**Every scheme advances the growth in ``r^2``.** In ``r^2`` the bare law is linear in time at constant
``s``, so it carries no stiffness: ``r^2 = r_0^2 + 2 A_3 s t`` is reproduced to machine precision by
every scheme at any step (decision 22). A particle that would pass zero within a step lands on zero;
there is no cutoff radius (decision 23).

**The parcel: `RosenbrockW34`.** The linearly implicit ROS34PW1a of Rang & Angermann (2005), four
stages each solving a ``2\times2`` system with the generator's Jacobian, kept for the genuine stiffness
the Kelvin term brings near activation. `step!(scheme, state, generator, buffers, cache, dt) -> (error,
squared_radii)` keeps the start in `ParcelBuffers(start, stage, landed)`, advances the mutable state
in place (the stages at ``h_n + c_i u_\mathrm{vert}\Delta t``, at the tableau's stage times as fractions of the step, the end at ``h_n + u_\mathrm{vert}\Delta t``, exact
for ``\mathrm{d}h/\mathrm{d}t = u_\mathrm{vert}``, the mean completed by the closed form), and returns the
embedded error, carried back to the radius as ``e_r = e_{r^2}/(2r)``, and the trial ``r^2`` of each
phase, negative where a phase would pass zero. A rejection is undone by `copyto!(state,
buffers.start)`. The norm `error_norm` is ``\mathrm{abstol} + |r| \mathrm{reltol}`` per phase, unit-covariant, and
`StepController` the controller of Hairer, Nørsett & Wanner (1993) with the initial step `initial_step`. A
parcel step allocates nothing, which a test pins, and `benchmark/parcel.jl` measures every change to it:
the parcel is run by the million.

Complete evaporation is an *event*. `crosses(start, squared_radii)` tells a crossing, and
`land_on_crossing(scheme, state, generator, buffers, cache, dt, squared_radii)` finds the step length
at which the trial ``r^2`` is zero by an Illinois iteration whose first chord is the closed form
``\Delta t^* = -r_n^2/(\mathrm{d}r^2/\mathrm{d}t)_n``, exact for the bare law at frozen supersaturation
(decision 26). The trial stages take the law continued through zero (`stage_growth_rates`), so the
step has no kink: a kink made the controller creep to zero geometrically. The iteration stops when
its bracket is below ``10^{-12} \Delta t`` or its ends are adjacent numbers of the state's type, and
throws if neither happens in 64 trials (decision 47). The parcel alone asks the law past zero, inside
this search and nowhere else: the trial ``r^2`` carried through zero is the event function, no radius,
held by no state.

**The Langevin models: `IFHeun` (default) and `IFEuler`.** The SDE splits as
``\mathrm{d}r^2 = F\,\mathrm{d}t`` (growth, no noise) and
``\mathrm{d}s' = \lambda s'\,\mathrm{d}t + G\,\mathrm{d}t + b\,\mathrm{d}W``, with ``\lambda = -1/\tau_{s_\mathrm{w}}``
(SLM) or ``-(1/\tau_{s_\mathrm{w}} + 1/\tau_{\varepsilon_{s_\mathrm{w}}})`` (nSLM), ``G`` the conditional sink
(nSLM only) and ``b`` the noise amplitude. The linear part is advanced exactly: `fluctuation_transition`
gives ``\mathrm{decay} = e^{\lambda \Delta t}`` and the scale of the Gaussian increment,
``\sigma_{s_\mathrm{w}}\sqrt{1 - \mathrm{decay}^2}`` on the SLM and
``\sqrt{V_n (e^{-2\Delta t/\tau_{\varepsilon_{s_\mathrm{w}}}} - \mathrm{decay}^2)}`` on the nSLM, ``V_n`` the
tracers' variance at the step's start, which carries the sink-free variance exactly across any step
(decision 29). Euler: ``s'_{n+1} = \mathrm{decay} (s'_n + \Delta t G_n) + \mathrm{noise} \xi``, ``r^2`` by
Euler. Heun: that is the predictor; the corrector is

```math
s'_{n+1} = \mathrm{decay} s'_n + \frac{\Delta t}{2}\bigl(\mathrm{decay} G_n + G_\star\bigr) + c \mathrm{noise} \xi,
```

with ``r^2`` by the trapezoid, ``G_n`` formed by `fluctuation_sink!` from the cached rates, ``G_\star`` by
`rhs!` at the predictor, and ``c`` = `noise_correction`, which keeps the nSLM's variance second order
while the sink drains it within the step (decision 50; ``c = 1`` on the SLM). The Wiener increments
``\xi`` are drawn from the run's `rng` once per particle per step and shared by the predictor and the
corrector; on the tracers the increments' and the sink's sample means are removed, so that
``\langle s'\rangle`` stays exactly zero (decision 48). A particle whose predictor ``r^2`` would pass zero
lands on zero there and ends the step at zero (decision 49). Every stage writes ``h`` and the mean from
the closed form. The buffers are `LangevinBuffers(predictor, noise, rhs, sink)`, the predictor
`nothing` on `IFEuler`. The nSLM's strong order is ½ at a finite tracer sample (the noise is
multiplicative through the sample variance), one on the SLM.

**The DNS.** The fields advance by HT's integrating-factor low-storage Runge–Kutta schemes,
`IFLowStorageRK3` (default) and `IFLowStorageRK4`, in their 2N recursion form: the linear diffusion
exactly through ``\exp(-\nu \kappa^2 \Delta t)`` (and ``\varkappa`` for ``s'``), the rest explicitly and
dealiased. The particles move by `AB(k)` alone, HT's Adams–Bashforth scheme, which owns no storage
(decision 56): a corrected step would depart from the extrapolation the field's stages used. The
DNS `step!(scheme, state, generator, buffers, cache, dt; droplet_traversal, ice_traversal)`
is the cloud's own, because HT's cannot host the radii on its stages. For a step
``t_n \to t_n + \Delta t`` (decision 57):

1. From each droplet's and ice particle's trail, the velocity and ``s_\mathrm{w}`` at the particle are
   extrapolated by the polynomials of degree ``J - 1`` through the ``J = \min(k, \text{samples})`` newest
   samples. Nothing is interpolated inside the step.
2. The squared radii go first, over the whole step, by the field scheme's own recursion and
   coefficients, under the extrapolated supersaturation, for every particle and every law, on whole
   arrays. Where a stage value would pass zero, the particle lands on zero there and its
   accumulator entry (the low-storage scheme's running sum of stage rates) is cleared with it, so that the memory of earlier rates cannot lift
   it again. For the bare law the step is a quadrature of the extrapolated ``s_\mathrm{w}``.
3. The water the step takes, each particle's change of
   ``\lambda_2 A_2 \tfrac{4\pi}{3}(\rho/\rho_0) m r^3``, is scattered once, at its position
   extrapolated to ``t_n + \Delta t/2``, transformed, its mean dropped, dealiased: the step's
   *supersaturation depletion* ``\Delta\hat D`` (`scatter_supersaturation_depletion!`).

   The velocity
   and ``\hat s'`` then advance through the stages as HT's do, and over each stage's interval, a part
   ``d_i`` of the step, ``\hat s'`` loses the part ``d_i`` of the depletion, diffused and linearly forced
   meanwhile as the fluctuation is (`remove_supersaturation_depletion!`). At a rate constant over
   the step this is exact:

   ```math
   \hat s' \leftarrow \hat s' - d_i \varphi_1(z_i) \Delta\hat D, \qquad \varphi_1(z) = \frac{e^z - 1}{z}, \qquad z_i = (A - \varkappa\kappa^2) d_i \Delta t,
   ```

   ``A`` the linear forcing rate. Carried through the later stages the parts add up to
   ``\varphi_1(z) \Delta\hat D`` with ``z`` over the whole step.
4. At the end ``r = \sqrt{r^2}``, ``h = h_n + u_\mathrm{vert}\Delta t`` and the mean is
   the closed form. No stage reads the mean or ``h``: the drive ``A_1 g u_\mathrm{vert}`` acts on the mean
   through ``h`` and never enters the field.
5. After the field step, `advect!(scheme, state, domain, cache, dt)` moves every set by `AB(k)` on its trail, the end of the same
   extrapolation; the traversals are rebuilt from the new positions; and the particle `deposit!`
   samples the advanced fields at the new positions, pushing the velocity and ``s_\mathrm{w}`` onto the
   trails. Per step that is one interpolation of each per set, where carrying everything on the
   stages would cost one per stage.

The basis is Simon, François & Massot (2025): coupling variables extrapolated over the step by a
polynomial of degree ``k - 1``, between subsystems of order at least ``k``, give order ``k``; with RK3 for
the fields and `AB(k)` for the particles, order ``\min(k, 3)``. With the interpolant's smoothness ``m`` (a
``C^m`` spline; Nordam & Duran, 2020) the particles' motion has the order
``q = \min(k, p, m + 2)``, ``p`` the field scheme's order; the water, scattered once at the
middle of the path, acts at second (decision 89). The
interpolant also sets a floor under the trajectory error that no step crosses (found in HT):
under `TwoThirds` the narrowest splines that bring it down to the time error are `LalescuSpline(6)`
(``C^2``) under `IFLowStorageRK3` and `LalescuSpline(8)` (``C^3``) under `IFLowStorageRK4`, so the
pairs are `AB(3)` with `LalescuSpline(6)`, the default, and `AB(4)` with `LalescuSpline(8)`
(decision 79). Still uniform air with particles reproduces the parcel's closed form at every ``k``; both orders are
measured (§10).

The DNS buffers are `DNSBuffers(field, droplets, ice, supersaturation_depletion_spectral)`: HT's
field buffers, one `PhaseBuffers(accumulator, squared_radii, s_w, growth_rate, deposit_positions)` per
phase (`nothing` if absent), and ``\Delta\hat D``. There is no physical-space buffer, by HT's rule: the
scatter fills the cache's physical field once the first stage's right-hand side has read it. Without
droplets and ice the step advances the fields as HT's does.

**The DNS step size.** `cfl_timestep` takes HT's rule — the smallest of the advective
``C\Delta/\max|u|`` (the CFL number times the grid spacing over the largest speed), the longest mode's diffusive time and `max_dt` — and one term more: the step times
the phase relaxation rate of the mean,
``\partial[\lambda_{2,\mathrm{w}} A_{2,\mathrm{w}}\langle C_\mathrm{w}\rangle + \lambda_{2,\mathrm{i}} A_{2,\mathrm{i}}\langle C_\mathrm{i}\rangle]/\partial s_\mathrm{w}``
at fixed radii, at most ``z_k``, the length of `AB(k)`'s stability interval on the negative real axis
(``6/11`` for `AB(3)`, ``3/10`` for `AB(4)`). For the bare laws the rate is
``(4\pi/\rho_0)(\lambda_{2,\mathrm{w}} A_{2,\mathrm{w}} \lambda_{3,\mathrm{w}} A_{3,\mathrm{w}} \rho_\mathrm{w} n_\mathrm{w} \langle r_\mathrm{w}\rangle + A_4 \lambda_{2,\mathrm{i}} A_{2,\mathrm{i}} \lambda_{3,\mathrm{i}} A_{3,\mathrm{i}} \rho_\mathrm{i} n_\mathrm{i} \langle r_\mathrm{i}\rangle)``,
from the state at each step, never a single particle's. With a flow this term is
seldom the smallest; in still air it sets the step. It is necessary, not sufficient: with the
particles at random positions, the sink they exert through the resolved field has modes faster than
the mean's, and a dense cloud in still air goes unstable below it (from ``0.95`` of it under
`AB(3)`, ``0.8`` under `AB(4)`). Still air is the user's `max_dt`, and the
`DNS` docstring says so (decision 71). While the
trails fill, the first steps are shortened (`shortened_first_steps`, HT's mechanism): the first is
``\tau(\Delta t/\tau)^{q/2}``, ``\tau`` the smaller of the Kolmogorov time and the phase relaxation time,
then the step doubles. A step by hand is refused meanwhile and, under `AB(k)`, ``k \ge 2``, below
``\sqrt{\epsilon}`` of the last (decision 85).

## 9. SimulationRun: assembling and driving a run

The run layer wires the parts and holds no physics or numerics of its own. One `Simulation` method
per model:

```julia
Simulation(model; conditions, state = nothing, air = nothing,
           droplets = nothing, ice = nothing)
```

with `rng = nothing` beside them on the Langevin models and the DNS, and `tracers = nothing` on
the DNS.

The keyword `conditions` is required; `state` is `nothing` to start from the descriptions, a state to continue.
The construction order: on the DNS build the model's forcings on its domain at the conditions'
``\nu``; build the state from the descriptions, or take the given one (checked: its type, its grid and
backend, its tracers against the model, the concentration rules, the zero mode, the spectrum of a
real field, finiteness); compute ``s_{\mathrm{w,inv}}`` from the state, once; build the generator with
it; allocate the cache and the buffers; make the seeding deposit, so that the first observation finds
the initial instant's observables. The clock starts at zero, the equations being autonomous.

**What each model refuses.** The parcel refuses radii vectors (one radius in their place would keep
the water and change the sink, which goes with the mean radius), positions, a stated `var_s_w` and a
`fluct_s_w`; the Langevin models refuse positions; the SLM refuses the air's `fluct_s_w` and a stated
`var_s_w` other than the model's; the nSLM requires exactly one of the air's `var_s_w` and
`fluct_s_w`, and a sample of at least two tracers; the DNS refuses the air's `var_s_w` (the forced
level is the model's) and a phase's `fluct_s_w`. A call with neither `air` nor `state` is refused on
the parcel and the Langevin models; on the DNS `air = nothing` is a run of the velocity alone. A
misspelt keyword is refused by the language, and nothing below the constructors guesses (decision 28).
Continuing, the parcel and the Langevin models take the state alone. The DNS takes `air`, `droplets`,
`ice` and `tracers` beside the state, each replacing that part or adding it, so the typical run is
a velocity-only warm-up, `warm = Simulation(dns; conditions)` stopped by the user's callback, then
`Simulation(dns; conditions, state = warm.state, air, droplets, ice)`.

`Simulation` is immutable: `Simulation(generator, state, cache, buffers, clock, step_policy, rng,
domain, traversals)`, the last two the DNS's (`nothing` on the 0-D models), the traversals one per
set of particles, as HT's (one order serves every gather of a step, rebuilt from the positions after
`advect!`, so that the order is a function of the state and a resumed run reproduces it; decision
54). The schemes and settings are read off the model value the generator holds; the step policy adds
only what a run has, the controller's memory. It is a container, read through `sim.state`,
`sim.cache` with its accessors, `sim.generator` (the conditions, the model, the invariant),
`current_time(sim)` and `current_step(sim)`.

**The random stream.** The run holds its own `Xoshiro`: a given one, advanced by the run, or by
default a fresh one seeded from one draw of `Random.default_rng()`, so that `Random.seed!` before the
run reproduces it. Anything else is refused. The seeding and the Langevin noise draw from it; after
construction the only draws are the Langevin Wiener increments and a `StochasticOU` forcing's own
keyed stream. HT holds no stream on its run; the cloud's Langevin noise is drawn per particle per step
by the scheme, and a stored generator needs no reseeding and no key.

**An iteration.** `advance!(sim; dt = nothing)` takes the step from the policy, or the `dt` given by
hand, which overrides for this call and touches no controller memory; calls `step!`; on the parcel
forms the error norm, undoes and retries shortened until accepted, and lands on a crossing; calls the
closing `deposit!`; on the DNS calls `advect!`, rebuilds the traversals and calls the particle
`deposit!`; calls `check_deposits`; raises an error on a non-finite state; and advances the clock.

**A run.** `run!(callback, sim)` hands the run to the callback once at the start and after every
iteration (``n`` iterations, ``n + 1`` observations); the callback reads what it wants, keeps what it
wants at the cadence `every_steps(n)` or `every_time(period)` sets (HT's predicates, both firing at
the start), and returns `false` to stop. There are no records, no solution objects and no
`simulate` (decision 58, as HT ships none): what a run produces is what its callback collects, the
only output possible for a DNS, whose history cannot be stored. There is no
`t_stop`: a run stopped on its clock stops at the first instant at or past the time, at most one step
beyond; a step given by hand lands the parcel and the Langevin models on it, not a DNS (decision 85). `GlaciationCriterion(;
ice_fraction)` is the test of glaciation, the same on every model: `glaciated(sim)` is `true` once no
liquid is left or the ice holds `ice_fraction` of the condensed water (decision 52), so a run to
glaciation is `run!(sim) do sim; !glaciated(sim) end`; passing it to `run!` as the callback is
refused. On the parcel `ice_fraction = 1` is the located crossing of the droplets; on the Langevin
models and the DNS a threshold below one is the meaningful one, the last of ``N`` droplets being an
extreme of the sample that moves with ``N``.

**A run is changed by adoption**, as HT's since its 0.2.0: the changed state goes to a new
`Simulation` as its `state`, which fixes a new ``s_{\mathrm{w,inv}}``, builds a new generator, cache and
buffers, and starts its clock at zero. The adopted arrays become the new run's own; the earlier run
is not advanced again. There is no announcement verb and no run-level `deposit!(sim)`.

**The checkpoint** (decision 60). `write_simulation(parent, name, sim)` and
`read_simulation(parent, name; array_family = Array)`, with the pairs `write_state` / `read_state`,
`write_domain` / `read_domain`, `write_forcing` / `read_forcing`, are declared in their modules and
written in the HDF5 extension, HT's pairs merged for the domain, the forcings and the trails. A file
holds the model value, the conditions' inputs, the state, ``s_{\mathrm{w,inv}}``, the clock, the
controller's memory, the `Xoshiro`'s words and the trails' earlier samples, nothing derivable. A
resume is a restore, not an adoption: it passes the stored invariant to the generator and restores
the clock, and it continues the run to the last bit on the CPU within one Julia version (on the DNS
on one thread, with the `ESTIMATE` planning flag). The invariant is stored although the state
determines it, because it determines it only to round-off, and a recomputed one would leave the
original run at the next step.

`predicted_stationary_state(domain; velocity_forcing, k = nothing, ε = nothing, ν)` is HT's
prediction of a forced flow's stationary state, used to fill a forcing's omitted strength; its
keywords are the symbols of HT's `kinetic_energy`, `dissipation` and `viscosity`, and HT's
`κ_max_η` is not taken (decision 74).

## 10. Validation and testing

Correctness rests on independent checks that run everywhere, CI included; there are no golden-master
values (decision 34). `test/oracle_registry.jl` lists where the tested answer of every public operation
comes from; a new operation fails there until it is listed.

**Analytic oracles.**
- The *``r^2`` law*: with no sink and no updraft, ``\langle s_\mathrm{w}\rangle`` is constant to the last
  bit and ``r^2(t) = r_0^2 + 2 A_3 s t`` exactly, to machine precision on the parcel, both
  Langevin schemes at any step, and the DNS in still uniform air at every `AB(k)`.
- The *budget*: after every step, on every model, the state's mean equals
  `mean_water_supersaturation(generator, state)` bitwise, and the closed form at the mixing ratios of
  the collected ``\langle r^3\rangle`` equals the state's mean to 100 eps of the element type
  (`test/water_content.jl`); on the DNS the field's mean mode stays exactly zero, and a step's
  depletion has the mean ``\lambda_2 A_2 \Delta q`` of the mixing ratios, through complete evaporation.
- The warm parcel follows its closed-form trajectory (Pinsky et al., 2016); the mixed-phase parcel conserves the
  ``\Delta r^2`` combination of the droplet and ice areas.
- The Langevin fluctuations: the SLM's ``s'`` a stationary Ornstein–Uhlenbeck process (variance
  ``\sigma^2``, correlation ``e^{-\Delta/\tau}`` over a time lag); without particles the nSLM's tracer variance decaying as
  ``\sigma^2 e^{-2t/\tau_\varepsilon}``; the tracers' ``\langle s'\rangle`` zero after every step with the
  sink active. The tolerances are the sampling noise.
- The DNS's order: third, second in a dense cloud, first under `AB(1)`; without droplets and
  ice, HT's field oracles and the right-hand side term by term (`test/dns_fields.jl`); on a GPU,
  the CPU's run (by hand).
- Thermodynamics against published fits and first principles.
- The parcel's crossing against its closed form at frozen supersaturation.

**Structural checks.** A run's element type is its state's throughout (decision 27, `test/precision.jl`); the conditions agree with
`Thermodynamics` and with `thermodynamic_parameters`; `Propagator` reaches the physics only through
the whole-right-hand-side verbs; a checkpoint resumes every model to the last bit
(`test/checkpoint.jl`); a run holds its own `Xoshiro`, and a seed reproduces it; every exported or
public name is documented; no function, argument or import goes unused (`test/unused_code.jl`,
decision 80); the number of methods is frozen (`test/method_parity.jl`).

**Cost** (decision 87). In-place operations allocate nothing (`test/allocations.jl`). A DNS step's
transforms, passes over its fields and fields held are measured against the fewest its equations need
(`test/step_audit.jl`); every array a run holds is accounted for (`test/memory_audit.jl`), and every
call's garbage (`test/temporary_audit.jl`). On a GPU the same is read off its memory pool
(`test/device_audit.jl`, by hand).

**Regression witnesses** — `test/regressions/`, one standalone file per confirmed defect, named by
the date of its discovery, as HT keeps them: each asserts the correct behaviour the bug violated, without
prescribing the mechanism, so that it survives a change of scheme.

**Cross-model checks.** With ``\sigma = 0`` the SLM's ensemble means reproduce the parcel's trajectory
(`test/stochasticmodel.jl`), and still uniform air on the DNS reduces to the parcel. The checks of
the other limits between models (§11) are still to be done (§12).

**Coverage contract.** A new model ships, wherever a closed form exists, an independent analytic
oracle, and a cross-model check against the model below it; a new process a cross-model
reduction check; a new *scheme* an order test (Cauchy self-convergence, the step triple
shown to lie in the asymptotic regime) and an allocation guard; a change to the
parcel's loop or scheme is benchmarked against the previous commit with `benchmark/parcel.jl`. A confirmed defect is promoted to `test/regressions/` as a witness. An
oracle's tolerance or a witness's bound moves only for a recorded change of scheme or physics, never
as tolerated drift.

## 11. Relations between models, and the sibling packages

**Projectors** map a state of one model to a state of another, as constructors of the target state
type; the target carries the source's mean supersaturation, ``h``, ``u_\mathrm{vert}`` and the
concentrations. Designed, not built (§12):
- `ParcelState(x::LangevinState)` and `ParcelState(x::DNSState)`: ``r = \langle r^3\rangle^{1/3}`` per
  phase, which conserves the water but not the condensation rate (that goes with
  ``\langle r\rangle \le \langle r^3\rangle^{1/3}`` and with ``\langle r s'\rangle``);
- `LangevinState{Nothing}(x::LangevinState{<:PhaseSample})`, the nSLM to the SLM, the tracers dropped;
- the DNS to a Langevin state, with the domain and the interpolation scheme: each particle's ``r`` and
  ``s'(\boldsymbol{x}_p)`` interpolated at its position.

A projector is deterministic and commutes with the dynamics only in limits: the Langevin models
reduce to the parcel as ``\sigma^2\tau \to 0`` from a monodisperse population; the nSLM to the SLM as
``\tau_\varepsilon \to \infty`` with negligible depletion and a large tracer sample; the DNS to the parcel
in still air with diffusion fast across the particle spacing; the DNS to the Langevin models only
statistically and approximately, the Lagrangian ``s'`` not being Markovian at lags near the
Kolmogorov time. The reverse, a coarser description run on a finer model, is seeding: the
descriptions go to the finer model's `Simulation`. A projected state reaches a run only by adoption,
so the target's generator fixes its own invariant.

**GBGPeriodicFields** is the DNS's mathematics backend, domain-neutral, with no notion of time or of
particles; this package is its consumer, where time, droplets and ice, named physical quantities and
the physics live. The bridge is exact: reading a field at a particle's position is *interpolation*,
and returning the particle's water to the grid is its adjoint, *anterpolation*, which conserves the
deposited total because both use the same stencil weights, a partition of unity. Raw arrays enter
only through its point and field types. Its craft — documentation tiers, testing rigor, naming
discipline, the public interface as the specification — is borrowed; its abstraction axis is not.

**GBGHomogeneousTurbulence** is the template of the architecture and the source of the DNS's field
code (§4). Where this package departs from HT's shape, the reason is stated where it is made: HT is
dimensionless (a Reynolds and a Schmidt number), the cloud is in SI units with ``\nu`` and ``\varkappa``
from the thermodynamics; HT holds nothing fixed by an initial state, the cloud's generators hold
``s_{\mathrm{w,inv}}``; HT has no error-controlled scheme, the parcel has one; HT's particles are
instruments pushed after the step, the cloud's are coupled both ways; HT holds no random stream, the
Langevin models need one. The package's statistical models stay on the CPU.

**GBGStreamingStatistics** supplies the summaries the nSLM's kernel closure reads out (decision 21).

## 12. Open

**Stated limitations.**
- `Float32` runs are exploratory; a publishable run is `Float64`. In `Float32` the height accumulates
  round-off (measured ``6.2\times10^{-5}`` relative after ``3\times10^4`` steps) and a composed law is
  evaluated in the run's type.
- The kernel closure's tail cut (``10^{-2}`` of the tracers' density) does not vanish as the sample
  grows.
- A DNS run is reproducible to the last bit only on one thread: GBGPeriodicFields' scatter
  accumulates with atomics.
- HT's stationary-state prediction, which fills a forcing's omitted strength, is HT's placeholder at
  the cloud's ``\nu``, ``L`` and ``k``; its accuracy there is not measured.
- The cost of the DNS's three sets of particles (a gather, a scatter and a traversal each) is not
  measured.
- The interpolant's floor is HT's measurement (its decision 125: Re``_\lambda \approx 65``,
  ``\kappa_\mathrm{max}\eta = 2``, HT's `ABM` tracer schemes); it is not measured on this
  package's `AB(k)`, nor on the supersaturation the particles sample, nor under `HouLi` or
  `PhaseShift`, where HT finds no width that reaches the time error.
- A growth law that depends on ``r``: the order and stability of the DNS step with it are not derived,
  and a law that changes fast with ``r`` within one field step (haze under `KöhlerKelvin`) is not
  resolved by one step per field step; how a step is kept above the dry radius is not designed, on
  any model.

**To do.**
- **The projectors** of §11, and with them the cross-model checks of their limits.
- **A study of the Langevin models and their numerics** (owner, 2026-12-27):
  - the kernel closure's departures: with 256 particles in each set one nSLM run of 16 departs, with
    `noise_correction` held at 1 too, and none under the linear closure; the suspect is the kernel's
    density ratio where the tracers are thin;
  - the sample that closure needs: its mean supersaturation after 200 s stood 40 % above the linear
    closure's with 256 particles in each set, 8 % with ``10^3`` and ``10^4`` tracers;
  - the step: a default `dt`, or one from the model's time scales, and the schemes' stability;
  - `ConditionalRatesKDE`'s defaults: whether 1024 bins and 256 query points come back.
- Time-dependent mixing parameters ``\sigma_{s_\mathrm{w}}(t)``, ``\tau_{s_\mathrm{w}}(t)`` (the two verbs that
  read them already take ``t``).
- LES is not built; a size distribution can join the descriptions once its third moment is stated
  rather than drawn.
- Richer physics, when it is wanted: the air as the vapor mixing ratio and the temperature, making
  the latent-heat feedback explicit; ice habit through the capacitance; electric charge;
  chemistry. The law's signature, `growth_rate(law, A_3, s, r)`, stays until one of them needs the
  law to query a richer state.

Discipline: an interface seam is introduced only where at least two concrete implementations are
named (decision 6). Water and ice stay explicit; there is no framework for an arbitrary number of
phases.

## 13. Decision log

*Chronological, append-only, each entry dated (year-month) from its commit. Later entries supersede earlier
"deferred" notes rather than contradicting them — a superseded claim gets a bracketed note, never a rewrite.
On 2026-12-20 every entry was reformatted for the GBGCodingTools rulebook, its content unchanged
(decision 82): mathematics between double backticks, emphasis in italic, hand spacing taken out of
formulas, "multiplier" or "setting" for "knob", and a sentence opening on a word.*

1. **Two-axis architecture.** *(2026-06)* `System` (representation-independent physical scenario) vs `Model` (a rung
   — one level of description — of the model ladder), over a shared representation-independent
   constitutive core. Rationale: keeps physics and level of description independent; O(processes) +
   O(models), not their product. (§2)
2. **Composable processes via `Nothing`-dispatch.** *(2026-06)* Each effect is a type; its absence is a type,
   compiled to zero cost. Growth is written through mass and capacitance, the sphere being the ``C = r``
   case. (§6)
3. **State as an interface.** *(2026-06)* Laws query the air and particle state; they never assume a concrete shape.
   The air has swappable representations (single supersaturation now; vapor-and-temperature later). (§7)
4. **SoA, population-typed; no per-droplet structs.** *(2026-06)* State shape is rung-dependent; the DNS rung uses
   GBGPeriodicFields' `PointSet`/`PointValues`. (§8)
5. **Parameter locality.** *(2026-06)* A law type marks the active terms (per population); the parameters may be
   per-particle attributes. Heterogeneous nuclei → per-particle ``\kappa`` and ``r_\mathrm{dry}``; distinct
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
12. **Explicit vapor phase + Damköhler multipliers.** *(2026-06)* The `System` carries an explicit `GasPhase` component
    (the vapor phase: initial supersaturation `s_w` and updraft forcing `u_vert`), restoring symmetry
    with the `CondensedPhase`s and giving the supersaturation equation a declarative home — `GasPhase`
    is a continuum field, *not* a `CondensedPhase`. Two dimensionless similarity multipliers tune the Damköhler
    numbers without disturbing the reference state: a particle-growth multiplier (the ``A_3`` side) and a
    supersaturation-sink multiplier (the ``A_2`` side). Both default to 1, bitwise-identical to the unscaled
    model; together they let one study larger systems / higher-Damköhler regimes otherwise out of
    computational reach. (Both multipliers were later co-located on the condensation/deposition process as
    `rate_scale` / `sink_scale` — decision 13.) (§2, §7)
13. **The System is an open reaction network; processes become first-class.** *(2026-06)* A
    `CloudSystem` is a graph — `Phase` nodes (the carrier `GasPhase`; the `CondensedPhase`s) joined by
    `Process` edges (`Condensation`, `Deposition`; later `Freezing` / `Melting` / `Riming`) that move
    conserved water with a fixed stoichiometry, so *mass conservation is structural*. We adopt applied
    category theory's *open-reaction-network / Petri-net picture as the mental model* (the conservation
    guarantee, plus a composition story) but the *concept, not the machinery*: our species are
    size-resolved per-particle ensembles, supersaturation is reconstructed not integrated (§9), and the
    rates are the §6 diffusional-growth laws, not mass-action — so a reaction-network library (Catalyst,
    AlgebraicPetri) is rejected and we use our own light `Phase` / `Process` structs. This refines
    decision 6: *processes* are first-class (justified by condensed-to-condensed processes; the
    two-implementations rule met by condensation + deposition), while *phases* stay concrete (vapor,
    liquid, ice) — not arbitrary-``N`` generality. Default multipliers reproduce today's results bitwise.
    Implementation is incremental — the `Phase` / `processes` data model first (0-D `compile` still
    hardcoded), then the type-stable reduction over the process tuple when a third process needs it.
    (§5, §8)
14. **Phases named by thermodynamic role: `GasPhase` / `CondensedPhase`.** *(2026-06)* The carrier is `GasPhase`
    (the vapor); droplets and ice are `CondensedPhase`s — the native mixed-phase carving (gas vs
    condensed), self-documenting and same-register, superseding the earlier `Air` / `Population`. The
    condensed phases share one concrete `CondensedPhase` type today (droplets and ice differ only by
    their process edge and parameters); when ice *habit* (§12) gives ice shape state droplets lack,
    `CondensedPhase` lifts to an abstract supertype over concrete liquid/ice types (decision 6's
    two-implementations rule), hosting the shared particle-population interface (concentration,
    sampling, the supersaturation-sink contribution). `GasPhase` stays a one-off concrete type — there
    is only ever one carrier. (§5, §7)
15. **Re-carve the numerics on GBGHomogeneousTurbulence's pattern and retire the SciML solvers.** *(2026-09)* The
    sibling package GBGHomogeneousTurbulence (HT) — thin fixed physics over rich, interchangeable numerics,
    the inverse of this package's rich physics over a thin numerical core — carries a numerics discipline
    worth having here too: the Mori–Zwanzig roles *State* (a bare struct, every operation external),
    *Generator* (the right-hand side reified with its conditions and scratch behind a fixed verb
    protocol, so a scheme can only consume the physics), *Observables* (pure functions of the state)
    and *Propagator* (stateless scheme tags; per-scheme stage arrays allocated exactly, with no abstract
    fallback; `step!` doing stage arithmetic only), under an observation-first run loop in which
    stopping is the caller's decision, never a run option. A role wears its role name (`State`,
    `Generator`, `Observables`, `Propagator`); a concrete mechanism wears its job (`Processes`,
    `Systems`). The second half of the decision is to *drop the four SciML dependencies*
    (`OrdinaryDiffEq`, `StochasticDiffEq`, `SciMLBase`, `RecursiveArrayTools`) and write the
    integrators the rungs need: the Langevin fluctuation is an Ornstein–Uhlenbeck relaxation whose
    linear part is *exactly* integrable (the flow map over a step is ``\exp(-\lambda \Delta t)`` with the
    matching exact Gaussian increment — HT's integrating-factor split applied to an SDE), combined with
    a Heun stage on the growth; the parcel's evaporation stiffness is nonlinear, so it takes a
    linearly-implicit (Rosenbrock) scheme with an analytic ``2\times2`` Jacobian as a generator verb and
    an embedded-error step controller — the temporal-accuracy control HT deferred because a DNS is
    stability-limited, which the accuracy-limited parcel needs. The work is staged so each stage is
    verified against the previous one: (0) environment-robust oracles for the fluctuation channel
    first (§10), since the seed-pinned goldens cannot survive a change of scheme; (1) the `State`,
    `Observables` and `Generator` reification with SciML still stepping through a thin adapter —
    *verified bitwise* on the parcel, the SLM, the nSLM under both closures, and the adaptive-SDE
    path; (2) the `Propagator` for the Langevin rungs, with order measured by self-convergence and
    statistical agreement with the retired solvers as the transitional oracle; (3) the parcel scheme
    and controller; (4) the run layer (`Simulation`, `advance!`, `run!`, a glaciation criterion), with
    `simulate` kept as the entry point users call; (5) the dependencies retired and the goldens re-baselined in one
    commit. One of HT's mechanisms is deliberately *not* imported: dimensionless control (this
    package is SI). *(The entry originally also excluded HT's deposit-driven observables cache,
    "since recovery costs nothing in 0-D" — a judgment on the one axis the cache is designed to be
    free on, and wrong; decision 16 reverses it and derives the cache for this package.)* (§4, §9, §10)

16. **The observables cache is adopted, and it enters with the propagator (stage 2).** *(2026-09)* HT's
    `ObservablesCache` is not a memoization for speed — by construction it adds nothing to what an
    iteration computes, moves, or stores — but the run's *data-flow contract*: the state holds only
    what is integrated; every value one component computes for another is deposited into a dated
    *slot* at the iteration's end, from the state just produced; a slot *is* the register (the stage array) its
    producer computed it in (taken as scratch mid-iteration, its epoch says so and a read throws);
    nothing is ever recomputed on a read; the observation (the caller's callback) reads through the
    same door; and the *contents are derived from the schedule*, not declared — an observable is
    cached exactly when it is a function of the state at one ``t_n``, some component computes it anyway,
    it is materialized whole, and it survives to the iteration's end in a register the iteration
    already owns. So the contents follow the solver options, and a storage decision in a scheme can
    add or remove a slot. Decision 15 excluded this on a cost argument that does not apply; it is
    reversed here, and the reason it was not part of stage 1 is only that the contents are derived
    from the *propagator's* schedule, which in stage 1 was still SciML's. Derived for this package by
    the four tests, under the planned schemes: *cached* — the parcel-mean supersaturations
    ``\langle s_\mathrm{w}\rangle``, ``\langle s_\mathrm{i}\rangle`` and the mean cubed radii
    ``\langle r^3\rangle`` (the closing reconstruction — the next first stage's work moved earlier;
    read by both right-hand-side verbs, the callback, and the recorded solution), the per-particle
    growth rates ``\mathrm{d}r/\mathrm{d}t`` (the Heun scheme's first-stage register, deposited at the
    close — the per-particle condensation rates), and their maximum (the one number the
    physics-derived step choice reads, scalar arithmetic and no pass — HT's `max_speed` pattern)
    *(superseded: the maximum was never built — decision 19 dropped the physics-derived step, and no
    slot holds it)*;
    *depends on the configuration* — the tracer variance and mean (nSLM, formed in `prepare!` for
    the noise amplitude) *(superseded: there is no `prepare!`; the variance is formed in the closing
    deposit, and no mean is cached)*, the conditional-rate closure itself (the fitted densities and moments under
    `ConditionalRatesKDE`, the regression slopes under `ConditionalRatesLinear`: built at the closing
    deposit into the generator's closure register *(superseded: the estimate is a cache slot the
    deposit replaces, the generator owning no register — decision 24)*, read by
    stage 1, taken as scratch by stage 2 — so
    the closure, the research question, is readable at every instant), and the parcel's ``2\times2``
    Jacobian (a Rosenbrock scheme forms it, an explicit one never would); *never* — the exact
    relaxation factor ``\exp(-\lambda \Delta t)``, the noise increments, the predictor states, the
    embedded error estimate and the controller's next step, which carry ``\Delta t``, the scheme's
    coefficients, or the noise and are functions of the state at no instant. One epoch per dynamical
    factor: the Langevin rungs have one (the whole ensemble, empty tracers included, advances in one
    step); the DNS rung will have fields and particles, as HT does. The solution objects `simulate`
    returns become what a *recording* callback accumulates from the cache, so the post-processing of a
    solver's `u` history disappears with the solvers. The cache is the exchange bus the propagator, the
    generator and the run layer are built around, so it is designed and lands *in stage 2*, with the
    first scheme. (§9, §10)
17. **The Langevin rungs step on the package's own exponential schemes; the SDE solvers are
    retired (decision 15, stage 2).** The `Propagator` and `Cache` modules land together, as decision
    16 required. The schemes are `ExponentialHeun` (default) and `ExponentialEuler`: the
    fluctuations' relaxation ``\lambda s'`` is advanced exactly by its flow map
    ``\alpha = \mathrm{e}^{\lambda\Delta t}`` with the exact Gaussian increment
    ``b\sqrt{(\alpha^2-1)/(2\lambda)} \xi`` — HT's integrating-factor split applied to the SDE, and
    the very update HT's own stochastic forcing uses — while the growth and the conditional-rate sink
    take a Heun predictor–corrector (one shared increment, HT's `IFHeun` shape) or an Euler step. A
    scheme does stage arithmetic only: its first stage reads the deposited observables from the cache,
    its second reconstructs the means and re-estimates the closure at the predictor (taking the
    closure and sink slots as scratch), and the closing deposit refills every slot from the new state.
    Registers are per scheme and exact (`allocate_buffers`, no fallback): a predictor state for Heun,
    noise registers for Euler. Measured, not asserted: the relaxation is exact at steps of ``2\tau``
    (variance within 2 % of ``\sigma^2`` over five such steps, ``N = 20\,000``); the deterministic
    (``\sigma = 0``) Cauchy ratios are 3.96 (Heun) and 2.02 (Euler) at ``\Delta t = 0.02/0.01/0.005`` s —
    a triple starting at ``0.4`` s measures the pre-asymptotic transient of the initial ice growth
    (rate ``\sim 7\ \mathrm{s^{-1}}``), not the order; against the parcel model at ``\Delta t = 0.05`` s
    Heun is at ``2\times10^{-5}`` relative, Euler at ``2\times10^{-3}``; the ensemble means reproduce the
    retired `SRA2` / `SRIW1` integrations within ``|z| \le 1.8`` (SLM, ``N = 20\,000``) and ``|z| \le 0.3``
    (nSLM, both closures) of the combined sampling error — the transitional oracle, now a test; and a
    stationary step allocates below one ensemble array (the KDE closure allocates, as `KernelDensity`
    does — the recorded reason to raise it to GBGStreamingStatistics). The stepping is ``\sim 25\times``
    faster than the fixed-step SDE solvers it replaces. Consequences: `simulate` takes a fixed `dt`
    (`t_max` a multiple of `dt_save`, itself a multiple of `dt`), a `scheme`, and an `rng`; the
    `adaptive` / `progress` keywords are gone (an accuracy-adaptive step over an ensemble is not
    meaningful — the fastest particle would govern — and a *stability* bound from the cached growth
    rates is the run layer's business); the solution objects hold the recorded series and interpolate
    *linearly* between stored instants (the run has no state between them; the SciML dense output
    is gone); the SDE goldens are re-baselined in this same commit; `StochasticDiffEq` and
    `RecursiveArrayTools` leave the dependencies. Along the way the fixed-step `SRA2` reference was
    found to blow up at ``\Delta t = 0.2`` s on the standard case (the initial ice growth), which the
    exponential schemes survive at every step size for the fluctuations and at ``\Delta t \lesssim 0.1`` s
    for the growth. (§4, §9, §10)
18. **The parcel steps on the package's own Rosenbrock-W scheme; the last SciML dependencies are
    retired (decision 15, stage 3).** `RosenbrockW34` is the ROS34PW1a tableau of Rang & Angermann
    (2005) — the very method the parcel was validated with — in the Rodas form and with the step
    conventions of the SciML implementation it replaces (the tolerance-weighted norm, the PI
    controller with ``\beta_1 = 7/(10p)``, ``\beta_2 = 2/(5p)``, safety ``0.9``, growth bounds ``[0.2, 10]``,
    the ``[1, 1.2]`` steady band, the initial step of Hairer, Nørsett & Wanner (1993)), so that a run reproduces the solutions the
    goldens were captured from. The Jacobian is a generator verb, `growth_jacobian`: the coupling
    through the reconstructed supersaturation is analytic, the law's ``s``-derivative exact (the law
    is linear in ``s``), and its ``r``-derivative at fixed ``s`` exactly zero for the bare law and a central
    difference under corrections — a W-method keeps its order with an inexact Jacobian. The parcel
    gets a `ParcelCache` (means, growth rates — the FSAL first stage and the interpolation
    derivatives — and the Jacobian, all deposited at the close) and a pure `step` on its immutable
    two-number struct, the run loop advancing the epoch on acceptance so a rejected step leaves the
    cache current at ``t_n``. A cutoff crossing is located by bisecting the crossing step (a few dozen
    ``2\times2`` solves once per crossing); `stop_condition = :glaciation` stops there, `:t_max` lands
    and continues with the phase's growth frozen; both are bounded by `t_max`. Measured: glaciation
    at ``t = 137.7050961499`` s against the retired solver's step-resolved ``137.7050961740`` s
    (``\Delta t = -2.4\times10^{-8}`` s), the ice radius there within ``8\times10^{-11}`` relative,
    1839 accepted steps against 1842 — the goldens pass unchanged; the warm-cloud closed form is
    reproduced to ``2\times10^{-7}`` relative through the solution's cubic Hermite interpolation (the
    SciML dense output is gone); the fixed-step Cauchy ratio is 8.07 at ``\Delta t = 0.05/0.025/0.0125`` s
    (order 3), and the Jacobian matches central differences to ``10^{-6}``. *Performance, since the
    parcel is run by the million:* a glaciation run takes ``0.41`` ms and allocates ``0.26`` MiB
    against the retired solver's ``2.4`` ms and ``1.5`` MiB — ``6\times`` faster — and the suite guards the
    allocation. The first version measured ``28`` ms: a closure over the loop's reassigned state and a
    stage tuple rebound inside generator expressions were boxed by the compiler, a ``12\times`` slowdown
    from type instability alone; the loop is now its own function with explicit arguments and the
    four stages are written out. `OrdinaryDiffEq` and `SciMLBase` leave the dependencies: the
    package now depends on `KernelDensity`, `Random` and `Statistics` only. Decision 15's stages 1–3 are complete; the run layer (stage 4) and the docs
    sweep remain. (§4, §9, §10)
19. **The run layer: `Simulation`, `advance!`, the observation-first `run!`, and `simulate` as
    a convenience function (decision 15, stage 4).** HT's §4.7 carried over: a `Simulation` is a *container, not a
    reading surface* — the state is read through `sim.state`, the observables through
    `sim.cache`, each by its accessor, and the layer adds no forwarding methods;
    `advance!(sim; dt, t_stop)` owns one iteration — on the parcel the step control's next accepted
    step with its rejections and the event location, on a Langevin rung one fixed step — closed by
    the deposit and its completeness check, a hand-fixed `dt` taken as given (no control) and
    `t_stop` clipping the step so a run lands on a time exactly; `run!(callback, sim)` observes
    ``n + 1`` instants for ``n`` iterations and stops only when the callback says so, any non-`Bool`
    return refused. `GlaciationCriterion(; t_max)` is the packaged observation and it is *one
    criterion on every rung* — glaciation is the liquid being gone, which the parcel reads off its
    mean droplet and a Langevin rung off every sampled droplet (a deterministic ``\sigma = 0``
    ensemble glaciates at the parcel's time; a stochastic one keeps the droplets that see positive
    fluctuations alive much longer, which is the physics; both tested). The rungs' `simulate`
    methods move into this layer as convenience functions: a recording observation — the parcel's records every
    accepted instant and its deposited growth rates, the Langevin's a snapshot every `dt_save` —
    over the same `run!`; they reproduce a hand-run loop *bitwise* and the goldens unchanged. The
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
    it covers — the settings — with the schemes' agreement stated for what it is), §9 rewritten as one
    piece from the run layer down, §10's coverage contract extended to schemes (an order test in a
    measured asymptotic regime, an allocation guard, a benchmark against the previous commit for the
    parcel), §12 opened with the estimator raise to GBGStreamingStatistics, decisions 8 and 10 marked
    superseded in place, and the references completed. One duplication was retired with it: the
    parcel's growth kernel now *is* the ensemble's `∂ₜln_r` (the `/(2r^2)` spelling is gone) — a
    single kernel that decision 22 later rewrote in ``r^2`` as `∂ₜr²`, keeping the sharing — which
    moved the parcel goldens at roundoff only — the two spellings had been kept apart for the bitwise
    stage, whose reason ended with the scheme change. The `README` and the docs' front page gain the
    run layer's example. Decision 15 is complete. (§1–§12)

21. **The nonstationary closure is estimated by GBGStreamingStatistics; the statistical models stay
    on the CPU.** The conditional condensation rates ``\langle C_\phi' \mid s_\mathrm{w}'\rangle`` — the
    nSLM's research question — were a `KernelDensity` fit at a default bandwidth with no error
    control. They are now read from the sibling package's binned summaries: at every stage state
    the three fluctuation populations are folded into one `Histogram1D` each over a common box and
    the (fluctuation, radius) pairs of the two condensed phases into one `Histogram2D` each; the
    marginal densities and the conditional mean radii are read out post hoc at each summary's
    normal-reference bandwidth (local-linear) on a query grid, and the rates are tabulated there
    for ``O(1)`` linear interpolation to the particles. The estimate object carries the summaries, so
    a standard error or any other GBGStreamingStatistics (SS) readout is one call away: the closure has become an
    *inspectable* estimate. Owner-ruled with it: *the statistical models stay on the CPU* — SS's
    CPU path is used as such, no array-type genericity enters the Langevin rungs, and the GPU story
    belongs to the DNS rung. Both closures' estimators now reduce in one fused pass with no
    temporaries (the linear closure is bitwise unchanged and allocation-free). The package's floor
    rises to *Julia 1.12* — the floor of the fleet, the GBG sibling packages (GBGPeriodicFields and GBGHomogeneousTurbulence are at 1.12,
    SS at 1.11) — and SS, unregistered, is declared through the `[sources]` section of
    `Project.toml`, the Manifest staying out of git (HT commits its Manifest instead; the docs
    workflow adds SS by URL). Measured: the SS closure reproduces the `KernelDensity` one to
    ``0.08\,\%`` on the golden run (re-baselined) and stays within ``|z| \le 0.3`` of the retired `SRIW1`
    reference; with no particles the two closures still coincide bitwise. *The cost is recorded
    honestly, and it is a request on SS:* a readout there costs one pass over the bins *and an
    allocation per query point* (`local_fit` builds its weights and design matrix afresh each time
    — about 0.2 ms and 450 KiB per query at 1024 bins), so the closure's cost is set by the readouts,
    not the ensemble: on the defaults (256 bins, 64 query points, chosen so the bin width stays a
    fifth of the bandwidth at ``10^4`` particles) a step costs about 22 ms and 37 MiB at ``10^3`` particles and 27 ms at ``10^4``, against 1.5 ms
    and 7 ms with `KernelDensity` at those sizes with `KernelDensity` (which evaluates
    its FFT-binned estimate on a grid once); the first defaults, 1024 bins and 256 points, cost
    257 ms. A vectorized, preallocated fit over a query grid in SS — one pass over the bins per
    query with no allocation — would bring the readouts to well under a millisecond, and belongs
    there (the "raise, don't reimplement" rule), not as a reimplementation here. Until it lands, a
    long nonstationary run is minutes rather than a minute, which is accepted for the closure's
    inspectability; `bins` and `query_points` are keywords of `ConditionalRatesKDE` for a run that
    wants a different trade. `KernelDensity` leaves the dependencies: the package depends on
    `GBGStreamingStatistics`, `Random` and `Statistics`. Roadmap item 0 is closed. (§4, §9, §12)

22. **The state becomes the radius; the schemes step in ``r^2``.** *(2026-09)* The state structs held ``\ln r`` and
    every rung exponentiated it — the constitutive core, the observables and the closure estimators
    all speak ``r``, so the state was the only layer in a different variable, and each crossing of
    that boundary cost a transcendental. Worse, the coordinate *manufactured* the stiffness the
    numerics were built around: the growth ``\mathrm{d}\ln r/\mathrm{d}t = A_3 s \mathrm{e}^{-2\ln r}``
    has ``\partial f/\partial \ln r = -2f = -2 A_3 s / r^2``, which at the cutoff
    ``r_\mathrm{min} = 10^{-8}\,\mathrm{m}`` is ``2.6 \times 10^{4}\,\mathrm{s^{-1}}`` — while the same
    problem written in ``y = r^2`` has

   ```math
   \frac{\partial}{\partial y}\frac{\mathrm{d}y}{\mathrm{d}t}
     = -4\pi \frac{\rho_\mathrm{w}}{\rho_0} A_{2,\mathrm{w}} A_{3,\mathrm{w}} n_\mathrm{w} r
     = -\frac{1}{\tau_\mathrm{phase}} \approx -3.4 \times 10^{-2}\,\mathrm{s^{-1}},
   ```

    *decreasing* as a droplet shrinks. Six orders of magnitude of stiffness, none of it physical:
    for the bare law ``\mathrm{d}r^2/\mathrm{d}t = 2 A_3 s`` does not depend on the radius at all, so
    at constant supersaturation ``r^2`` is linear in ``t`` — the ``r^2`` law every cloud-physics text
    writes the solution as. The evidence was measured before the change: the parcel's accepted step
    tracked ``r^2`` across five decades of radius (median ``\Delta t`` from ``7.3\,\mu\mathrm{s}`` at
    ``10\,\mathrm{nm}`` to ``9.3 \times 10^{-2}\,\mathrm{s}`` at ``1\,\mu\mathrm{m}``, a ratio of
    ``1.1 \times 10^{9}`` within one run), spending ``21\,\%`` of its steps below ``0.1\,\mu\mathrm{m}``
    where a droplet is dying and nothing physical happens; and the fixed-step Langevin rungs, which
    adaptivity cannot rescue, left evaporating droplets at ``r \sim 10^{-49}\,\mathrm{m}`` at the
    default ``\Delta t = 10^{-2}\,\mathrm{s}`` and produced `NaN` at ``\Delta t = 1\,\mathrm{s}``.

    **The change.** `ParcelState` holds `r_w`, `r_i` and `PhaseSamples` holds `r`; the growth kernel
    is `∂ₜr²(law, rate_scale, A_3, s, r, r_min)` — the constitutive law itself, with no division —
    and `∂ₜr` beside it for the derivative of the state, which the cache deposits and a solution
    interpolates with *(decision 23 removed `r_min` from the kernel and retired `∂ₜr`: the cache
    now deposits ``\mathrm{d}r^2/\mathrm{d}t``)*. Every scheme squares on entry and takes the root on exit: `ExponentialHeun`
    and `ExponentialEuler` advance ``r^2`` by their stage combination while the fluctuations keep
    their exact Ornstein–Uhlenbeck flow map, and `RosenbrockW34` runs its four stages on
    ``(r_\mathrm{w}^2, r_\mathrm{i}^2)`` with `growth_jacobian` taken in that variable, carrying its
    embedded error back to the state as ``e_r = e_{r^2}/(2r)``. A step that would take a radius below
    ``r_\mathrm{min}`` *lands on it* in one comparison — the evaporation event, not an excursion to
    absorb.

    **`error_norm` is corrected with it.** Weighting `reltol` by ``\lvert \ln r \rvert`` was not
    unit-covariant: the logarithm of a dimensional quantity is ``\approx 12`` in metres and
    ``\approx 1.6`` in microns, so the same physical run was accepted on different criteria — and
    against `abstol = 1e-6` the relative term never governed at all, leaving the setting dead. The norm
    now weighs `abstol + |r| * reltol` in metres, and the defaults are restated in those units:
    `reltol = 1e-6`, `abstol = 1e-12`, which reproduce the old effective accuracy on a micron-scale
    droplet and deliberately relax it toward the cutoff, where nothing downstream can use the
    precision.

    **Measured.** The parcel glaciation run: *343 accepted steps, 0.067 ms, 35.9 KiB* against
    1838 steps, 0.41 ms and 266 KiB on the log-radius state — ``5.4\times`` fewer steps and
    ``6\times`` faster — *and* more accurate at the defaults (relative error ``2.9 \times 10^{-8}`` in
    the glaciation time against a converged reference, versus ``4.5 \times 10^{-8}`` before). The
    growth kernel over ``10^4`` particles falls from ``3.28`` to ``0.18\,\mathrm{ns}`` per particle
    (``18\times``; a hardware `sqrt` replacing `exp`). The Langevin rungs land every evaporating
    droplet exactly on ``r_\mathrm{min}`` at every step size tried, up to ``\Delta t = 1\,\mathrm{s}``,
    with no `NaN` — their ``\Delta t`` is no longer pinned by the smallest droplet in the ensemble but
    by the accuracy of the coupling, against ``\tau_{s_\mathrm{w}} = 60\,\mathrm{s}`` and
    ``\tau_\mathrm{phase} = 29\,\mathrm{s}``.

    **What is kept.** `RosenbrockW34` stays: the Kelvin term ``\propto a/r`` near activation is
    genuinely stiff in every variable, and a W-method keeps its order under the inexact Jacobian a
    corrected law's finite-difference ``r``-derivative gives. The physics is unchanged — the parcel's
    golden masters, the warm-cloud closed-form trajectory, the ``\Delta r^2`` conservation invariant,
    the ``\sigma \to 0`` cross-model reduction and the retired solvers' ensemble statistics all pass
    untouched; the Langevin golden *values* are re-baselined, a change of scheme being exactly what
    they are allowed to move for. *A new exact oracle* replaces what they pinned: with
    ``n_\mathrm{w} = n_\mathrm{i} = 0`` there is no supersaturation sink and no forcing, so
    ``\langle s_\mathrm{w}\rangle`` is constant to the last bit and
    ``r^2(t) = r_0^2 + 2 A_3 s t`` holds exactly — reproduced to machine precision by the parcel
    (through its interpolant), and by both Langevin schemes at every step size including
    ``\Delta t = 50\,\mathrm{s}``. It is exact, environment-robust and unit-free, a sharper regression
    net than the values it replaces. (§2, §8, §9, §10)

23. **The cutoff radius ``r_\mathrm{min}`` is removed; a particle evaporates to exactly zero.** *(2026-09)*
    ``r_\mathrm{min} = 10^{-8}\,\mathrm{m}`` entered as a numerical artefact of the log-radius state —
    ``\ln 0`` is undefined — and decision 22 removed the coordinate but kept the guard. In ``r^2``
    nothing is singular at ``r = 0``: the bare law's rate ``2 A_3 s`` does not depend on the radius, the
    reconstruction sees ``r^3 = 0``, and complete evaporation is a *transversal* crossing of zero —
    more exactly locatable than a crossing of ``10^{-8}``. Of the four jobs the constant was quietly
    doing, two dissolve (the closure estimators' "an evaporated particle contributes nothing" guards
    — at ``r = 0``, ``C \propto r`` is zero by itself — and the landing floor), one survives
    parameter-free (the glaciation event is ``r_\mathrm{w}`` reaching zero), and one survives as the
    modelling statement it always was: a vanished particle does not grow again, `r > 0 ? rate : 0`,
    with no length in it. `CloudSystem` loses the field; no length scale of the numerics enters the
    scenario.

    **Two things had to change with it.** The cache deposited ``\mathrm{d}r/\mathrm{d}t = (\mathrm{d}r^2/\mathrm{d}t)/(2r)``,
    which the cutoff was bounding and which is genuinely infinite as ``r \to 0``, while
    ``\mathrm{d}r^2/\mathrm{d}t`` is finite and, for the bare law, constant through the crossing. The
    deposited growth is now ``\mathrm{d}r^2/\mathrm{d}t`` — the variable every scheme consumes (the
    audit of 2026-09-04 asked for exactly this) — so there is one growth verb where there were two,
    the division is gone, and the parcel's Hermite interpolant takes the deposited value directly.
    And the parcel's trial stages must *continue the law through zero*: a stage that overshoots
    ``r^2 < 0`` read as a vanished particle gave a rate of zero — a kink inside the step — and the
    controller, seeing it in the embedded error, rejected and shortened its way toward zero
    geometrically instead of landing on it: measured, 42 of 362 accepted steps below
    ``10\,\mathrm{nm}``, 26 of them in the last nanometre at ``\Delta t \approx 10^{-8}\,\mathrm{s}``. The
    cutoff had hidden the same kink at ``10^{-8}\,\mathrm{m}``. `stage_growth_rates(generator, stage,
    start, s_w, s_i)` is the generator verb for a trial stage: a phase present at the start of the
    step keeps its law through the stage (the linear continuation of ``r^2(t)`` the event location
    needs), a phase already at zero stays frozen. The Langevin schemes, at a fixed step with no
    controller, are unchanged.

    **Measured.** The parcel glaciation run: *297 accepted steps, 0.050 ms, 35.2 KiB* against
    343 steps, 0.067 ms and 35.9 KiB before — ``13\,\%`` fewer steps, ``25\,\%`` faster — with no
    accepted step below ``100\,\mathrm{nm}`` at all: the droplet goes from there to zero in the one
    located step. The glaciation time moves by ``+2.3 \times 10^{-4}\,\mathrm{s}`` on ``137.7\,\mathrm{s}``,
    exactly the time the last ``10^{-16}\,\mathrm{m}^2`` of ``r^2`` take at the glaciation
    supersaturation: the crossing now reaches zero rather than stopping short of it. The Langevin
    golden means move by ``0.1\,\%`` for a real reason: the old landing froze any droplet whose ``r^2``
    dipped below ``10^{-16}\,\mathrm{m}^2`` although it had not evaporated, and such a droplet now lives
    and can regrow — the cutoff was killing droplets. Every analytic oracle passes untouched (the
    ``r^2`` law, the warm-cloud closed form, the ``\Delta r^2`` invariant, the ``\sigma \to 0`` reduction,
    the retired solvers' statistics); the goldens are re-baselined.

    **What this does not decide.** Whether a completely evaporated droplet may re-form when the
    supersaturation turns positive again — the model carries a fixed ``n_\mathrm{w}``, which reads as
    a persistent nucleus population — is a physics question the guard `r > 0` answers *no* to, as the
    cutoff always did. It is now visible as one line and should get its own decision when a warm
    oscillating case needs it. And when Köhler / kinetic corrections are composed in, the Kelvin
    term's ``a/r`` singularity is physics, regularized by physics — the kinetic factor ``r/(r + \ell)``
    and the dry core — never by a numerical length: ``r_\mathrm{min}`` must not come back under a new
    name. (§2, §5, §9, §12)

24. **The cache moves below the generator; `deposit!` moves to the producer.** *(2026-09)* HT's `Cache` is
    dated storage that imports nothing above `Observables`; the verb that fills it, `deposit!`,
    lives with the producer (`Propagator`, since it needs the scheme's scratch); the constructor
    allocates slots at "never deposited" and `Simulation` seeds. This package's (CP's) `Cache` had `using`ed
    `Generator`, evaluated the right-hand side and the closure inside its own `deposit!`, and
    deposited from its constructors — the cache was a producer sitting *above* the generator, the
    include order inverted against HT's, and the earlier claim that the include order mirrored HT's false
    (found by the fidelity audit of 2026-09-04).

    **The change.** `Cache` is included before `Generator` and names nothing of it — the include
    order itself now makes a cache that computes unwritable, and a test pins it. `ParcelCache(state)`
    and `StochasticModelCache(state; closure)` allocate every slot at "never deposited"; `closure` is a
    prototype value that types the closure slot (`empty_closure(generator, state)` builds an empty
    estimate of exactly the type `estimate_closure` returns — unit boxes, zero tables, computed from
    nothing). Producers fill slots through unexported stampers — `take_growth!` / `deposit_growth!`,
    `deposit_numbers!`, `deposit_closure!`, `take_drift!` / `deposit_drift!`, `deposit_jacobian!` —
    each dating its slot at the current epoch, on HT's `take_*!` / `deposit_*!` pattern. The closing `deposit!`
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
    rather than a register the producer computes into, which waits on resettable
    summaries in GBGStreamingStatistics. And the scheme still reconstructs the mean supersaturations
    itself at its later stages, which the whole-RHS protocol will absorb next.
    (§4, §9)

25. **The whole-right-hand-side protocol: a scheme hands in a state and a time, never a mean.** *(2026-09)*
    HT's decision 31 — "both schemes now contain no physics: no viscosity, no forcing calls, no
    conditions" — exists because a scheme that assembles the right-hand side from parts can pair a
    stage with the wrong intermediate, which is how HT's decision-29 bug silently dropped an order.
    CP's schemes were doing exactly that: `Propagator` imported `mean_s_w` / `mean_s_i`, reconstructed
    the parcel means at every stage itself and threaded them into `growth_rhs!`, `estimate_closure`
    and `fluctuation_sink!`; derived the Ornstein–Uhlenbeck flow map and increment from a bare
    `relaxation_rate`; and dispatched on the generator's closure type to find the noise amplitude
    (found by the fidelity audit). Decision 23 had already taken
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
    part still lands in the cache's drift slots taken as scratch, HT's take/deposit pattern. The closing `deposit!`
    is `rhs!` into the cache's registers plus the stampers: one evaluation of the physics per closing
    deposit, the same one the scheme's corrector makes. `Propagator` now imports from `Generator` only
    `stage_growth_rates`, `rhs!` and `fluctuation_transition`, nothing from `Observables`, reads no
    `generator.conditions`, and a test pins all of it. The parts — `growth_rhs!`, `estimate_closure`,
    `fluctuation_sink!`, `conditional_sink` — remain readable on their own, for tests and observation;
    no scheme calls them.

    **Measured.** No cost: 297 accepted steps, 0.052 ms, 35.2 KiB on the parcel (0.050 before — each
    parcel verb now reconstructs its own two means, scalar arithmetic); every golden and oracle passes
    unchanged; the stationary step still allocates nothing at the ensemble's scale. 247 tests.

    **What remains of that finding.** Nothing in the scheme. What the audit called the mismatched-intermediate
    class is now unrepresentable in the same sense as HT's: a stage's `t` and its state enter one
    verb together. (§4, §9)

26. **The event location moves beside the step and lands on the closed-form crossing.** *(2026-09)* The
    parcel's crossing of complete evaporation was found by bisecting the step length — up to sixty-four
    Rosenbrock steps per crossing, about forty in practice — from `_crosses` / `_land_on_crossing`
    homed in `ParcelModels`, a module whose docstring said "types", which had to import
    `Propagator.step` to do it, and which the run layer reached through underscore-private names (the
    fidelity audit: a mechanism wearing a types module, against HT's "a mechanism
    wears its job"). It bisected because `step` returned only the landed, clamped radius: the sign
    that locates the crossing was discarded inside the scheme.

    **The change.** `step` returns a third value, the scheme's working variable ``r^2`` at the end of
    the step *before* landing — negative where a phase was carried past zero. `crosses(start,
    squared_radii)` and `land_on_crossing(scheme, state, generator, buffers, cache, t, dt, proposal,
    squared_radii)` live in `Propagator`, beside the step they drive, exported and documented;
    `ParcelModels` holds types only and imports nothing from the numerics. The landing is the Illinois
    iteration — a bracketed secant on ``r^2(\tau)`` over the step length, the bracket ``(0, r_n^2)`` and
    ``(\Delta t, r^2(\Delta t) \le 0)``, to a bracket width of ``10^{-12} \Delta t``, the bisection's
    tolerance. Its first chord is the closed-form crossing of the bare law at frozen supersaturation,

   ```math
   \tau^{*} = -\frac{r_n^2}{(\mathrm{d}r^2/\mathrm{d}t)_n},
   ```

    exact there because ``r^2`` is linear in ``t`` and the scheme integrates a constant right-hand side
    exactly. With the supersaturation varying over the step the
    secant adds evaluations superlinearly. The returned step is always a crossing one, so the landed
    phase is at exactly zero.

    **Measured.** On the coupled glaciation crossing of the reference run, *six* scheme
    evaluations inside the landing (a counting wrapper scheme, from the state at ``t = 137.70\,\mathrm{s}``
    with a ``0.5\,\mathrm{s}`` step) against about forty for the bisection; on the frozen-supersaturation
    oracle, one. The glaciation time of the reference run is decision 23's golden to the last digit,
    ``137.70532408654208\,\mathrm{s}``; the run is 297 accepted steps, ``0.050\,\mathrm{ms}``. Two new exact
    oracles: with ``n_\mathrm{w} = n_\mathrm{i} = 0`` and ``s_\mathrm{w} < 0`` a droplet vanishes at
    ``t^{*} = r_0^2 / (2 A_3 \lvert s \rvert)``, and both `land_on_crossing` on one step and the
    glaciation run reproduce it to ``10^{-12}``. (§4, §9, §12)

27. **The element-type invariant is made true, and tested.** *(2026-09)* §2 and §8 asserted that a run is
    `Float32` or `Float64` throughout and that this was tested; the fidelity audit found it neither
    held nor tested above `growth_rate`: `thermodynamic_parameters` returned `Float64`
    constants whatever the reference state, the ensemble was sampled with `randn` in `Float64` beside
    `T` radii, the ROS34PW1a tableau promoted every parcel stage, the recorders and all three solution
    types were hard `Float64`, and a `Float32` parcel run failed at `sim.state = proposal`.

    **The change.** `T` enters once, as the element type of the `ReferenceThermodynamicState`
    (`element_type(system)`), and flows: `thermodynamic_parameters` returns every number in the
    type of its arguments; `compile_conditions` converts the phases' numbers and the Damköhler multipliers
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
    ``137.70534\,\mathrm{s}`` against ``137.70532\,\mathrm{s}``; the `Float32` KDE closure runs through
    GBGStreamingStatistics unchanged. What this does not do: the DNS rung will need a frame
    (`SimulationDomain`'s role) carrying the storage backend as well as `T`; the reference state is
    that frame's element-type half until then. (§2, §8)

28. **The hygiene pass: guards HT has, stale surfaces, and three run-layer semantics.** *(2026-09)* Three
    themes of the fidelity audit, closed together (2026-09-07).

    *Stale surfaces.* Decision 16 advertised three things never built — a cached growth-rate
    maximum, a `prepare!` verb, a generator closure register — and now carries *(superseded)* notes
    at each, the log being append-only. The §4 table named a `Models` module that does not exist and
    listed `DNS` / `LES` types that are unbuilt; it now names `ParcelModels` / `StochasticModels` and
    points at the roadmap. `CLAUDE.md`'s CI matrix line and `test/runtests.jl`'s header were rewritten
    to what the workflow and the suite are.

    *Guards, each in HT's form — the argument, its value, the remedy.* The constructor a user calls
    validates and nothing below it guesses: `ReferenceThermodynamicState` (positive, finite ``p_0``, ``T_0``),
    `GasPhase` and `CondensedPhase` (finite; ``n, r \ge 0``), the Langevin model types (``N \ge 1``, a
    tracer count of at least two, ``\sigma \ge 0``, ``\tau, \tau_\varepsilon > 0``), the parcel's
    `reltol` / `abstol` (positive, finite), a Langevin `dt` (positive, finite — `Inf` used to pass
    `dt > 0`). `LangevinGenerator` takes its turbulence parameters as named keywords rather than a
    splat, so a misspelt one is refused by the language instead of merged into the conditions and
    missed later as an absent field. `RosenbrockW34` declares `order(::RosenbrockW34) = 3` and the
    controller and initial step take it from the scheme — no fallback, a second parcel scheme cannot
    silently inherit another's exponents (HT's rule for `recommended_cfl`). A step that leaves a
    non-finite state is an error on both rungs, raised *after* the closing deposit so the cache
    stands at the last finite instant (HT's post-deposit blow-up guard). The scheme's `step!` refuses another
    scheme's `IntegratorBuffers`; `deposit!` refuses a tracer-carrying state into a cache built
    without drift slots. What is *not* added: a physical bound on the Langevin `Δt` — that is the
    convergence study of the Langevin step (§12), a defaults decision, not a guard; decision 29 measures what
    bounds it.

    *Run-layer semantics.* A time budget composes with a criterion: `run!(…; t_stop = T)` now
    lands on `T` and *stops there* whatever the callback would say next, where before the next
    `advance!` threw; stopping is still the observation's — the budget is a landing that ends the
    loop, and a hand-run `advance!` at the budget still refuses. `GlaciationCriterion` *warns*
    when it gives up at `t_max` with droplets still present, as HT's `StationarityCriterion` does at
    its cap. A hand-fixed `dt` on the parcel takes the step as given and touches no controller memory
    (`step_factor!` used to run anyway). `StochasticModelRecord` records the clock as it ran, not a nominal
    ``j \cdot \Delta t_\mathrm{save}`` — the stored `t` is now the instant the stored mean was
    reconstructed at. Two run-level forms HT has and CP lacked: `deposit!(sim)` and
    `state_modified!(sim)`, the latter re-depositing and, on the parcel, forgetting the controller's
    memory (`restart!`) and proposing a fresh first step — a hand-written radius no longer leaves
    `sim.dt` stale. The module docstring no longer claims the layer holds no numerics: it holds the
    parcel's acceptance policy and the event-location orchestration. The nonstationary rung's
    "`simulate` reproduces a hand-run loop bitwise" is now tested (it was tested on the other two).
    The injection door (adopt a caller's state at construction) stays deferred: the generator is
    baked to the sample through ``s_{\mathrm{w},\mathrm{inv}}``, so adopting a state means rebuilding
    the generator, a design of its own. (§4, §9)

29. **The nonstationary transition carries the variance exactly; the frozen amplitude was first
    order.** The fidelity audit found that the nSLM's noise amplitude ``b = \sqrt{2\langle s'^2\rangle/\tau}``
    is state-dependent and was frozen over the step from the deposited tracer variance — the
    left-endpoint rule HT's decision 58 warns can collapse an order — and decision 17's Cauchy
    ratios were measured at ``\sigma = 0``, so its order had never been measured.

    **Measured (2026-09-07).** Iterating the scheme's own transition as the mean-field variance
    recursion ``v \to \texttt{decay}^2 v + \texttt{noise}^2`` with no particles, against the variance
    equation's closed form ``v_0 \mathrm{e}^{-2T/\tau_\varepsilon}`` (``\tau = \tau_\varepsilon = 60\,\mathrm{s}``,
    ``T = 60\,\mathrm{s}``): the frozen amplitude drifts by ``+2.7\,\%``, ``+1.34\,\%``, ``+0.67\,\%``,
    ``+0.33\,\%``, ``+0.17\,\%`` at ``\Delta t = 0.8, 0.4, 0.2, 0.1, 0.05\,\mathrm{s}`` — a ratio of ``2.0``
    per halving, *first order* — with the coefficient derived by hand,

   ```math
   \frac{v(T)}{v_0 \mathrm{e}^{-2T/\tau_\varepsilon}} - 1 \approx \frac{2 T \Delta t}{\tau \tau_\varepsilon},
   ```

    (``0.0133`` predicted, ``0.0134`` measured at ``\Delta t = 0.4``). A Monte Carlo of ``10^5`` tracers
    confirms it: ``+1.3\,\% \pm 0.45\,\%`` at ``\Delta t = 0.5``, noise-level at ``0.05``. Over the
    reference run's ``350\,\mathrm{s}`` that is ``0.2\,\%`` at the default ``\Delta t = 0.01`` and ``10\,\%``
    at ``\Delta t = 0.5`` — the bound the Langevin step's convergence study would have run into.

    **The change.** `fluctuation_transition` on the nonstationary closures now sets the increment's
    scale from the variance the step must carry,

   ```math
   \texttt{noise}^2 = \langle s'^2\rangle \bigl(\mathrm{e}^{-2\Delta t/\tau_\varepsilon} - \mathrm{e}^{2\lambda\Delta t}\bigr),
   ```

    which makes the mean-field recursion exact for any step — the same principle as decision 17's
    exact relaxation, applied to the one coefficient that was still explicit. It agrees with the
    frozen amplitude to first order in ``\Delta t`` (so a run at the default step is unchanged to
    ``0.2\,\%`` in the variance), and on the stationary rung the transition is unchanged (there the
    amplitude is a constant and ``\sigma^2(1 - \texttt{decay}^2)`` was already exact). The continuous-time
    coefficient `noise_amplitude` stays, as the SDE's ``b``; the transition no longer freezes it. The
    conditional-rate sink is still integrated explicitly by the scheme's stage combination — the
    variance carried exactly is the sink-free part, as before.

    **Verified.** The recursion test reproduces ``v_0 \mathrm{e}^{-2T/\tau_\varepsilon}`` to ``10^{-12}``
    at ``\Delta t = 0.8`` and ``0.05``; the Monte Carlo oracle now passes at ``\Delta t = 0.5`` where the
    frozen amplitude sat ``1.7\,\%`` high; the nSLM goldens are re-baselined (the default-step values
    move at the ``10^{-4}`` level, as the first-order agreement predicts); every other oracle is
    untouched. (§9)

30. **Documentation craft, adopted from GBGHomogeneousTurbulence with its checks.** *(2026-09)* Two
    themes of the fidelity audit. The findings were a list of habits HT has and this package had not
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
    (all nine converted, §14's incomplete entries completed) — and *no dead references* on the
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

31. **Four decisions the audit found undocumented, now recorded.** *(2026-09)* An audit theme
    and the questions decisions 23 and 30 surfaced. None changes code.

    *The solution types are a deliberate divergence from HT.* HT returns no solution object — a
    run's output is what an observation recorded, and its fields are too large to keep. This
    package's `ParcelSolution`, `StationaryLangevinSolution` and `NonstationaryLangevinSolution`
    are kept on purpose: a 0-D rung's whole output *is* a trajectory of a few numbers per instant,
    the callable interpolant is what the analytic oracles, the cross-model reduction and the papers'
    figures consume, and the parcel's Hermite interpolant in ``r^2`` is exact for the bare law — a
    property no observer could offer. They are built by the observation-first loop (a recording
    callback), so the run layer is HT's; the divergence is in what `simulate` hands back. The DNS
    rung will follow HT: observers, no solution object. *(Withdrawn by decision 33: the solution
    objects were inherited, not chosen; the recorders now offer the interpolant themselves.)*

    *The turbulence parameters live on the Model, not the System.* ``\sigma_{s_\mathrm{w}}``,
    ``\tau_{s_\mathrm{w}}`` and ``\tau_{\varepsilon_{s_\mathrm{w}}}`` describe turbulence a Langevin
    rung *does not resolve* and must assume; they are the closure's parameters, and the DNS rung will
    *compute* them from the resolved flow rather than take them as inputs. The `System` carries what
    every rung shares — the reference state, the phases, the exchange processes — and these are not
    shared across the ladder, so §2's "the System carries the environment" is read as "the
    environment every rung sees". A scenario that *prescribes* turbulence statistics as physics
    (a chamber with measured ``\sigma``, ``\tau``) would argue the other way; if one arrives, a
    `Turbulence` component on the `GasPhase` is the shape, and the Langevin rungs would read it
    instead of their own fields. *(Reversed by decision 40: the chamber is this package's own
    second reference, and the turbulence is now `SupersaturationFluctuations` on the `GasPhase`.)*

    *A completely evaporated droplet does not re-form.* The guard `r > 0 ? rate : 0` in the growth
    kernel — all that is left of ``r_\mathrm{min}`` — says that a phase at zero has nothing to grow
    on. The model's fixed ``n_\mathrm{w}`` reads as a persistent nucleus population, which would argue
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
    — except one finding (the closure estimate as a register the producer computes into), which
    waits on resettable summaries in GBGStreamingStatistics. (§2, §5, §6, §9)

32. **The conditions are one typed struct; a run's facts are the generator's own fields.** *(2026-09)*
    Asked what this package's analogue of HT's `FlowConditions` was, the honest answer was
    "`generator.conditions`, a `NamedTuple`, and it is the least [HT]-shaped object in the package":
    untyped and unnamed, validated only upstream, and mixing three kinds of numbers — the conditions
    proper, the scenario's phase data, and facts derived from the initial state (``s_{\mathrm{w},\mathrm{inv}}``,
    the initial radii) that made the generator "baked to the sample". At the bottom of it was the
    oldest preserved thing in the package: `thermodynamic_parameters` returning the flat tuple the
    pre-refactor `simulate_*` functions took, carried up through `compile_conditions` unchanged.

    **The change.** `Conditions{T, LW, LI}` is a struct — the thermodynamic coefficients in the
    run's element type, the phases' numbers, the edges' laws and multipliers with the sink multipliers folded
    into ``A_2``, and the turbulence parameters (``\sigma``, ``\tau``, ``\tau_\varepsilon``; `NaN` where a
    rung has none, ``\tau_\varepsilon = \infty`` on the stationary rung, which lets one relaxation
    formula serve both — *the turbulence left the struct with decision 40; the relaxation formula
    had a separate stationary method all along*) — with an inner constructor that refuses a non-finite or negative number,
    naming the field and the value, so a hand-built generator is guarded at its own boundary, not
    only at the user's constructor. `Conditions(system; …)` is the compiler; `compile_conditions` and the
    tuple merges are gone. The generators keep the record as a field, as `ResolvedGenerator` keeps
    `FlowConditions`, and carry the facts a run fixes from its initial state as *named fields of
    their own* — `s_w_inv` on both, `r_w_initial` / `r_i_initial` on the parcel's (*the latter two,
    read by nothing, deleted by decision 40*). The observables
    take the invariant as an explicit argument, `mean_s_w(state, t, conditions, s_w_inv)`: nothing
    state-derived hides in a condition any more, and the generator's state-dependence is written
    where it can be seen — which is what an injection door would have to rebuild. Every verb still
    reads `p.A_3_w` as before: the field names are the tuple's, so the change is a type and a
    boundary, not a vocabulary. The function `thermodynamic_parameters` stays as the record's thermodynamic half
    and the oracle for the constitutive numbers.

    The solutions carry `parameters::Conditions` and an `s_w_inv` of their own for now; both go with
    the solutions in decision 33. (§4, §9)

33. **No solution objects: the recorders are the result, `simulate` is a one-line convenience function.** *(2026-09)*
    Asked why the package returned `ParcelSolution`, `StationaryLangevinSolution` and
    `NonstationaryLangevinSolution` when HT returns nothing of the kind, the honest answer was that
    they were the pre-refactor `simulate_*` functions' return values, carried through decisions 15–20
    unexamined and then rationalized as a divergence (decision 31). With them came a train of small
    preserved choices: the `stop_condition::Symbol` and `t_max` keywords, the `fast_condensation_model::Bool`
    selecting a closure the generator already had a type for, `dt_save` as a `simulate` argument
    rather than the recorder's, the solutions' `parameters` field, and `simulate` itself as a verb
    with a docstring per rung — a second entry point beside `Simulation` + `run!`.

    **The change.** The three solution types are gone; `ParcelModels` and `StochasticModels`
    hold the rung types only. The recorders are public and are the result: `ParcelRecord(sim)`
    and `StochasticModelRecord(sim; t_stop, dt_save)` are the packaged recording observations —
    callbacks of `run!` that write the series from the cache and the state (the parcel's every
    accepted instant with its deposited means and growth rates; a Langevin snapshot every `dt_save`,
    the tracers' column `nothing` on the stationary rung, as the cache's slots follow the
    configuration) — and afterwards the recording, readable as series and callable at a time for
    the interpolated state (Hermite in ``r^2``; linear between snapshots). A recorder keeps the run's
    generator for the reconstruction, so `parameters` is `record.generator.conditions` and the
    invariant `record.generator.s_w_inv` — the same objects a hand loop reads. The nonstationary
    rung's closure is the *model's*: `NonstationaryLangevin(…; closure = ConditionalRatesKDE())`,
    `ConditionalRatesLinear()` for the former `fast_condensation_model` — a modelling choice, so it
    lives with the rung, not the run. `simulate(model, system; …)` is one method per rung and one
    line each: assemble a `Simulation` with the rung's keywords, record it, hand the recorder back —
    the parcel under `stop = GlaciationCriterion()` (`nothing` for none) to `t_stop = Inf`, a
    Langevin rung to `t_stop` with `dt_save`. The keyword `t_max` is gone from every signature but the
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
    pins the package is what already pinned it more sharply: the ``r^2`` law, the warm-cloud closed
    form, the ``\Delta r^2`` invariant, the equilibrium radius, the OU statistics, the ``\sigma \to 0``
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
    dimensionless factor that multiplies …* (said explicitly of ``A_2`` and ``A_3``, which are now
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
    initial-instant call, so their own examples collect ``n+1`` values, not ``n``. The entry point of
    the package, `CloudSystem`, had no example at all, and every downstream example opened with an
    undefined `system`; it now carries a runnable one. (§3)

36. **A forced fluctuation field is admissible: `NonstationaryLangevin` accepts `τ_ε_s_w = Inf`.** *(2026-09)*
    The nonstationary rung's constructor demanded a *finite* dissipation time, while `Conditions`
    demanded only a positive one and explicitly allowed `Inf` — and the internals depend on that
    allowance, since `LangevinGenerator` encodes the stationary model's absent dissipation as
    ``\tau_\varepsilon = \infty`` so that one relaxation formula, ``\lambda = -(1/\tau + 1/\tau_\varepsilon)``,
    serves both. The two doors disagreed, and the documentation followed the permissive one: three
    docstrings advertised `Inf` for a forced field, and the constructor threw. Decision 35's reading
    pass found it.

    **The resolution is to relax the constructor, not the documentation.** ``\tau_\varepsilon = \infty``
    is a physically meaningful configuration the machinery already computes correctly — the
    relaxation rate collapses to ``-1/\tau_{s_\mathrm{w}}`` and the variance transition's carried
    factor ``e^{-2\Delta t/\tau_\varepsilon}`` to one, both finite and both distinct from the
    finite-``\tau_\varepsilon`` case. It is *not* the stationary model: there the variance is held
    fixed by construction, whereas here it is free to move and only the turbulent drain is switched
    off, so the growing particles still deplete it through the conditional sink. That isolates
    particle-driven depletion from turbulent decay, which no other configuration does.

    The guard is now `τ_ε_s_w > 0`, matching `Conditions`, and a new oracle pins the limit: without
    particles the tracer variance is *conserved* at ``\tau_\varepsilon = \infty``, the
    ``\sigma^2 e^{-2t/\tau_\varepsilon}`` oracle of decision 29 at its infinite-time limit. Front-door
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
    `ParcelState` and `StochasticModelState` hold it at ``t = 0`` — the same numbers in two encodings.
    Everything else in the system (the reference conditions, the concentrations, the forcing, the
    laws) never appears in a state. The question was whether to decouple an initial condition from
    the system, and the answer is no, for two reasons. The system states the initial cloud in terms
    no model owns — a population, not a mean radius and not `N` samples — and that is what lets one
    specification feed every model; an initial condition written per representation would break
    the package's one capability. And the line between a fixed parameter and an initial condition
    moves with the physics: today ``n`` is fixed, and the day collisions land it evolves, at which
    point a decoupled design would have to migrate ``n`` across an API boundary. Under "the system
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
    reduces a population to the radius of the same water content, ``\langle r^3\rangle^{1/3}`` (the
    single-radius path is kept bitwise — `parcel_radius`); a Langevin model takes the radii as given
    or draws `N_w` copies of the one radius, so `N_w`/`N_i` are optional and consulted only for a
    single radius, and a count that disagrees with the data is refused (`initial_radii`) — the
    counts moved from the models to the run with decision 40. A uniform
    vector reproduces the single radius to the last bit of a run — tested. *Reserved:* a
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
    beside ``\Delta t``. Neither? Then it is an assumption about how the cloud is described, and
    belongs to the `Model`. The rule decides the DNS case as well (§12).

    **The turbulence.** ``\sigma_{s_\mathrm{w}}``, ``\tau_{s_\mathrm{w}}`` and
    ``\tau_{\varepsilon_{s_\mathrm{w}}}`` are what a chamber reports — this package's own second
    reference is a chamber intercomparison — and they sat on `StationaryLangevin` and
    `NonstationaryLangevin`. Decision 39's defence, "an input at one level and an outcome at the
    next is a closure parameter", does not survive its own examples: by that test the initial mean
    supersaturation is a closure parameter of the parcel, since a DNS computes it as the mean of a
    field — and decision 39 rules the other way, reserving the field for the system and lowering
    it. The test detects *level of detail*, and the answer to level of detail is decision 39's own:
    state the datum in the system and let each model lower it. The parcel discards the turbulence
    (well mixed *is* the closure that throws it away); the stationary model consumes ``\sigma`` and
    ``\tau``; the nonstationary one ``\tau`` and ``\tau_\varepsilon``, with ``\sigma`` as the initial
    draw; a DNS will realize a stated ``\sigma``, ``\tau`` through its forcing, or refuse. Three
    symptoms in the code said the same. `Conditions` was `NaN`-padded for the parcel, its
    validation weakened to let `NaN` through; it was the one object compiled from *both* axes; and
    on the nonstationary model `σ_s_w` was read nowhere but the initial draw — an initial condition
    of the air, which decision 39 places in the system. The front page's "the same `system` at two
    levels of description" was, moreover, false: one run was a quiescent cloud, the other a
    turbulent one, and the difference sat in the line that chose the model.

    *Landed:* `SupersaturationFluctuations(; σ_s_w, τ_s_w, τ_ε_s_w = Inf)` in `Systems`, given to
    the `GasPhase` as `turbulence` — `nothing`, the default, is quiescent air, which only the parcel
    can simulate; a Langevin model on it is refused by its constructor with the remedy named. (It
    landed first as a top-level field of `CloudSystem`, for a future DNS forcing to share; the
    owner asked why the fluctuations of the air's supersaturation were not the air's, and they
    are: the spread belongs beside the mean it is the spread of, and the turbulent motion beside
    the updraft, the air's other motion — which is where decision 31 had already said it would go.)
    `Conditions(system)` takes no keywords and holds no turbulence; `LangevinGenerator(system,
    closure, r_w, r_i)` reads the system's and keeps it, in the run's element type, as its own
    field `turbulence` beside `s_w_inv` — no `NaN` anywhere, and the stationary rung's
    ``\tau_\varepsilon = \infty`` is gone with it, its `relaxation_rate` method never having read
    ``\tau_\varepsilon``. The parcel generator's `r_w_initial`/`r_i_initial`, read by nothing but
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
    the tracers in the state, and ``\Delta t``, the tolerances and the random stream on the run.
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
    Nyquist wavenumber ``\pi/\Delta`` is the same on every axis (refused otherwise), with the
    scenario's new `PeriodicBox` (§5, §12) as its extent; the forcing band is in units of the
    shortest side's fundamental and the spectrum's shells in the longest's; `FlowConditions`
    takes a `diffusivity` in place of a Schmidt number (the cloud's ``\varkappa`` is its own number,
    not ``\nu/\mathrm{Sc}``); the schemes subtype this package's `AbstractIntegrator` and extend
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
    energy held by `VarianceController` on the lowest shells, and, when ``\sigma_{s_\mathrm{w}}`` is
    stated, the supersaturation variance held likewise (the paper's "forced ``\sigma``" runs). A DNS
    refuses `SupersaturationFluctuations` (it cannot impose an autocorrelation time) and a Langevin
    model refuses `ForcedTurbulence`, each naming the remedy; `nothing` is still air, which the DNS
    simulates with a zero velocity and no forcing. The bridge is measurement:
    `SupersaturationFluctuations(record::DNSRecord)` gives ``\sigma_{s_\mathrm{w}}`` from the
    field's variance and ``\tau_{s_\mathrm{w}}`` from the Lagrangian autocorrelation along the empty
    tracers, integrated to its first zero crossing — the paper's own workflow, in one line.
    *The particles* are one set: droplets, ice and empty tracers share one `Tracers` (one point set,
    one interpolation scheme, one advection) and one radius array, indexed by population, each
    computational particle carrying a multiplicity ``n V / M`` so that a subsample depletes the
    supersaturation as the whole population would; the numbers default to the physical ``n V``.
    *The step* is the lifted low-storage Runge–Kutta with the radii riding its stages: at every
    stage the supersaturation is interpolated to the particles, each radius takes its growth
    (`dr²dt`, the one growth kernel, landing on zero), and the condensation
    ``-A_2 (4/3)\pi (\rho_\phi/\rho_0) \cdot \mathrm{multiplicity} \cdot \mathrm{d}r^3/\mathrm{d}t / V_\mathrm{cell}``
    is scattered (`anterpolate!`, the adjoint of the gather, weights summing to one) with the
    uniform updraft drive ``A_1 g u_\mathrm{vert}``, transformed, dealiased and added to the
    scalar's right-hand side at that stage — in-stage coupling, the alternative (pushed after the
    step) being first order, which HT measured and rejected for its scalar. The positions move
    after the step on the two endpoint velocities, as HT's tracers do. *The run* is this package's
    `Simulation`: `state` a `DNSState`, `generator` a `DNSGenerator` holding the domain, `buffers`
    a `DNSBuffers`, `controller` the advective-CFL step (bounded also by the longest mode's
    diffusive time and by the fastest growth: no squared radius changes by more than half in a
    step), `rng`; `advance!` steps, deposits the fields, advects, deposits the velocity at the
    particles; `initial_state(DNS(), system; domain, …)` lowers the scenario (velocity seeded at
    the stated ``k`` or adopted, supersaturation uniform at the air's `s_w` with fluctuations of the
    stated spread, particles uniform in the box at the radii the populations give); `DNSRecord`
    stores a snapshot at every multiple of `dt_save` the adaptive step crosses (the field means,
    the mean cubed radii, ``k``, ``\varepsilon``, the supersaturation variance, the supersaturation at
    the tracers, and optionally every particle's radius); `GlaciationCriterion` works unchanged.
    *The oracles* (`test/dns.jl`): the conserved supersaturation combination of the whole box holds
    to ``10^{-7}`` through the coupling (the scatter's weights sum to one and the mean sink is exactly
    the mean-field one; the residual is the ``r^2``-versus-``r^3`` nonlinearity across a stage); in
    still uniform air the DNS reduces to the parcel model (droplet radius to ``10^{-4}``, the ice's
    within a few percent while the field is inhomogeneous around the few ice particles); a forced
    run holds ``k`` to 5 % and ``\sigma_{s_\mathrm{w}}`` to 10 % and yields measured statistics of the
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
    drawn in grams per cubic metre. Ice is counted as spheres of density ``\rho_\mathrm{i}``, the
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

    which `test/water_content.jl` checks to ``10^{-12}`` on the parcel and the Langevin models and to
    ``10^{-6}`` on the DNS, alongside the two contents against numbers formed by hand from the
    densities of water and ice. A missing ``\tfrac{4}{3}\pi``, a radius read as a diameter, or the
    wrong density breaks it at once. The parcel's cost is unchanged at its benchmark. (§9)

44. **The dependencies are taken at their releases, from the fleet's registry.** *(2026-10)* On
    2026-10-21/22 the sibling packages went public and released — GBGPeriodicFields 0.1.1,
    GBGStreamingStatistics 0.1.0, GBGHomogeneousTurbulence 0.1.0 — through a registry of their
    own, [GBGRegistry](https://github.com/GrigorySarnitsky/GBGRegistry), written only by
    GBGCodingTools' `gbg release`. Until then this package took GBGPeriodicFields (PF) and SS from `[sources]` by URL,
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
    approved its staged migration (2026-12-17: "Yes, I approve the order. Implement"). Each stage
    lands here with its check.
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
      `_conditions(system)` reads the reference state, the processes' laws and `rate_scale` → ``\lambda_3``,
      `sink_scale` → ``\lambda_2``, and the updraft; `u_vert` leaves at stage 3, the keyword constructor
      arrives at stage 4). Every number is `Float64` with no element type; the coefficients are
      evaluated from the relations of `Thermodynamics` at the reference state, so
      `thermodynamic_parameters` has no call site in the package and stays for users; the
      multipliers are stored and multiplied in where a coefficient is used, never folded into
      ``A_2`` or ``A_3``; `q_v_0`, `R_a`, `R_v` go. A verb converts the conditions to the state's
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
      relative at the same step counts, the reconstruction's products regrouped as ``\lambda_2 A_2 q``;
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
      the Jacobian's time column becomes the height column, ``\partial f / \partial h``, which the
      scheme multiplies by the updraft; `mean_water_supersaturation` and
      `supersaturation_invariant` take the height in place of the time.
      `ParcelGenerator(conditions, s_w_inv)` is built by `Simulation`, which fixes the invariant from the initial state at
      ``h = 0`` and sets the state's mean to the closed form. `ParcelRecord` records `h`, and
      `record(t)` interpolates it linearly (exact for a steady updraft). `Conditions` keeps
      `u_vert` until the Langevin and DNS states hold it. Check: every case of the parcel's time
      column study (bare and Kelvin, updrafts −0.5 to 5 m/s) against stage 2(b) — bitwise where the
      updraft is a power of two, within 1.2e-11 relative otherwise, every step count unchanged at
      the default tolerances (at ``10^{-9}`` one Kelvin case moves 26572 → 26230, its values within
      4e-13); the fingerprint (the fixed reference runs) and the `Float32` runs bitwise; the parcel benchmark unchanged in time
      (297 steps, 0.055 ms/run), 60.3 → 67.0 KiB/run, the recorded height column; a parcel step
      allocates nothing, before and after, now pinned by a test, and the run-total guard raised from
      64 to 80 KiB for the column; the Jacobian's height column against a finite difference; the
      suite.
    - **Stage 3(b), the Langevin models.** The state becomes the mutable
      `StochasticModelState(droplets, ice, tracers, mean_s_w, h, u_vert)`, the three sets `const`;
      a step lifts `h` by ``u_\mathrm{vert} \Delta t`` and completes the mean of the predictor and of
      the new state by `mean_water_supersaturation(generator, x)`. `rhs!(d, generator, x)` and
      `deposit!(cache, state, generator)` take no time, `rhs!` reading the state's mean; its
      derivatives are the named tuple `(; droplets, ice, tracers)`, which carries no mean.
      `fluctuation_transition(generator, x, t, dt)` reads the tracers' variance off the state at the
      step's start (`var`, as the cache stored it).
      `LangevinGenerator(conditions, turbulence, closure, s_w_inv)` is built by `Simulation`, the
      invariant from the initial state at ``h = 0``.
      The run owns its random stream, a `Random.Xoshiro`: a given one is used and advanced, by
      default a fresh one is seeded from one draw of `Random.default_rng()`, and any other stream is
      refused; `step!` requires `rng`. `StochasticModelRecord` records `h`; the Observables method
      `mean_s_w(state, t, conditions, s_w_inv)` goes, a state holding its own mean. Check: with the
      same explicit `Xoshiro`, the fingerprint's Langevin runs bitwise in still air and within
      1.2e-14 relative at ``u_\mathrm{vert} = 1`` m/s (the accumulated height against
      ``u_\mathrm{vert} t`` from the clock); the `Float32` runs bitwise; the suite. Measured: in
      `Float32` the accumulated height drifts, 6.2e-5 relative after 30 000 steps (6.9 mm in 111 m),
      moving the mean supersaturation by at most 8.4e-7 against the previous commit.
    - **Stage 3(c), the DNS.** `DNSState` becomes mutable, its fields and sets `const`, with
      `mean_s_w`, `h` and `u_vert` beside them. The supersaturation field holds the fluctuation
      ``s_\mathrm{w}'``, its mean (zero) mode zero: it is seeded without a mean, the condensation
      sink loses its mean coefficient before it enters the field's right-hand side, and the uniform
      drive ``A_1 g u_\mathrm{vert}`` is no longer added to it. The mean is the closed form
      `mean_water_supersaturation(generator, x)` at the stage's radii and height
      ``h_n + c_i u_\mathrm{vert} \Delta t`` (the stage fractions ``c_{i+1} = c_i + d_i`` of the
      low-storage tableau) and at the step's end at ``h_n + u_\mathrm{vert} \Delta t``; a particle
      sees the mean plus the fluctuation interpolated to it. The DNS `step!` takes no time; the
      particle `deposit!` keeps `t`, which labels the trails' samples, until the trails are reworked
      (stage 6). `Simulation` computes `s_w_inv` at ``h = 0``, as on the other models, and the run owns
      its `Xoshiro` (the DNS draws from it at the seeding only). `u_vert` leaves `Conditions`, whose
      positional constructor loses its tenth argument; nothing in the package reads the updraft from
      the conditions any more. `DNSRecord` records `h`, the box's mean from the state and the
      fluctuation's variance from the field (no mean left to subtract); the supersaturation recorded
      at a particle is the mean plus the fluctuation there. Fixes a defect of the supersaturation
      forcing, found while specifying this decision (the scalar `VarianceController` held ``\langle s \rangle^2 + \langle s'^2 \rangle``): at
      ``\langle s \rangle = 0.05`` the spread now settles at 0.0199 like at zero mean, witness
      `test/regressions/2026-12-17-dns-variance-controller-holds-the-fluctuation.jl`. Check: after
      every step the state's mean equals the closed form bitwise and the field's mean mode is exactly
      zero (`test/dns.jl`); the budget's residual below ``100 \varepsilon`` in `Float64` and
      `Float32` (measured 5e-18 over 60 steps at ``u_\mathrm{vert} = 1`` m/s, previously held to
      1e-7 by the scheme's order); against the previous commit with the same explicit `Xoshiro`, the
      mean differs by 9e-9 in still and rising air and 2.4e-12 in forced air at zero mean (the
      zero-mode integration against the closed form), the fluctuation's variance by up to 23 % in
      forced, rising air started at a mean of 0.01 (the controller's fix); still air against the parcel as before; the suite.
    - **Stage 4, the renames that change no behaviour**, each its own change: `DiffusionalGrowth`'s
      fields `equilibrium`, `kinetic` become `equilibrium_supersaturation`, `accommodation_factor`
      (the quantities they model), `kinetic_factor` becomes `accommodation_factor`, and
      `KineticCorrection(r_A3)` becomes `AccommodationCorrection(r_A_3)`, after the
      condensation accommodation correction it models and its length ``r_{A_3}``. `Thermodynamics`' 25 names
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
      `PhaseParticles(domain, phase; unwrapped, rng)`; a present phase has ``n > 0``, and the counts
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
      run and is checked (type, grid, tracers against the model, the ``n``/``r`` rule), and on the DNS
      descriptions beside a state replace or add its parts. The DNS's levels ``k``, ``\varepsilon``
      and the variance are the model's; HT's `predicted_stationary_state` is taken (adapted to the
      conditions' ``\nu``) and completes a deferred forcing; a forced field is seeded at HT's peak
      shell 2 at the level its forcing holds, an unforced one starts at rest; a run without the
      supersaturation and without particles carries the velocity alone, the warm-up a cloud is
      later added to. `PeriodicBox` moves to `SimulationDomain`; `SupersaturationFluctuations(record)`
      returns `(; var_s_w, τ_s_w)` for `StationaryLangevin` until stage 5 removes it. Found on the
      way: the previous change's keyword rename was missed in the stochastic forcing's companion
      grid, so any `StochasticOU` threw a `MethodError`; no test reached it, and one does now.
      Check: the 0-D fingerprints (four parcel runs, the stationary model, both nonstationary
      closures, at ``u_\mathrm{vert} = 0`` and 1 m/s) and the `Float32` runs bitwise against stage 3;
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
      absent, the supersaturation budget closed to ``10^{-15}``; at a negligible variance the stationary
      model with the ice absent against the parcel with the droplets alone, to ``10^{-7}`` relative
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
      continued past glaciation with no stop reaches ``5.4 \times 10^{307}`` s and ends with the
      guard's own message).

47. **The parcel's landing stops on its own type, and throws when it cannot close.** *(2026-12-17;
    decision 46, stage 5)* The Illinois iteration of `land_on_crossing` stopped on a bracket of
    ``10^{-12} \Delta t`` in the `Float64` step length. A `Float32` state does not resolve that: the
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
    stage 5)* The tracers sample the air's fluctuation ``s'`` about the mean supersaturation the
    state holds, so their mean ``\langle s' \rangle`` is zero by definition (owner, 2026-11-07: a
    nonzero mean is "a hard error", for the tracers of the stochastic models and the field of the
    DNS; a droplet's or an ice particle's own ``s'`` is not constrained). The conditional sink was
    applied to them as sampled and the noise drawn uncentred, so ``\langle s' \rangle`` wandered: at
    64 tracers it reached ``1.4 \times 10^{-3}`` under the linear closure and
    ``1.7 \times 10^{-3}`` under the kernel closure within 100 s, 7–9 % of the initial spread of 0.02;
    at 256 tracers over 200 s, 0.18 and 0.48 of the tracers' own spread. Now, at every stage, the
    tracers' sink (`fluctuation_sink!`) and their Gaussian increments (drawn by the schemes) enter
    with their sample means over the tracers removed (owner, 2026-12-11: "Yes, per-stage removal.",
    over an end-of-step projection, which would leave the predictor's tracers off-centre where the
    closure is estimated). Centring the increments leaves their sample variance, with ``N - 1`` in
    the denominator, unbiased, so the transition still carries the sink-free variance exactly. The
    stationary model has no tracers and is unchanged. Check: ``|\langle s' \rangle| \le 2.5 \times
    10^{-18}`` after every step of 4 000 (both closures, both schemes, 256 tracers); the witness
    `test/regressions/2026-12-17-nslm-tracers-mean-fluctuation-held-at-zero.jl`, failing before the
    change; the parcel and stationary fingerprints and their `Float32` runs bitwise; under the linear
    closure the droplets and the ice move at round-off (relative ``4 \times 10^{-15}``), its sink being
    linear in ``s'``, and the tracers by the centring (1.4 %). Under the kernel closure the result
    moves beyond the sampling noise: on 8 seeds (256 particles per set, rising at 1 m/s), the mean
    supersaturation at 200 s went from ``0.00898 \pm 0.00035`` to ``0.00787 \pm 0.00134`` (mean ±
    seed-to-seed standard deviation). The wider spread comes from two seeds. In one of them the
    tracers' spread fell to ``10^{-4}``, below the droplets' ``2.3 \times 10^{-4}``, at 80 s, and by
    100 s both had grown back, the droplets' to 0.031, above where they started. In the
    previous code the same seed's tracers did not fall below ``1.2 \times 10^{-3}``. That the
    kernel closure's ratio of particle to tracer density, large in the tracers' tails once the
    particles are spread wider, drives the growth is a hypothesis, not checked.

49. **A Langevin particle whose predictor reaches zero ends the step at zero.** *(2026-12-17; decision
    46, stage 5)* `IFHeun` landed a particle's ``r^2`` on zero at the predictor, where the law gives a
    rate of zero, and the trapezoid then revived it, ``r_n^2 + \tfrac{\Delta t}{2}(F_n + 0)``
    being positive whenever ``r_n^2 > -F_n \Delta t/2``: an evaporating particle survived one step
    more, landing on average a whole step after its crossing, against half a step for `IFEuler`
    (setting a rate to zero abruptly inside a step is the kink this package's own self-guards warn
    against). The propagator knows one thing valid under any growth law, ``r^2 \ge 0``: a particle
    whose predictor reaches zero now ends the step there, and one whose corrected ``r^2`` would pass zero
    lands on it, as before (owner, 2026-12-15: "Yes."). A particle predicted to vanish that would
    have survived, its supersaturation turning positive within the step, is removed: the cost of the
    rule. Check: dilute droplets at a frozen supersaturation (a constant rate, the exact crossing
    ``t^* = r_0^2/|F|``, 500 random starts) now land in ``[0, 1) \Delta t`` after ``t^*``, mean
    ``0.50 \Delta t``, under both schemes (`IFHeun` was in ``[0.5, 1.5] \Delta t``, mean
    ``1.00 \Delta t``), in `test/propagator.jl`; the order tests unchanged (Heun's Cauchy ratio in
    ``(3, 6)``, Euler's in ``(1.5, 3)``); the parcel fingerprints bitwise; the Langevin fingerprints move
    only where a droplet evaporates (the radii by up to 1.7 %, 1.9 % in the `Float32` run, the mean
    supersaturation by at most ``4 \times 10^{-6}`` relative); the suite.

50. **The Heun corrector rescales the noise for the variance the sink drains within the step.** *(2026-12-17;
    decision 46, stage 5)* The nonstationary model's increment is scaled by the tracers' variance
    ``V_n`` at the step's start, carried exactly across the step without the sink (decision 29). The
    conditional sink drains the variance within the step, and a scale frozen at the start made
    `IFHeun` first order in the variance. `noise_correction(generator, state, drift, t, dt)` gives the
    factor ``c = \sqrt{1 + \kappa/2}``, ``\kappa = \mathrm{E}[V^*]/(V_n \mathrm{e}^{-2\Delta t/\tau_\varepsilon}) - 1``,
    ``\mathrm{E}[V^*] = \operatorname{var}(\alpha(s' + \Delta t G)) + \texttt{noise}^2`` the
    predictor's expected variance over the tracers given the step's start, and the corrector's
    increment is ``c \eta`` in place of the predictor's ``\eta`` (``c = 1`` on the stationary model, with
    no sink, and with ``V_n = 0``). `IFHeun` keeps its increments in the workspace's `noise` arrays, which
    it now allocates too. Two other forms were measured and excluded in the design: normalizing by the
    predictor's sample variance converges to the Stratonovich process, inflating the variance at any
    step, and normalizing by ``V_n`` alone counts the ``\tau_\varepsilon`` decay twice. Check: the expected
    variance recursion of a linear sink ``G = -k s'`` on 16 tracers (``\tau = \tau_\varepsilon = 1`` s,
    ``k = 0.5`` s``^{-1}``, ``T = 2`` s), its closed form ``\mathrm{e}^{-2(k + 1/\tau_\varepsilon)T}``, fed the
    package's ``\alpha``, noise and ``c``: errors 0.1006, 0.0287, 0.0077, 0.0020 at
    ``\Delta t = 0.2 \dots 0.025`` s (orders 1.81, 1.90, 1.94), against first order frozen at ``c = 1``; no
    sink gives ``c = 1`` to round-off, ``V_n = 0`` exactly (all in `test/propagator.jl`). On the package's own
    step with the linear closure and coupled noise (12 seeds, a strong sink: 50 droplets per cm³,
    ``\tau = 10`` s), the Cauchy differences of the tracers' variance at 16 s fell from 27 %, 12 %, 5.6 %,
    2.7 %, 1.3 % of it (ratios 2.1) to 2.9 %, 0.48 %, 0.15 % (ratios 6.0, 3.2), below that within the
    seeds' noise. The parcel and stationary fingerprints and their `Float32` runs bitwise; the
    nonstationary ones move by up to ``10^{-3}`` relative (`Float32`: ``7 \times 10^{-4}``); a step allocates
    nothing; the suite.

51. **The nonstationary closures are built from the law the particles grow by.** *(2026-12-17;
    decision 46, stage 5)* Both closures built the condensation rate from the uncorrected law,
    ``4\pi (\rho_\phi/\rho_0) A_3 n r (\langle s \rangle + s')``: the multiplier ``\lambda_3`` and any
    composed law (an accommodation or Köhler correction) were dropped, so the sink on the
    fluctuations disagreed with what the particles took from the vapour (at ``\lambda_3 = 2.5`` the
    linear slope was ``1/2.5`` of it). A particle's condensation rate is now its own mass rate,
    ``C_\phi = 2\pi (\rho_\phi/\rho_0) n_\phi r\, \mathrm{d}r^2/\mathrm{d}t``, with
    ``\mathrm{d}r^2/\mathrm{d}t`` the generator's composed, scaled law at the supersaturation the
    particle sees. The linear closure regresses these rates on the fluctuations; the kernel closure
    accumulates the (fluctuation, rate) pairs in its joint histograms, in place of the (fluctuation,
    radius) pairs, and takes
    ``\langle C_\phi' \mid s' \rangle = (f_\phi/f) \langle C_\phi \mid s' \rangle - \langle C_\phi \rangle``.
    That last is a choice: a composed law is not linear in ``s``, so the
    conditional mean radius times the law at the query point, the previous form, has no
    counterpart; the conditional mean of the rates is exact for any law in the histogram's power
    sums, and differs from the previous form under the uncorrected law at the order of the kernel's
    smoothing in ``s'``. Check: the witness
    `test/regressions/2026-12-17-nslm-closures-use-the-particles-own-law.jl` (the uncorrected law at
    ``\lambda_3 = 1`` and ``2.5``, an accommodation law at ``2.5``; the linear slope equal to the
    regression of the particles' own rates to ``10^{-12}``, the kernel estimate within 2 % of that line
    in the bulk), 10 of its 15 checks failing before the change; the parcel and stationary
    fingerprints bitwise; under the linear closure the uncorrected law moves at round-off
    (``3.5 \times 10^{-15}``); under the kernel closure the fingerprints' mean supersaturation by up to
    1.4 %; the suite.

52. **`GlaciationCriterion` tests glaciation and returns `true` when the cloud is glaciated.**
    *(2026-12-17; decision 46, stage 5; owner, 2026-12-16: "let it return true when it is
    glaciated.")* `GlaciationCriterion(; ice_fraction)` (required, in ``(0, 1]``) replaces
    `GlaciationCriterion(; t_max)`: `glaciated(sim)` is `true` once no liquid water is left or the
    ice fraction ``\mathrm{IWC}/(\mathrm{LWC} + \mathrm{IWC})`` has reached the threshold, and a run to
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
    radii zero, the refusals (a threshold outside ``(0, 1]``, a run without droplets, the criterion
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
    check; the dealias cutoff and the two band limits, ``f (N/2)(2\pi/L)`` in place of
    ``f \pi/\Delta``; the uniform seeding of positions, one side for every axis; the forcing band in
    units of ``2\pi/L``, not the shortest side's; the stochastic forcing's companion grid, a cube;
    ``\varepsilon``'s ``L`` and the spectrum's shell width ``2\pi/L``. HT's other changes since the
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
    `AB(j)` on the ``j`` samples present, uncorrected (before, the start was corrected by `ABM(j)`).
    Forward Euler's first step then makes a local error of second order, and full steps from the
    start leave a global error of second order whatever ``k``. The `DNS` model's
    `shortened_first_steps` (HT's setting and bound, `_startup_bound` at its commit 1d7dc35d,
    adapted) takes the first step as ``\tau(\Delta t/\tau)^{q/2}``, with ``\Delta t`` the step the other
    bounds give and ``q = \min(k, p, m + 2)`` (``p`` the field scheme's order, now declared by
    `order(IFLowStorageRK3) = 3` and `order(IFLowStorageRK4) = 4`, ``m`` the interpolant's
    smoothness), then lets each step grow by HT's factor (2 through order 5) over the one before,
    read off the trail's own times. Three points depart from HT, each forced by the scheme: the
    exponent ``q/2``, not HT's ``p/3``, which assumes a corrected first step of local error of third
    order; the default `true`, as the start's error enters the coupled state; ``\tau`` the smaller of
    the Kolmogorov time ``\sqrt{\nu/\varepsilon}`` and the phase relaxation time of the mean
    supersaturation, which still sets a time in air at rest (this choice of ``\tau`` is mine and
    unmeasured). A hand-given `dt` is refused while the trails hold fewer than ``k`` samples and taken
    as given afterwards (HT refuses it for the whole run). The values move: the DNS runs take
    different steps and different positions. Check: `test/dns_fields.jl`, the tracers' oracles for
    `AB(1)`–`AB(4)` (exact uniform advection) and the order in an oscillating uniform flow whose
    acceleration is not zero at the start: full steps from the start converge at second order for
    `AB(3)` and `AB(4)` (ratios 3.5–4.5 per halving), the shortened start at third and fourth
    (measured slopes 3.1 and 4.0 from 16 to 512 steps); `test/dns.jl`, the first step against
    ``\tau(\Delta t/\tau)^{3/2}`` with the phase relaxation time from an independent central difference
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
    by the particle deposit). Through a step ``t_n \to t_n + \Delta t``: (1) the velocity and ``s_\text{w}``
    at a particle are the polynomials through its last ``J = \min(k, \text{samples})`` samples; (2) the
    squared radii ride the field scheme's 2N recursion with its ``(a_i, b_i)``, at the ``s_\text{w}``
    extrapolated to each stage's time (`particle_growth_rates!`), and a stage value that would pass
    zero lands on zero with its accumulator entry cleared; (3) between consecutive stages each
    particle's ``\lambda_2 A_2 \tfrac{4}{3}\pi(\rho/\rho_0) m \Delta(r^3)`` is scattered at the midpoint of
    its two extrapolated positions and summed into the step's depletion ``D``
    (`add_supersaturation_depletion!`, the cache's scalar array as its working storage); the scheme
    advances ``s' + D``, whose equation carries no condensation term but the explicit
    ``(\varkappa\kappa^2 - A)\hat D`` (`add_depletion_linear_term!`), and the fluctuation at a stage and at
    the end is the sum less ``D``; (4) `advect!` moves the positions by AB(k), the end of the same
    extrapolation; (5) the deposit samples the new fields at the new positions. Over a step the
    field loses exactly the water the particles gained. The generator holds no per-particle
    storage (`s_at_particles`, `growth_rates`, `condensation` and the sink field go, and with them
    `supersaturation_at_particles`); the buffers hold `PhaseBuffers` per phase and the two spectral
    fields. The step's bound loses the per-particle cap (half a squared radius per step) and gains
    the phase relaxation term: ``\Delta t`` times the phase relaxation rate of the mean at most ``z_k``, the
    length of AB(k)'s stability interval on the negative real axis (2, 1, 6/11, 3/10 for ``k`` = 1–4;
    computed for 5–8). Two choices are mine: the verb `add_supersaturation_depletion!` takes, beyond
    the target's signature, the per-particle working storage of the scattered weights (the
    buffers' `growth_rate`, free once consumed) and the two field arrays it works in, as keywords;
    the traversals stay in `DNSBuffers` (the target moves them to the `Simulation`, a separate
    change). The values move: every DNS run with particles. Measured on a forced 16³ case (2 cm,
    ``k = 4\times10^{-3}`` m²/s², 160 droplets, 4 ice particles, self-convergence at ``t = 0.12`` s against
    ``\Delta t/64``, CFL 0.06–0.5): AB(1) first order in every quantity; AB(2) second; AB(3) with
    `IFLowStorageRK3` and `CatmullRom` 2.8–3.0 in ``r^2``, positions, ``\hat s'`` and the mean; AB(4) with
    `IFLowStorageRK4` and `LalescuSpline(6)` 3.8–4.1 in ``r^2`` and 3.4–3.8 in the positions, ``\hat s'`` 3.9 falling to 3.1
    at the finest step (the midpoint placement's second order, as the toy showed below CFL about
    0.05); AB(3) with the ``C^0`` `LagrangeSpline(4)` 2.7–3 falling to 2.05 in the positions at the
    finest step (its cap ``m + 2 = 2``). In still air at the default step (the diffusive bound, 0.5 s
    on the 2 cm box) the supersaturation at an ice particle is ``-5.6\times10^{-4}`` against a converged
    ``-9.5\times10^{-5}``, and a droplet far from the ice grows where it should shrink: the modes between
    close particles, which the target leaves to `max_dt`; at `max_dt` = 20 ms it is within 0.3 %,
    and both couplings converge to the same values (to ``10^{-4}`` at 5 ms). Check: `test/dns.jl` —
    without the sink (``\lambda_2 = 0``) the closed form ``r^2 = r_0^2 + 2A_3 s t`` at every ``k`` to
    ``10^{-12}``; a stage's depletion whose box mean is ``\lambda_2 A_2 \Delta q`` of the mixing ratios to
    ``10^{-12}``, with seven particles vanishing, its mean dropped; the linear term against the
    Laplacian; each stored ``z_k`` checked on the scheme's recurrence; AB(3) converging at third order
    (ratios 7.9 per halving in ``r^2`` and ``\hat s'``) and AB(1) at first (2.4); the subsample test at
    `max_dt` = 20 ms; the rest of the DNS tests unchanged; the suite; the docs build.

58. **No records and no `simulate`: a run produces what its callback collects; `t_stop` leaves
    `advance!` and `run!`; HT's `every_steps` and `every_time` come in.** *(2026-12-17; the target
    architecture, stage 7)* Following HT, which ships no records ("Let's drop the records completely
    and follow HT", owner, 2026-11-10), `ParcelRecord`, `LangevinRecord`, `DNSRecord` and every
    `simulate` method go, and with them the interpolants `record(t)` (Hermite in ``r^2`` on the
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
    ``2\times10^{-32}``); the tests of the interpolants went with them, the comparisons at a time
    landing the parcel on it by hand, and the 2026-09-04 witness now pins the reconstruction of the
    mean from the state's radii. What moved: no run's numbers. The bench: 296 steps (the "297"
    quoted since decision 23 counted the record's observations, one more than the steps),
    0.057 → 0.048 ms/run, 65.6 → 0.6 KiB/run, the glaciation time ``\tau_\mathrm{gl}`` = 137.7053240865416 s unchanged.
    Check: the suite; the docs build; the front page run (the parcel's glaciation at 137.7 s; 0.476
    and 0.123 of the droplets growing at 0 and 100 s; the resumed run to glaciation; the DNS block
    at 16³ for 0.5 s). A finding for the owner, not acted on: `cfl_timestep`'s bound
    ``z_k \tau_\mathrm{phase}`` (decision 57) is not a stability bound in still air — a hand step of
    ``0.6 z_k \tau_\mathrm{phase}`` is unstable at 16³ with AB(1), and ``0.8`` with AB(3), while 8³ is
    stable to ``0.8``; the grid, not the particles per cell, moves the threshold, which points at the
    explicit linear term of the depletion at ``\varkappa \kappa_\mathrm{max}^2 \Delta t \gg 1``.

59. **The traversals are the run's.** *(2026-12-17; the target architecture,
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
    *(2026-12-17; the target architecture, stage 7)* HDF5 becomes a weak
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
    ``\langle C_\text{w}' \mid s_\text{w}' \rangle``, ``\langle C_\text{i}' \mid s_\text{w}' \rangle``
    at every droplet, ice particle and tracer, unweighted, from one closure estimate at the deposited
    state (`conditional_condensation_rate_at_droplets(cache)` and its five siblings; an absent phase's
    rate is zero, the estimate's). The step forms the sink
    ``-\lambda_{2,\text{w}} A_{2,\text{w}} \langle C_\text{w}' \mid s_\text{w}' \rangle - \lambda_{2,\text{i}} A_{2,\text{i}} \langle C_\text{i}' \mid s_\text{w}' \rangle``
    from them with `fluctuation_sink!(d, generator, condensation_rates, deposition_rates)` into a new
    `sink` array of `LangevinBuffers`, and `rhs!` (now returning `nothing`) forms the predictor's sink
    by the same expression. The estimates carry no coefficients: `KDEConditionalRates` and
    `LinearConditionalRates` lose `A_2_w`, `A_2_i` (the conditions' ``\lambda_2 A_2``), `conditional_sink`
    gives way to the two rates `conditional_condensation_rate(closure, s)` and
    `conditional_deposition_rate(closure, s)`, and `empty_closure` goes with the cache's closure
    entry. Removed from the API: `mean_s_w(cache)`, `mean_s_i(cache)`, `mean_cubed_radius(cache, set)`,
    `tracer_variance`, `fluctuation_drift`, `conditional_rates`, `conditional_sink`, `empty_closure`.
    What moved: no parcel run, no stationary run, no run under the kernel closure (bitwise, `Float64`
    and `Float32`, with and without ice); under the linear closure the sink is now the sum of
    ``\lambda_2 A_2 \cdot (\text{slope} \cdot s)`` where it was ``(\sum \lambda_2 A_2 \text{slope}) \cdot s``, the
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
    ``s'`` at the droplets, the ice and the tracers, and the growth rates of the droplets and the ice.
    None is added. The newest sample of a trail of ``s_w`` (decision 57) is the fluctuation interpolated
    at the particle plus the state's mean, so ``s'`` there would repeat it; no step reads the growth
    rates; ``s'`` at the tracers is `interpolate_at_particles!` on
    `water_supersaturation_fluctuation_physical(cache)`, as the `ParticleTrail` example does. The rule
    is decision 65's: a cache holds what the next step reads and nothing the state holds. The owner
    chose this over storing the tracers' ``s'`` alone (one more interpolation per step on every run with
    tracers) or all five. What moved: nothing; the code had none of them. Check: the docs build.

69. **Sections 1–12 describe the target architecture as built.** *(2026-12-17; owner's request)*
    Until now §1–12 described the design this package started from: a `CloudSystem` graph of
    phases and processes compiled for each model, records, the old run keywords; decision 46
    replaced it in the code, stage by stage, and only the log followed. They are written anew from
    the target the code was migrated to, not edited from the old text, so that the earlier design
    leaves no trace in the description: the physics and its assumptions (§1); the conditions, the
    descriptions and the model value (§2); the modules and how HT's code is merged (§4); the five
    roles, each its own section (§5–9); the checks (§10); the relations between models (§11); what
    is open (§12). The conventions (§3) stay as they were, with the naming policy and the export
    rule added; the decision log and the references stay, the log's section numbers being those of
    the document when each entry was written. The figure `architecture-ladder.svg` is no longer
    embedded. Two rulings of the same day are recorded in §12: `Float32` runs are exploratory and a
    publishable run is `Float64`, so the height's round-off in `Float32` is accepted, not fixed; and
    the Langevin models' step and its stability are studied after the release. What moved: nothing
    in the code. Check: the docs build.

70. **The DNS's depletion is diffused exactly.** *(2026-12-17; owner's approval)* The step's
    depletion ``\hat D`` (decision 57) is the supersaturation the condensation took since the step's
    start. The scheme advances ``\Sigma = \hat s' + \hat D`` under HT's integrating factor, which
    integrates ``\Sigma``'s diffusion exactly; ``\hat D``'s own diffusion was added back as an explicit
    term ``(\varkappa\kappa^2 - A)\hat D`` in the right-hand side (`add_depletion_linear_term!`), and
    the water taken was summed into ``\hat D`` undiffused (`add_supersaturation_depletion!`). At a mode
    with ``\lambda\Delta t \gg 1``, ``\lambda = \varkappa\kappa^2``, an explicit term cannot follow
    the decay: on one mode at a constant rate the scheme leaves about ``\lambda\Delta t`` times the
    exact fluctuation. In still air at the default step (the diffusive bound) the modes between
    nearby particles are of that kind, and the supersaturation at an ice particle came out seven
    times its converged value, with a droplet far from the ice growing. The two verbs are replaced
    by one, `advance_supersaturation_depletion!(depletion, generator, domain, δt; …)`: over each
    interval between consecutive stages it carries ``\hat D`` by the fluctuation's own linear flow and
    adds the water taken weighted by ``\varphi_1(z) = (e^z - 1)/z``, ``z = (A - \varkappa\kappa^2)\delta``,
    the exact integral at a rate constant over the interval (§8, step 3); the explicit term is gone.
    A form taking the rate linear over the interval (``\varphi_2``, with the rate at the interval's
    start scattered too) was built and measured first: third order on a resolved mode where
    ``\varphi_1`` is second, but in the coupled order test the two give the same errors, and its
    second scatter per stage cost 72 % per step; it was not kept.
    What moved: at the default still-air step (the subsample case of `test/dns.jl`, 5 steps to
    1.046 s) the supersaturation at the first ice particle is ``-9.73 \times 10^{-5}`` against
    ``-6.65 \times 10^{-4}`` before and ``-9.52 \times 10^{-5}`` converged, and every droplet shrinks; that
    test now runs at the default step, no longer at `max_dt` = 20 ms. The coupled order test is
    unchanged (`AB(3)` ratios 7.94 and 7.92 per halving, `AB(1)` 2.44 and 6.72). The hand-step scan
    of §12 (still air, 16³ over 2 cm, droplets of 10 µm at ``s_\mathrm{w} = 0.01``, 300 steps) moved:
    at ``n_\mathrm{w} = 10^8\,\mathrm{m}^{-3}`` `AB(1)` and `AB(2)` were unstable from ``\alpha = 0.2``
    and are stable to 0.5, `AB(3)` was unstable at every ``\alpha`` tried and is stable to 0.85, but
    `AB(4)` (with `IFLowStorageRK4`), stable to 0.75 before, is unstable from 0.6; at
    ``10^9\,\mathrm{m}^{-3}`` `AB(1)`, unstable at 0.5 before, is stable to it, and `AB(3)` goes
    unstable from 0.85 against 0.65. The cost: 23.4 ms per step against
    22.9 at 32³ with 20 000 droplets and 200 ice particles, 238 ms against 234 at 64³ with 200 000
    and 2000 (forced flow, 1 ms steps, median). Check: the new oracle that the verb advances each
    mode as ``e^z\hat D + \varphi_1(z)\Delta\hat D``, with ``z`` from ``-1.3`` to ``-250`` (``10^{-12}`` relative);
    ``\varphi_1`` against `BigFloat`, within one unit in the last place in `Float32` and `Float64`;
    the DNS tests; the suite; the docs build.

71. **Still air is the user's `max_dt`.** *(2026-12-18; owner's ruling)* In a dense cloud in
    still air the step went unstable short of its bound ``\Delta t \le z_k \tau_\mathrm{phase}``
    (decision 57; §12 as of decision 70). The cause was found, and with it the suspect of §12
    dropped. Each test was run on 16³ over 2 cm with droplets of 10 µm at
    ``n_\mathrm{w} = 10^9\,\mathrm{m}^{-3}``, starting at ``s_\mathrm{w} = 0.01``, for 300 steps given by
    hand at a fraction ``\alpha`` of the bound.
    - **The mean alone.** With no water put into the field every `AB(k)` is stable to
      ``\alpha = 0.95``, so the bound is right for the mean and the field's feedback is the cause.
    - **Lattice against random positions.** On a lattice of ``20^3`` or ``16^3`` particles the step is
      as stable as the mean's; at the same count placed at random, `AB(3)` goes unstable from
      ``0.8`` and `AB(4)` from ``0.7``.
    - **The particle's own deposit is not the cause.** A model of one particle with its own
      deposit is stable at the physical multiplicity; it explains only multiplicities of 64 and
      more, where every droplet evaporates.
    - **The cause.** The sink the particles exert through the field is
      ``C = \Phi^\mathsf{H}\Phi/(N\tau_\mathrm{phase})``, with ``\Phi`` the gather of each kept mode at
      each particle and its adjoint the scatter. Its largest eigenvalue is ``1/\tau_\mathrm{phase}``
      on a lattice, and ``1.57/\tau_\mathrm{phase}`` for 8000 random particles (``3.56`` for 1000,
      ``11.5`` for 125); groups of nearby particles deplete faster than the mean.
    - **The exact map agrees.** The exact linearized step (the last ``k`` vectors of the 619 kept
      modes) reproduces the measured thresholds for 8000 particles, ``0.99``, ``0.95``, ``0.80`` and
      ``0.70`` for `AB(1)`–`AB(4)`, and for 1000. The one disagreement is 125 particles under
      `AB(1)`, unstable in the map at ``0.5`` where the run decays; there the run ends far from the
      state it was linearized about.

    A bound from ``\lambda_{\max}(C)``, found by power iteration with the step's own gather and
    scatter, was measured and not taken. An iteration costs 2.8, 6.4 and 61 ms at 16³, 32³ and 64³
    with 8000, 20 000 and 200 000 particles, and 13 to 27 iterations bring it within 5 % (from
    below). The owner ruled that still air is the user's: `max_dt`, documented in the `DNS`
    docstring with the measured case and the check of halving it. What moved: nothing in the code;
    the `DNS` and `CFLStep` docstrings, §8's step size, and §12, which no longer lists it. Check:
    the docs build; the suite.

72. **The retired figure is gone; the projectors and the bursts are after the release.**
    *(2026-12-18; owner's ruling)* Decision 69 stopped embedding `architecture-ladder.svg` but left
    the file in `docs/`, copied into every build, and listed it in §12 as owed. It drew the retired
    picture: one system under a ladder of models. A description written from the target carries no
    figure of the design it replaced, so the file is deleted, with its copy in `docs/make.jl` and
    its line in `.gitignore`. The owner ruled the same day that the projectors of §11, with the
    cross-model checks of their limits, and the kernel closure's bursts are taken up after the
    release; §12 lists them there, and nothing is left under "Owed before the release". What
    moved: nothing in the code. Check: the docs build.

73. **Where the code departs from the target, recorded.** *(2026-12-18; owner's approval)* A
    sweep of the target's statement of the models and the schemes against the code found departures no entry had recorded. Each
    is kept, for the reason given; none changes behaviour.
    - The DNS `step!(scheme, state, generator, buffers, cache, dt; droplet_traversal,
      ice_traversal)` takes no `domain`, where the target has it gain one. The domain is the
      model's (decision 62) and the step reads `generator.model.domain`; an argument would state
      it a second time. `advect!` and the field `deposit!` keep HT's `domain`.
    - The DNS particle `deposit!(cache, state, generator, t; …)` keeps `t`, which decision 46,
      stage 3(c) kept "until the trails are reworked (stage 6)" and no entry since settled. The
      trails date each sample by its time, and `AB(k)`'s weights divide by the differences of the
      sample times, uneven under the CFL step, so the sample needs its time.
    - The run's internal `Clock` keeps HT's field `time`, where the target's naming policy gives
      `t`: no user reads the field (`current_time(sim)` is the reading), so the policy's purpose,
      short names left free for the user, is not at stake.
    - `LangevinBuffers(predictor, noise, rhs, sink)` orders its fields so, where the target has
      (predictor, rhs, noise); `sink` is decision 65's. The order is the constructor's only.
    - `LangevinState{Tr, W, I, T}` has a fourth parameter, where the target has three: it types the
      mean, the height and the updraft, which a concrete state needs.
    - On the parcel the run advances the cache's epoch when it accepts a step, not `step!`: a
      rejected step is undone and retried from the same cache, which must stay current for it.
    - One `Simulation` method serves both Langevin models (`model::LangevinModel`), where the
      target has one per model type; what differs between them is dispatched below it
      (`_langevin_air`, `_particle_fluctuations`, `_tracer_sample`, `_matching_tracers`).
    - `advect!` reads no interpolation scheme and no velocity field, where the target has it
      read both: under `AB(k)` the positions move by the trail's samples alone (decision 56), which
      the particle `deposit!` interpolated.

    What moved: nothing in the code. Check: the docs build.

74. **`predicted_stationary_state` takes `k`, `ε` and `ν`.** *(2026-12-18; owner's approval)* The
    target merges HT's prediction with HT's signature and its keywords spelt as symbols by the
    naming policy, `predicted_stationary_state(domain; velocity_forcing, k = nothing, ε = nothing,
    κ_max_η = nothing, ν)`, `velocity_forcing` and `ν` required. The code kept HT's words
    `kinetic_energy`, `dissipation` and `viscosity`; it now takes `k`, `ε` and `ν`, the names the
    `DNS` model already uses for the same levels. HT's body is kept as the internal
    `_predicted_stationary_state`, in HT's words. HT's `κ_max_η` is not taken. HT accepts at most
    one of `κ_max_η` and `viscosity`, solving ``\nu`` from the resolution when it is given. With `ν`
    required, as the target has it and as the conditions fix it on a run, a given `κ_max_η` could
    only be refused, so the keyword would be dead; the returned `κ_max_η` stays. Check: a new test
    in `test/dns.jl` (`k` and `ε` give each other back to ``10^{-10}``; both given, or `ν` left out,
    is refused), the suite and the docs build.

75. **The condition at ``r = 0`` is the law's.** *(2026-12-18; owner's ruling of 2026-12-14, approval
    of the change)* The owner ruled that "the branching condition should be part of the growth
    law, not defined and treated explicitly anywhere else"; the code kept it in `Generator`, in the
    kernel `dr²dt` (`r > 0 ? λ_3 g : 0`) and again in the Jacobian's partials, while
    `Processes.growth_rate` returned ``2A_3 s`` at ``r = 0``. Now `growth_rate(law, A_3, s, r)` is zero
    at ``r = 0``, and the law's derivatives move to `Processes` with it (`∂s_growth_rate`,
    `∂r²_growth_rate`, both zero at ``r = 0``), since the Jacobian's guard was the same condition. The
    law's rate for ``r > 0`` continued past zero is the internal `continued_growth_rate`, which only
    the parcel's `stage_growth_rates` calls, for a phase present at the step's start: the trial
    ``r^2`` it carries through zero is the event function of the crossing (§8). `Generator` keeps no
    test on a radius but that presence. What moved: nothing for the bare law. The parcel
    benchmark is identical (296 steps, 0.050–0.051 ms/run, 0.5 KiB/run, the tolerance sweep to
    the last digit printed), and the SLM, the nSLM under the kernel closure and the DNS are
    bitwise identical. A law with corrections and ``\lambda_3 \ne 1`` rounds its Jacobian entry
    ``\partial f/\partial r^2`` differently (``k (a/b)`` for ``(k a)/b``); its parcel run drifts
    within the tolerance, by ``7\times10^{-7}`` in the time after 300 steps. Check: new tests in
    `test/processes.jl`, the suite, the benchmark and the docs build.

76. **`deposit!` lives in `Propagator`, for every model.** *(2026-12-18; owner's ruling: "It should
    be in the same place for every model.", and approval)* The function, its docstring and the
    parcel's and the Langevin models' methods were in `Generator`; the DNS's three methods were in
    `Propagator`, extending it. HT keeps every `deposit!` with its schemes (`Propagator`, the
    particle form in `ParticlePropagator`), and the target moves the closing `deposit!` there.
    All five methods are now in `Propagator`. The parcel's moved unchanged: it stores
    `growth_rates(generator, state)` and `growth_jacobian(generator, state)`, whole values at the
    state. The Langevin method evaluated the generator's parts inline (the conditions'
    ``A_4``, `mean_ice_supersaturation`, `growth_rhs!`, `estimate_closure`), which decision 25 keeps
    out of `Propagator`; that work is now the new `Generator` verb
    `growth_and_conditional_rates!(growth, rates, generator, state)`, writing into the arrays the
    cache hands out, and the deposit takes them, calls it and stamps them. A deposit evaluates
    nothing itself on any model, and the decision-25 tests hold unchanged. What moved: nothing.
    The parcel, both Langevin models and the DNS are bitwise identical to the commit before, a
    corrected law included, and the parcel benchmark is unchanged (296 steps, 0.05 ms/run,
    0.5 KiB/run). Check: `test/propagator.jl` now pins `deposit!` to `Propagator` and absent from
    `Generator`, the suite and the docs build.

77. **HT followed to `68433470`.** *(2026-12-19; owner: "Do 2 and 3.")* The DNS was lifted
    from HT at `e11008fb`; HT has since made 67 commits to its sources (2026-12-14 to 18). Read
    with the docstrings and line numbers stripped from the syntax tree, three change code: HT's
    `ResolvedFields` takes the forcing states as keywords (not taken: `DNSState` has no optional
    positional arguments), its `Tracers` refuses the spectral interpolation schemes `DirectDFT` and
    `NUFFT` (taken: the `DNS` model's constructor refuses them with HT's message, where before the
    run failed in `Simulation` with a bare `MethodError`; witness
    `2026-12-19-dns-refuses-spectral-interpolation.jl`), and a `Forcing` message says "the domain
    side" (taken). The rest is HT's documentation review, taken where our text still held HT's
    (84 passages word for word, about 30 by hand) and adapted to this package's vocabulary and
    fields; what describes what this package does not have (`ABM`, `TrajectoryHeun`, `IFSSPRK3`,
    the field `IFHeun`, `Tracers`, `ParticleTracking`, HT's `Simulation`) is not taken. HT's
    decision 125 (the interpolation error sets a floor under the trajectory error, and the spline
    width that brings it down to the time error depends on the dealiasing) was measured on HT's
    tracer schemes; whether `CatmullRom` with `AB(3)` under `TwoThirds` sits at that floor here is
    not measured (§12). What moved: nothing; the suite and the docs build are the check.

78. **No argument nothing reads, no code nothing calls.** *(2026-12-19; owner: "Why do we have
    arguments that are never used? If our architecture deliberately differs from HT, we need to
    update the signatures." and "Why do we have dead code? Any other instances?")* A sweep of the
    lowered code of every method (an argument no method of its function reads, keyword methods
    judged by their bodies) found two signatures carrying arguments of HT's design that ours does
    not use. `advect!` took `generator` and the traversals because HT's `ABM` interpolates the
    velocity at its predicted positions; `AB(k)` integrates the trails' samples and interpolates
    nothing (decision 56), so the signature is now `advect!(scheme, state, domain, cache, dt)`,
    which revises the departure decision 73 kept. The DNS `allocate_buffers` took a `cache` it never
    read; it is now `allocate_buffers(scheme, state, domain)`. Kept, with their reasons: the
    forcing protocol's `domain` in `initial_forcing_state` and `prepare_forcing!`, unread by every
    forcing here and in HT, is HT's protocol for a forcing that needs the grid; the `t` of
    `fluctuation_transition` and `noise_correction` is for the time-dependent mixing parameters of
    §12. A sweep of every function and type not exported nor public for a use in `src/` or `ext/`
    found five with no caller, each left when its caller went: `take_velocity_at_particles!` (HT's
    `ABM` working storage, gone with decision 56), `_takes_design` (gone with decision 46's stage
    4), `_model_covers` and `_zeros` (dead in HT, lifted with it), and the extension's
    `_model_kind` (written with decision 60, never called); they are deleted, and 28 imported
    names no file used. What moved: nothing. Check: the suite and the docs build.

79. **The particles' default interpolant is HT's, `LalescuSpline(6)`.** *(2026-12-19; owner: "Our
    defaults are RK3 and TwoThirds, same as HT. So CatmullRom is most likely insufficient, we need
    to take whatever HT uses.")* HT's decision 125 measured the interpolation floor under the
    trajectory error (rms, box side over ``2\pi``, Re``_\lambda \approx 65``,
    ``\kappa_\mathrm{max}\eta = 2``, `TwoThirds`): `CatmullRom` ``2.7\times10^{-4}``,
    `LalescuSpline(6)` ``6.1\times10^{-5}``, `LalescuSpline(8)` ``2.5\times10^{-5}``, against a time
    error of ``3.4``–``5\times10^{-5}`` under RK3 and ``2.3``–``2.7\times10^{-5}`` under RK4; HT's
    `ParticleTracking` defaults to `LalescuSpline(6)` and pairs `LalescuSpline(8)` with
    `IFLowStorageRK4`. Our defaults are HT's (`IFLowStorageRK3`, `TwoThirds`), and our `CatmullRom`
    default sat five to eight times above the time error, so the `DNS` default is now
    `LalescuSpline(6)` and the recommended pairs `AB(3)` with `LalescuSpline(6)` under
    `IFLowStorageRK3` and `AB(4)` with `LalescuSpline(8)` under `IFLowStorageRK4` (§8, which had
    recommended `LalescuSpline(4)`, that is `CatmullRom`, against its own default). The coupled order
    ``q = \min(k, p, m + 2)`` stays 3 (``m = 2``). Cost, measured at ``32^3`` with ``N`` droplets and ``N``
    tracers (one iteration; the velocity alone 2.65 ms): `CatmullRom` / `LalescuSpline(6)` /
    `LalescuSpline(8)` 5.8 / 8.0 / 12.2 ms at ``N = 10^3``, 14.9 / 36.2 / 78.4 ms at ``10^4``, 108 / 319 /
    742 ms at ``10^5``: the work at the particles grows with the stencil's volume, ``6^3/4^3 = 3.4``. The
    floor is HT's measurement on HT's `ABM` schemes; it is not measured on `AB(k)` nor on the
    supersaturation the particles sample (§12). What moved: the default; a run with `CatmullRom`
    named is as before. Check: the suite; the coupled-order test, which runs on the default, measures
    ratios 8.0 and 7.9 per halving (7.9 and 7.9 under `CatmullRom`), AB(1) 2.4 as before.

80. **Unused code is a test failure.** *(2026-12-19; owner approved the recommendation that
    closed decision 78: the dead code had come from callers removed with nothing to notice.)*
    `test/unused_code.jl` fails on a function or type the package defines that is neither exported,
    public nor named in `src/` or `ext/` outside its definition, docstrings and comment lines excluded; on
    an argument no method of its function reads, judged by position (a keyword by name, a method
    with keywords by its body, an unnamed argument not judged); and on a name an explicit `using`
    list imports and its file never uses. The arguments kept unread are listed in the file with their
    reasons (the forcing protocol's `domain`, `fluctuation_transition`'s `t`, the `element_type`
    keywords read through their type parameter), and an entry that becomes read fails the test too.
    The checks read the source and the lowered code; a call made only by name through `getfield` or
    `@eval` would escape the first, and an argument read only by another method at the same
    position the second. Mutation-tested: a planted uncalled function, an unread positional argument,
    an unread keyword and an unused import each fail it. What moved: nothing.

81. **The supersaturation is not written ``\varphi`` where it is known to be the supersaturation.**
    *(2026-12-19; owner: "Scalar is to be renamed into supersaturation only where the scalar is
    known to be supersaturation", applied to HT's symbol ``\varphi``; owner approved the rename.)*
    `supersaturation_rhs!` wrote the supersaturation fluctuation as ``\varphi`` and named its
    arguments `φ̂`, `φ`; it is now `supersaturation_rhs!(N̂, generator, û, fluct_s_w_spectral,
    u_consumed, fluct_s_w, domain; displaced_velocity_current)` and its docstring writes
    ``s_\mathrm{w}'``. The names are the package's own for that quantity (the state's field, the
    descriptions' keyword), not new symbols. In the DNS `step!` the state's field, which holds
    ``\Sigma = \hat s' + \hat D`` during the stages (§8), is `Σ`, its stage increment `hΣ` and
    integrating factor `ℰΣ`, the stage's fluctuation `stage_ŝ`, its physical form `fluct_s_w`; in
    the fields' deposit and in `Simulation`'s seeding the fluctuation is `fluct_s_w` and
    `fluct_s_w_spectral`. Kept: ``\varphi`` in what acts on any scalar — `Forcing`, the scalar
    reductions in `Observables`, `random_scalar_spectral!`, the flux helpers and `PhaseShiftBuffers`
    that `supersaturation_rhs!` calls — and ``\varphi`` as the phase index (water or ice) and in
    ``\varphi_1``, which are other symbols. What moved: nothing. Check: the suite and the docs build.

82. **The package is wired to GBGCodingTools, its documentation brought to the rulebook first.**
    *(2026-12-20; owner: "The role of CT is to serve as the standard harness.")* The findings of
    GBGCodingTools 2.9.0 were met in a commit of their own: mathematics between double backticks
    (887 dollar spans here); bold for headings only; hand spacing out of formulas but SI's thin
    spaces; three or more arguments, or any keyword, as `# Arguments` bullets; stored fields under
    `# Fields`; a name another module documents linked once, at its first mention; a cited work
    under the docstring's `# References`, as in §14, by DOI or stable record; siblings linked to
    their sites; this page's AI banner; the log above reformatted, its content unchanged (owner).
    The parcel benchmark moved to `benchmark/` (owner); `ParticleTraversal`'s `scratch` keeps HT's
    name (owner); arguments took their docstrings' names, `p` → `conditions`, `x` → `state` (owner).
    The wiring followed: the rulebook in `.gbg/policy/`, imported by `CLAUDE.md`; the docs built by
    `GBGCodingTools.makedocs`; the code rules and wiring check closing the suite, whose environment
    moved to `test/Project.toml`; hooks and review skills in `.claude/`; the MIT `LICENSE`,
    2025–2026 (owner). Then the package's own five lints and the rules `CLAUDE.md` and §3 restated
    went (owner: "old lints should go, as well as old entries in Claude.md"), their word list a
    pattern rule in `.gbg/config.jl`; the check of one spelling per scenario has no rule and went
    with them. What moved: nothing
    numerical. Check: the tool's findings at zero, the suite and the docs build.

83. **Four fixes of HT 0.4.0.** *(2026-12-26; owner: "Yes.", to the four proposed.)* HT was read from
    `68433470` to its release 0.4.0 (`27c57f3d`); each defect was reproduced here before it was fixed.

    (a) *The clock and `every_time`.* The test compared the clock with a rounded multiple of the
    period; it now counts multiples, allowing four units in the last place. The clock was a plain sum
    of steps, on the Langevin models the step count times `dt`, which forgot a step of another size
    given by hand; on every model it now carries its rounding error into the next step whose addition
    rounds. HT corrects every step; here that made runs miss an instant they were landed on by hand
    (1538 of ``10^6``, none now), so an exact addition leaves the carry waiting. A checkpoint stores
    it as `time_carry`; a file without it reads as zero.

    (b) *The sharp masks* decide in integers which modes they keep: in `Float32` the modes on the
    cutoff were dropped for some box sides.
    (c) *`StochasticOU`'s band* is checked on the run's domain too, not only on the one it was built on;
    the forcing protocol's `domain`, kept unread by decision 78, is read now.
    (d) *`read_state`* returns a random forcing's state on the domain's backend; on a GPU it stayed
    on the host and `Simulation` refused it.

    What moved: the clock in its last digits, and with it the weights of the DNS's particle scheme;
    the `Float32` runs that had lost modes. Not taken yet: HT's single `rhs!` with its smaller storage,
    its fewer passes per step, and derivatives at any sample of a trail. Check: four witnesses dated
    2026-12-26 in `test/regressions/`, each failing before; the GPU half of (d) run on CUDA.

84. **One right-hand side, less memory, fewer passes; the DNS tested on a GPU.** *(2026-12-27; owner:
    "Yes, we need to fix this following HT", and "Yes, add.")* `velocity_rhs!` and
    `supersaturation_rhs!` are one verb, `rhs!(N̂_u, N̂_s, generator, û, fluct_s_w_spectral, u, ω,
    fluct_s_w, domain)`, as in HT 0.4.0 (its decisions 132, 133 and 135). It works in the arrays it is
    given, so the caller has no freshness to promise, and `DNSGenerator` holds no field under a mask
    and one spectral vector under `PhaseShift`.

    Held per grid point, by a run with a cloud, the particles aside: 198 → 173 bytes under
    `TwoThirds` and 295 → 198 under `PhaseShift` in `Float64`, half of each in `Float32`.

    The low-storage schemes keep the accumulator in the units of the right-hand side and carry it over
    a stage where the next one reads it, so that transporting and accumulating are one pass; the
    accumulator and the right-hand side trade arrays every stage. A step at ``128^3`` on an RTX 5070 Ti
    takes 1.7 % less time in `Float64` and 2.4 to 4.3 % less in `Float32`.

    What moved: nothing but roundoff, in 144 runs over the schemes, the dealiasing, the forcings, the
    precision and the presence of a cloud, on the CPU and on CUDA; under the masks `rhs!` alone is
    bitwise. Not taken: derivatives at any sample of a trail. Check: `rhs!` against its terms
    composed from fields by formula (`test/dns_fields.jl`); the GPU run against the CPU's
    (`test/dns_gpu.jl`), in an environment of its own, `test/gpu`, because the suite's holds no GPU
    package.

85. **A DNS refuses a step far shorter than the last, and is not landed on an instant.**
    *(2026-12-27; owner: "Yes.", to both.)* `AB(k)` from ``k = 2`` on divides differences of the
    sampled velocity by the time between the samples, so a tiny step makes the next one magnify their
    roundoff. In `Float32` under `AB(3)`, a step ``10^{-6}`` of the last displaced droplets by up to
    0.016 of the box side, one of ``10^{-8}`` by half of it, against 0.001 for the scheme's own error;
    in `Float64` nothing showed down to ``10^{-12}``. `advance!` now refuses a step below
    ``\sqrt{\epsilon}`` of the last before anything moves, as HT 0.4.1 does (its decision 136).

    Such a step comes from ending a run with ``T - t``. The documentation offered that on every model
    (decision 58); it now does for the parcel and the Langevin models, whose steps start from the
    state alone. HT 0.4.1 also took our clock's rule, so decision 83 (a) no longer departs from it.

    What moved: nothing in a run that is not refused. Check: the witness dated 2026-12-27 in
    `test/regressions/`, failing before.

86. **A trail is differentiated at any of its samples.** *(2026-12-27; owner: "Yes, take HT's
    version".)* `time_derivative!` and `time_derivative` took the newest sample's time only, where the
    polynomial through the samples is least accurate. They now take `at`, a sample's index in the trail
    or `:middle`, and return the named pair `(time, value)`, as HT 0.4.2's do (its decision 129): a call
    that used the returned values reads `.value` now. `trail[:middle]` reads that sample. Nothing in
    the package calls them. Check: exact on a cubic at every sample, and the orders of convergence on a
    sine (`test/particle_trail.jl`).

87. **HT's remaining tests, written for this package.** *(2026-12-27; owner: "Add the tests. But be
    sure to carefully check what they actually do and what is their intent.")* What was taken is each
    test's purpose, not its text (§10 lists them). Two differ in method.

    HT writes its list of a step's operations by hand and derives the bounds from it. Here the run is
    built on arrays that count their reads and writes, `FixedDomain`'s `array_family`, so the list is
    itself checked against the step. HT's two audits of passes and of storage become one file.

    Not taken: the runs under a hard limit on the GPU's memory, since the pool is measured to hold what
    the walk through the run predicts, to the byte, with the excess at the start measured too; and the
    tests of code this package does not have.

    What moved: nothing in `src/`. The tests found a DNS step at its fewest transforms, and with a cloud
    one spectral scalar above its fewest fields under a mask, which stays (owner, 2026-12-28).

88. **The linear closure's slope divides by the count less one.** *(2026-12-28; owner: "Yes, fix it.")*
    The covariance of the condensation rate and the fluctuation was divided by the number of particles
    ``N``, the variance under it by ``N - 1``: the slope was low by one part in ``N``. Both now divide by
    the count less one; a single particle keeps the slope zero.

    What moved: the nonstationary model under `ConditionalRatesLinear`, its sink larger by the factor
    ``N/(N - 1)``, 0.1 % at 1000 particles. The kernel closure is unchanged. Check: the witness dated
    2026-12-28 in `test/regressions/`, failing before.

89. **The step's water is scattered once.** *(2026-12-28; owner: "First reavulate the whole staging
    order/operations with blind agents", then "Yes.")* Decisions 57 and 70 scattered and transformed
    the water after every stage and carried a depletion ``\hat D`` beside the sum ``\hat s' + \hat D``.
    The radii read only the particles' trails, never a stage's field, so they are now advanced first,
    over the whole step; the water is scattered once, at the positions extrapolated to the middle of
    the step, and removed from ``\hat s'`` by parts over the stages (§8, steps 2 and 3).
    `advance_supersaturation_depletion!` is replaced by `scatter_supersaturation_depletion!` and
    `remove_supersaturation_depletion!`.

    Time of a step on an RTX 5070 Ti in `Float32`, droplets of 10 µm: ``128^3`` with 0.3 million
    8.2 → 5.5 ms, with 2 million 31 → 15 ms; ``192^3`` with 1 million 29 → 20 ms, with 7 million
    119 → 60 ms; with a tenth as much ice beside them, the same ratios. Held: one spectral scalar
    less, now the fewest the step can run in, and one number per particle less.

    What moved: the condensation's effect on ``s'`` is second order in the step, where it was between
    second and third; the flow's and the particles' motion keep their order. Relative error of ``s'``
    against a run at a quarter of the finest step, ``32^3``, `AB(3)` with RK3, at steps of 4, 2, 1 and
    0.5 ms, where the droplets alone make the fluctuation: ``8.3 \cdot 10^{-3}``,
    ``1.1 \cdot 10^{-3}``, ``1.6 \cdot 10^{-4}``, ``2.8 \cdot 10^{-5}`` before; ``1.3 \cdot 10^{-2}``,
    ``3.1 \cdot 10^{-3}``, ``7.7 \cdot 10^{-4}``, ``1.9 \cdot 10^{-4}`` now. Under a forced fluctuation
    ``1.1 \cdot 10^{-3}`` before and ``1.3 \cdot 10^{-3}`` now at 4 ms. Scattering at the end of the
    step was measured too, first order, and not taken.

    Stability in still air (the case of decision 71, 8000 droplets, 600 steps): unstable from ``0.95``
    of the bound under `AB(3)` and ``0.8`` under `AB(4)`, before from ``0.8`` and ``0.6``. In
    turbulence at the default step both schemes give the same variance; both go unstable at
    ``10^{10}\,\mathrm{m}^{-3}`` under `AB(4)` when each droplet followed stands for ten, and
    neither the new one at four or fewer nor `AB(3)` in that case.

    Check: the parts of a step add up to the whole step's removal, at the intervals of both field
    schemes and under a linear forcing; the scattered water's mean against the mixing ratios; the
    order in a dense cloud (`test/dns.jl`, ratio 4.9 per halving, 6.7 before); the step's
    transforms, storage and passes (`test/step_audit.jl`).

90. **A DNS stops on a radius that is not a number.** *(2026-12-28; owner: "Yes.")* A stage kept a
    squared radius only where it was greater than zero. NaN is not, so a particle whose growth rate
    was NaN was recorded as evaporated and the run went on. A stage now puts at zero what is at or below
    zero, NaN is kept, and the check of the radii after the step stops the run.

    What moved: nothing where every number is finite. Check: the witness dated 2026-12-28 in
    `test/regressions/`, failing before.

91. **So do the Langevin models and the parcel.** *(2026-12-28; owner: "yes".)* Their steps had the
    same comparison. A Langevin particle whose growth rate alone was NaN was recorded as evaporated, and
    so was a phase of the parcel where the step was given by hand; under its own step control the parcel
    refuses such a step already. The rule of decision 90 now holds in both, at the trial stages too.

    What moved: nothing where every number is finite (runs of both, before and after, equal to the last
    bit; the parcel's benchmark 0.046 ms/run in both). Check: the second witness dated 2026-12-28 on
    a radius that is not a number, failing before.

92. **The parcel shortens a step that gives NaN, and the errors name it.** *(2026-12-28; owner: "Yes,
    do both.")* An error estimate of NaN made the next trial step NaN: the control never tried a shorter
    one, and after 10⁴ attempts blamed the tolerances. NaN now counts as an infinite error, so the step
    shrinks by the largest factor, and `initial_step` falls back on the step of its probe. The run stops
    where the growth rates at the start are not finite, or once the step no longer moves the clock. The
    kernel closure, which failed on its histogram's range, says that a rate or a fluctuation is not
    finite.

    What moved: nothing where every number is finite (runs of the parcel equal to the last bit). Check:
    the witness dated 2026-12-28 on a step that gives not a number, failing before.

## 14. References

The works cited above.

- G. Sarnitsky et al., [*Does small-scale turbulence matter for ice growth in mixed-phase
  clouds?*](https://doi.org/10.1103/PhysRevFluids.10.053803), *Phys. Rev. Fluids* 10, 053803 (2025) — the
  parcel and Langevin models this package implements.
- A. Wang et al., [*A model intercomparison study of mixed-phase clouds in a laboratory
  chamber*](https://doi.org/10.1029/2025MS005648), *JAMES* 18, e2025MS005648 (2026) —
  the models' validation.
- M. D. Petters & S. M. Kreidenweis, [*A single parameter representation of hygroscopic growth and
  cloud condensation nucleus activity*](https://doi.org/10.5194/acp-7-1961-2007), *Atmos. Chem. Phys.*
  7, 1961–1971 (2007) — the ``\kappa``-Köhler model of equilibrium supersaturation (§4).
- A. Chouippe & M. Uhlmann, [*Forcing homogeneous turbulence in direct numerical simulation of
  particulate flow with interface resolution and gravity*](https://doi.org/10.1063/1.4936274),
  *Phys. Fluids* 27, 123301 (2015) — forcing homogeneous turbulence in an elongated cuboidal
  box on an isotropic wavenumber sub-lattice (§4, decision 55).
- M. Pinsky, A. Khain, A. Korolev & L. Magaritz-Ronen, [*Theoretical investigation of mixing in warm
  clouds – Part 2: Homogeneous mixing*](https://doi.org/10.5194/acp-16-9255-2016), *Atmos. Chem. Phys.*
  16, 9255–9272 (2016) — the homogeneous-mixing closed-form warm-cloud trajectory used as an
  analytic oracle (§10).
- J. C. Baez & B. S. Pollard, [*A compositional framework for reaction networks*](https://doi.org/10.1142/S0129055X17500283),
  *Rev. Math. Phys.* 29, 1750028 (2017) — the open-reaction-network mental model (decision 13).
- C. A. Petri, [*Kommunikation mit Automaten*](https://d-nb.info/481889272), Ph.D. thesis,
  Technische Hochschule Darmstadt (1962), published by the Institut für instrumentelle Mathematik,
  Univ. Bonn (1962), no DOI — Petri nets (decision 13).
- J. Rang & L. Angermann, [*New Rosenbrock W-methods of order 3 for partial differential algebraic
  equations of index 1*](https://doi.org/10.1007/s10543-005-0035-y), *BIT Numer. Math.* 45, 761–787
  (2005) — the Rosenbrock-W method ROS34PW1a the parcel steps on (`RosenbrockW34`, §8, decision 18).
- E. Hairer, S. P. Nørsett & G. Wanner, [*Solving Ordinary Differential Equations I: Nonstiff
  Problems*](https://doi.org/10.1007/978-3-540-78862-1), 2nd ed., Springer (1993), §II.4 — the embedded-error norm, the step controller's form,
  and the initial-step estimate (`StepController`, `initial_step`, §8).
- G. Sarnitsky, [*GBGHomogeneousTurbulence.jl*](https://grigorysarnitsky.github.io/GBGHomogeneousTurbulence.jl/)
  (2026), software, no DOI — the sibling DNS package whose
  roles this package adopted (decisions 15–19).
- A. E. Simon, L. François & M. Massot, [*High-order multistep coupling: convergence, stability and
  PDE application*](https://doi.org/10.5802/crmeca.333), *C. R. Mécanique* 353, 1159–1184
  (2025) — the order of a coupling whose variables are extrapolated over the step (the DNS step,
  §8, decision 57).
- T. Nordam & R. Duran, [*Numerical integrators for Lagrangian
  oceanography*](https://doi.org/10.5194/gmd-13-5935-2020), *Geosci. Model Dev.* 13, 5935–5957
  (2020) — the interpolant's smoothness capping a trajectory scheme's order (§8).
- M. H. P. Ambaum, [*Thermal Physics of the Atmosphere*](https://doi.org/10.1016/C2020-0-03048-3),
  2nd ed., Elsevier (2021) — the gas constant of water vapor (`R_v`).
- D. Lamb & J. Verlinde, [*Physics and Chemistry of Clouds*](https://doi.org/10.1017/CBO9780511976377),
  Cambridge University Press (2011) — the densities of liquid water and ice (`ρ_w`, `ρ_i`).
- World Meteorological Organization, [*Guide to Instruments and Methods of Observation (WMO-No. 8),
  Volume I – Measurement of Meteorological Variables*](https://doi.org/10.59327/WMO/CIMO/1), WMO
  (2024), Annex 4B — the saturation vapor pressures over water and ice (`p_v_w`, `p_v_i`).
- W. J. Massman, [*Molecular diffusivities of Hg vapor in air, O₂ and N₂ near STP and the kinematic
  viscosity and thermal diffusivity of air near STP*](https://doi.org/10.1016/S1352-2310(98)00204-0),
  *Atmos. Environ.* 33, 453–457 (1999) — the viscosity and thermal diffusivity of air (`ν`, `ϰ_T`).
- W. J. Massman, [*A review of the molecular diffusivities of H₂O, CO₂, CH₄, CO, O₃, SO₂, NH₃, N₂O,
  NO, and NO₂ in air, O₂ and N₂ near STP*](https://doi.org/10.1016/S1352-2310(97)00391-9),
  *Atmos. Environ.* 32, 1111–1127 (1998) — the diffusivity of water vapor in air (`ϰ_q_v`).
- S. B. Pope, [*Turbulent Flows*](https://doi.org/10.1017/CBO9780511840531), Cambridge University
  Press (2000) — the energy and dissipation below a scale (`kinetic_energy_and_dissipation_below_scale`).
- R. Betchov, [*An inequality concerning the production of vorticity in isotropic
  turbulence*](https://doi.org/10.1017/S0022112056000317), *J. Fluid Mech.* 1, 497–504 (1956) — the
  velocity-derivative skewness (`derivative_skewness`).
- S. A. Orszag, [*On the elimination of aliasing in finite-difference schemes by filtering
  high-wavenumber components*](https://doi.org/10.1175/1520-0469%281971%29028%3C1074:OTEOAI%3E2.0.CO;2),
  *J. Atmos. Sci.* 28, 1074 (1971) — the two-thirds rule (`TwoThirds`).
- T. Y. Hou & R. Li, [*Computing nearly singular solutions using pseudo-spectral
  methods*](https://doi.org/10.1016/j.jcp.2007.04.014), *J. Comput. Phys.* 226, 379–397 (2007) — the
  smooth spectral filter (`HouLi`).
- G. S. Patterson & S. A. Orszag, [*Spectral calculations of isotropic turbulence: efficient removal
  of aliasing interactions*](https://doi.org/10.1063/1.1693365), *Phys. Fluids* 14, 2538–2541 (1971)
  — dealiasing by phase shifts (`PhaseShift`).
- R. S. Rogallo, [*Numerical experiments in homogeneous
  turbulence*](https://ntrs.nasa.gov/citations/19810022965), NASA TM-81315 (1981), no DOI — the
  spherical truncation of phase-shift dealiasing (`PhaseShift`).
- J. H. Williamson, [*Low-storage Runge–Kutta schemes*](https://doi.org/10.1016/0021-9991%2880%2990033-9),
  *J. Comput. Phys.* 35, 48–56 (1980) — the 2N-storage schemes (`IFLowStorageRK3`, `IFLowStorageRK4`).
- C. C. Lalescu, B. Bramas, M. Rampp & M. Wilczek, [*An efficient particle tracking algorithm for
  large-scale parallel pseudo-spectral simulations of turbulence*](https://doi.org/10.1016/j.cpc.2022.108406),
  *Comput. Phys. Commun.* 278, 108406 (2022) — TurTLE's Adams–Bashforth stepping of tracers (`AB`).
- C. C. Lalescu, B. Teaca & D. Carati, [*Implementation of high order spline interpolations for
  tracking test particles in discretized fields*](https://doi.org/10.1016/j.jcp.2009.10.046),
  *J. Comput. Phys.* 229, 5862–5869 (2010) — the splines `LalescuSpline` and their smoothness (`AB`).
- B. Fornberg, [*Generation of finite difference formulas on arbitrarily spaced
  grids*](https://doi.org/10.1090/S0025-5718-1988-0935077-0), *Math. Comp.* 51, 699–706 (1988) — the
  weights of a time derivative off a particle's trail (`time_derivative!`).
- N. P. Sullivan, S. Mahalingam & R. M. Kerr, [*Deterministic forcing of homogeneous, isotropic
  turbulence*](https://doi.org/10.1063/1.868274), *Phys. Fluids* 6, 1612–1614 (1994) — forcing by
  rescaling a band (`VarianceRescaling`).
- G. Bussi, D. Donadio & M. Parrinello, [*Canonical sampling through velocity
  rescaling*](https://doi.org/10.1063/1.2408420), *J. Chem. Phys.* 126, 014101 (2007) — the limits of
  rescaling at every step (`VarianceRescaling`).
- M. Bassenne, J. Urzay, G. I. Park & P. Moin, [*Constant-energetics physical-space forcing methods
  for improved convergence to homogeneous-isotropic turbulence with application to particle-laden
  flows*](https://doi.org/10.1063/1.4944629), *Phys. Fluids* 28, 035114 (2016) — forcing at a held
  energy (`VarianceController`).
- H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren, A. DiNola & J. R. Haak, [*Molecular
  dynamics with coupling to an external bath*](https://doi.org/10.1063/1.448118), *J. Chem. Phys.* 81,
  3684–3690 (1984) — the thermostat whose law the controller follows (`VarianceController`).
- S. Nosé, [*A unified formulation of the constant temperature molecular dynamics
  methods*](https://doi.org/10.1063/1.447334), *J. Chem. Phys.* 81, 511–519 (1984) — the
  extended-variable thermostat (`VarianceController`).
- W. G. Hoover, [*Canonical dynamics: Equilibrium phase-space distributions*](https://doi.org/10.1103/PhysRevA.31.1695),
  *Phys. Rev. A* 31, 1695–1697 (1985) — the extended-variable thermostat (`VarianceController`).
- T. S. Lundgren, [*Linearly forced isotropic turbulence*](https://web.stanford.edu/group/ctr/ResBriefs03/lundgren.pdf),
  *CTR Annual Research Briefs*, 461–473 (2003), no DOI — linear forcing (`Linear`, `ConstantPower`,
  `VarianceController`).
- V. Eswaran & S. B. Pope, [*An examination of forcing in direct numerical simulations of
  turbulence*](https://doi.org/10.1016/0045-7930%2888%2990013-8), *Computers & Fluids* 16, 257–278
  (1988) — the stochastic band forcing (`StochasticOU`).
