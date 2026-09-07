using Pkg
Pkg.activate(@__DIR__)

function remove_jupyter_files()
  dirs = [joinpath(r, d) for (r, ds, _) in walkdir(@__DIR__) for d in ds if d == ".ipynb_checkpoints"]
  foreach(p -> rm(p; recursive = true), dirs)
end

# Render the design-rationale docs into the site without moving them: ARCHITECTURE.md stays the
# single source (the repo's entry point, referenced by CLAUDE.md), copied into src/ at build time
# along with the figures it embeds by relative path. The copies (src/architecture.md, the svg) are
# gitignored. Mirrors GBGPeriodicFields' docs/make.jl.
function copy_rationale_pages()
  for name in ("ARCHITECTURE.md",)
    cp(joinpath(@__DIR__, name), joinpath(@__DIR__, "src", lowercase(name)); force = true)
  end
  for figure in ("architecture-ladder.svg",)
    cp(joinpath(@__DIR__, figure), joinpath(@__DIR__, "src", figure); force = true)
  end
end

remove_jupyter_files()
copy_rationale_pages()

using Documenter
using GBGCloudPhysics

const MODULES = [GBGCloudPhysics, GBGCloudPhysics.Thermodynamics, GBGCloudPhysics.Processes, GBGCloudPhysics.Systems,
                 GBGCloudPhysics.State, GBGCloudPhysics.Observables, GBGCloudPhysics.Cache, GBGCloudPhysics.Generator,
                 GBGCloudPhysics.Propagator, GBGCloudPhysics.ParcelModels, GBGCloudPhysics.StatisticalModels,
                 GBGCloudPhysics.SimulationRun]

# No dead references on the user-facing surface: a docstring is read at the REPL, where "§9" and
# "decision 22" point at nothing. Pointers into ARCHITECTURE.md belong in `#` comments. The build
# refuses a docstring that carries one (the rule-plus-check pairing GBGIsotropicTurbulence uses).
function lint_dead_references(modules)
  offenders = String[]
  for m in modules, (binding, multidoc) in Docs.meta(m)
    for (sig, doc) in multidoc.docs
      text = string(doc.text...)
      occursin(r"ARCHITECTURE\.md|§\s?\d|\bdecision \d", text) && push!(offenders, "$(binding) $(sig)")
    end
  end
  isempty(offenders) || error("dead references on the user-facing surface (ARCHITECTURE.md / §n / decision n) in: " * join(offenders, ", "))
end
lint_dead_references(MODULES)

# No in-house vocabulary on the user-facing surface: a docstring is read by a cloud physicist who
# has never seen this repository's design documents, so the words this package coined for its own
# architecture ("rung", "knob", "edge", "the run layer") and the metaphors borrowed from software
# and startups ("front door", "sugar", "ledger", "witness") are unreadable there. They are correct
# in ARCHITECTURE.md and in `#` comments, which is where they belong. The list is deliberately
# narrow — terms with a legitimate use are left to review ("bin edges" is carved out here;
# `deposit!`, `advance_epoch!` and `closure_slot` are names, not prose).
const IN_HOUSE_VOCABULARY = r"\brungs?\b|\bknobs?\b|front[- ]door|\bsugar\b|\bstampers?\b|\brun layer\b|\bhand-run\b|\bobservation-first\b|\breified\b|\bbitwise\b|\bledgers?\b|\bwitness(es)?\b|\bregisters?\b|\bladder\b|GBGIsotropicTurbulence|\bSoA\b|\bFSAL\b|(?<!bin )\bedges?\b|\bslots?\b|\bscratch\b|\bstamps?\b|\bfooting\b|frozen supersaturation|observation callback"i

function lint_in_house_vocabulary(modules)
  offenders = String[]
  for m in modules, (binding, multidoc) in Docs.meta(m)
    for (sig, doc) in multidoc.docs
      match_found = match(IN_HOUSE_VOCABULARY, string(doc.text...))
      match_found === nothing || push!(offenders, "$(binding) $(sig): \"$(match_found.match)\"")
    end
  end
  isempty(offenders) || error("in-house vocabulary on the user-facing surface (architecture words, borrowed metaphors) in: " * join(offenders, ", "))
end
lint_in_house_vocabulary(MODULES)

makedocs(
  sitename  = "GBGCloudPhysics.jl",
  modules   = MODULES,
  checkdocs = :exports,                  # every exported name is documented, or the build fails
  doctest   = false,                     # the docstring examples are illustrations (some need Plots)
  format    = Documenter.HTML(),
  pages    = [
    "Home" => "index.md",
    "API"  => Any[
      "Overview"         => "api.md",
      "GBGCloudPhysics"  => "api/GBGCloudPhysics.md",
      "Thermodynamics"   => "api/Thermodynamics.md",
      "Processes"        => "api/Processes.md",
      "Systems"          => "api/Systems.md",
      "State"            => "api/State.md",
      "Observables"      => "api/Observables.md",
      "Generator"        => "api/Generator.md",
      "Cache"            => "api/Cache.md",
      "Propagator"       => "api/Propagator.md",
      "ParcelModels"      => "api/ParcelModels.md",
      "StatisticalModels" => "api/StatisticalModels.md",
      "SimulationRun"    => "api/SimulationRun.md",
    ],
    "Architecture" => "architecture.md",
  ]
)

deploydocs(
  repo      = "github.com/GrigorySarnitsky/GBGCloudPhysics.jl",
  devbranch = "master",
)