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