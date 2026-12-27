using Pkg
Pkg.activate(@__DIR__)

function remove_jupyter_files()
  dirs = [joinpath(r, d) for (r, ds, _) in walkdir(@__DIR__) for d in ds if d == ".ipynb_checkpoints"]
  foreach(p -> rm(p; recursive = true), dirs)
end

# Render the design-rationale docs into the site without moving them: ARCHITECTURE.md stays the
# single source (the repo's entry point, referenced by CLAUDE.md), copied into src/ at build time.
# The copy (src/architecture.md) is gitignored. Mirrors GBGPeriodicFields' docs/make.jl.
function copy_rationale_pages()
  for name in ("ARCHITECTURE.md",)
    cp(joinpath(@__DIR__, name), joinpath(@__DIR__, "src", lowercase(name)); force = true)
  end
end

remove_jupyter_files()
copy_rationale_pages()

using Documenter
using GBGCodingTools
using GBGCloudPhysics
const ROOT = normpath(joinpath(@__DIR__, ".."))
const TOOLING = GBGCodingTools.Render.pages(GBGCodingTools.ConfigIO.read_config(ROOT), ROOT)

# Every module of the package; the code taken from GBGHomogeneousTurbulence for the DNS sits in the
# modules of its role.
const MODULES = [GBGCloudPhysics, GBGCloudPhysics.Thermodynamics, GBGCloudPhysics.Processes,
                 GBGCloudPhysics.SimulationDomain, GBGCloudPhysics.Observables, GBGCloudPhysics.State,
                 GBGCloudPhysics.Cache, GBGCloudPhysics.Forcing, GBGCloudPhysics.Generator,
                 GBGCloudPhysics.Propagator, GBGCloudPhysics.SimulationRun]

GBGCodingTools.makedocs(ROOT;
  sitename  = "GBGCloudPhysics.jl",
  modules   = MODULES,
  checkdocs = :public,                   # every exported or `public` name is on a page, or the build fails
  doctest   = false,                     # the docstring examples are illustrations (some need Plots)
  # The spec is one long page by design — fourteen sections and forty-odd decision-log entries,
  # cross-linked throughout — and it crossed Documenter's default 200 KiB ceiling with decision 43.
  # That ceiling guards against a page slow to load; this one is text, it compresses to a fraction
  # of its size, and splitting it would break the cross-references that make the log usable. The
  # warning threshold stays where it is, so the page's growth keeps showing up in the build log.
  format    = Documenter.HTML(collapselevel = 1, size_threshold = 500 * 2^10),
  pages    = [
    "Home" => "index.md",
    "Notation" => "notation.md",
    "API"  => Any[
      "Overview"         => "api.md",
      "GBGCloudPhysics"  => "api/GBGCloudPhysics.md",
      "SimulationRun"    => "api/SimulationRun.md",
      "Thermodynamics"   => "api/Thermodynamics.md",
      "Processes"        => "api/Processes.md",
      "SimulationDomain" => "api/SimulationDomain.md",
      "Observables"      => "api/Observables.md",
      "State"            => "api/State.md",
      "Cache"            => "api/Cache.md",
      "Forcing"          => "api/Forcing.md",
      "Generator"        => "api/Generator.md",
      "Propagator"       => "api/Propagator.md",
    ],
    "Design & Internals" => Any[
      "Architecture"          => "architecture.md",
      "Documentation tooling" => only(TOOLING),
    ],
  ]
)

deploydocs(
  repo      = "github.com/GrigorySarnitsky/GBGCloudPhysics.jl",
  devbranch = "master",
)