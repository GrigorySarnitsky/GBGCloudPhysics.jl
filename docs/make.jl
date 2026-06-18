using Pkg
Pkg.activate(@__DIR__)

function remove_jupyter_files()
  dirs = [joinpath(r, d) for (r, ds, _) in walkdir(@__DIR__) for d in ds if d == ".ipynb_checkpoints"]
  foreach(p -> rm(p; recursive = true), dirs)
end

remove_jupyter_files()

using Documenter
using GBGCloudPhysics


makedocs(
  sitename = "GBGCloudPhysics.jl",
  modules  = [GBGCloudPhysics],
  format   = Documenter.HTML(),
  pages    = [
    "Home" => "index.md",
    "Development" => "development.md",
    "API"  => Any[
      "Overview"         => "api.md",
      "GBGCloudPhysics"  => "api/GBGCloudPhysics.md",
      "Thermodynamics"   => "api/Thermodynamics.md",
      "Processes"        => "api/Processes.md",
      "Systems"          => "api/Systems.md",
      "ParcelModel"      => "api/ParcelModel.md",
      "StatisticalModel" => "api/StatisticalModel.md",
    ],
  ]
)

deploydocs(
  repo      = "github.com/GrigorySarnitsky/GBGCloudPhysics.jl",
  devbranch = "master",
)