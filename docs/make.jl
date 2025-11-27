using Documenter
using GBGCloudPhysics

DocMeta.setdocmeta!(GBGCloudPhysics, :DocTestSetup, :(using GBGCloudPhysics); recursive = true)

makedocs(
    sitename = "GBGCloudPhysics.jl",
    authors = "Grigory Sarnitsky",
    modules = [GBGCloudPhysics],
    pages = [
        "Home" => "index.md",
        "API" => "api.md",
    ],
)

deploydocs(
    repo = "github.com/GrigorySarnitsky/GBGCloudPhysics.jl.git",
    devbranch = "main",
)
