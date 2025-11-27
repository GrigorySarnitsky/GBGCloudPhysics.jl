using Documenter
using GBGCloudPhysics

DocMeta.setdocmeta!(GBGCloudPhysics, :DocTestSetup, :(using GBGCloudPhysics); recursive = true)

makedocs(
    sitename = "GBGCloudPhysics.jl",
    authors = "Grigory Sarnitsky, Henry Hudoyo",
    modules = [GBGCloudPhysics],
    pages = [
        "Home" => "index.md",
        "API" => "api.md",
    ],
)
# Deployment is handled by GitHub Pages via the docs workflow.
