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

# The modules lifted from GBGHomogeneousTurbulence for the DNS carry that package's docstrings, swept
# word by word into this package's voice (a "slot" is a cached value, "scratch" is working storage,
# a "register" a stage array); the vocabulary lint covers them like everything else.
const LIFTED = [GBGCloudPhysics.FieldDomain, GBGCloudPhysics.FieldObservables, GBGCloudPhysics.FieldState,
                GBGCloudPhysics.FieldCache, GBGCloudPhysics.FieldForcing, GBGCloudPhysics.FieldGenerator,
                GBGCloudPhysics.FieldPropagator, GBGCloudPhysics.Particles]
const OWN = [GBGCloudPhysics, GBGCloudPhysics.Thermodynamics, GBGCloudPhysics.Processes, GBGCloudPhysics.Systems,
             GBGCloudPhysics.State, GBGCloudPhysics.Observables, GBGCloudPhysics.Cache, GBGCloudPhysics.Generator,
             GBGCloudPhysics.Propagator, GBGCloudPhysics.CloudDNS, GBGCloudPhysics.ParcelModels, GBGCloudPhysics.StochasticModels,
             GBGCloudPhysics.SimulationRun]
const MODULES = vcat(OWN, LIFTED)

# No dead references on the user-facing surface: a docstring is read at the REPL, where "§9" and
# "decision 22" point at nothing. Pointers into ARCHITECTURE.md belong in `#` comments. The build
# refuses a docstring that carries one (the rule-plus-check pairing GBGHomogeneousTurbulence uses).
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
# `deposit!` and `advance_epoch!` are names, not prose).
const IN_HOUSE_VOCABULARY = r"\brungs?\b|\bknobs?\b|front[- ]door|\bsugar\b|\bstampers?\b|\brun layer\b|\bhand-run\b|\bobservation-first\b|\breified\b|\bbitwise\b|\bledgers?\b|\bwitness(es)?\b|\bregisters?\b|\bladder\b|GBGHomogeneousTurbulence|\bSoA\b|\bFSAL\b|(?<!bin )\bedges?\b|\bslots?\b|\bscratch\b|\bstamps?\b|\bfooting\b|frozen supersaturation|observation callback"i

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

# Rendered code boxes scroll, they do not wrap: Documenter's `.content pre` sets `overflow-x: auto`
# with `white-space: pre`, so a line longer than the box is simply off-screen behind a scrollbar —
# present, but unread. The readable width follows from the theme: an article of 52rem less its
# padding, the docstring section's padding and the `pre code` padding leaves about 744px, which at
# 14px monospace is ~88 characters. Every line of code the site draws in a box stays within it —
# inside a ```julia fence, and in the four-space-indented signature block that opens a docstring.
const EXAMPLE_WIDTH = 88

# The fenced Julia blocks, plus the signature block that opens a docstring — four-space indented,
# and rendered in the same kind of box. Only the *leading* indented run counts: further in, a
# four-space indent is an admonition body or a list continuation, which render as ordinary prose.
fenced_julia_lines(text) = [line for block in eachmatch(r"```julia[^\n]*\n(.*?)```"s, text)
                                 for line in split(block.captures[1], "\n")]

function signature_lines(docstring)
  lines = String[]
  for line in split(lstrip(docstring, '\n'), "\n")
    startswith(line, "    ") && !isempty(strip(line)) || break
    push!(lines, line)
  end
  return lines
end

function lint_example_width(modules, pages)
  offenders = String[]
  for m in modules, (binding, multidoc) in Docs.meta(m), (sig, doc) in multidoc.docs
    text = string(doc.text...)
    for line in vcat(fenced_julia_lines(text), signature_lines(text))
      length(line) > EXAMPLE_WIDTH && push!(offenders, "$(binding): $(length(line)) chars, \"$(first(line, 46))…\"")
    end
  end
  for page in pages, line in fenced_julia_lines(read(page, String))
    length(line) > EXAMPLE_WIDTH && push!(offenders, "$(basename(page)): $(length(line)) chars, \"$(first(line, 46))…\"")
  end
  isempty(offenders) || error("code wider than $EXAMPLE_WIDTH characters (it scrolls off the rendered box):\n  " * join(offenders, "\n  "))
end
lint_example_width(MODULES, [joinpath(@__DIR__, "src", "index.md"), joinpath(@__DIR__, "..", "README.md"),
                             joinpath(@__DIR__, "ARCHITECTURE.md")])   # rendered as a site page too

# One scenario, one spelling. The same mixed-phase cloud opens the front page, the README and
# several docstrings; a reader who meets it repeatedly must recognize it instantly, and copies
# maintained by hand drift (they already had, one carrying `u_vert = 0.0` where the others relied
# on the default). Every copy is compared byte for byte, and a surface that has lost its copy is an
# offender rather than an absence — a check that passes when the thing it checks is gone is a wish.
# The call is delimited by balancing parentheses, so reordering the phases cannot truncate it.
function scenario_stanzas(text)
  stanzas = String[]
  for m in eachmatch(r"system = CloudSystem\(", text)
    depth, stop = 0, nothing
    for i in eachindex(text)
      i < m.offset && continue
      text[i] == '(' && (depth += 1)
      if text[i] == ')'
        depth -= 1
        if depth == 0
          stop = i
          break
        end
      end
    end
    push!(stanzas, stop === nothing ? "" : text[m.offset:stop])   # "" marks an unterminated call
  end
  return stanzas
end

function lint_one_scenario(sources, required)
  found = [(source, stanza) for source in sources for stanza in scenario_stanzas(read(source, String))]
  missing_from = [basename(r) for r in required if !any(source == r for (source, _) in found)]
  isempty(missing_from) || error("the scenario example has vanished from: " * join(missing_from, ", "))
  _, reference = first(found)
  offenders = ["$(basename(source)) differs:\n--- expected\n$reference\n--- found\n$stanza"
               for (source, stanza) in found if stanza != reference]
  isempty(offenders) || error("the scenario example is spelled differently on different surfaces:\n" * join(offenders, "\n"))
end

const SCENARIO_SOURCES = vcat([joinpath(@__DIR__, "src", "index.md"), joinpath(@__DIR__, "..", "README.md")],
                              filter(f -> endswith(f, ".jl"), readdir(joinpath(@__DIR__, "..", "src"); join = true)))
lint_one_scenario(SCENARIO_SOURCES, [joinpath(@__DIR__, "src", "index.md"), joinpath(@__DIR__, "..", "README.md"),
                                     joinpath(@__DIR__, "..", "src", "Systems.jl")])

# The install instructions are the one surface no local run takes: a suite, a docs build and CI all
# resolve inside the package's folder, with its Manifest, where `[sources]` is honoured; the reader
# resolves from the registries alone. The two dependencies are released in the GBG registry, so the
# reader's path is: add that registry, then add this package — unreleased, so by its repository.
# Three things rot that path, and each is refused here: a dependency taken from `[sources]` again,
# so that the suite tests code the reader never gets (`gbg release` refuses the same); an install
# block that forgets the registry or adds it after the package; and a dependency installed by its
# URL, which gives its newest commit rather than its release. The dependencies are read from
# `[deps]`, so a fourth sibling is covered the day it is added — the day `GBGPeriodicFields` was,
# the install blocks were not touched and `]add` failed for every reader (decision 42).
const REGISTRY = "https://github.com/GrigorySarnitsky/GBGRegistry"
const PACKAGE_REPOSITORY = "https://github.com/GrigorySarnitsky/GBGCloudPhysics.jl"

function stanza_names(project, stanza)
  names, inside = String[], false
  for line in eachline(project)
    text = strip(line)
    if startswith(text, "[")
      inside = text == "[$stanza]"
    elseif inside && !isempty(text)
      push!(names, strip(first(split(text, "="))))
    end
  end
  return names
end

fenced_julia_blocks(text) = [split(block.captures[1], "\n") for block in eachmatch(r"```julia[^\n]*\n(.*?)```"s, text)]

function lint_install_instructions(project, pages)
  sourced = stanza_names(project, "sources")
  isempty(sourced) ||
    error("$project takes $(join(sourced, ", ")) from `[sources]`: the suite would test code the reader never gets")
  siblings = filter(startswith("GBG"), stanza_names(project, "deps"))
  # A check that passes by reading nothing is a wish: if the parse comes back empty, say so rather
  # than certify every page clean.
  isempty(siblings) &&
    error("no GBG dependency was read from $project, so the install instructions cannot be checked")
  offenders = String[]
  for page in pages
    blocks = filter(lines -> any(contains(PACKAGE_REPOSITORY), lines), fenced_julia_blocks(read(page, String)))
    isempty(blocks) && push!(offenders, "$(basename(page)): the install instructions have vanished")
    for lines in blocks
      package = findfirst(contains(PACKAGE_REPOSITORY), lines)
      registry = findfirst(contains(REGISTRY), lines)
      registry === nothing ?
        push!(offenders, "$(basename(page)): an install block never adds the GBG registry") :
        registry > package &&
          push!(offenders, "$(basename(page)): an install block adds the GBG registry after the package that needs it")
      for name in siblings
        any(contains("github.com/GrigorySarnitsky/$name"), lines) &&
          push!(offenders, "$(basename(page)): $name is installed by URL, which gives its newest commit and not its release")
      end
    end
  end
  isempty(offenders) ||
    error("the install instructions do not take the reader's path:\n  " * join(offenders, "\n  "))
end
lint_install_instructions(joinpath(@__DIR__, "..", "Project.toml"),
                          [joinpath(@__DIR__, "src", "index.md"), joinpath(@__DIR__, "..", "README.md")])

makedocs(
  sitename  = "GBGCloudPhysics.jl",
  modules   = MODULES,
  checkdocs = :exports,                  # every exported name is documented, or the build fails
  doctest   = false,                     # the docstring examples are illustrations (some need Plots)
  # The spec is one long page by design — fourteen sections and forty-odd decision-log entries,
  # cross-linked throughout — and it crossed Documenter's default 200 KiB ceiling with decision 43.
  # That ceiling guards against a page slow to load; this one is text, it compresses to a fraction
  # of its size, and splitting it would break the cross-references that make the log usable. The
  # warning threshold stays where it is, so the page's growth keeps showing up in the build log.
  format    = Documenter.HTML(size_threshold = 500 * 2^10),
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
      "Cache"            => "api/Cache.md",
      "Generator"        => "api/Generator.md",
      "Propagator"       => "api/Propagator.md",
      "FieldDomain"      => "api/FieldDomain.md",
      "FieldObservables" => "api/FieldObservables.md",
      "FieldState"       => "api/FieldState.md",
      "FieldCache"       => "api/FieldCache.md",
      "FieldForcing"     => "api/FieldForcing.md",
      "FieldGenerator"   => "api/FieldGenerator.md",
      "FieldPropagator"  => "api/FieldPropagator.md",
      "Particles"        => "api/Particles.md",
      "CloudDNS"         => "api/CloudDNS.md",
      "ParcelModels"      => "api/ParcelModels.md",
      "StochasticModels" => "api/StochasticModels.md",
      "SimulationRun"    => "api/SimulationRun.md",
    ],
    "Architecture" => "architecture.md",
  ]
)

deploydocs(
  repo      = "github.com/GrigorySarnitsky/GBGCloudPhysics.jl",
  devbranch = "master",
)