# .gbg/config.jl — this package's settings, as data.
#
# Read by `ConfigIO`, which parses this file and evaluates nothing: only literals and the constructors
# of `Model` are accepted. Every field not written here takes its default; write a line only where the
# default is wrong for this package.
Config(
    package = "GBGCloudPhysics",
    tool = v"2.9.1",
    docs_build = ["julia", "--project=docs", "docs/make.jl"],
    test = ["julia", "--project", "-e", "using Pkg; Pkg.test()"],
    leak_emails = ["grigory@sarnitsky.se"],
    copies = ["docs/src/architecture.md" => "docs/ARCHITECTURE.md"],
    switches = [
        Switch(target = Symbol("RULE.DOC.SHAPE"),
               files = ["docs/src/notation.md"],
               reason = "The notation page is tables, not prose: the check counts a whole Markdown table \
                         as one paragraph, so every table of symbols exceeds the 120-word cap, while the \
                         rule caps a paragraph of prose and the rubric reads a table row as standing alone. \
                         Owner-decided 2026-12-22."),
        Switch(target = Symbol("RULE.GIT.TRACKED"), files = ["docs/make_pdf.jl"],
               reason = "builds the documentation as one PDF on demand, from the pages and setup of docs/make.jl, which nothing else calls, as GBGHomogeneousTurbulence does (the owner, 2026-12-22)"),
    ],
    rules = [
        PatternRule(id = :in_house_vocabulary,
                    statement = "A docstring carries no word this package coined for its own structure and no metaphor borrowed from software: its reader is a cloud physicist who has never read ARCHITECTURE.md.",
                    filesets = [FileSet.DOCSTRINGS],
                    pattern = r"\brungs?\b|\bknobs?\b|front[- ]door|\bsugar\b|\bstampers?\b|\brun layer\b|\bhand-run\b|\bobservation-first\b|\breified\b|\bbitwise\b|\bledgers?\b|\bwitness(es)?\b|\bregisters?\b|\bladder\b|GBGHomogeneousTurbulence|\bSoA\b|\bFSAL\b|(?<!bin )\bedges?\b|\bslots?\b|\bstamps?\b|\bfooting\b|frozen supersaturation|observation callback"i),
    ],
)
