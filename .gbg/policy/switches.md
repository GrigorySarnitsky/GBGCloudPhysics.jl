<!-- gbg:managed begin v2.9.0 — rewritten by `gbg sync`; do not edit -->
# What GBGCloudPhysics has switched off

Each entry names a rule this package does not hold itself to, and why. A rule listed
here is read as the entry states it.

- `RULE.DOC.SHAPE` — The notation page is tables, not prose: the check counts a whole Markdown table as one paragraph, so every table of symbols exceeds the 120-word cap, while the rule caps a paragraph of prose and the rubric reads a table row as standing alone. Owner-decided 2026-12-22. (`docs/src/notation.md`)
- `RULE.GIT.TRACKED` — builds the documentation as one PDF on demand, from the pages and setup of docs/make.jl, which nothing else calls, as GBGHomogeneousTurbulence does (the owner, 2026-12-22) (`docs/make_pdf.jl`)

Rules this package adds for itself, which are nobody else's:

- `in_house_vocabulary` — A docstring carries no word this package coined for its own structure and no metaphor borrowed from software: its reader is a cloud physicist who has never read ARCHITECTURE.md.

<!-- gbg:managed end -->
