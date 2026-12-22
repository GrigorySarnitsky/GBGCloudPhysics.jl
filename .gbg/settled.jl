# .gbg/settled.jl — what the owner has already decided, and agents are told not to report.
#
# Read as data by ConfigIO, which evaluates nothing. Written by `gbg answer`; no build, test
# or check reads it, and only the agents of a run are shown it.
[
    Settled(question = "2026-12-21-documentation-review-01-004-code",
            text = "(b), owner 2026-12-22: leave the copies of the sink, the Langevin model blocks and the phase relaxation rate, so each docstring reads on its own without following a link.",
            date = "2026-12-22",
            locations = [
                Location(file = "src/Generator.jl", node = "rhs!", text = "The sink on a particle's fluctuation is", line = 966),
                Location(file = "src/Generator.jl", node = "conditional_condensation_rate", text = "linearly on its query grid (zero outside it), or the regression slope times `s`. The sink on a", line = 1269),
                Location(file = "src/Cache.jl", node = "conditional_condensation_rate_at_droplets", text = "The name says where the rate is evaluated, not whose rate it is. The supersaturation sink on a", line = 227),
                Location(file = "src/Generator.jl", node = "StationaryLangevin", text = "The parcel-mean supersaturations ``\\\\langle s_\\\\text{w} \\\\rangle`` and ``\\\\langle s_\\\\text{i} \\\\rangle`` over water and ice evolve as", line = 569),
                Location(file = "src/Generator.jl", node = "NonstationaryLangevin", text = "The parcel-mean supersaturations ``\\\\langle s_\\\\text{w} \\\\rangle`` and ``\\\\langle s_\\\\text{i} \\\\rangle`` over water and ice evolve as", line = 733),
                Location(file = "src/Generator.jl", node = "DNS", text = "\\\\tau_\\\\text{phase}^{-1} = \\\\frac{4\\\\pi}{\\\\rho_0}\\\\bigl(\\\\lambda_{2,\\\\text{w}} A_{2,\\\\text{w}} \\\\lambda_{3,\\\\text{w}} A_{3,\\\\text{w}} \\\\rho_\\\\text{w} n_\\\\text{w} \\\\langle r_\\\\text{w}\\\\rangle", line = 2083),
                Location(file = "src/Generator.jl", node = "growth_jacobian", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 315),
                Location(file = "src/Generator.jl", node = "growth_jacobian", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 316),
                Location(file = "src/Generator.jl", node = "StationaryLangevin", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 573),
                Location(file = "src/Generator.jl", node = "StationaryLangevin", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 576),
                Location(file = "src/Generator.jl", node = "StationaryLangevin", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 601),
                Location(file = "src/Generator.jl", node = "NonstationaryLangevin", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 737),
                Location(file = "src/Generator.jl", node = "NonstationaryLangevin", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 740),
                Location(file = "src/Generator.jl", node = "NonstationaryLangevin", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 758),
                Location(file = "src/Observables.jl", node = "mean_water_supersaturation", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 76),
                Location(file = "src/Observables.jl", node = "mean_ice_supersaturation", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 132),
                Location(file = "src/State.jl", node = "LangevinState", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 130),
                Location(file = "src/State.jl", node = "DNSState", text = "\\\\langle s_\\\\text{w} \\\\rangle", line = 940),
                Location(file = "src/Generator.jl", node = "StationaryLangevin", text = "\\\\langle s_\\\\text{i} \\\\rangle", line = 575),
                Location(file = "src/Generator.jl", node = "StationaryLangevin", text = "\\\\langle s_\\\\text{i} \\\\rangle", line = 606),
                Location(file = "src/Generator.jl", node = "NonstationaryLangevin", text = "\\\\langle s_\\\\text{i} \\\\rangle", line = 739),
                Location(file = "src/Generator.jl", node = "NonstationaryLangevin", text = "\\\\langle s_\\\\text{i} \\\\rangle", line = 763),
            ]),
]
