"""
    ParcelModels

The parcel model: a `CloudSystem` simulated as ordinary differential equations for the parcel-mean
state. The air is well mixed and each population monodisperse, so one droplet radius and one ice
radius grow in the parcel-mean supersaturations over water and over ice. Those supersaturations
are not integrated: they are recovered at each instant from a conserved combination of
supersaturation and condensed water, leaving the two radii as the only integrated variables, which
the scheme advances as ``r^2``.

This module defines the model type. A run is set up with `simulate(ParcelModel(), system)` or as a
[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation), uses a linearly implicit scheme under
embedded-error step-size control, and locates the instant a phase evaporates completely; the result
is a [`ParcelRecord`](@ref GBGCloudPhysics.SimulationRun.ParcelRecord), callable at any time
within the recorded interval.

- [`ParcelModel`](@ref) — the model.
"""
module ParcelModels

export ParcelModel

"""
    ParcelModel()

The well-mixed parcel model: one mean droplet radius and one mean ice radius, growing in the
parcel-mean supersaturations over water and over ice with no turbulent fluctuations. The model
carries no settings of its own — the physics is the scenario's, and the numerics are chosen when a
run is set up. A population whose radii are given one
per particle is represented by the single radius of the same water content, ``\\langle r^3
\\rangle^{1/3}``.

`simulate(ParcelModel(), system)` simulates a
[`CloudSystem`](@ref GBGCloudPhysics.Systems.CloudSystem) and returns a
[`ParcelRecord`](@ref GBGCloudPhysics.SimulationRun.ParcelRecord): the time series of every
accepted step, readable as vectors and callable at a time within them for the interpolated state. By
default the run stops at glaciation — the instant the mean droplet radius reaches zero, located to a
tight bracket — so `record.t[end]` is the glaciation time [s]; pass `stop = nothing` and a `t_stop`
[s] to run on a time budget instead.

The remaining keywords are forwarded to
[`Simulation`](@ref GBGCloudPhysics.SimulationRun.Simulation), which is also how to drive the run
yourself. They are the integration scheme `scheme`, by default the linearly implicit
[`RosenbrockW34`](@ref GBGCloudPhysics.Propagator.RosenbrockW34), and the tolerances
`reltol = 1e-6` and `abstol = 1e-12` [m], relative and absolute, against which the step-size control
judges the scheme's embedded error estimate.

# Examples
```julia
record = simulate(ParcelModel(), system)          # to glaciation
record.t[end]                                     # the glaciation time [s]
record(record.t[end] / 2).r_w                     # the mean droplet radius halfway [m]

record = simulate(ParcelModel(), system; reltol = 1e-8, abstol = 1e-14)
```
"""
struct ParcelModel end

end # module ParcelModels
