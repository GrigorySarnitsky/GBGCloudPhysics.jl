"""
    ParcelModels

The parcel-model rung: realize a `CloudSystem` as a 0-D ODE for the parcel-mean state. Well-mixed
and monodisperse; the parcel-mean supersaturation is reconstructed from the conserved invariant
``s_{\\text{w},\\text{inv}}`` rather than integrated, and the state is the radii themselves, the
scheme advancing them through ``r^2``. This module holds the rung's model type; the
run itself — a linearly-implicit scheme under embedded-error step control, with the evaporation
crossing located by `Propagator` — is the run layer's (`SimulationRun`), reached through
`simulate(ParcelModel(), system)` or a `Simulation`, whose `ParcelRecorder` is the recorded, callable
result.

- [`ParcelModel`](@ref) — the rung.
"""
module ParcelModels

export ParcelModel

"""
    ParcelModel()

The 0-D parcel-model rung. Realize a scenario with `simulate(ParcelModel(), system)`, or assemble a
`Simulation(ParcelModel(), system)` and drive it yourself.
"""
struct ParcelModel end

end # module ParcelModels
