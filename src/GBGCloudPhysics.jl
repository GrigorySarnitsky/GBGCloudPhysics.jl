"""
Our very own package for cloud simulation
"""
module GBGCloudPhysics

export thermodynamic_parameters,
       DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
       growth_rate, equilibrium_supersaturation, kinetic_factor,
       ReferenceState, Phase, GasPhase, CondensedPhase, element_type,
       Process, Condensation, Deposition, CloudSystem,
       ParcelModel, simulate, ParcelSolution,
       StationaryLangevin, NonstationaryLangevin,
       StationaryLangevinSolution, NonstationaryLangevinSolution,
       ExponentialHeun, ExponentialEuler, RosenbrockW34,
       Simulation, advance!, run!, GlaciationCriterion, current_time, current_step

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("Processes.jl")
using .Processes: DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
                  growth_rate, equilibrium_supersaturation, kinetic_factor

include("Systems.jl")
using .Systems: ReferenceState, Phase, GasPhase, CondensedPhase, element_type,
                Process, Condensation, Deposition, CloudSystem, simulate

include("State.jl")
include("Observables.jl")
include("Cache.jl")
include("Generator.jl")
include("Propagator.jl")
using .Propagator: ExponentialHeun, ExponentialEuler, RosenbrockW34

include("ParcelModel.jl")
using .ParcelModels: ParcelModel, ParcelSolution

include("StatisticalModel.jl")
using .StatisticalModels: StationaryLangevin, NonstationaryLangevin,
                          StationaryLangevinSolution, NonstationaryLangevinSolution

include("SimulationRun.jl")
using .SimulationRun: Simulation, advance!, run!, GlaciationCriterion, current_time, current_step


end # module GBGCloudPhysics
