"""
Our very own package for cloud simulation
"""
module GBGCloudPhysics

export thermodynamic_parameters,
       DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
       growth_rate, equilibrium_supersaturation, kinetic_factor,
       parcel_model_parameters, simulate_parcel_model,
       stationary_langevin_model_parameters,    simulate_stationary_langevin_model,
       nonstationary_langevin_model_parameters, simulate_nonstationary_langevin_model

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("Processes.jl")
using .Processes: DiffusionalGrowth, KöhlerKelvin, KineticCorrection,
                  growth_rate, equilibrium_supersaturation, kinetic_factor

include("ParcelModel.jl")
using .ParcelModel: parcel_model_parameters, simulate_parcel_model

include("StatisticalModel.jl")
using .StatisticalModel: stationary_langevin_model_parameters,    simulate_stationary_langevin_model,
                         nonstationary_langevin_model_parameters, simulate_nonstationary_langevin_model


end # module GBGCloudPhysics
