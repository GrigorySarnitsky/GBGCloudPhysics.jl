"""
Our very own package for cloud simulation
"""
module GBGCloudPhysics

export thermodynamic_parameters,
       parcel_model_parameters, simulate_parcel_model,
       basic_langevin_model_parameters, simulate_basic_langevin_model

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("ParcelModel.jl")
using .ParcelModel: parcel_model_parameters, simulate_parcel_model

include("StatisticalModel.jl")
using .StatisticalModel: basic_langevin_model_parameters, simulate_basic_langevin_model


end # module GBGCloudPhysics
