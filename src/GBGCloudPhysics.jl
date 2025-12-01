"""
Our very own package for cloud simulation
"""
module GBGCloudPhysics


export thermodynamic_parameters,
       simulate_parcel

using DifferentialEquations

include("Thermodynamics.jl")
using .Thermodynamics: thermodynamic_parameters

include("ParcelModel.jl")
using .ParcelModel: simulate_parcel


end # module GBGCloudPhysics
