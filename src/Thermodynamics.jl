"""
Something-something, all units are SI.
"""
module Thermodynamics

export thermodynamic_parameters, unified_thermodynamic_parameters

const R_a = 287.05
const R_v = 461.52
const c_p = 7/2 * R_a

"""
Standard value of gravitational acceleration
"""
const g = 9.80665

"Density of water"
const ρ_w = 1000
const ρ_i = 917

ρ_0(p, T) = p / (R_a * T)

p_w(T) = 611.2 * exp(17.62 * (T - 273.15) / (T - 30.03))
p_i(T) = 611.2 * exp(22.46 * (T - 273.15) / (T -  0.53))

L_w(T) = R_v * 4283.77 * T^2 / (T - 30.03)^2
L_i(T) = R_v * 6123.05 * T^2 / (T -  0.53)^2

ν(p, T)    = 1.327e-5 * 101325 / p * (T / 273.15)^1.81
ϰ_T(p, T)  = 1.869e-5 * 101325 / p * (T / 273.15)^1.81
ϰ_qv(p, T) = 2.178e-5 * 101325 / p * (T / 273.15)^1.81

ϰ(p, T) = √(ϰ_T(p, T) * ϰ_qv(p, T))

A_1(p, T, s_w_0) = (1 + s_w_0) * (L_w(T) / (c_p * R_v * T^2) - 1 / (R_a * T))

A_2_w(p, T, s_w_0) = R_v / R_a * p / p_w(T) + (1 + s_w_0) * L_w(T) * L_w(T) / (c_p * R_v * T^2)
A_2_i(p, T, s_w_0) = R_v / R_a * p / p_w(T) + (1 + s_w_0) * L_w(T) * L_i(T) / (c_p * R_v * T^2)

A_3_w(p, T) = 1 / ( R_a / R_v * ρ_w * L_w(T)^2 / (ϰ_T(p, T) * c_p * T * p) + ρ_w * R_v * T / (ϰ_qv(p, T) * p_w(T)) )
A_3_i(p, T) = 1 / ( R_a / R_v * ρ_i * L_i(T)^2 / (ϰ_T(p, T) * c_p * T * p) + ρ_i * R_v * T / (ϰ_qv(p, T) * p_i(T)) )

A_4(T) = p_w(T) / p_i(T)

s_w(q_v, p, T) = R_v / R_a * p / p_w(T) * q_v - 1
s_i(q_v, p, T) = R_v / R_a * p / p_i(T) * q_v - 1
q_v(s_w, p, T) = (1 + s_w) * R_a / R_v * p_w(T) / p


"""
    thermodynamic_parameters(p_0, T_0, s_w_0)

Compute a named tuple of thermodynamic parameters for the reference
pressure `p_0`, temperature `T_0`, and saturation ratio `s_w_0` using
the moist-air relationships defined in this module.
"""
function thermodynamic_parameters(p_0, T_0, s_w_0)
  parameters = (
    p_0 = p_0,
    T_0 = T_0,
    s_w_0 = s_w_0,
    q_v_0 = q_v(s_w_0, p_0, T_0),
    ρ_0 = ρ_0(p_0, T_0),
    ρ_w = ρ_w,
    ρ_i = ρ_i,
    A_1   = A_1(  p_0, T_0, s_w_0),
    A_2_w = A_2_w(p_0, T_0, s_w_0),
    A_2_i = A_2_i(p_0, T_0, s_w_0),
    A_3_w = A_3_w(p_0, T_0),
    A_3_i = A_3_i(p_0, T_0),
    A_4  = A_4(T_0),
    ν = ν(p_0, T_0),
    ϰ = ϰ(p_0, T_0),
    R_v = R_v,
    R_a = R_a,
    g = g,
  )
  
  return parameters
end


end #Thermodynamics
