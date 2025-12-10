"""
Thermodynamic parameters for modeling mixed-phase clouds.
"""
module Thermodynamics

export R_a, R_v, c_p, g, ρ_w, ρ_i,
       ρ_a, p_v_w, p_v_i, L_w, L_i, ν, ϰ_T, ϰ_q_v, ϰ, A_1, A_2_w, A_2_i, A_3_w, A_3_i, A_4,
       s_w, s_i, q_v,
       thermodynamic_parameters #, unified_thermodynamic_parameters

"""
    R_a

Specific gas constant ``R_\\text{a}`` [J/(kg K)] of dry air, as specified by ISO standard atmosphere, [ISO 2533:1975](https://www.iso.org/standard/7472.html):
```math
  R_\\text{a} = 287.05 \\, \\frac{\\text{J}}{\\text{kg} \\, \\text{K}}.
```
"""
const R_a = 287.05

"""
    R_v

Specific gas constant ``R_\\text{a}`` [J/(kg K)] of water vapor, from _Thermal Physics of the Atmosphere_ by M. H. P. Ambaum, [10.1016/C2020-0-03048-3](https://doi.org/10.1016/C2020-0-03048-3)
"""
const R_v = 461.52

"""
    c_p

Specific heat capacity ``c_p`` [J/(kg K)] of dry air at constant pressure, calculated from [`R_a`](@ref) and assuming diatomic ideal gas:
```math
  c_p = \\frac{7}{2} R_\\text{a}.
```
"""
const c_p = 7/2 * R_a

"""
    g

Standard value of gravitational acceleration ``g`` [m/s²], as specified by ISO standard atmosphere, [ISO 2533:1975](https://www.iso.org/standard/7472.html):
```math
  g = 9.806\\,65 \\, \\frac{\\text{m}}{\\text{s}^2}.
```
"""
const g = 9.80665

"""
    ρ_w

Liquid water density ``\\rho_\\text{w}`` [kg/m³], from _Physics and chemistry of clouds_ by D. Lamb and J. Verlinde, [10.1017/CBO9780511976377](https://doi.org/10.1017/CBO9780511976377):
```math
  \\rho_\\text{w} = 1.00 \\times 10^3 \\, \\frac{\\text{kg}}{\\text{m}^3}.
```
"""
const ρ_w = 1000


"""
    ρ_i

Ice density ``\\rho_\\text{i}`` [kg/m³], from _Physics and chemistry of clouds_ by D. Lamb and J. Verlinde, [10.1017/CBO9780511976377](https://doi.org/10.1017/CBO9780511976377):
```math
  \\rho_\\text{i} = 0.917 \\times 10^3 \\, \\frac{\\text{kg}}{\\text{m}^3}.
```
"""
const ρ_i = 917


"""
    ρ_a(p, T)

Dry air density ``\\rho_\\text{a}`` [kg/m³] as a function of pressure `p` [Pa] and temperature `T` [K]. Calculated with the ideal gas law and [`R_a`](@ref):
```math
\\rho_\\text{a}(p, T) = \\frac{p}{R_\\text{a} T}.
```
"""
ρ_a(p, T) = p / (R_a * T)


"""
    p_v_w(T)

Saturation water vapor pressure ``p_{\\text{v}, \\text{w}}`` [Pa] over liquid water as a function of temperature `T` [K].
Based on WMO _Guide to Instruments and Methods of Observation_, Annex 4B, [10.59327/WMO/CIMO/1](https://doi.org/10.59327/WMO/CIMO/1):
```math
p_{\\text{v}, \\text{w}}(T) = 611.2 \\, \\text{Pa} \\exp\\biggl( 17.62 \\frac{T - 273.15 \\, \\text{K}}{T - 30.03 \\, \\text{K}} \\biggr).
```
"""
p_v_w(T) = 611.2 * exp(17.62 * (T - 273.15) / (T - 30.03))


"""
Saturation water vapor pressure ``p_{\\text{v}, \\text{i}}`` [Pa] over ice as a function of temperature `T` [K].
Based on WMO _Guide to Instruments and Methods of Observation_, Annex 4B, [10.59327/WMO/CIMO/1](https://doi.org/10.59327/WMO/CIMO/1):
```math
p_{\\text{v}, \\text{i}}(T) = 611.2 \\, \\text{Pa} \\exp\\biggl( 22.46 \\frac{T - 273.15 \\, \\text{K}}{T - 0.53 \\, \\text{K}} \\biggr).
```
"""
p_v_i(T) = 611.2 * exp(22.46 * (T - 273.15) / (T -  0.53))


"""
    L_w(T)

Latent heat of water evaporation ``L_\\text{w}`` [J/kg] as a function of temperature `T` [K],
based on the [Clausius–Clapeyron relation,](https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation) [`p_v_w`](@ref) and [`R_v`](@ref):
```math
L_\\text{w} = R_\\text{v} \\frac{4\\,283.77 \\, \\text{K} \\, T^2}{(T - 30.03 \\, \\text{K})^2}.
```
"""
L_w(T) = R_v * 4283.77 * T^2 / (T - 30.03)^2


"""
    L_i(T)

Latent heat of ice sublimation ``L_\\text{i}`` [J/kg] as a function of temperature `T` [K],
based on the [Clausius–Clapeyron relation,](https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation) [`p_v_i`](@ref) and [`R_v`](@ref):
```math
L_\\text{i} = R_\\text{v} \\frac{6\\,123.05 \\, \\text{K} \\, T^2}{(T - 0.53 \\, \\text{K})^2}.
```
"""
L_i(T) = R_v * 6123.05 * T^2 / (T -  0.53)^2


"""
    ν(p, T)

Kinematic viscosity of air ``\\nu`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
We use expression of W. J. Massman (1999), [10.1016/S1352-2310(98)00204-0](https://doi.org/10.1016/S1352-2310(98)00204-0):
```math
  \\nu(p, T) = 1.327 \\times 10^{-5} \\, \\frac{\\text{m}^2}{\\text{s}} \\frac{101\\,325\\,\\text{Pa}}{p} \\biggl(\\frac{T}{273.15\\,\\text{K}} \\biggr)^{\\!1.81}.
```
"""
ν(p, T)    = 1.327e-5 * 101325 / p * (T / 273.15)^1.81


"""
    ϰ_T(p, T)

Thermal diffusivity ``\\varkappa_T`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
We use expression of W. J. Massman (1999), [10.1016/S1352-2310(98)00204-0](https://doi.org/10.1016/S1352-2310(98)00204-0):
```math
  \\varkappa_T(p, T) = 1.869 \\times 10^{-5} \\, \\frac{\\text{m}^2}{\\text{s}} \\frac{101\\,325\\,\\text{Pa}}{p} \\biggl(\\frac{T}{273.15\\,\\text{K}} \\biggr)^{\\!1.81}.
```
"""
ϰ_T(p, T)  = 1.869e-5 * 101325 / p * (T / 273.15)^1.81


"""
    ϰ_q_v(p, T)

Water vapor diffusivity in air ``\\varkappa_{q_\\text{v}}`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
We use expression of W. J. Massman (1997), [10.1016/S1352-2310(97)00391-9](https://doi.org/10.1016/S1352-2310(97)00391-9):
```math
  \\varkappa_{q_\\text{v}}(p, T) = 2.178 \\times 10^{-5} \\, \\frac{\\text{m}^2}{\\text{s}} \\frac{101\\,325\\,\\text{Pa}}{p} \\biggl(\\frac{T}{273.15\\,\\text{K}} \\biggr)^{\\!1.81}.
```
"""
ϰ_q_v(p, T) = 2.178e-5 * 101325 / p * (T / 273.15)^1.81


"""
    ϰ(p, T)

Supersaturation diffusivity in air ``\\varkappa`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
```math
  \\varkappa(p, T) = \\sqrt{\\varkappa_T(p, T) \\varkappa_{q_\\text{v}}(p, T)}.
```
"""
ϰ(p, T) = √(ϰ_T(p, T) * ϰ_q_v(p, T))


"""
    A_1(T_0, s_w_0)

Thermodynamic coefficient ``A_1`` of the supersaturation equation as a function of reference pressure `p_0` [Pa], reference temperature `T_0` [K] and reference supersaturation `s_w_0` with respect to liquid water.
```math
  A_1(T_0, s_{\\text{w}, 0}) = (1 + s_{\\text{w}, 0}) \\biggl(\\frac{L_\\text{w}(T_0)}{c_p R_\\text{v} T_0^2} - \\frac{1}{R_\\text{a} T_0} \\biggr).
```
"""
A_1(T_0, s_w_0) = (1 + s_w_0) * (L_w(T_0) / (c_p * R_v * T_0^2) - 1 / (R_a * T_0))


"""
    A_2_w(p_0, T_0, s_w_0)

Thermodynamic coefficient ``A_{2, \\text{w}}`` of the supersaturation equation as a function of reference pressure `p_0` [Pa], reference temperature `T_0` [K] and reference supersaturation `s_w_0` with respect to liquid water.
```math
  A_{2, \\text{w}}(p_0, T_0, s_{\\text{w}, 0}) = \\frac{R_\\text{v}}{R_\\text{a}} \\frac{p_0}{p_{\\text{v}, \\text{w}}(T_0)} + (1 + s_{\\text{w}, 0}) \\frac{L_\\text{w}^2(T_0)}{c_p R_\\text{v} T_0^2}.
```
"""
A_2_w(p_0, T_0, s_w_0) = R_v / R_a * p / p_v_w(T) + (1 + s_w_0) * L_w(T) * L_w(T) / (c_p * R_v * T^2)


"""
    A_2_i(p_0, T_0, s_w_0)

Thermodynamic coefficient ``A_{2, \\text{i}}`` of the supersaturation equation as a function of reference pressure `p_0` [Pa], reference temperature `T_0` [K] and reference supersaturation `s_w_0` with respect to liquid water.
```math
  A_{2, \\text{i}}(p_0, T_0, s_{\\text{w}, 0}) = \\frac{R_\\text{v}}{R_\\text{a}} \\frac{p_0}{p_{\\text{v}, \\text{w}}(T_0)} + (1 + s_{\\text{w}, 0}) \\frac{L_\\text{w}(T_0) L_\\text{i}(T_0)}{c_p R_\\text{v} T_0^2}.
```
"""
A_2_i(p_0, T_0, s_w_0) = R_v / R_a * p / p_v_w(T) + (1 + s_w_0) * L_w(T) * L_i(T) / (c_p * R_v * T^2)


"""
    A_3_w(p, T)

Calculate thermodynamic coefficient A3 for water (A_3_w).
A_3_w is related to droplet growth/evaporation rates at certain pressure and temperature.
"""
A_3_w(p, T) = 1 / ( R_a / R_v * ρ_w * L_w(T)^2 / (ϰ_T(p, T) * c_p * T * p) + ρ_w * R_v * T / (ϰ_q_v(p, T) * p_v_w(T)) )

"""
    A_3_i(p, T)

Calculate thermodynamic coefficient A3 for ice (A_3_i).
A_3_i is related to ice particle growth/sublimation rates at certain pressure and temperature.
"""
A_3_i(p, T) = 1 / ( R_a / R_v * ρ_i * L_i(T)^2 / (ϰ_T(p, T) * c_p * T * p) + ρ_i * R_v * T / (ϰ_q_v(p, T) * p_v_i(T)) )


"""
    A_4(T)

Calculate A_4 as the ratio of saturated vapor pressure over water to saturated vapor pressure over ice at the reference temperature.
p_v_w(T): maximum water vapor the air can hold before condensing into droplet (liquid).
p_v_i(T): maximum water vapor the air can hold before depositing into ice particle.
A4 > 1 indicates the air can hold more vapor over water than over ice at certain T --> the air will favor ice formation over droplet condensation. 
```math
  A_4(T) = \\frac{p_{\\text{v}, \\text{w}}(T)}{p_{\\text{v}, \\text{i}}(T)}
```
"""
A_4(T) = p_v_w(T) / p_v_i(T)

"""
Calculate supersaturation with respect to water.
s_w = 0: saturated (equilibrium).
s_w < 0: subsaturated (droplet evaporates to water vapor).
s_w > 0: supersaturated (water vapor condenses to droplet).
"""
s_w(q_v, p, T) = R_v / R_a * p / p_v_w(T) * q_v - 1

"""
Calculate superaturation with respect to ice.
s_i = 0: saturated (equilibrium).
s_i < 0: subsaturated (ice sublimates to water vapor).
s_i > 0: supersaturated (water vapor becomes ice).
"""
s_i(q_v, p, T) = R_v / R_a * p / p_v_i(T) * q_v - 1

"""
Calculate water vapor mixing ratio (q_v) as a function of supersaturation with respect to water (s_w).
"""
q_v(s_w, p, T) = (1 + s_w) * R_a / R_v * p_v_w(T) / p

"""
    thermodynamic_parameters(p_0, T_0, s_w_0)

Return a `NamedTuple` with thermodynamic parameters evaluated at the reference state with pressure `p_0` [Pa], temperature `T_0` [K] and supersaturation with respect to
liquid water `s_w_0`. These reference values ``p_0``, ``T_0`` and ``s_{\\text{w}, 0}`` correspond to the domain-averaged values of the Oberbeck-Boussinesq approximation.

All quantities are computed using the functions and constants defined in this module, `GBGCloudPhysics.Thermodynamics`.

The returned tuple has the fields

  - `p_0`, `T_0`, `s_w_0`: reference pressure ``p_0`` [Pa], temperature ``T_0`` [K] and supersaturation ``s_{\\text{w}, 0}`` with respect to liquid water.
  - `q_v_0`: water-vapour mixing ratio ``q_{\\text{v}, 0}`` of the reference state, see [`q_v`](@ref).
  - `ρ_0`: dry-air density ``\\rho_a(p_0, T_0)`` [kg/m³] at the reference state, see [`ρ_a`](@ref).
  - `ρ_w`, `ρ_i`: liquid-water and ice densities, ``\\rho_\\text{w}`` and ``\\rho_\\text{i}`` [kg/m³], see [`ρ_w`](@ref), [`ρ_i`](@ref).
  - `A_1`, `A_2_w`, `A_2_i`:  thermodynamic coefficients of the supersaturation equation,  see [`A_1`](@ref), [`A_2_w`](@ref), [`A_2_i`](@ref).
  - `ν`: kinematic viscosity ``\nu(p_0, T_0)`` [m²/s] at the reference state, see [`ν`](@ref).
  - `ϰ`: supersaturation diffusivity ``\\varkappa(p_0, T_0)`` [m²/s] at the reference state, see [`ϰ`](@ref).
  - `R_a`, `R_v`: specific gas constants ``R_\\text{a}`` and ``R_\\text{v}`` [J/(kg K)] of dry air and water vapor, see [`R_v`](@ref), [`R_a`](@ref).
  - `g`: gravitational acceleration, see [`g`](@ref) [m/s²].

This function is a convenience constructor for passing a self-consistent set of thermodynamic parameters to cloud models.
"""
function thermodynamic_parameters(p_0, T_0, s_w_0)
  parameters = (
    p_0 = p_0,
    T_0 = T_0,
    s_w_0 = s_w_0,
    q_v_0 = q_v(s_w_0, p_0, T_0),
    ρ_0 = ρ_a(p_0, T_0),
    ρ_w = ρ_w,
    ρ_i = ρ_i,
    A_1   = A_1(T_0, s_w_0),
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
