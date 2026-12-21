"""
    Thermodynamics

The thermodynamics of moist air on which the mixed-phase cloud models are built: the physical
constants, the saturation vapor pressures and latent heats over liquid water and over ice, the
transport coefficients of air, the coefficients ``A_1`` to ``A_4`` in which the supersaturation and
particle-growth equations are written (see
[`StationaryLangevin`](@ref GBGCloudPhysics.Generator.StationaryLangevin) and
[`DiffusionalGrowth`](@ref GBGCloudPhysics.Processes.DiffusionalGrowth)), and the conversions between the water vapor mixing ratio and
the supersaturations.

Everything here is a small function of pressure `p` [Pa], temperature `T` [K] and, where it enters,
the supersaturation `s_w` over liquid water; nothing here keeps a value between calls. A simulation evaluates them
once at its reference pressure, temperature and supersaturation, in its
[`Conditions`](@ref GBGCloudPhysics.Generator.Conditions), and thereafter works with those numbers;
`thermodynamic_parameters` gives the whole set at a reference state at once. The names are
public but not exported: call them qualified, `GBGCloudPhysics.Thermodynamics.A_3_w(p, T)`, or import
them by name, `using GBGCloudPhysics.Thermodynamics: A_3_w`.

- [`R_a`](@ref), [`R_v`](@ref), [`c_p`](@ref), [`g`](@ref), [`ρ_w`](@ref), [`ρ_i`](@ref) — the constants: the specific gas constants of dry air and of water vapor, the heat capacity of dry air at constant pressure, the gravitational acceleration, and the densities of liquid water and of ice.
- [`ρ_a`](@ref) — the density of dry air at a given pressure and temperature.
- [`p_v_w`](@ref), [`p_v_i`](@ref), [`L_w`](@ref), [`L_i`](@ref) — the saturation water vapor pressures over liquid water and over ice, and the latent heats of evaporation and of sublimation.
- [`ν`](@ref), [`ϰ_T`](@ref), [`ϰ_q_v`](@ref), [`ϰ`](@ref) — the kinematic viscosity of air and the thermal, water vapor and supersaturation diffusivities.
- [`A_1`](@ref), [`A_2_w`](@ref), [`A_2_i`](@ref) — the coefficients of the supersaturation equation: the production by the updraft, and the depletion by condensation onto droplets and deposition onto ice.
- [`A_3_w`](@ref), [`A_3_i`](@ref), [`A_4`](@ref) — the coefficients of droplet and ice particle growth, and the ratio of the two saturation vapor pressures, which converts the supersaturation over water into the one over ice.
- [`s_w`](@ref), [`s_i`](@ref), [`q_v`](@ref) — the conversions between the water vapor mixing ratio and the supersaturations over liquid water and over ice.
- [`thermodynamic_parameters`](@ref) — every constant and coefficient of this module evaluated at a reference state, as one named tuple, every number in the floating-point type of the arguments.
"""
module Thermodynamics

# Public, not exported: the relations are the notes' symbols, called qualified, so they take no
# short name from a user's namespace (the target architecture's naming policy).
public R_a, R_v, c_p, g, ρ_w, ρ_i,
       ρ_a, p_v_w, p_v_i, L_w, L_i, ν, ϰ_T, ϰ_q_v, ϰ, A_1, A_2_w, A_2_i, A_3_w, A_3_i, A_4,
       s_w, s_i, q_v,
       thermodynamic_parameters

"""
    R_a

This is the specific gas constant ``R_\\text{a}`` [J/(kg K)] of dry air, as specified by ISO standard atmosphere, [ISO 2533:1975](https://www.iso.org/standard/7472.html):
```math
  R_\\text{a} = 287.05 \\, \\frac{\\text{J}}{\\text{kg} \\, \\text{K}}.
```
"""
const R_a = 287.05

"""
    R_v

This is the specific gas constant ``R_\\text{v}`` [J/(kg K)] of water vapor, from Ambaum (2021):
```math
  R_\\text{v} = 461.52 \\, \\frac{\\text{J}}{\\text{kg} \\, \\text{K}}.
```

# References
- Ambaum, M. H. P. (2021). [*Thermal Physics of the Atmosphere*](https://doi.org/10.1016/C2020-0-03048-3), 2nd ed. Elsevier.
"""
const R_v = 461.52


"""
    c_p

This is the specific heat capacity ``c_p`` [J/(kg K)] of dry air at constant pressure, calculated from [`R_a`](@ref) for a diatomic ideal gas:
```math
  c_p = \\frac{7}{2} R_\\text{a}.
```
"""
const c_p = 7/2 * R_a

"""
    g

This is the standard gravitational acceleration ``g`` [m/s²], as specified by ISO standard atmosphere, [ISO 2533:1975](https://www.iso.org/standard/7472.html):
```math
  g = 9.806\\,65 \\, \\frac{\\text{m}}{\\text{s}^2}.
```
"""
const g = 9.80665

"""
    ρ_w

This is the liquid water density ``\\rho_\\text{w}`` [kg/m³], from Lamb & Verlinde (2011):
```math
  \\rho_\\text{w} = 1.00 \\times 10^3 \\, \\frac{\\text{kg}}{\\text{m}^3}.
```

# References
- Lamb, D. & Verlinde, J. (2011). [*Physics and Chemistry of Clouds*](https://doi.org/10.1017/CBO9780511976377). Cambridge University Press.
"""
const ρ_w = 1000


"""
    ρ_i

This is the ice density ``\\rho_\\text{i}`` [kg/m³], from Lamb & Verlinde (2011):
```math
  \\rho_\\text{i} = 0.917 \\times 10^3 \\, \\frac{\\text{kg}}{\\text{m}^3}.
```

# References
- Lamb, D. & Verlinde, J. (2011). [*Physics and Chemistry of Clouds*](https://doi.org/10.1017/CBO9780511976377). Cambridge University Press.
"""
const ρ_i = 917


"""
    ρ_a(p, T)

The function returns the dry air density ``\\rho_\\text{a}`` [kg/m³] as a function of pressure `p` [Pa] and temperature `T` [K]. It is calculated with the ideal gas law and [`R_a`](@ref):
```math
\\rho_\\text{a}(p, T) = \\frac{p}{R_\\text{a} T}.
```
"""
ρ_a(p, T) = p / (R_a * T)


"""
    p_v_w(T)

The function returns the saturation water vapor pressure ``p_{\\text{v}, \\text{w}}`` [Pa] over liquid water as a function of temperature `T` [K].
It is based on the WMO's *Guide to Instruments and Methods of Observation* (WMO 2024), Annex 4B:
```math
p_{\\text{v}, \\text{w}}(T) = 611.2 \\, \\text{Pa} \\exp\\biggl( 17.62 \\frac{T - 273.15 \\, \\text{K}}{T - 30.03 \\, \\text{K}} \\biggr).
```

# References
- World Meteorological Organization (2024). [*Guide to Instruments and Methods of Observation (WMO-No. 8), Volume I – Measurement of Meteorological Variables*](https://doi.org/10.59327/WMO/CIMO/1). WMO.
"""
p_v_w(T) = 611.2 * exp(17.62 * (T - 273.15) / (T - 30.03))


"""
    p_v_i(T)

The function returns the saturation water vapor pressure ``p_{\\text{v}, \\text{i}}`` [Pa] over ice as a function of temperature `T` [K].
It is based on the WMO's *Guide to Instruments and Methods of Observation* (WMO 2024), Annex 4B:
```math
p_{\\text{v}, \\text{i}}(T) = 611.2 \\, \\text{Pa} \\exp\\biggl( 22.46 \\frac{T - 273.15 \\, \\text{K}}{T - 0.53 \\, \\text{K}} \\biggr).
```

# References
- World Meteorological Organization (2024). [*Guide to Instruments and Methods of Observation (WMO-No. 8), Volume I – Measurement of Meteorological Variables*](https://doi.org/10.59327/WMO/CIMO/1). WMO.
"""
p_v_i(T) = 611.2 * exp(22.46 * (T - 273.15) / (T -  0.53))


"""
    L_w(T)

The function returns the latent heat of water evaporation ``L_\\text{w}`` [J/kg] as a function of temperature `T` [K],
based on the [Clausius–Clapeyron relation,](https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation) [`p_v_w`](@ref) and [`R_v`](@ref):
```math
L_\\text{w}(T) = R_\\text{v} \\frac{4\\,283.77 \\, \\text{K} T^2}{(T - 30.03 \\, \\text{K})^2}.
```
"""
L_w(T) = R_v * 4283.77 * T^2 / (T - 30.03)^2


"""
    L_i(T)

The function returns the latent heat of ice sublimation ``L_\\text{i}`` [J/kg] as a function of temperature `T` [K],
based on the [Clausius–Clapeyron relation,](https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation) [`p_v_i`](@ref) and [`R_v`](@ref):
```math
L_\\text{i}(T) = R_\\text{v} \\frac{6\\,123.05 \\, \\text{K} T^2}{(T - 0.53 \\, \\text{K})^2}.
```
"""
L_i(T) = R_v * 6123.05 * T^2 / (T -  0.53)^2


"""
    ν(p, T)

The function returns the kinematic viscosity of air ``\\nu`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
We use the parametrization of Massman (1999):
```math
  \\nu(p, T) = 1.327 \\times 10^{-5} \\, \\frac{\\text{m}^2}{\\text{s}} \\frac{101\\,325\\,\\text{Pa}}{p} \\biggl(\\frac{T}{273.15\\,\\text{K}} \\biggr)^{\\!1.81}.
```

# References
- Massman, W. J. (1999). [*Molecular diffusivities of Hg vapor in air, O₂ and N₂ near STP and the kinematic viscosity and thermal diffusivity of air near STP*](https://doi.org/10.1016/S1352-2310(98)00204-0). *Atmos. Environ.* 33, 453–457.
"""
ν(p, T) = 1.327e-5 * 101325 / p * (T / 273.15)^1.81


"""
    ϰ_T(p, T)

The function returns the thermal diffusivity ``\\varkappa_T`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
We use the parametrization of Massman (1999):
```math
  \\varkappa_T(p, T) = 1.869 \\times 10^{-5} \\, \\frac{\\text{m}^2}{\\text{s}} \\frac{101\\,325\\,\\text{Pa}}{p} \\biggl(\\frac{T}{273.15\\,\\text{K}} \\biggr)^{\\!1.81}.
```

# References
- Massman, W. J. (1999). [*Molecular diffusivities of Hg vapor in air, O₂ and N₂ near STP and the kinematic viscosity and thermal diffusivity of air near STP*](https://doi.org/10.1016/S1352-2310(98)00204-0). *Atmos. Environ.* 33, 453–457.
"""
ϰ_T(p, T) = 1.869e-5 * 101325 / p * (T / 273.15)^1.81


"""
    ϰ_q_v(p, T)

The function returns the water vapor diffusivity in air ``\\varkappa_{q_\\text{v}}`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
We use the parametrization of Massman (1998):
```math
  \\varkappa_{q_\\text{v}}(p, T) = 2.178 \\times 10^{-5} \\, \\frac{\\text{m}^2}{\\text{s}} \\frac{101\\,325\\,\\text{Pa}}{p} \\biggl(\\frac{T}{273.15\\,\\text{K}} \\biggr)^{\\!1.81}.
```

# References
- Massman, W. J. (1998). [*A review of the molecular diffusivities of H₂O, CO₂, CH₄, CO, O₃, SO₂, NH₃, N₂O, NO, and NO₂ in air, O₂ and N₂ near STP*](https://doi.org/10.1016/S1352-2310(97)00391-9). *Atmos. Environ.* 32, 1111–1127.
"""
ϰ_q_v(p, T) = 2.178e-5 * 101325 / p * (T / 273.15)^1.81


"""
    ϰ(p, T)

The function returns the supersaturation diffusivity in air ``\\varkappa`` [m²/s] as a function of pressure `p` [Pa] and temperature `T` [K].
It is calculated as the geometric mean of [`ϰ_T`](@ref) and [`ϰ_q_v`](@ref):
```math
  \\varkappa(p, T) = \\sqrt{\\varkappa_T(p, T) \\varkappa_{q_\\text{v}}(p, T)}.
```
"""
ϰ(p, T) = √(ϰ_T(p, T) * ϰ_q_v(p, T))


"""
    A_1(T, s_w)

The function returns the thermodynamic coefficient ``A_1`` [s²/m²] of the supersaturation equation as a function of temperature `T` [K] and supersaturation `s_w` with respect to liquid water.
It is calculated using [`R_a`](@ref), [`R_v`](@ref), [`c_p`](@ref), [`L_w`](@ref):
```math
  A_1(T, s_{\\text{w}}) = (1 + s_\\text{w}) \\biggl(\\frac{L_\\text{w}(T)}{c_p R_\\text{v} T^2} - \\frac{1}{R_\\text{a} T} \\biggr).
```
"""
A_1(T, s_w) = (1 + s_w) * (L_w(T) / (c_p * R_v * T^2) - 1 / (R_a * T))


"""
    A_2_w(p, T, s_w)

The function returns the thermodynamic coefficient ``A_{2, \\text{w}}`` (dimensionless) of the supersaturation equation as a function of pressure `p` [Pa], temperature `T` [K] and supersaturation `s_w` with respect to liquid water.
It is calculated using [`R_a`](@ref), [`R_v`](@ref), [`c_p`](@ref), [`L_w`](@ref), [`p_v_w`](@ref):
```math
  A_{2, \\text{w}}(p, T, s_\\text{w}) = \\frac{R_\\text{v}}{R_\\text{a}} \\frac{p}{p_{\\text{v}, \\text{w}}(T)} + (1 + s_\\text{w}) \\frac{L_\\text{w}^2(T)}{c_p R_\\text{v} T^2}.
```

# Arguments
- `p` — the pressure [Pa].
- `T` — the temperature [K].
- `s_w` — the supersaturation over liquid water.
"""
A_2_w(p, T, s_w) = R_v / R_a * p / p_v_w(T) + (1 + s_w) * L_w(T) * L_w(T) / (c_p * R_v * T^2)


"""
    A_2_i(p, T, s_w)

The function returns the thermodynamic coefficient ``A_{2, \\text{i}}`` (dimensionless) of the supersaturation equation as a function of pressure `p` [Pa], temperature `T` [K] and supersaturation `s_w` with respect to liquid water.
It is calculated using [`R_a`](@ref), [`R_v`](@ref), [`c_p`](@ref), [`L_w`](@ref), [`L_i`](@ref), [`p_v_w`](@ref):
```math
  A_{2, \\text{i}}(p, T, s_\\text{w}) = \\frac{R_\\text{v}}{R_\\text{a}} \\frac{p}{p_{\\text{v}, \\text{w}}(T)} + (1 + s_\\text{w}) \\frac{L_\\text{w}(T) L_\\text{i}(T)}{c_p R_\\text{v} T^2}.
```

# Arguments
- `p` — the pressure [Pa].
- `T` — the temperature [K].
- `s_w` — the supersaturation over liquid water.
"""
A_2_i(p, T, s_w) = R_v / R_a * p / p_v_w(T) + (1 + s_w) * L_w(T) * L_i(T) / (c_p * R_v * T^2)


"""
    A_3_w(p, T)

The function returns the thermodynamic coefficient ``A_{3, \\text{w}}`` [m²/s] of droplet growth as a function of pressure `p` [Pa] and temperature `T` [K].
It is calculated using [`R_a`](@ref), [`R_v`](@ref), [`ρ_w`](@ref), [`c_p`](@ref), [`L_w`](@ref), [`p_v_w`](@ref), [`ϰ_T`](@ref), [`ϰ_q_v`](@ref):
```math
  A_{3, \\text{w}}(p, T) = \\biggl(
    \\frac{R_\\text{a}}{R_\\text{v}} \\frac{\\rho_\\text{w} L_\\text{w}^2(T)}{\\varkappa_T(p, T) c_p p T} + \\frac{\\rho_\\text{w} R_\\text{v} T}{\\varkappa_{q_\\text{v}}(p, T) p_{\\text{v}, \\text{w}}(T)}
  \\biggr)^{\\!-1}.
```
"""
A_3_w(p, T) = 1 / ( R_a / R_v * ρ_w * L_w(T)^2 / (ϰ_T(p, T) * c_p * p * T) + ρ_w * R_v * T / (ϰ_q_v(p, T) * p_v_w(T)) )


"""
    A_3_i(p, T)

The function returns the thermodynamic coefficient ``A_{3, \\text{i}}`` [m²/s] of ice particle growth as a function of pressure `p` [Pa] and temperature `T` [K].
It is calculated using [`R_a`](@ref), [`R_v`](@ref), [`ρ_i`](@ref), [`c_p`](@ref), [`L_i`](@ref), [`p_v_i`](@ref), [`ϰ_T`](@ref), [`ϰ_q_v`](@ref):

```math
  A_{3, \\text{i}}(p, T) = \\biggl(
    \\frac{R_\\text{a}}{R_\\text{v}} \\frac{\\rho_\\text{i} L_\\text{i}^2(T)}{\\varkappa_T(p, T) c_p p T} + \\frac{\\rho_\\text{i} R_\\text{v} T}{\\varkappa_{q_\\text{v}}(p, T) p_{\\text{v}, \\text{i}}(T)}
  \\biggr)^{\\!-1}.
```
"""
A_3_i(p, T) = 1 / ( R_a / R_v * ρ_i * L_i(T)^2 / (ϰ_T(p, T) * c_p * p * T) + ρ_i * R_v * T / (ϰ_q_v(p, T) * p_v_i(T)) )


"""
    A_4(T)

The function returns the thermodynamic coefficient ``A_4`` as a function of temperature `T` [K], defined as the ratio of the saturation water vapor pressures [`p_v_w`](@ref) and [`p_v_i`](@ref):
```math
  A_4(T) = \\frac{p_{\\text{v}, \\text{w}}(T)}{p_{\\text{v}, \\text{i}}(T)}.
```
"""
A_4(T) = p_v_w(T) / p_v_i(T)


"""
    s_w(q_v, p, T)

The function returns the supersaturation ``s_\\text{w}`` of water vapor with respect to liquid water as a function of water vapor mixing ratio `q_v`, pressure `p` [Pa] and temperature `T` [K].
It is calculated using [`R_v`](@ref), [`R_a`](@ref) and [`p_v_w`](@ref):
```math
  s_\\text{w}(q_\\text{v}, p, T) = \\frac{R_\\text{v}}{R_\\text{a}} \\frac{p}{p_{\\text{v}, \\text{w}}(T)} q_\\text{v} - 1.
```

# Arguments
- `q_v` — the water vapor mixing ratio [kg/kg].
- `p` — the pressure [Pa].
- `T` — the temperature [K].
"""
s_w(q_v, p, T) = R_v / R_a * p / p_v_w(T) * q_v - 1


"""
    s_i(q_v, p, T)

The function returns the supersaturation ``s_\\text{i}`` of water vapor with respect to ice as a function of water vapor mixing ratio `q_v`, pressure `p` [Pa] and temperature `T` [K].
It is calculated using [`R_v`](@ref), [`R_a`](@ref) and [`p_v_i`](@ref):
```math
  s_\\text{i}(q_\\text{v}, p, T) = \\frac{R_\\text{v}}{R_\\text{a}} \\frac{p}{p_{\\text{v}, \\text{i}}(T)} q_\\text{v} - 1.
```

# Arguments
- `q_v` — the water vapor mixing ratio [kg/kg].
- `p` — the pressure [Pa].
- `T` — the temperature [K].
"""
s_i(q_v, p, T) = R_v / R_a * p / p_v_i(T) * q_v - 1


"""
    q_v(s_w, p, T)

The function returns the water vapor mixing ratio ``q_\\text{v}`` as a function of supersaturation with respect to liquid water `s_w`, pressure `p` [Pa] and temperature `T` [K]. It is calculated using [`R_a`](@ref), [`R_v`](@ref) and [`p_v_w`](@ref):
```math
  q_\\text{v}(s_\\text{w}, p, T) = (1 + s_\\text{w}) \\frac{R_\\text{a}}{R_\\text{v}} \\frac{p_{\\text{v}, \\text{w}}(T)}{p}.
```

# Arguments
- `s_w` — the supersaturation over liquid water.
- `p` — the pressure [Pa].
- `T` — the temperature [K].
"""
q_v(s_w, p, T) = (1 + s_w) * R_a / R_v * p_v_w(T) / p


"""
    thermodynamic_parameters(; p_0, T_0, s_w_0)

Return a `NamedTuple` with thermodynamic parameters evaluated at the reference values of pressure `p_0` [Pa], temperature `T_0` [K] and supersaturation with respect to
liquid water `s_w_0`. These reference values ``p_0``, ``T_0`` and ``s_{\\text{w}, 0}`` correspond to the domain-averaged values of the Oberbeck–Boussinesq approximation.

All quantities are computed using the functions and constants defined in this module, `GBGCloudPhysics.Thermodynamics`.

The returned tuple has the fields

  - `p_0`, `T_0`, `s_w_0`: reference pressure ``p_0`` [Pa], temperature ``T_0`` [K] and supersaturation ``s_{\\text{w}, 0}`` with respect to liquid water.
  - `q_v_0`: water vapor mixing ratio ``q_{\\text{v}, 0}``, see [`q_v`](@ref).
  - `ρ_0`: dry-air density ``\\rho_\\text{a}(p_0, T_0)`` [kg/m³], see [`ρ_a`](@ref).
  - `ρ_w`, `ρ_i`: liquid-water and ice densities, ``\\rho_\\text{w}`` and ``\\rho_\\text{i}`` [kg/m³], see [`ρ_w`](@ref), [`ρ_i`](@ref).
  - `A_1`, `A_2_w`, `A_2_i`: thermodynamic coefficients ``A_1(T_0, s_{\\text{w}, 0})`` [s²/m²], ``A_{2, \\text{w}}(p_0, T_0, s_{\\text{w}, 0})`` and ``A_{2, \\text{i}}(p_0, T_0, s_{\\text{w}, 0})`` of the supersaturation equation, see [`A_1`](@ref), [`A_2_w`](@ref), [`A_2_i`](@ref).
  - `A_3_w`, `A_3_i`: thermodynamic coefficients ``A_{3, \\text{w}}(p_0, T_0)`` and ``A_{3, \\text{i}}(p_0, T_0)`` [m²/s] of the droplet and ice particle growth equation, see [`A_3_w`](@ref), [`A_3_i`](@ref).
  - `A_4`: thermodynamic coefficient ``A_4(T_0)``, see [`A_4`](@ref).
  - `ν`: kinematic viscosity ``\\nu(p_0, T_0)`` [m²/s], see [`ν`](@ref).
  - `ϰ`: supersaturation diffusivity ``\\varkappa(p_0, T_0)`` [m²/s], see [`ϰ`](@ref).
  - `R_a`, `R_v`: specific gas constants ``R_\\text{a}`` and ``R_\\text{v}``, [J/(kg K)], of dry air and water vapor, see [`R_a`](@ref), [`R_v`](@ref).
  - `g`: gravitational acceleration ``g`` [m/s²], see [`g`](@ref).

This function gives the user every coefficient at a reference state at once; the simulations evaluate
the same relations themselves, in their [`Conditions`](@ref GBGCloudPhysics.Generator.Conditions),
and do not call it.

Every number is returned in the floating-point element type of the arguments — `Float32` in,
`Float32` out, the constants included.

# Arguments
- `p_0` — the reference pressure [Pa].
- `T_0` — the reference temperature [K].
- `s_w_0` — the reference supersaturation over water.

# Examples
```julia
p = thermodynamic_parameters(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
p.A_3_w                                   # the droplets' growth coefficient [m²/s]
```
"""
function thermodynamic_parameters(; p_0, T_0, s_w_0)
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
    R_a = R_a,
    R_v = R_v,
    g = g,
  )
  # Every number in the element type of the reference state — `Float32` in, `Float32` out.
  T = float(promote_type(typeof(p_0), typeof(T_0), typeof(s_w_0)))
  return map(x -> T(x), parameters)
end


end # module Thermodynamics
