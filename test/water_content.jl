# Standalone: `julia --project=. -e 'include("test/water_content.jl")'` runs this file alone; the suite includes it.
module TestWaterContent

using GBGCloudPhysics
using Random
using Statistics
using Test

# The water each phase holds, per volume of air:
#
#   LWC = (4/3)π ρ_w ⟨n_w⟩ ⟨r_w³⟩,   IWC = (4/3)π ρ_i ⟨n_i⟩ ⟨r_i³⟩,   f_i = IWC / (LWC + IWC),
#
# recorded by every model. Two oracles pin them, and neither reads the implementation. The first is
# arithmetic: the values at the initial instant against numbers formed here from the densities of
# liquid water and ice. The second is the package's own conservation law — the combination the
# supersaturation equation conserves is
#
#   ⟨s_w⟩ + A_2_w LWC/ρ_0 + A_2_i IWC/ρ_0 = s_w_inv + A_1 g h, with h the height risen
#
# at every instant, because the condensed water that combination counts IS the two water contents
# over the density of air. A wrong prefactor, a missing 4/3π, or a radius read as a diameter breaks
# it at once.

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# The cloud's descriptions; `N` the sample sizes of a Langevin model, `nothing` for the parcel and the
# DNS (which counts n V in its box).
scenario(; u_vert = 0.0, N_w = nothing, N_i = nothing) =
  (air = GasPhase(; s_w = 0.0, u_vert), droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = N_w),
   ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = N_i))

# The conserved combination, reconstructed from the recorded water contents alone.
residual(record, k, t) = (p = record.generator.conditions;
  record.mean_s_w[k] + p.A_2_w * record.LWC[k] / p.ρ_0 + p.A_2_i * record.IWC[k] / p.ρ_0 -
  record.generator.s_w_inv - p.A_1 * p.g * record.h[k])

@testset "WaterContent" begin
  @testset "the formulas, at the instant they are written down for" begin
    record = simulate(ParcelModel(); conditions, scenario()...)
    @test record.LWC[1] ≈ 4 / 3 * π * 1000 * 20e6 * (5e-6)^3      # ρ_w = 1000 kg/m³
    @test record.IWC[1] ≈ 4 / 3 * π * 917 * 0.1e6 * (1e-6)^3      # ρ_i = 917 kg/m³
    @test record.ice_fraction[1] ≈ record.IWC[1] / (record.LWC[1] + record.IWC[1])
    @test record.LWC[1] > 1e4 * record.IWC[1]                      # a cloud of droplets, barely any ice
    # The functions the records are built on, called directly on a radius and on radii.
    p = record.generator.conditions
    @test water_content(liquid_water_mixing_ratio(20e6, 5e-6, p), p.ρ_0) ≈ record.LWC[1]
    @test water_content(ice_water_mixing_ratio(0.1e6, [1e-6, 1e-6], p), p.ρ_0) ≈ record.IWC[1]
    @test liquid_water_mixing_ratio(20e6, 5e-6, p) ≈ record.LWC[1] / p.ρ_0      # kg per kg of air
    @test ice_fraction(0.0, 1e-7) == 1                             # no liquid left: all of it is ice
    @test ice_fraction(1e-3, 0.0) == 0                             # no ice yet
    @test isnan(ice_fraction(0.0, 0.0))                            # nothing condensed: no share
  end

  @testset "the parcel: the conserved combination, and glaciation" begin
    record = simulate(ParcelModel(); conditions, scenario()...)
    @test all(k -> abs(residual(record, k, record.t[k])) < 1e-12, eachindex(record.t))
    @test record.r_w[end] == 0 && record.LWC[end] == 0             # the droplets are gone, exactly
    @test record.ice_fraction[end] == 1
    @test record.ice_fraction[1] < 1e-4
    @test issorted(record.ice_fraction)                            # ice takes the water, and keeps it
    @test issorted(record.IWC) && issorted(record.LWC; rev = true)
    # Nine tenths ice is the practical definition of a glaciated cloud, and it comes before the end.
    glaciating = findfirst(≥(0.9), record.ice_fraction)
    @test glaciating !== nothing && record.t[glaciating] < record.t[end]
    # The interpolant agrees with the series where the two meet, and follows it between.
    k = length(record.t) ÷ 2
    @test record(record.t[k]).LWC ≈ record.LWC[k] && record(record.t[k]).IWC ≈ record.IWC[k]
    @test record(record.t[k]).ice_fraction ≈ record.ice_fraction[k]
    midway = (record.t[k] + record.t[k + 1]) / 2
    @test record.LWC[k + 1] ≤ record(midway).LWC ≤ record.LWC[k]
    # An updraft drives the mean supersaturation, and the combination still closes.
    rising = simulate(ParcelModel(); conditions, scenario(; u_vert = 1.0)..., stop = nothing, t_stop = 5.0)
    @test all(k -> abs(residual(rising, k, rising.t[k])) < 1e-12, eachindex(rising.t))
    @test rising.LWC[end] > rising.LWC[1]                          # rising air grows its droplets
  end

  @testset "the Langevin models: the sampled populations' water" begin
    Random.seed!(1)
    slm = StationaryLangevin(; var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
    record = simulate(slm; conditions, scenario(; N_w = 200, N_i = 50)..., t_stop = 20.0, dt_save = 5.0)
    p = record.generator.conditions
    for j in eachindex(record.t)
      # Recomputed from the stored radii, not from the mean the iteration deposited.
      @test record.LWC[j] ≈ 4 / 3 * π * p.ρ_w * 20e6 * mean(record.r_w[:, j] .^ 3)
      @test record.IWC[j] ≈ 4 / 3 * π * p.ρ_i * 0.1e6 * mean(record.r_i[:, j] .^ 3)
      @test abs(residual(record, j, record.t[j])) < 1e-12
    end
    @test record.ice_fraction[end] > record.ice_fraction[1]
    @test record(record.t[2]).LWC ≈ record.LWC[2]
    Random.seed!(2)
    nslm = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = ConditionalRatesLinear(), dt = 0.05)
    nonstationary = simulate(nslm; conditions, scenario(; N_w = 50, N_i = 50)...,
                             air = GasPhase(; s_w = 0.0, var_s_w = 0.02^2, number_of_tracers = 100), t_stop = 1.0, dt_save = 0.5)
    @test all(j -> abs(residual(nonstationary, j, nonstationary.t[j])) < 1e-12, eachindex(nonstationary.t))
  end

  @testset "the direct numerical simulation: the same water in a resolved box" begin
    dns = DNS(; grid_points_per_axis = 16, side_length = 0.02, velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
    Random.seed!(3)
    record = simulate(dns; conditions, scenario(; N_i = 4)..., t_stop = 0.5, dt_save = 0.25)
    p = record.generator.conditions
    for k in eachindex(record.t)
      @test record.LWC[k] ≈ 4 / 3 * π * p.ρ_w * 20e6 * record.mean_r_w_cubed[k]
      @test abs(residual(record, k, record.t[k])) < 100eps()      # the state's mean, the closed form
    end
    @test record.ice_fraction[1] < 1e-4 && record.ice_fraction[end] > record.ice_fraction[1]
    # The adaptive step lands just past each multiple of `dt_save`, so the interpolant is asked at
    # the instant the snapshot was taken, not at the multiple it followed.
    @test record(record.t[2]).LWC ≈ record.LWC[2]
    @test record(record.t[2]).ice_fraction ≈ record.ice_fraction[2]
  end

  @testset "air with nothing condensed in it has no ice fraction" begin
    record = simulate(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0), stop = nothing, t_stop = 1.0)
    @test all(==(0), record.LWC) && all(==(0), record.IWC)
    @test all(isnan, record.ice_fraction)
    @test isnan(record(0.5).ice_fraction)
  end

  @testset "the series are in the run's element type" begin
    record = simulate(ParcelModel(; element_type = Float32); conditions, scenario()..., t_stop = 1.0, stop = nothing)
    @test eltype(record.LWC) === Float32 && eltype(record.IWC) === Float32 && eltype(record.ice_fraction) === Float32
    @test typeof(record(0.5).LWC) === Float32
    @test all(k -> abs(residual(record, k, record.t[k])) < 1e-6, eachindex(record.t))
  end
end

end # module TestWaterContent
