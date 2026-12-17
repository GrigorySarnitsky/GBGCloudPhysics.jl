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
# computed from every model's state by the same functions. Two oracles pin them, and neither reads the implementation. The first is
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

# The mixing ratios of the two condensed phases of a state, on any model; an absent phase holds none.
_mixing_ratio(f, ::Nothing, p) = 0.0
_mixing_ratio(f, phase, p) = f(phase.n, phase.r, p)
condensed(x::GBGCloudPhysics.State.ParcelState, p) = (liquid_water_mixing_ratio(x.n_w, x.r_w, p), ice_water_mixing_ratio(x.n_i, x.r_i, p))
condensed(x, p) = (_mixing_ratio(liquid_water_mixing_ratio, x.droplets, p), _mixing_ratio(ice_water_mixing_ratio, x.ice, p))
mean_supersaturation(x::GBGCloudPhysics.State.ParcelState) = x.s_w
mean_supersaturation(x) = x.mean_s_w

# The water series of a run, collected by the callback of `run!` at the instants `save(sim)` picks
# (every instant by default), while `continues(sim)` holds: the time, the mean supersaturation, the
# height, the liquid and ice water contents and the ice fraction, from the state by the observables.
function water_series(sim; continues, save = Returns(true))
  p = sim.generator.conditions
  T = typeof(mean_supersaturation(sim.state))
  series = (t = Float64[], mean_s_w = T[], h = T[], LWC = T[], IWC = T[], ice_fraction = T[], generator = sim.generator, sim)
  run!(sim) do s
    if save(s)
      x = s.state
      q_w, q_i = condensed(x, p)
      push!(series.t, current_time(s)); push!(series.mean_s_w, mean_supersaturation(x)); push!(series.h, x.h)
      push!(series.LWC, water_content(q_w, p.ρ_0)); push!(series.IWC, water_content(q_i, p.ρ_0))
      push!(series.ice_fraction, ice_fraction(q_w, q_i))
    end
    return continues(s)
  end
  return series
end
until(T) = s -> current_time(s) < T
const glaciated = GlaciationCriterion(; ice_fraction = 1)
unglaciated(s) = !glaciated(s)

# The conserved combination, reconstructed from the collected water contents alone.
residual(series, k, t) = (p = series.generator.conditions;
  series.mean_s_w[k] + p.A_2_w * series.LWC[k] / p.ρ_0 + p.A_2_i * series.IWC[k] / p.ρ_0 -
  series.generator.s_w_inv - p.A_1 * p.g * series.h[k])

@testset "WaterContent" begin
  @testset "the formulas, at the instant they are written down for" begin
    record = water_series(Simulation(ParcelModel(); conditions, scenario()...); continues = unglaciated)
    @test record.LWC[1] ≈ 4 / 3 * π * 1000 * 20e6 * (5e-6)^3      # ρ_w = 1000 kg/m³
    @test record.IWC[1] ≈ 4 / 3 * π * 917 * 0.1e6 * (1e-6)^3      # ρ_i = 917 kg/m³
    @test record.ice_fraction[1] ≈ record.IWC[1] / (record.LWC[1] + record.IWC[1])
    @test record.LWC[1] > 1e4 * record.IWC[1]                      # a cloud of droplets, barely any ice
    # The functions the series are built from, called directly on a radius and on radii.
    p = record.generator.conditions
    @test water_content(liquid_water_mixing_ratio(20e6, 5e-6, p), p.ρ_0) ≈ record.LWC[1]
    @test water_content(ice_water_mixing_ratio(0.1e6, [1e-6, 1e-6], p), p.ρ_0) ≈ record.IWC[1]
    @test liquid_water_mixing_ratio(20e6, 5e-6, p) ≈ record.LWC[1] / p.ρ_0      # kg per kg of air
    @test ice_fraction(0.0, 1e-7) == 1                             # no liquid left: all of it is ice
    @test ice_fraction(1e-3, 0.0) == 0                             # no ice yet
    @test isnan(ice_fraction(0.0, 0.0))                            # nothing condensed: no share
  end

  @testset "the parcel: the conserved combination, and glaciation" begin
    record = water_series(Simulation(ParcelModel(); conditions, scenario()...); continues = unglaciated)
    @test all(k -> abs(residual(record, k, record.t[k])) < 1e-12, eachindex(record.t))
    @test record.sim.state.r_w == 0 && record.LWC[end] == 0        # the droplets are gone, exactly
    @test record.ice_fraction[end] == 1
    @test record.ice_fraction[1] < 1e-4
    @test issorted(record.ice_fraction)                            # ice takes the water, and keeps it
    @test issorted(record.IWC) && issorted(record.LWC; rev = true)
    # Nine tenths ice is the practical definition of a glaciated cloud, and it comes before the end.
    glaciating = findfirst(≥(0.9), record.ice_fraction)
    @test glaciating !== nothing && record.t[glaciating] < record.t[end]
    # An updraft drives the mean supersaturation, and the combination still closes.
    rising = water_series(Simulation(ParcelModel(); conditions, scenario(; u_vert = 1.0)...); continues = until(5.0))
    @test all(k -> abs(residual(rising, k, rising.t[k])) < 1e-12, eachindex(rising.t))
    @test rising.LWC[end] > rising.LWC[1]                          # rising air grows its droplets
  end

  @testset "the Langevin models: the sampled populations' water" begin
    Random.seed!(1)
    slm = StationaryLangevin(; var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
    cubes = (w = Float64[], i = Float64[])                         # ⟨r³⟩ of the samples, formed here
    keep_cubes(s) = (push!(cubes.w, mean(s.state.droplets.r .^ 3)); push!(cubes.i, mean(s.state.ice.r .^ 3)); true)
    every = every_steps(100)                                       # every 5 s
    record = water_series(Simulation(slm; conditions, scenario(; N_w = 200, N_i = 50)...);
                          continues = s -> (every(s) && keep_cubes(s); current_step(s) < 400), save = every_steps(100))
    p = record.generator.conditions
    @test length(record.t) == 5
    for j in eachindex(record.t)
      @test record.LWC[j] ≈ 4 / 3 * π * p.ρ_w * 20e6 * cubes.w[j]
      @test record.IWC[j] ≈ 4 / 3 * π * p.ρ_i * 0.1e6 * cubes.i[j]
      @test abs(residual(record, j, record.t[j])) < 1e-12
    end
    @test record.ice_fraction[end] > record.ice_fraction[1]
    Random.seed!(2)
    nslm = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = ConditionalRatesLinear(), dt = 0.05)
    nonstationary = water_series(Simulation(nslm; conditions, scenario(; N_w = 50, N_i = 50)...,
                                            air = GasPhase(; s_w = 0.0, var_s_w = 0.02^2, number_of_tracers = 100));
                                 continues = s -> current_step(s) < 20)
    @test all(j -> abs(residual(nonstationary, j, nonstationary.t[j])) < 1e-12, eachindex(nonstationary.t))
  end

  @testset "the direct numerical simulation: the same water in a resolved box" begin
    dns = DNS(; grid_points_per_axis = 16, side_length = 0.02, velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
    Random.seed!(3)
    cubes = Float64[]
    every = every_time(0.25)
    record = water_series(Simulation(dns; conditions, scenario(; N_i = 4)...);
                          continues = s -> (every(s) && push!(cubes, mean(s.state.droplets.r .^ 3)); current_time(s) < 0.5),
                          save = every_time(0.25))
    p = record.generator.conditions
    @test length(record.t) == 3
    for k in eachindex(record.t)
      @test record.LWC[k] ≈ 4 / 3 * π * p.ρ_w * 20e6 * cubes[k]
      @test abs(residual(record, k, record.t[k])) < 100eps()      # the state's mean, the closed form
    end
    @test record.ice_fraction[1] < 1e-4 && record.ice_fraction[end] > record.ice_fraction[1]
  end

  @testset "air with nothing condensed in it has no ice fraction" begin
    record = water_series(Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0)); continues = until(1.0))
    @test all(==(0), record.LWC) && all(==(0), record.IWC)
    @test all(isnan, record.ice_fraction)
  end

  @testset "the series are in the run's element type" begin
    record = water_series(Simulation(ParcelModel(; element_type = Float32); conditions, scenario()...); continues = until(1.0))
    x, p = record.sim.state, conditions
    q_w, q_i = condensed(x, p)                                     # the observables themselves keep the type
    @test typeof(water_content(q_w, p.ρ_0)) === Float32 && typeof(water_content(q_i, p.ρ_0)) === Float32
    @test typeof(ice_fraction(q_w, q_i)) === Float32
    @test all(k -> abs(residual(record, k, record.t[k])) < 1e-6, eachindex(record.t))
  end
end

end # module TestWaterContent
