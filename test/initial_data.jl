# Standalone: `julia --project=. -e 'include("test/initial_data.jl")'` runs this file alone; the suite includes it.
module TestInitialData

using GBGCloudPhysics
using Test
using Random
using Statistics

# The initial data live in the system, at whatever detail the user has; each model lowers them to
# its own state through `initial_state` (decision 39). A population's radii may be one radius for
# every particle, as before, or the radii themselves; the two are the same population at two levels
# of detail, and a uniform vector must reproduce the single radius.

@testset "InitialData" begin
  reference = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  mono = CloudSystem(reference_thermodynamic_state = reference, air = GasPhase(s_w = 0.0),
                     droplets = CondensedPhase(n = 20e6, r = 5e-6), ice = CondensedPhase(n = 0.1e6, r = 1e-6))

  @testset "the monodisperse specification is unchanged" begin
    @test mono.phases.droplets.r === 5e-6
    @test initial_state(ParcelModel(), mono) == ParcelState(5e-6, 1e-6)
    Random.seed!(7); a = Simulation(StationaryLangevin(N_w = 50, N_i = 20, σ_s_w = 0.02, τ_s_w = 60.0), mono; dt = 0.05)
    Random.seed!(7); b = initial_state(StationaryLangevin(N_w = 50, N_i = 20, σ_s_w = 0.02, τ_s_w = 60.0), mono)
    @test a.state.droplets.r == b.droplets.r && a.state.droplets.fluct_s_w == b.droplets.fluct_s_w   # Simulation starts from initial_state, bitwise
  end

  @testset "the radii given one per particle" begin
    radii = [4e-6, 5e-6, 6e-6, 5e-6]
    poly = CloudSystem(reference_thermodynamic_state = reference, air = GasPhase(s_w = 0.0),
                       droplets = CondensedPhase(n = 20e6, r = radii), ice = CondensedPhase(n = 0.1e6, r = 1e-6))
    @test poly.phases.droplets.r == radii && eltype(poly.phases.droplets.r) === Float64
    Random.seed!(1)
    state = initial_state(StationaryLangevin(N_i = 3, σ_s_w = 0.02, τ_s_w = 60.0), poly)
    @test state.droplets.r == radii && length(state.droplets.fluct_s_w) == 4 && length(state.ice.r) == 3
    @test_throws ArgumentError initial_state(StationaryLangevin(N_w = 3, N_i = 3, σ_s_w = 0.02, τ_s_w = 60.0), poly)   # 3 ≠ 4
    @test_throws ArgumentError initial_state(StationaryLangevin(N_i = 3, σ_s_w = 0.02, τ_s_w = 60.0), mono)           # no count for a single radius
    parcel = initial_state(ParcelModel(), poly)
    @test parcel.r_w ≈ cbrt(mean(radii .^ 3)) && parcel.r_i == 1e-6
    g = ParcelGenerator(poly)
    @test g.r_w_initial == parcel.r_w
    same_water = CloudSystem(reference_thermodynamic_state = reference, air = GasPhase(s_w = 0.0),
                             droplets = CondensedPhase(n = 20e6, r = cbrt(mean(radii .^ 3))), ice = CondensedPhase(n = 0.1e6, r = 1e-6))
    @test g.s_w_inv ≈ ParcelGenerator(same_water).s_w_inv
    nst = initial_state(NonstationaryLangevin(N = 10, σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0,
                                              closure = ConditionalRatesLinear(), N_i = 2), poly)
    @test length(nst.droplets.r) == 4 && length(nst.tracers.fluct_s_w) == 10
  end

  @testset "a uniform vector is the single radius, to the last bit of the run" begin
    uniform = CloudSystem(reference_thermodynamic_state = reference, air = GasPhase(s_w = 0.0),
                          droplets = CondensedPhase(n = 20e6, r = fill(5e-6, 40)), ice = CondensedPhase(n = 0.1e6, r = fill(1e-6, 10)))
    model_mono = StationaryLangevin(N_w = 40, N_i = 10, σ_s_w = 0.02, τ_s_w = 60.0)
    model_data = StationaryLangevin(σ_s_w = 0.02, τ_s_w = 60.0)
    Random.seed!(3); a = simulate(model_mono, mono;    t_stop = 1.0, dt = 0.05, dt_save = 0.5)
    Random.seed!(3); b = simulate(model_data, uniform; t_stop = 1.0, dt = 0.05, dt_save = 0.5)
    @test a.r_w == b.r_w && a.fluct_s_w_w == b.fluct_s_w_w && a.mean_s_w == b.mean_s_w
    @test initial_state(ParcelModel(), uniform).r_w ≈ 5e-6 rtol = 1e-15
  end

  @testset "validation and element type" begin
    @test_throws ArgumentError CondensedPhase(n = 1e6, r = Float64[])
    @test_throws ArgumentError CondensedPhase(n = 1e6, r = [1e-6, -1e-6])
    @test_throws ArgumentError CondensedPhase(n = 1e6, r = [1e-6, NaN])
    @test_throws ArgumentError StationaryLangevin(N_w = 0, N_i = 1, σ_s_w = 0.02, τ_s_w = 60.0)
    f32 = CloudSystem(reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700f2, T_0 = 258.15f0, s_w_0 = 0f0),
                      air = GasPhase(s_w = 0f0), droplets = CondensedPhase(n = 20f6, r = Float32[4e-6, 6e-6]), ice = CondensedPhase(n = 0.1f6, r = 1f-6))
    s = initial_state(StationaryLangevin(N_i = 2, σ_s_w = 0.02, τ_s_w = 60.0), f32)
    @test eltype(s.droplets.r) === Float32 && eltype(s.droplets.fluct_s_w) === Float32
    @test typeof(initial_state(ParcelModel(), f32).r_w) === Float32
  end
end

end # module
