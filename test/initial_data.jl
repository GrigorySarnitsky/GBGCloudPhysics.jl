# Standalone: `julia --project=. -e 'include("test/initial_data.jl")'` runs this file alone; the suite includes it.
module TestInitialData

using GBGCloudPhysics
using GBGPeriodicFields: point_positions, PointSet
using Test
using Random
using Statistics

# A run is started from descriptions of the cloud — the air, the droplets, the ice, on the DNS the
# tracers — at whatever detail the user has, and each model builds its own state from them or
# refuses what it cannot hold (decision 46, stage 4). A population's radii may be one radius for
# every particle or the radii themselves; the two are the same population at two levels of detail,
# and a uniform vector must reproduce the single radius.

@testset "InitialData" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  air = GasPhase(; s_w = 0.0)
  slm = StationaryLangevin(; var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05)
  nslm = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = ConditionalRatesLinear(), dt = 0.05)
  ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 20)

  @testset "the parcel's state is the descriptions' numbers" begin
    x = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0, u_vert = 1.0, h = 5.0),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 0.1e6, r = 1e-6)).state
    @test (x.r_w, x.r_i, x.h, x.n_w, x.n_i, x.u_vert) === (5e-6, 1e-6, 5.0, 20e6, 0.1e6, 1.0)
    # The sample size is a Langevin model's: the parcel, holding no sample, does not read it.
    y = Simulation(ParcelModel(); conditions, air, droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 7)).state
    @test y.r_w === 5e-6 && y.r_i === 0.0 && y.n_i === 0.0                  # an absent phase holds no water
  end

  @testset "a Langevin model's sample is drawn from the run's stream" begin
    droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 50)
    a = Simulation(slm; conditions, air, droplets, ice, rng = Xoshiro(7)).state
    rng = Xoshiro(7)
    w = PhaseSample(droplets; var_s_w = 0.02^2, rng)
    i = PhaseSample(ice; var_s_w = 0.02^2, rng)
    @test a.droplets.r == w.r && a.droplets.fluct_s_w == w.fluct_s_w && a.ice.fluct_s_w == i.fluct_s_w   # the droplets, then the ice
    @test a.tracers === nothing && length(a.droplets.r) == 50 && a.droplets.n === 20e6
  end

  @testset "the radii given one per particle" begin
    radii = [4e-6, 5e-6, 6e-6, 5e-6]
    poly = CondensedPhase(; n = 20e6, r = radii)
    @test poly.r == radii && poly.number_of_particles == 4
    state = Simulation(slm; conditions, air, droplets = poly, ice, rng = Xoshiro(1)).state
    @test state.droplets.r == radii && length(state.droplets.fluct_s_w) == 4 && length(state.ice.r) == 20
    @test_throws ArgumentError CondensedPhase(; n = 20e6, r = radii, number_of_particles = 3)          # 3 ≠ 4
    @test_throws ArgumentError Simulation(slm; conditions, air, droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice)   # no count for one radius
    # The parcel follows the mean radius, and the radii one by one would change its sink: refused.
    @test_throws ArgumentError Simulation(ParcelModel(); conditions, air, droplets = poly)
  end

  @testset "a uniform vector is the single radius, to the last bit of the run" begin
    single = (droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 40),
              ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 10))
    uniform = (droplets = CondensedPhase(; n = 20e6, r = fill(5e-6, 40)), ice = CondensedPhase(; n = 0.1e6, r = fill(1e-6, 10)))
    a = run!(s -> current_time(s) < 1.0, Simulation(slm; conditions, air, single..., rng = Xoshiro(3))).state
    b = run!(s -> current_time(s) < 1.0, Simulation(slm; conditions, air, uniform..., rng = Xoshiro(3))).state
    @test a.droplets.r == b.droplets.r && a.droplets.fluct_s_w == b.droplets.fluct_s_w && a.mean_s_w == b.mean_s_w
  end

  @testset "the fluctuations a particle starts in" begin
    # Stated with the phase, particle by particle: taken as given, nothing drawn for them.
    f = [0.01, -0.02, 0.0]
    stated = CondensedPhase(; n = 20e6, r = [4e-6, 5e-6, 6e-6], fluct_s_w = f)
    @test Simulation(slm; conditions, air, droplets = stated, ice, rng = Xoshiro(1)).state.droplets.fluct_s_w == f
    @test_throws ArgumentError CondensedPhase(; n = 20e6, r = [4e-6, 5e-6], fluct_s_w = f)               # 2 radii, 3 fluctuations
    # The nonstationary model's air: drawn at its variance with the sample mean removed, or given.
    x = Simulation(nslm; conditions, air = GasPhase(; s_w = 0.0, var_s_w = 0.02^2, number_of_tracers = 64),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 30), ice, rng = Xoshiro(2)).state
    @test length(x.tracers.fluct_s_w) == 64 && abs(mean(x.tracers.fluct_s_w)) < 1e-17
    sample = [-0.03, -0.01, 0.01, 0.03]
    y = Simulation(nslm; conditions, air = GasPhase(; s_w = 0.0, fluct_s_w = sample),
                   droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 200), ice, rng = Xoshiro(2)).state
    @test y.tracers.fluct_s_w == sample
    @test all(in(sample), y.droplets.fluct_s_w) && all(in(sample), y.ice.fluct_s_w)       # each particle picks one entry
    @test length(unique(y.droplets.fluct_s_w)) == 4                                        # with replacement, every entry met
    @test_throws ArgumentError GasPhase(; s_w = 0.0, fluct_s_w = sample .+ 0.01)           # the mean is the air's s_w
    @test_throws ArgumentError GasPhase(; s_w = 0.0, fluct_s_w = sample, number_of_tracers = 5)
  end

  @testset "a model refuses what it cannot hold" begin
    droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 10)
    @test_throws ArgumentError Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0, var_s_w = 1e-4), droplets)
    @test_throws ArgumentError Simulation(ParcelModel(); conditions, droplets)                              # no air, no state
    @test_throws ArgumentError Simulation(slm; conditions, air = GasPhase(; s_w = 0.0, var_s_w = 1e-4), droplets, ice)   # not the model's
    @test Simulation(slm; conditions, air = GasPhase(; s_w = 0.0, var_s_w = 0.02^2), droplets, ice) isa Simulation  # the model's own
    @test_throws ArgumentError Simulation(slm; conditions, air = GasPhase(; s_w = 0.0, fluct_s_w = [-0.01, 0.01]), droplets, ice)
    @test_throws ArgumentError Simulation(nslm; conditions, air, droplets, ice)                             # neither var_s_w nor fluct_s_w
    @test_throws ArgumentError Simulation(nslm; conditions, air = GasPhase(; s_w = 0.0, var_s_w = 1e-4), droplets, ice)   # no tracers
    domain = FixedDomain(; grid_points_per_axis = 8, side_length = 0.02, dealiasing = TwoThirds(), element_type = Float64,
                         array_family = Array)
    placed = CondensedPhase(; n = 20e6, r = 5e-6, positions = PointSet(zeros(10, 3)))
    @test_throws ArgumentError Simulation(slm; conditions, air, droplets = placed, ice)                      # no positions on a Langevin model
    @test_throws ArgumentError Simulation(ParcelModel(); conditions, air, droplets = placed)
    @test Simulation(slm; conditions, air, ice).state.droplets === nothing                                 # an absent phase is `nothing`
  end

  @testset "a direct numerical simulation's particles" begin
    domain = FixedDomain(; grid_points_per_axis = 8, side_length = 0.02, dealiasing = TwoThirds(), element_type = Float64,
                         array_family = Array)
    droplets = CondensedPhase(; n = 20e6, r = 5e-6)
    p = PhaseParticles(domain, droplets; rng = Xoshiro(1))
    @test length(p.r) == round(Int, 20e6 * 0.02^3) && all(==(5e-6), p.r) && p.n === 20e6   # n V, rounded
    x = point_positions(p.positions)
    @test all(0 .≤ x .< 0.02)
    @test_throws ArgumentError PhaseParticles(domain, CondensedPhase(; n = 1e3, r = 1e-6); rng = Xoshiro(1))   # fewer than one in the box
    given = PointSet(fill(0.01, 3, 3))
    q = PhaseParticles(domain, CondensedPhase(; n = 1e3, r = 1e-6, positions = given); rng = Xoshiro(1))
    @test point_positions(q.positions) == fill(0.01, 3, 3) && length(q.r) == 3
    t = PhaseParticles(domain, Tracers(; number_of_particles = 5); rng = Xoshiro(1))
    @test t.r === nothing && t.n === nothing && size(point_positions(t.positions)) == (5, 3)
    @test_throws ArgumentError Tracers()
    @test_throws ArgumentError Tracers(; positions = given, number_of_particles = 3)
    # Each set is drawn on its own, in the order droplets, ice, tracers: adding tracers leaves the
    # droplets' positions bitwise.
    dns = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
    a = Simulation(dns; conditions, air, droplets, rng = Xoshiro(5))
    b = Simulation(dns; conditions, air, droplets, tracers = Tracers(; number_of_particles = 8), rng = Xoshiro(5))
    @test point_positions(a.state.droplets.positions) == point_positions(b.state.droplets.positions)
    @test_throws ArgumentError Simulation(dns; conditions, air, droplets = CondensedPhase(; n = 20e6, r = 5e-6, fluct_s_w = [0.0]))
  end

  @testset "validation and element type" begin
    @test_throws ArgumentError CondensedPhase(; n = 1e6, r = Float64[])
    @test_throws ArgumentError CondensedPhase(; n = 1e6, r = [1e-6, -1e-6])
    @test_throws ArgumentError CondensedPhase(; n = 1e6, r = [1e-6, NaN])
    @test_throws ArgumentError CondensedPhase(; n = 0, r = 1e-6)
    @test_throws ArgumentError CondensedPhase(; n = 1e6, r = 1e-6, number_of_particles = 0)
    @test_throws ArgumentError GasPhase(; s_w = NaN)
    @test_throws ArgumentError GasPhase(; s_w = 0.0, var_s_w = 1e-4, fluct_s_w = [-0.01, 0.01])
    @test_throws ArgumentError GasPhase(; s_w = 0.0, number_of_tracers = 1)
    droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 4)
    s = Simulation(StationaryLangevin(; var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05, element_type = Float32); conditions, air,
                   droplets, ice).state                                     # Float64 data, converted in
    @test eltype(s.droplets.r) === Float32 && eltype(s.droplets.fluct_s_w) === Float32
    @test typeof(Simulation(ParcelModel(; element_type = Float32); conditions, air, droplets).state.r_w) === Float32
  end
end

end # module
