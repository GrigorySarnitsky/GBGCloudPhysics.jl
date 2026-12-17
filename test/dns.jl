# Standalone: `julia --project=. -e 'include("test/dns.jl")'` runs this file alone; the suite includes it.
module TestDNS

using GBGCloudPhysics
using GBGCloudPhysics.Observables: mean_water_supersaturation, mean_ice_supersaturation
using GBGPeriodicFields: point_values, point_positions, npoints, field_data
using Random
using Statistics
using Test

# The DNS model (decision 42, stages 2–6): the supersaturation field with the condensation sinks
# scattered from the particles and the updraft drive, the radii riding the field scheme's stages,
# the two-way coupling, and the run layer with its record. The oracles: the conserved
# supersaturation combination of the whole box (the scatter is the adjoint of the gather with the
# same weights, and the mean sink is exactly the mean-field one); the reduction to the parcel model
# in still, uniform air; a forced run holding its kinetic energy and fluctuation spread, and the
# statistics measured from its record; the refusals of every mismatched representation.

const reference = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const box = PeriodicBox(0.02)                    # 2 cm: 160 droplets at 20 cm⁻³, ice sampled explicitly
const domain = FixedDomain(box; grid_points_per_axis = 16)

scenario(; s_w = 0.0, r_w = 5e-6, turbulence = nothing, n_w = 20e6, u_vert = 0.0) = CloudSystem(
  reference_thermodynamic_state = reference,
  air      = GasPhase(; s_w, u_vert, turbulence),
  droplets = CondensedPhase(n = n_w, r = r_w),
  ice      = CondensedPhase(n = 0.1e6, r = 1e-6),
  box      = box)

# The mean supersaturation the invariant predicts from the recorded mean cubed radii, the mixing
# ratios formed from them at the scenarios' concentrations (every check below runs at the default n_w).
function reconstructed(record, k; n_w = 20e6)
  p = record.generator.conditions
  q(n, ρ, r³) = 4π / 3 * ρ / p.ρ_0 * n * r³
  return mean_water_supersaturation(record.generator.s_w_inv, q(n_w, p.ρ_w, record.mean_r_w_cubed[k]),
                                    q(0.1e6, p.ρ_i, record.mean_r_i_cubed[k]), record.h[k], p)
end

@testset "DNS" begin
  @testset "still, uniform air: the invariant holds and the run reduces to the parcel" begin
    still = scenario()
    Random.seed!(1)
    record = simulate(DNS(), still; domain, N_i = 4, t_stop = 2.0, dt_save = 0.5)
    @test length(record.t) == 5 && record.t[end] == 2.0 && record.t[1] == 0.0
    @test all(isfinite, record.mean_s_w) && all(record.mean_s_w[2:end] .< 0)   # the ice takes the vapor
    @test record.mean_r_i_cubed[end] > record.mean_r_i_cubed[1]               # and grows
    @test record.mean_r_w_cubed[end] < record.mean_r_w_cubed[1]               # at the droplets' expense
    @test all(record.kinetic_energy .== 0)                                    # still air stays still
    for k in eachindex(record.t)                                              # the box conserves the invariant
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    parcel = simulate(ParcelModel(), still; stop = nothing, t_stop = 2.0)
    for t in (0.5, 1.0, 2.0)
      @test cbrt(record(t).mean_r_w_cubed) ≈ parcel(t).r_w rtol = 1e-4
      @test cbrt(record(t).mean_r_i_cubed) ≈ parcel(t).r_i rtol = 0.05
      @test record(t).mean_s_w ≈ parcel(t).mean_s_w rtol = 0.1
    end
    @test record(1.0).mean_s_i ≈ mean_ice_supersaturation(record(1.0).mean_s_w, record.generator.conditions.A_4)
    @test_throws ArgumentError record(3.0)                                    # outside the record
    @test all(isempty, record.s_w_tracers) && isempty(record.r_w)             # no tracers, no particle columns

    # The physical particle numbers: n·V droplets, and the multiplicity is one.
    sim = Simulation(DNS(), still; domain, N_i = 4)
    x = sim.state
    @test length(x.droplets.r) == round(Int, 20e6 * 0.02^3) && length(x.ice.r) == 4 && x.tracers === nothing
    @test npoints(x.droplets.positions) == length(x.droplets.r) && npoints(x.ice.positions) == 4
    @test sim.generator.multiplicity_w ≈ 1 && sim.generator.multiplicity_i ≈ 0.1e6 * 0.02^3 / 4
    @test all(x.droplets.r .== 5e-6) && all(x.ice.r .== 1e-6)
    @test all(0 .<= point_positions(x.droplets.positions) .< 0.02) && all(0 .<= point_positions(x.ice.positions) .< 0.02)
  end

  @testset "a subsample carries its multiplicity, and the invariant still holds" begin
    still = scenario()
    Random.seed!(2)
    record = simulate(DNS(), still; domain, N_w = 40, N_i = 4, t_stop = 1.0, dt_save = 0.5, particles = true)
    @test record.generator.s_w_inv ≈ simulate(DNS(), still; domain, N_i = 4, t_stop = 0.01, dt_save = 0.01).generator.s_w_inv rtol = 1e-12
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    @test length(record.r_w[end]) == 40 && length(record.r_i[end]) == 4
    @test all(record.r_w[end] .< 5e-6) && all(record.r_i[end] .> 1e-6)
    @test length(record.s_w_w[end]) == 40
  end

  @testset "the updraft drives the mean; the growth law's landing on zero and glaciation" begin
    rising = scenario(; u_vert = 1.0)
    Random.seed!(3)
    record = simulate(DNS(), rising; domain, N_i = 4, t_stop = 0.5, dt_save = 0.25)
    @test record.mean_s_w[end] > 0                                            # the parcel rises into supersaturation
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()          # the drive rides the invariant
    end
    dry = scenario(; s_w = -0.2, r_w = 0.3e-6)                                # tiny droplets in dry air evaporate
    Random.seed!(4)
    sim = Simulation(DNS(), dry; domain, N_i = 4)
    run!(GlaciationCriterion(; t_max = 20.0), sim)
    @test all(==(0), sim.state.droplets.r)                                     # landed on zero exactly
    @test all(sim.state.ice.r .> 0) && current_time(sim) < 20.0
  end

  @testset "forced turbulence: the targets are held, the fluctuations are measured" begin
    turbulent = scenario(; turbulence = ForcedTurbulence(kinetic_energy = 4e-3, σ_s_w = 0.02))
    Random.seed!(5)
    sim = Simulation(DNS(), turbulent; domain, N_i = 4, N_tracers = 200)
    @test npoints(sim.state.tracers.positions) == 200 && sim.state.tracers.r === nothing
    @test sim.dt > 0 && isfinite(sim.dt)
    record = DNSRecord(sim; t_stop = 3.0, dt_save = 0.1)
    run!(record, sim; t_stop = 3.0)
    @test current_time(sim) == 3.0 && length(record.t) == 31
    @test all(isfinite, record.kinetic_energy) && all(isfinite, record.dissipation) && all(record.dissipation .> 0)
    @test all(≈(4e-3; rtol = 0.05), record.kinetic_energy[10:end])           # held by the controller
    @test all(≈(0.02; rtol = 0.1), sqrt.(record.s_w_variance[10:end]))        # and the fluctuations' spread
    @test all(length(v) == 200 for v in record.s_w_tracers)
    @test all(v -> all(isfinite, v), record.s_w_tracers)
    for k in eachindex(record.t)                                              # the invariant survives forcing of the fluctuations (its band excludes the mean)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    fluctuations = SupersaturationFluctuations(record; t_start = 1.0)
    @test fluctuations.σ_s_w ≈ 0.02 rtol = 0.1
    @test 0.02 < fluctuations.τ_s_w < 2.0                                     # an autocorrelation time of the order of L/u'
    @test fluctuations.τ_ε_s_w == Inf
    # The measured statistics feed a Langevin model of the same cloud (the bridge of decision 40).
    langevin = CloudSystem(reference_thermodynamic_state = reference, air = GasPhase(s_w = 0.0, turbulence = fluctuations),
                           droplets = turbulent.phases.droplets, ice = turbulent.phases.ice)
    Random.seed!(6)
    slm = simulate(StationaryLangevin(), langevin; N_w = 100, N_i = 100, t_stop = 1.0, dt = 0.01, dt_save = 0.5)
    @test slm isa LangevinRecord
    # The velocity at the particles and the supersaturation they see are readable between steps.
    @test all(isfinite, point_values(velocity_at_tracers_trail(sim.cache)[0].value))
    @test all(isfinite, point_values(velocity_at_droplets_trail(sim.cache)[0].value))
    @test length(supersaturation_at_particles(sim.generator).droplets) == length(sim.state.droplets.r)
    @test length(supersaturation_at_particles(sim.generator).ice) == 4
    @test string(record) == "DNSRecord: 31 snapshots from t = 0.0 to 3.0 s"
  end

  @testset "the representations refuse each other, and the box is checked" begin
    still = scenario()
    statistics = scenario(; turbulence = SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0))
    forced = scenario(; turbulence = ForcedTurbulence(kinetic_energy = 4e-3))
    @test_throws ArgumentError Simulation(DNS(), statistics; domain)          # a DNS cannot impose τ
    @test_throws ArgumentError Simulation(StationaryLangevin(), forced; N_w = 4, N_i = 4, dt = 0.05)   # the SLM needs the statistics
    noboxed = CloudSystem(reference_thermodynamic_state = reference, air = GasPhase(),
                          droplets = still.phases.droplets, ice = still.phases.ice)
    @test_throws ArgumentError Simulation(DNS(), noboxed; domain)              # no extent stated
    other = FixedDomain(PeriodicBox(0.04); grid_points_per_axis = 16)
    @test_throws ArgumentError Simulation(DNS(), still; domain = other)       # the domain's box is not the scenario's
    @test_throws ArgumentError Simulation(DNS(), still; domain, precision = Float32)
    @test_throws ArgumentError Simulation(DNS(), still; domain, scheme = IFHeun())   # a Langevin scheme
    @test_throws ArgumentError Simulation(DNS(), still; domain, cfl = 0.0)
    @test_throws ArgumentError Simulation(DNS(), still; domain, N_w = 0)
    @test_throws ArgumentError ForcedTurbulence(kinetic_energy = 0.0)
    @test_throws ArgumentError ForcedTurbulence(kinetic_energy = 1.0, σ_s_w = -0.1)
    @test_throws ArgumentError GasPhase(turbulence = 1.0)
    @test_throws ArgumentError CloudSystem(reference_thermodynamic_state = reference, droplets = still.phases.droplets,
                                           ice = still.phases.ice, box = 0.02)
    # The parcel and the Langevin models ignore the box.
    @test simulate(ParcelModel(), still).t[end] > 0
  end

  @testset "the run on a cuboid, and in Float32" begin
    tall_box = PeriodicBox(0.02, 0.02, 0.04)
    tall = FixedDomain(tall_box; grid_points_per_axis = (16, 16, 32))
    system = CloudSystem(reference_thermodynamic_state = reference,
                         air = GasPhase(turbulence = ForcedTurbulence(kinetic_energy = 4e-3)),
                         droplets = CondensedPhase(n = 20e6, r = 5e-6), ice = CondensedPhase(n = 0.1e6, r = 1e-6), box = tall_box)
    Random.seed!(7)
    record = simulate(DNS(), system; domain = tall, N_i = 4, N_tracers = 20, t_stop = 0.2, dt_save = 0.1)
    @test all(isfinite, record.mean_s_w) && all(isfinite, record.kinetic_energy)
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    d32 = FixedDomain(box; grid_points_per_axis = 16, element_type = Float32)
    Random.seed!(8)
    r32 = simulate(DNS(), scenario(); domain = d32, N_i = 4, t_stop = 0.1, dt_save = 0.05)
    @test eltype(r32.mean_s_w) === Float32 && eltype(r32.mean_r_w_cubed) === Float32
    @test all(isfinite, r32.mean_s_w)
    for k in eachindex(r32.t)
      @test abs(r32.mean_s_w[k] - reconstructed(r32, k)) < 100eps(Float32)
    end
  end

  # The mean supersaturation is the state's, the closed form of the budget after every step, and
  # the field carries the fluctuation alone: its mean (zero) mode stays exactly zero under the
  # updraft, the condensation and the forcing.
  @testset "the mean is the state's, the field the fluctuation" begin
    forced_rising = scenario(; s_w = 0.01, u_vert = 1.0, turbulence = ForcedTurbulence(kinetic_energy = 4e-3, σ_s_w = 0.02))
    sim = Simulation(DNS(), forced_rising; domain, N_i = 4, N_tracers = 8, rng = Xoshiro(3))
    x = sim.state
    @test x.mean_s_w === mean_water_supersaturation(sim.generator, x) && x.h === 0.0 && x.u_vert === 1.0
    @test field_data(x.scalar_spectral)[1, 1, 1] == 0
    for _ in 1:20
      advance!(sim)
      @test x.mean_s_w === mean_water_supersaturation(sim.generator, x)
      @test field_data(x.scalar_spectral)[1, 1, 1] == 0
    end
    @test x.h ≈ current_time(sim) rtol = 1e-14                                  # h = u_vert t, summed step by step
    @test !hasproperty(sim.generator.conditions, :u_vert)                      # the updraft is the state's
  end
end

end # module TestDNS
