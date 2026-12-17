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

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
cube(N, L; element_type = Float64) =
  FixedDomain(; grid_points_per_axis = N, side_length = L, dealiasing = TwoThirds(), element_type, array_family = Array)
const domain = cube(16, 0.02)   # 2 cm: 160 droplets at 20 cm⁻³
const still = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
# The velocity held at k by a controller, and the supersaturation's fluctuation at σ_s_w² (or unforced).
forced(; var_s_w = 0.02^2, domain = domain) =
  DNS(domain; velocity_forcing = VarianceController(), k = 4e-3,
      supersaturation_forcing = var_s_w === nothing ? NoForcing() : VarianceController(), var_s_w)

# The cloud's descriptions: the droplets n V in the box unless counted, the ice sampled explicitly.
scenario(; s_w = 0.0, r_w = 5e-6, u_vert = 0.0, N_w = nothing, N_i = 4) =
  (air = GasPhase(; s_w, u_vert), droplets = CondensedPhase(; n = 20e6, r = r_w, number_of_particles = N_w),
   ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = N_i))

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
    record = simulate(still; conditions, scenario()..., t_stop = 2.0, dt_save = 0.5, rng = Xoshiro(1))
    @test length(record.t) == 5 && record.t[end] == 2.0 && record.t[1] == 0.0
    @test all(isfinite, record.mean_s_w) && all(record.mean_s_w[2:end] .< 0)   # the ice takes the vapor
    @test record.mean_r_i_cubed[end] > record.mean_r_i_cubed[1]               # and grows
    @test record.mean_r_w_cubed[end] < record.mean_r_w_cubed[1]               # at the droplets' expense
    @test all(record.kinetic_energy .== 0)                                    # still air stays still
    for k in eachindex(record.t)                                              # the box conserves the invariant
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    parcel = simulate(ParcelModel(); conditions, scenario()..., stop = nothing, t_stop = 2.0)   # the parcel reads no count
    for t in (0.5, 1.0, 2.0)
      @test cbrt(record(t).mean_r_w_cubed) ≈ parcel(t).r_w rtol = 1e-4
      @test cbrt(record(t).mean_r_i_cubed) ≈ parcel(t).r_i rtol = 0.05
      @test record(t).mean_s_w ≈ parcel(t).mean_s_w rtol = 0.1
    end
    @test record(1.0).mean_s_i ≈ mean_ice_supersaturation(record(1.0).mean_s_w, record.generator.conditions.A_4)
    @test_throws ArgumentError record(3.0)                                    # outside the record
    @test all(isempty, record.s_w_tracers) && isempty(record.r_w)             # no tracers, no particle columns

    # The physical particle numbers: n·V droplets, and the multiplicity is one.
    sim = Simulation(still; conditions, scenario()...)
    x = sim.state
    @test length(x.droplets.r) == round(Int, 20e6 * 0.02^3) && length(x.ice.r) == 4 && x.tracers === nothing
    @test npoints(x.droplets.positions) == length(x.droplets.r) && npoints(x.ice.positions) == 4
    @test sim.generator.multiplicity_w ≈ 1 && sim.generator.multiplicity_i ≈ 0.1e6 * 0.02^3 / 4
    @test all(x.droplets.r .== 5e-6) && all(x.ice.r .== 1e-6)
    @test all(0 .<= point_positions(x.droplets.positions) .< 0.02) && all(0 .<= point_positions(x.ice.positions) .< 0.02)
  end

  @testset "a subsample carries its multiplicity, and the invariant still holds" begin
    record = simulate(still; conditions, scenario(; N_w = 40)..., t_stop = 1.0, dt_save = 0.5, particles = true, rng = Xoshiro(2))
    @test record.generator.s_w_inv ≈ simulate(still; conditions, scenario()..., t_stop = 0.01, dt_save = 0.01).generator.s_w_inv rtol = 1e-12
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    @test length(record.r_w[end]) == 40 && length(record.r_i[end]) == 4
    @test all(record.r_w[end] .< 5e-6) && all(record.r_i[end] .> 1e-6)
    @test length(record.s_w_w[end]) == 40
  end

  @testset "the updraft drives the mean; the growth law's landing on zero and glaciation" begin
    record = simulate(still; conditions, scenario(; u_vert = 1.0)..., t_stop = 0.5, dt_save = 0.25, rng = Xoshiro(3))
    @test record.mean_s_w[end] > 0                                            # the parcel rises into supersaturation
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()          # the drive rides the invariant
    end
    dry = scenario(; s_w = -0.2, r_w = 0.3e-6)                                # tiny droplets in dry air evaporate
    sim = Simulation(still; conditions, dry..., rng = Xoshiro(4))
    glaciated = GlaciationCriterion(; ice_fraction = 1)
    run!(s -> !glaciated(s) && current_time(s) < 20, sim)
    @test all(==(0), sim.state.droplets.r)                                     # landed on zero exactly
    @test all(sim.state.ice.r .> 0) && current_time(sim) < 20.0
  end

  @testset "forced turbulence: the targets are held, the fluctuations are measured" begin
    sim = Simulation(forced(); conditions, scenario()..., tracers = Tracers(; number_of_particles = 200), rng = Xoshiro(5))
    @test npoints(sim.state.tracers.positions) == 200 && sim.state.tracers.r === nothing
    dt = GBGCloudPhysics.SimulationRun.cfl_timestep(sim)
    @test dt > 0 && isfinite(dt)
    @test kinetic_energy(sim.state.velocity_spectral) ≈ 4e-3 && scalar_variance(sim.state.scalar_spectral) ≈ 0.02^2   # seeded at the levels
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
    # The velocity at the particles and the supersaturation they see are readable between steps.
    @test all(isfinite, point_values(velocity_at_tracers_trail(sim.cache)[0].value))
    @test all(isfinite, point_values(velocity_at_droplets_trail(sim.cache)[0].value))
    @test length(supersaturation_at_particles(sim.generator).droplets) == length(sim.state.droplets.r)
    @test length(supersaturation_at_particles(sim.generator).ice) == 4
    @test string(record) == "DNSRecord: 31 snapshots from t = 0.0 to 3.0 s"
  end

  @testset "the particles' order is a function of the state: a rebuild mid-run changes no bit" begin
    # A run continued from a state builds its orders from the current positions; the run that reached
    # that state must have been visiting them in the same order, or the scatter's sums differ. The
    # droplets are polydisperse, so that their deposits differ and a changed order shows in the bits.
    radii = 5e-6 .* (1 .+ 0.5 .* rand(Xoshiro(3), 160))
    function twelve_steps(rebuild_at)
      sim = Simulation(forced(); conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = radii),
                       ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 4),
                       tracers = Tracers(; number_of_particles = 50), rng = Xoshiro(5))
      for k in 1:12
        if k == rebuild_at
          for (traversal, particles) in ((sim.buffers.traversals.droplets, sim.state.droplets),
                                         (sim.buffers.traversals.ice, sim.state.ice),
                                         (sim.buffers.traversals.tracers, sim.state.tracers))
            rebuild_traversal!(traversal, sim.domain, particles)
          end
        end
        advance!(sim; dt = k <= 2 ? nothing : 5e-3)      # the first two steps are the start-up's
      end
      return sim
    end
    a, b = twelve_steps(0), twelve_steps(7)
    @test field_data(a.state.scalar_spectral) == field_data(b.state.scalar_spectral)
    @test a.state.droplets.r == b.state.droplets.r && a.state.ice.r == b.state.ice.r
    @test point_positions(a.state.droplets.positions) == point_positions(b.state.droplets.positions)
    @test a.state.mean_s_w == b.state.mean_s_w
  end

  @testset "the first steps are shortened while the trails fill, then grow by doubling" begin
    SR = GBGCloudPhysics.SimulationRun
    shortened = Simulation(forced(); conditions, scenario()..., rng = Xoshiro(6))
    full = Simulation(DNS(domain; velocity_forcing = VarianceController(), k = 4e-3, supersaturation_forcing = VarianceController(),
                          var_s_w = 0.02^2, shortened_first_steps = false); conditions, scenario()..., rng = Xoshiro(6))
    Δt = SR.cfl_timestep(full)
    # The phase relaxation time, from the change of the liquid water at a unit supersaturation
    # (the ice has none here: s_i = A_4 (s_w + 1) − 1 moves A_4 per unit s_w).
    p = conditions; x = shortened.state; δ = 1e-3                          # a central difference over δ seconds
    q(n, ρ, r) = 4π / 3 * ρ / p.ρ_0 * n * mean(r .^ 3)
    rate(phase, ρ, A_3, ∂s) = (q(phase.n, ρ, sqrt.(phase.r .^ 2 .+ 2A_3 * ∂s * δ)) -
                               q(phase.n, ρ, sqrt.(phase.r .^ 2 .- 2A_3 * ∂s * δ))) / 2δ
    τ_phase = 1 / (p.A_2_w * rate(x.droplets, p.ρ_w, p.A_3_w, 1) + p.A_2_i * rate(x.ice, p.ρ_i, p.A_3_i, p.A_4))
    @test SR.phase_relaxation_time(x, p) ≈ τ_phase rtol = 1e-5
    ε = GBGCloudPhysics.Observables.dissipation(x.velocity_spectral, shortened.domain, p.ν)
    τ = min(sqrt(p.ν / ε), τ_phase)
    @test SR.cfl_timestep(shortened) ≈ τ * (Δt / τ)^(3 / 2) rtol = 1e-5    # q = 3: AB(3), IFLowStorageRK3, CatmullRom
    @test_throws ArgumentError advance!(shortened; dt = 1e-3)               # a hand step while the trails fill
    advance!(full; dt = 1e-3)                                               # but not without the start-up
    previous = 0.0
    for k in 1:4
      before = current_time(shortened)
      advance!(shortened)
      previous > 0 && @test current_time(shortened) - before <= 2previous * (1 + 1e-12)
      previous = current_time(shortened) - before
    end
    before = current_time(shortened)
    advance!(shortened; dt = 1e-3)                                          # the trails full: taken as given
    @test current_time(shortened) - before ≈ 1e-3
  end

  @testset "adding tracers leaves the fields and the cloud's particles as they were drawn" begin
    # The fields are seeded first and each set drawn on its own, the tracers last, from the run's stream.
    without = Simulation(forced(); conditions, scenario()..., rng = Xoshiro(7))
    with = Simulation(forced(); conditions, scenario()..., tracers = Tracers(; number_of_particles = 37), rng = Xoshiro(7))
    @test point_positions(with.state.droplets.positions) == point_positions(without.state.droplets.positions)
    @test point_positions(with.state.ice.positions) == point_positions(without.state.ice.positions)
    @test field_data(with.state.velocity_spectral) == field_data(without.state.velocity_spectral)
    @test field_data(with.state.scalar_spectral) == field_data(without.state.scalar_spectral)
  end

  @testset "a model refuses what it cannot hold, and the state is checked" begin
    @test_throws ArgumentError Simulation(still; conditions, scenario()..., air = GasPhase(; s_w = 0.0, var_s_w = 1e-4))   # the level is the model's
    @test_throws ArgumentError Simulation(still; conditions, droplets = scenario().droplets)   # a phase without the supersaturation
    @test_throws ArgumentError DNS(domain; velocity_forcing = VarianceController(), supersaturation_forcing = NoForcing())   # no level
    @test_throws ArgumentError DNS(domain; velocity_forcing = VarianceController(), k = 1e-3, ε = 1e-3, supersaturation_forcing = NoForcing())
    @test_throws ArgumentError DNS(domain; velocity_forcing = NoForcing(), k = 1e-3, supersaturation_forcing = NoForcing())
    @test_throws ArgumentError DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), field_integration_scheme = IFHeun())
    @test_throws ArgumentError DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), cfl = 0.0)
    @test_throws ArgumentError DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), traversal_mode = :sometimes)
    @test_throws ArgumentError Simulation(forced(; var_s_w = nothing); conditions, scenario()..., tracers = 3)
    other = DNS(cube(16, 0.04); velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
    sim = Simulation(still; conditions, scenario()...)
    @test_throws ArgumentError Simulation(other; conditions, state = sim.state)   # a state on another grid
    @test_throws ArgumentError Simulation(still; conditions, state = Simulation(ParcelModel(); conditions, scenario()...).state)
    # A uniform start under a forced supersaturation: a zero field given overrides the forcing's seed.
    zero_field = new_scalar_field_physical(domain)
    flat = Simulation(forced(); conditions, scenario()..., air = GasPhase(; s_w = 0.0, fluct_s_w = zero_field))
    @test scalar_variance(flat.state.scalar_spectral) == 0
  end

  # The stochastic forcing builds a companion grid of its own, in the domain's element type; no other
  # test reached it, and a keyword renamed on the domain was left behind there for a commit.
  @testset "a stochastic forcing builds on the domain, in its element type, and drives a run" begin
    for T in (Float64, Float32)
      on = cube(16, 0.02; element_type = T)
      ou = StochasticOU(on; forcing_variance = 1e-3, correlation_time = 0.1, seed = 5)
      @test eltype(ou.companion.grid.domain_size) === T
    end
    dns = DNS(domain; velocity_forcing = StochasticOU(forcing_variance = 1e-3, correlation_time = 0.1, seed = 5), k = 4e-3,
              supersaturation_forcing = NoForcing())
    sim = Simulation(dns; conditions, scenario()..., rng = Xoshiro(11))
    run!(s -> current_step(s) < 5, sim)
    @test current_time(sim) > 0 && isfinite(kinetic_energy(sim.state.velocity_spectral))
  end

  @testset "the warm-up of the velocity alone, then the cloud beside its state" begin
    dns = forced()
    warm = Simulation(dns; conditions, rng = Xoshiro(9))
    @test warm.state.scalar_spectral === nothing && warm.state.droplets === nothing && warm.generator.s_w_inv === nothing
    run!(s -> current_time(s) < 0.05, warm)
    @test current_step(warm) > 0
    @test kinetic_energy(warm.state.velocity_spectral) ≈ 4e-3 rtol = 0.05
    @test_throws ArgumentError DNSRecord(warm; t_stop = 1.0, dt_save = 0.1)   # the record is the cloud's
    cloud = Simulation(dns; conditions, state = warm.state, scenario(; u_vert = 1.0)..., rng = Xoshiro(10))
    @test cloud.state.velocity_spectral === warm.state.velocity_spectral       # the velocity adopted, not copied
    @test current_time(cloud) == 0.0 && cloud.state.u_vert == 1.0 && cloud.state.h == 0.0
    @test scalar_variance(cloud.state.scalar_spectral) ≈ 0.02^2                # the supersaturation seeded at the model's level
    record = DNSRecord(cloud; t_stop = 0.1, dt_save = 0.05)
    run!(record, cloud; t_stop = 0.1)
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
  end

  @testset "the run in Float32" begin
    d32 = DNS(; grid_points_per_axis = 16, side_length = 0.02, element_type = Float32, velocity_forcing = NoForcing(),
              supersaturation_forcing = NoForcing())
    r32 = simulate(d32; conditions, scenario()..., t_stop = 0.1, dt_save = 0.05, rng = Xoshiro(8))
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
    sim = Simulation(forced(); conditions, scenario(; s_w = 0.01, u_vert = 1.0)..., tracers = Tracers(; number_of_particles = 8),
                     rng = Xoshiro(3))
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
