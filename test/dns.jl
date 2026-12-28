# Standalone: `julia --project=. -e 'include("test/dns.jl")'` runs this file alone; the suite includes it.
module TestDNS

using GBGCloudPhysics
using GBGCloudPhysics.Observables: mean_water_supersaturation, mean_ice_supersaturation, liquid_water_mixing_ratio, ice_water_mixing_ratio
using GBGCloudPhysics.SimulationDomain: new_scalar_field_spectral, new_scalar_field_physical
using GBGPeriodicFields: point_values, point_positions, npoints, field_data, laplacian!, interpolate!, ScalarPointValues,
                         to_spectral!, convolve!, exponential_convolve!, ScalarFieldPhysical, VectorFieldPhysical, PointSet
using Random
using Statistics
using Test

# The DNS model (decision 42, stages 2–6): the supersaturation field with the condensation sinks
# scattered from the particles and the updraft drive, the radii advanced before the fields,
# the two-way coupling, and the run. The oracles: the conserved
# supersaturation combination of the whole box (the scatter is the adjoint of the gather with the
# same weights, and the mean sink is exactly the mean-field one); the reduction to the parcel model
# in still, uniform air; a forced run holding its kinetic energy and fluctuation spread, and the
# statistics a callback measures from it; the refusals of every mismatched representation.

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

# Snapshots of a DNS run at the first instant at or past every multiple of `dt_save` [s], collected
# by the callback of `run!` until the run reaches `t_stop` [s]: the time, the mean supersaturation,
# the height, the mean cubed radii, the kinetic energy and its dissipation rate, the variance of the
# supersaturation field, the supersaturation at the tracers (interpolated here from the field), and
# with `particles` the radii and the supersaturation at the droplets and the ice (the cache's).
_cubed(::Nothing) = 0.0
_cubed(set) = mean(set.r .^ 3)
function at_tracers(sim)
  x = sim.state
  x.tracers === nothing && return Float64[]
  s = ScalarPointValues(zeros(npoints(x.tracers.positions)))
  interpolate!(s, water_supersaturation_fluctuation_physical(sim.cache), x.tracers.positions, sim.generator.interpolation_scheme)
  return point_values(s) .+ x.mean_s_w                                     # the mean plus the fluctuation there
end
function snapshots(sim; t_stop, dt_save, particles = false)
  save, p = every_time(dt_save), sim.generator.conditions
  T = typeof(sim.state.mean_s_w)
  out = (t = Float64[], mean_s_w = T[], h = T[], mean_r_w_cubed = T[], mean_r_i_cubed = T[], kinetic_energy = T[],
         dissipation = T[], s_w_variance = T[], s_w_tracers = Vector{T}[], r_w = Vector{T}[], r_i = Vector{T}[],
         s_w_w = Vector{T}[], generator = sim.generator)
  run!(sim) do s
    if save(s)
      x = s.state
      push!(out.t, current_time(s)); push!(out.mean_s_w, x.mean_s_w); push!(out.h, x.h)
      push!(out.mean_r_w_cubed, _cubed(x.droplets)); push!(out.mean_r_i_cubed, _cubed(x.ice))
      push!(out.kinetic_energy, kinetic_energy(x.velocity_spectral))
      push!(out.dissipation, dissipation(x.velocity_spectral, s.domain, p.ν))
      push!(out.s_w_variance, scalar_variance(x.fluct_s_w_spectral)); push!(out.s_w_tracers, at_tracers(s))
      if particles
        push!(out.r_w, copy(x.droplets.r)); push!(out.r_i, copy(x.ice.r))
        push!(out.s_w_w, copy(point_values(water_supersaturation_at_droplets_trail(s.cache)[0].value)))
      end
    end
    return current_time(s) < t_stop
  end
  return out
end

# A parcel run taken to exactly `T` [s]: the steps the controller proposes while they fall short of
# it, then one step by hand onto it.
function advance_to!(sim, T)
  while current_time(sim) + sim.step_policy.dt < T
    advance!(sim)
  end
  current_time(sim) < T && advance!(sim; dt = T - current_time(sim))
  return sim
end

# The mean supersaturation the invariant predicts from the collected mean cubed radii, the mixing
# ratios formed from them at the scenarios' concentrations (every check below runs at the default n_w).
function reconstructed(record, k; n_w = 20e6)
  p = record.generator.conditions
  q(n, ρ, r³) = 4π / 3 * ρ / p.ρ_0 * n * r³
  return mean_water_supersaturation(record.generator.s_w_inv, q(n_w, p.ρ_w, record.mean_r_w_cubed[k]),
                                    q(0.1e6, p.ρ_i, record.mean_r_i_cubed[k]), record.h[k], p)
end

@testset "DNS" begin
  @testset "still, uniform air: the invariant holds and the run reduces to the parcel" begin
    record = snapshots(Simulation(still; conditions, scenario()..., rng = Xoshiro(1)); t_stop = 2.0, dt_save = 0.5)
    @test length(record.t) == 5 && 2.0 ≤ record.t[end] < 2.5 && record.t[1] == 0.0
    @test all(isfinite, record.mean_s_w) && all(record.mean_s_w[2:end] .< 0)   # the ice takes the vapor
    @test record.mean_r_i_cubed[end] > record.mean_r_i_cubed[1]               # and grows
    @test record.mean_r_w_cubed[end] < record.mean_r_w_cubed[1]               # at the droplets' expense
    @test all(record.kinetic_energy .== 0)                                    # still air stays still
    for k in eachindex(record.t)                                              # the box conserves the invariant
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    parcel = Simulation(ParcelModel(); conditions, scenario()...)             # the parcel reads no count
    for k in 2:5
      advance_to!(parcel, record.t[k])                                        # onto the snapshot's instant
      @test cbrt(record.mean_r_w_cubed[k]) ≈ parcel.state.r_w rtol = 1e-4
      @test cbrt(record.mean_r_i_cubed[k]) ≈ parcel.state.r_i rtol = 0.05
      @test record.mean_s_w[k] ≈ parcel.state.s_w rtol = 0.1
    end
    @test all(isempty, record.s_w_tracers)                                    # no tracers

    # The physical particle numbers: n·V droplets, and the multiplicity is one.
    sim = Simulation(still; conditions, scenario()...)
    x = sim.state
    @test length(x.droplets.r) == round(Int, 20e6 * 0.02^3) && length(x.ice.r) == 4 && x.tracers === nothing
    @test npoints(x.droplets.positions) == length(x.droplets.r) && npoints(x.ice.positions) == 4
    @test sim.generator.droplet_multiplicity ≈ 1 && sim.generator.ice_multiplicity ≈ 0.1e6 * 0.02^3 / 4
    @test all(x.droplets.r .== 5e-6) && all(x.ice.r .== 1e-6)
    @test all(0 .<= point_positions(x.droplets.positions) .< 0.02) && all(0 .<= point_positions(x.ice.positions) .< 0.02)
  end

  @testset "a subsample carries its multiplicity, and the invariant still holds" begin
    # At the default step, in still air the diffusive bound (0.5 s here): with the water taken
    # diffused exactly (decision 70) the supersaturation at an ice particle is within about 2 % of
    # its converged value and every droplet shrinks; before it, seven times too deep, and a droplet far
    # from the ice grew.
    record = snapshots(Simulation(still; conditions, scenario(; N_w = 40)..., rng = Xoshiro(2)); t_stop = 1.0, dt_save = 0.5, particles = true)
    @test record.generator.s_w_inv ≈ Simulation(still; conditions, scenario()...).generator.s_w_inv rtol = 1e-12
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
    @test length(record.r_w[end]) == 40 && length(record.r_i[end]) == 4
    @test all(record.r_w[end] .< 5e-6) && all(record.r_i[end] .> 1e-6)
    @test length(record.s_w_w[end]) == 40
  end

  @testset "the updraft drives the mean; the growth law's landing on zero and glaciation" begin
    record = snapshots(Simulation(still; conditions, scenario(; u_vert = 1.0)..., rng = Xoshiro(3)); t_stop = 0.5, dt_save = 0.25)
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
    @test kinetic_energy(sim.state.velocity_spectral) ≈ 4e-3 && scalar_variance(sim.state.fluct_s_w_spectral) ≈ 0.02^2   # seeded at the levels
    record = snapshots(sim; t_stop = 3.0, dt_save = 0.1)
    @test 3.0 ≤ current_time(sim) < 3.1 && length(record.t) == 31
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
    @test length(point_values(water_supersaturation_at_droplets_trail(sim.cache)[0].value)) == length(sim.state.droplets.r)
    @test length(point_values(water_supersaturation_at_ice_trail(sim.cache)[0].value)) == 4
  end

  @testset "the predicted stationary state takes k or ε at the conditions' ν" begin
    p = predicted_stationary_state(domain; velocity_forcing = VarianceController(), k = 4e-3, ν = conditions.ν)
    @test p.kinetic_energy == 4e-3 && p.viscosity == conditions.ν && p.dissipation > 0
    q = predicted_stationary_state(domain; velocity_forcing = VarianceController(), ε = p.dissipation, ν = conditions.ν)
    @test q.kinetic_energy ≈ 4e-3 rtol = 1e-10                    # ε from k and k from ε agree
    @test_throws ArgumentError predicted_stationary_state(domain; velocity_forcing = VarianceController(), k = 4e-3,
                                                          ε = p.dissipation, ν = conditions.ν)   # given twice
    @test_throws UndefKeywordError predicted_stationary_state(domain; velocity_forcing = VarianceController(), k = 4e-3)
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
          for (traversal, particles) in ((sim.traversals.droplets, sim.state.droplets),
                                         (sim.traversals.ice, sim.state.ice),
                                         (sim.traversals.tracers, sim.state.tracers))
            rebuild_traversal!(traversal, sim.domain, particles)
          end
        end
        advance!(sim; dt = k <= 2 ? nothing : 5e-3)      # the first two steps are the start-up's
      end
      return sim
    end
    a, b = twelve_steps(0), twelve_steps(7)
    @test field_data(a.state.fluct_s_w_spectral) == field_data(b.state.fluct_s_w_spectral)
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
    @test SR.cfl_timestep(shortened) ≈ τ * (Δt / τ)^(3 / 2) rtol = 1e-5    # q = 3: AB(3), IFLowStorageRK3, LalescuSpline(6)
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

  @testset "the coupling: the closed form in still air, the water each particle takes, its exact diffusion while it is removed" begin
    # (i) Without the sink (λ_2 = 0) the supersaturation stays uniform and constant, and each squared
    # radius grows as the closed form r² = r₀² + 2 A_3 s t at every k: the trail's extrapolation of a
    # constant is that constant, and the recursion integrates a constant rate exactly.
    unsunk = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, λ_2_w = 0, λ_2_i = 0)
    for k in 1:4
      model = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), particle_integration_scheme = AB(k))
      sim = Simulation(model; conditions = unsunk, scenario(; s_w = 0.01)..., rng = Xoshiro(8))
      run!(s -> current_time(s) < 1.0, sim)
      p, t = unsunk, current_time(sim)
      @test sim.state.mean_s_w == 0.01
      @test sim.state.droplets.r .^ 2 ≈ fill((5e-6)^2 + 2 * p.A_3_w * 0.01 * t, 160) rtol = 1e-12
      @test sim.state.ice.r .^ 2 ≈ fill((1e-6)^2 + 2 * p.A_3_i * (p.A_4 * 1.01 - 1) * t, 4) rtol = 1e-12
      @test all(iszero, field_data(sim.state.fluct_s_w_spectral))
    end

    # (iii, v) The water a step takes is, in its mean, what the particles took between its two ends,
    # through complete evaporations too: the box mean of the scattered field against λ_2 A_2 Δq from
    # the mixing ratios. The mean is then dropped from the spectral field.
    sim = Simulation(forced(); conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6 .* (1 .+ rand(Xoshiro(3), 160))),
                     ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 4), rng = Xoshiro(9))
    x, g, p = sim.state, sim.generator, conditions
    after_w = x.droplets.r .^ 2 .* (rand(Xoshiro(4), 160) .* 2); after_w[1:7] .= 0       # some grow, some shrink, seven vanish
    after_i = x.ice.r .^ 2 .* 1.5
    ΔD̂ = new_scalar_field_spectral(sim.domain); physical = new_scalar_field_physical(sim.domain)
    fill!(field_data(physical), 1e3)                                                      # what it held must not count
    scatter_supersaturation_depletion!(ΔD̂, g, sim.domain; droplet_r_start = x.droplets.r, droplet_r²_end = after_w,
                                       ice_r_start = x.ice.r, ice_r²_end = after_i,
                                       droplet_positions = x.droplets.positions, ice_positions = x.ice.positions,
                                       droplet_weights = sim.buffers.droplets.growth_rate, ice_weights = sim.buffers.ice.growth_rate,
                                       physical_working = physical)
    Δq_w = liquid_water_mixing_ratio(x.droplets.n, sqrt.(after_w), p) - liquid_water_mixing_ratio(x.droplets.n, x.droplets.r, p)
    Δq_i = ice_water_mixing_ratio(x.ice.n, sqrt.(after_i), p) - ice_water_mixing_ratio(x.ice.n, x.ice.r, p)
    @test mean(field_data(physical)) ≈ p.A_2_w * Δq_w + p.A_2_i * Δq_i rtol = 1e-12
    @test field_data(ΔD̂)[1, 1, 1] == 0
    @test maximum(abs, field_data(ΔD̂)) > 0
    transformed = new_scalar_field_spectral(sim.domain); to_spectral!(transformed, physical, sim.domain.transform_plans)
    field_data(transformed)[1, 1, 1] = 0; convolve!(transformed, transformed, sim.domain.dealias)
    @test field_data(ΔD̂) ≈ field_data(transformed) rtol = 1e-12

    # (vi) A part d of the water, taken at a constant rate over an interval, is diffused meanwhile:
    # ŝ′ ← ŝ′ − d φ₁(z) ΔD̂ per mode, z = −ϰ|κ|² δt; δt = 0.5 s spans z from −1.3 to −250 over the
    # grid's modes.
    δt, d = 0.5, 0.3
    ŝ = deepcopy(x.fluct_s_w_spectral); before = copy(field_data(ŝ))
    remove_supersaturation_depletion!(ŝ, g, sim.domain, ΔD̂, d, δt)
    ones_field = new_scalar_field_spectral(sim.domain); field_data(ones_field) .= 1
    z = new_scalar_field_spectral(sim.domain); laplacian!(z, ones_field, sim.domain.multipliers)
    zs = p.ϰ * δt .* real.(field_data(z))
    φ₁ = ifelse.(zs .== 0, 1.0, expm1.(zs) ./ zs)
    @test minimum(zs) < -50
    @test field_data(ŝ) ≈ before .- d .* φ₁ .* field_data(ΔD̂) rtol = 1e-12
    # The parts of a step, each diffused through what follows, make the whole step's: Σ d_i φ₁(z_i)
    # e^(later z) = φ₁(z), on either field scheme's intervals, and with a linear forcing's rate in z.
    for scheme in (IFLowStorageRK3(), IFLowStorageRK4()), rate in (nothing, 1.0)
      forcing = rate === nothing ? NoForcing() : Linear(; rate)
      level = rate === nothing ? (;) : (; var_s_w = 1e-4)
      whole = Simulation(DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = forcing, level...);
                         conditions, scenario()..., rng = Xoshiro(9))
      parts = new_scalar_field_spectral(domain); once = new_scalar_field_spectral(domain)
      for fraction in GBGCloudPhysics.Propagator._tableau(scheme, Float64)[3]
        exponential_convolve!(parts, parts, domain.multipliers; supersaturation_integrating_factor(whole.generator, fraction * δt)...)
        remove_supersaturation_depletion!(parts, whole.generator, domain, ΔD̂, fraction, fraction * δt)
      end
      remove_supersaturation_depletion!(once, whole.generator, domain, ΔD̂, 1, δt)
      @test field_data(parts) ≈ field_data(once) rtol = 1e-12
      @test maximum(abs, field_data(once)) > 0
    end

    # The step's bound: Δt times the phase relaxation rate at most the length of AB(k)'s stability
    # interval on the negative real axis. Each stored length checked on the scheme itself, the
    # recurrence y' = z y at uniform steps: it decays just inside the interval and grows just beyond.
    for k in 1:8
      β = GBGCloudPhysics.Propagator._adams_weights(ntuple(j -> -(j - 1.0), k), 1.0)
      function after(z; n = 2000)
        y = collect(1.0 .+ 0.1 .* (1:k))                                    # the newest first
        for _ in 1:n
          y = vcat(y[1] + z * sum(β[j] * y[j] for j in 1:k), y[1:end-1])
        end
        return maximum(abs, y)
      end
      z = GBGCloudPhysics.SimulationRun._AB_REAL_AXIS_INTERVAL[k]
      @test after(-0.99z) < 1 && !(after(-1.05z) < 1e3)
    end
  end

  @testset "the order: the flow's own in a thin cloud, second in a dense one, first under AB(1)" begin
    # (ii) Temporal self-convergence in turbulence, the squared radii and the supersaturation
    # fluctuation at t = 0.06 s against a run at an eighth of the coarser step, each run started by
    # shortened steps τ (Δt/τ)^(k/2) and doubling, given by hand. The CFL number is about 0.3 at a step
    # of 4 ms. The coupling is second order, the water a step takes being scattered at the middle of
    # each particle's path. In a thin cloud under a forced fluctuation its error is below the field
    # scheme's, and the run converges at third order; where the droplets alone make the fluctuation, the
    # coupling's is most of the error. AB(1)'s radii show the first order of a supersaturation held
    # through the step.
    warm = Simulation(forced(); conditions, air = GasPhase(; s_w = 0.0), rng = Xoshiro(11))
    run!(s -> current_time(s) < 0.2, warm)
    function coupled(k, Δt; dense = false, T = 0.06, τ = 0.05)
      levels = dense ? (supersaturation_forcing = NoForcing(),) : (supersaturation_forcing = VarianceController(), var_s_w = 0.02^2)
      droplets = dense ? CondensedPhase(; n = 1e9, r = 10e-6) : CondensedPhase(; n = 20e6, r = 5e-6 .* (1 .+ 0.5 .* rand(Xoshiro(3), 160)))
      sim = Simulation(DNS(domain; velocity_forcing = VarianceController(), k = 4e-3, levels...,
                           particle_integration_scheme = AB(k), shortened_first_steps = false);
                       conditions, state = deepcopy(warm.state), air = GasPhase(; s_w = dense ? 0.01 : 0.0), droplets,
                       ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = 4), rng = Xoshiro(5))
      h = τ * (Δt / τ)^(k / 2)
      while current_time(sim) < T - 1e-12
        h = min(h, Δt, T - current_time(sim)); advance!(sim; dt = h); h = 2h
      end
      return (r² = sim.state.droplets.r .^ 2, s = copy(field_data(sim.state.fluct_s_w_spectral)))
    end
    largest(x) = maximum(abs, x)
    rms(x) = sqrt(mean(abs2, x))
    function ratios(k, Δt, size; dense = false)
      fine, coarse, half = coupled(k, Δt / 8; dense), coupled(k, Δt; dense), coupled(k, Δt / 2; dense)
      return map((c, h, f) -> size(c .- f) / size(h .- f), values(coarse), values(half), values(fine))
    end
    thin, dense, first = ratios(3, 0.004, largest), ratios(3, 0.002, rms; dense = true), ratios(1, 0.004, largest)
    @test 6.0 < thin[1] < 11.0 && 6.0 < thin[2] < 11.0                         # measured 8.0, 8.0
    @test 3.4 < dense[1] < 6.0 && 3.4 < dense[2] < 6.0                         # measured 5.0, 4.9
    @test 1.5 < first[1] < 3.0                                                # measured 2.4
  end

  @testset "adding tracers leaves the fields and the cloud's particles as they were drawn" begin
    # The fields are seeded first and each set drawn on its own, the tracers last, from the run's stream.
    without = Simulation(forced(); conditions, scenario()..., rng = Xoshiro(7))
    with = Simulation(forced(); conditions, scenario()..., tracers = Tracers(; number_of_particles = 37), rng = Xoshiro(7))
    @test point_positions(with.state.droplets.positions) == point_positions(without.state.droplets.positions)
    @test point_positions(with.state.ice.positions) == point_positions(without.state.ice.positions)
    @test field_data(with.state.velocity_spectral) == field_data(without.state.velocity_spectral)
    @test field_data(with.state.fluct_s_w_spectral) == field_data(without.state.fluct_s_w_spectral)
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
    @test scalar_variance(flat.state.fluct_s_w_spectral) == 0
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
    @test warm.state.fluct_s_w_spectral === nothing && warm.state.droplets === nothing && warm.generator.s_w_inv === nothing
    run!(s -> current_time(s) < 0.05, warm)
    @test current_step(warm) > 0
    @test kinetic_energy(warm.state.velocity_spectral) ≈ 4e-3 rtol = 0.05
    cloud = Simulation(dns; conditions, state = warm.state, scenario(; u_vert = 1.0)..., rng = Xoshiro(10))
    @test cloud.state.velocity_spectral === warm.state.velocity_spectral       # the velocity adopted, not copied
    @test current_time(cloud) == 0.0 && cloud.state.u_vert == 1.0 && cloud.state.h == 0.0
    @test scalar_variance(cloud.state.fluct_s_w_spectral) ≈ 0.02^2                # the supersaturation seeded at the model's level
    record = snapshots(cloud; t_stop = 0.1, dt_save = 0.05)
    for k in eachindex(record.t)
      @test abs(record.mean_s_w[k] - reconstructed(record, k)) < 100eps()
    end
  end

  @testset "the run in Float32" begin
    d32 = DNS(; grid_points_per_axis = 16, side_length = 0.02, element_type = Float32, velocity_forcing = NoForcing(),
              supersaturation_forcing = NoForcing())
    r32 = snapshots(Simulation(d32; conditions, scenario()..., rng = Xoshiro(8)); t_stop = 0.1, dt_save = 0.05)
    @test eltype(r32.mean_s_w) === Float32 && eltype(r32.mean_r_w_cubed) === Float32
    @test all(isfinite, r32.mean_s_w)
    for k in eachindex(r32.t)
      @test abs(r32.mean_s_w[k] - reconstructed(r32, k)) < 100eps(Float32)
    end
  end

  @testset "what the cache stores: the fields, and their values at the particles, of a flow given by formula" begin
    # u = (a sin κy, b sin κz, c sin κx) and s_w' = d sin κx, κ = 2π/L. The particles sit on grid
    # points, where the interpolation returns the field's own value.
    κ, spacing, (a, b, c, d) = 2π / 0.02, 0.02 / 16, (0.01, 0.02, -0.015, 0.03)
    u(x, y, z) = (a * sin(κ * y), b * sin(κ * z), c * sin(κ * x))
    fluct(x, y, z) = d * sin(κ * x)
    nodes(N, seed) = PointSet(spacing .* rand(Xoshiro(seed), 0:15, N, 3))
    start = Simulation(still; conditions, air = GasPhase(; s_w = 0.01, fluct_s_w = ScalarFieldPhysical(Array, fluct, domain.grid; layout = domain.layout)),
                       droplets = CondensedPhase(; n = 20e6, r = 5e-6, positions = nodes(160, 1)),
                       ice = CondensedPhase(; n = 0.1e6, r = 1e-6, positions = nodes(4, 2)),
                       tracers = Tracers(; positions = nodes(20, 3)), rng = Xoshiro(4))
    to_spectral!(start.state.velocity_spectral, VectorFieldPhysical(Array, u, domain.grid; layout = domain.layout), domain.transform_plans)
    sim = Simulation(still; conditions, state = start.state)                # its cache filled from the velocity given
    points = [((i, j, k) .- 1) .* spacing for i in 1:16, j in 1:16, k in 1:16]
    @test field_data(velocity_physical(sim.cache)) ≈ [u(x...)[m] for x in points, m in 1:3] rtol = 1e-12
    @test field_data(water_supersaturation_fluctuation_physical(sim.cache)) ≈ [fluct(x...) for x in points] rtol = 1e-12
    vorticity(x, y, z) = (-b * κ * cos(κ * z), -c * κ * cos(κ * x), -a * κ * cos(κ * y))
    @test field_data(vorticity_physical(sim.cache)) ≈ [vorticity(x...)[m] for x in points, m in 1:3] rtol = 1e-12
    @test max_speed(sim.cache) ≈ sqrt(a^2 + b^2 + c^2) rtol = 1e-12
    for (set, trail) in ((sim.state.droplets, velocity_at_droplets_trail), (sim.state.ice, velocity_at_ice_trail),
                         (sim.state.tracers, velocity_at_tracers_trail))
      X = point_positions(set.positions)
      @test point_values(trail(sim.cache)[0].value) ≈ [u(X[n, 1], X[n, 2], X[n, 3])[m] for n in axes(X, 1), m in 1:3] rtol = 1e-12
    end
    for (set, trail) in ((sim.state.droplets, water_supersaturation_at_droplets_trail), (sim.state.ice, water_supersaturation_at_ice_trail))
      X = point_positions(set.positions)
      @test point_values(trail(sim.cache)[0].value) ≈ [0.01 + fluct(X[n, 1], X[n, 2], X[n, 3]) for n in axes(X, 1)] rtol = 1e-12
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
    @test field_data(x.fluct_s_w_spectral)[1, 1, 1] == 0
    for _ in 1:20
      advance!(sim)
      @test x.mean_s_w === mean_water_supersaturation(sim.generator, x)
      @test field_data(x.fluct_s_w_spectral)[1, 1, 1] == 0
    end
    @test x.h ≈ current_time(sim) rtol = 1e-14                                  # h = u_vert t, summed step by step
    @test !hasproperty(sim.generator.conditions, :u_vert)                      # the updraft is the state's
  end
end

end # module TestDNS
