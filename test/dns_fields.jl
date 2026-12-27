# Standalone: `julia --project=. -e 'include("test/dns_fields.jl")'` runs this file alone; the suite includes it.
module TestDNSFields

using GBGCloudPhysics
using GBGCloudPhysics.Observables: vorticity_physical!
using GBGPeriodicFields: divergence, divergence!, helmholtz_projection!, convolve!, l2norm, field_data, gradient!, to_physical!, to_spectral!, inner,
                         VectorFieldPhysical, ScalarFieldPhysical, PointSet, CatmullRom, LagrangeSpline,
                         point_positions, point_values, npoints
using Random
using Test

# The resolved flow lifted from GBGHomogeneousTurbulence: HT's own oracles on the DNS model — the
# temporal order of every scheme (Cauchy self-convergence), the forced-run invariants and the
# allocation bound, the supersaturation fluctuation's exact diffusion, coupled order and zero mean, the
# tracers' exactness, order, wrapping and allocation — and the box is HT's cube, every keyword of
# `FixedDomain` stated.
#
# HT states its oracles at a viscosity ν_HT on a 2π box; the run's viscosity is the air's, `conditions.ν`.
# The Navier–Stokes equations are invariant under x → λx, u → λu, ν → λ²ν with t kept, so each oracle
# runs on the box of side 2πλ, λ = √(ν/ν_HT), its velocities ×λ, its energies, targets and injection
# rates ×λ², its times and rates as HT's.
const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
similarity(ν_HT) = sqrt(conditions.ν / ν_HT)

# The model on `domain` with the velocity forcing `forcing`, the supersaturation unforced; a forcing
# that states no level is given a nominal one (the run is continued from a state, so it seeds nothing).
function fields_model(domain, forcing; kwargs...)
  stated = forcing isa NoForcing || GBGCloudPhysics.Forcing._stated_state(forcing) !== nothing
  level = stated ? (;) : (; k = 1.0)
  return DNS(domain; velocity_forcing = forcing, supersaturation_forcing = NoForcing(), level..., kwargs...)
end

# The run continued from copies of `û0` and `φ̂0` (the supersaturation fluctuation, or `nothing` for a
# run of the velocity alone), the mean, the height and the updraft zero.
function fields_run(model, û0, φ̂0; tracers = nothing)
  domain = model.domain
  û = new_vector_field_spectral(domain); copyto!(field_data(û), field_data(û0))
  φ̂ = φ̂0 === nothing ? nothing : (f = new_scalar_field_spectral(domain); copyto!(field_data(f), field_data(φ̂0)); f)
  carried = φ̂ === nothing ? nothing : 0.0
  state = DNSState(û, φ̂, nothing, nothing, nothing, nothing, tracers, carried, carried, carried)
  return Simulation(model; conditions, state)
end

# Integrate with a fixed `dt` for `nsteps`; returns the velocity and the supersaturation fluctuation.
function integrate(model, û0, φ̂0, dt, nsteps)
  sim = fields_run(model, û0, φ̂0)
  for _ in 1:nsteps
    advance!(sim; dt)
  end
  return sim.state.velocity_spectral, sim.state.fluct_s_w_spectral
end

# A velocity written by formula, put into the cache the way the field step and its deposit put
# theirs (HT's test helper `test/prescribed_flow.jl`): to the particle step it is a field step.
using GBGCloudPhysics.Cache: take_velocity!, deposit_velocity!, advance_fields_epoch!
function deposit_prescribed_velocity!(write!, cache; step::Bool = true)
  step && advance_fields_epoch!(cache)
  write!(take_velocity!(cache))
  deposit_velocity!(cache)
  return cache
end
function advect_in_prescribed_flow!(write!, scheme, state, generator, domain, cache, steps; t0 = 0.0)
  deposit_prescribed_velocity!(u -> write!(u, t0), cache; step = false)
  deposit!(cache, state, generator, t0)
  t = t0
  for h in steps
    deposit_prescribed_velocity!(u -> write!(u, t + h), cache)
    advect!(scheme, state, domain, cache, h)
    t += h
    deposit!(cache, state, generator, t)
  end
  return t
end

# A DNS state carrying empty tracers alone, sharing the given fields, with its generator: the
# hand-assembled run the particle schemes' oracles drive in a prescribed flow. The cloud's numbers are
# never read.
function tracers_only(domain, positions::Matrix; interpolation_scheme = CatmullRom,
                      û = new_vector_field_spectral(domain), φ̂ = new_scalar_field_spectral(domain))
  state = DNSState(û, φ̂, nothing, nothing, nothing, nothing, PhaseParticles(PointSet(positions), nothing, nothing),
                   0.0, 0.0, 0.0)
  model = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), interpolation_scheme)
  return state, DNSGenerator(conditions, model, domain, nothing, nothing, 0.0)
end

# The bytes the particle half of a step allocates, called by hand as the run calls it after a field
# step of `dt`: measured on the second call, the first compiling, inside a function so that no
# reassigned local of a test set is boxed.
function particle_half_bytes(sim, dt)
  state, cache, domain = sim.state, sim.cache, sim.domain
  traversals = (droplet_traversal = nothing, ice_traversal = nothing, tracer_traversal = sim.traversals.tracers)
  t, bytes = current_time(sim), 0
  for _ in 1:2
    step!(IFLowStorageRK3(), state, sim.generator, sim.buffers, cache, dt)
    deposit!(cache, state, domain, sim.buffers.field)
    t += dt
    bytes = @allocated (advect!(AB(3), state, domain, cache, dt);
                        deposit!(cache, state, sim.generator, t; traversals...))
  end
  return bytes
end

diffnorm(a, b) = sqrt(sum(abs2, field_data(a) .- field_data(b)))
set_uniform_x!(uf, cx) = (d = field_data(uf); d .= 0; @views(d[:, :, :, 1] .= cx); uf)

const N = 16
const L = 2π
cube(N, L; element_type = Float64, dealiasing = TwoThirds()) =
  FixedDomain(; grid_points_per_axis = N, side_length = L, dealiasing, element_type, array_family = Array)
const domain = cube(N, L)

# HT's seeds, on the box of the viscosity ν_HT: the velocity at kinetic energy 0.5 (×λ²), band-limited.
function seeded_velocity(domain, λ)
  û = new_vector_field_spectral(domain)
  random_solenoidal_velocity_spectral!(û, domain, 0.5 * λ^2; peak_shell = sqrt(2), rng = MersenneTwister(7))
  return truncate_to_band!(û, domain)
end

@testset "DNSFields" begin
  λ = similarity(0.1)                                         # HT's ν = 0.1
  box = cube(N, 2π * λ)
  û0 = seeded_velocity(box, λ)
  unforced = fields_model(box, NoForcing())

  @testset "the domain is a cube" begin
    @test domain.grid.grid_spacing == (L / N, L / N, L / N) && domain.grid.domain_size == (L, L, L)
    @test max_retained_wavenumber(domain) ≈ (2 / 3) * (N / 2) * (2π / L)
    @test_throws ArgumentError cube(8, 0.0)
    @test_throws ArgumentError cube(8, -1.0)
    @test_throws ArgumentError cube(0, 1.0)
    @test_throws UndefKeywordError FixedDomain(; grid_points_per_axis = 8, side_length = 1.0)   # nothing defaults
    # Float32 through the domain's element_type keyword.
    d32 = cube(N, L; element_type = Float32)
    @test eltype(d32.grid.domain_size) === Float32
    @test eltype(field_data(new_scalar_field_physical(d32))) === Float32
  end

  @testset "rhs!: both right-hand sides, term by term, under every dealiasing strategy" begin
    # Fields held to |κᵢ| ≤ 2: their products reach |κᵢ| ≤ 4, inside every strategy's band, so nothing
    # aliases and the term is the plain composition of the operators, times the strategy's multiplier.
    for T in (Float64, Float32), dealiasing in (TwoThirds(), HouLi(), PhaseShift())
      d = cube(N, 2π; element_type = T, dealiasing)
      x = [T(2π * (i - 1) / N) for i in 1:N]
      u, s = new_vector_field_physical(d), new_scalar_field_physical(d)
      for (c, f) in enumerate(((x, y, z) -> sin(2z) + cos(y), (x, y, z) -> sin(x) + cos(2z), (x, y, z) -> cos(2x) + sin(y)))
        field_data(u)[:, :, :, c] .= [f(x[i], x[j], x[k]) for i in 1:N, j in 1:N, k in 1:N]      # divergence-free
      end
      field_data(s) .= [sin(x[i] + 2x[j]) + cos(x[k]) for i in 1:N, j in 1:N, k in 1:N]
      û, ŝ = new_vector_field_spectral(d), new_scalar_field_spectral(d)
      to_spectral!(û, u, d.transform_plans); to_spectral!(ŝ, s, d.transform_plans)
      ω, work = new_vector_field_physical(d), new_vector_field_spectral(d)
      vorticity_physical!(ω, û, d, work)
      # The oracle, from the fields by formula: −ℙ(ω×u) and −∇·(u s′), each its own arrays.
      lamb, flux = new_vector_field_physical(d), new_vector_field_physical(d)
      U, W, F = field_data(u), field_data(ω), field_data(lamb)
      F[:, :, :, 1] .= U[:, :, :, 2] .* W[:, :, :, 3] .- U[:, :, :, 3] .* W[:, :, :, 2]
      F[:, :, :, 2] .= U[:, :, :, 3] .* W[:, :, :, 1] .- U[:, :, :, 1] .* W[:, :, :, 3]
      F[:, :, :, 3] .= U[:, :, :, 1] .* W[:, :, :, 2] .- U[:, :, :, 2] .* W[:, :, :, 1]
      field_data(flux) .= U .* field_data(s)
      expected_u, expected_s = new_vector_field_spectral(d), new_scalar_field_spectral(d)
      to_spectral!(work, lamb, d.transform_plans); helmholtz_projection!(expected_u, work, d.multipliers)
      to_spectral!(work, flux, d.transform_plans); divergence!(expected_s, work, d.multipliers)
      convolve!(expected_u, expected_u, d.dealias); convolve!(expected_s, expected_s, d.dealias)
      field_data(expected_s) .*= -1

      model = DNS(d; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
      generator = DNSGenerator(conditions, model, d, nothing, nothing, 0.0)
      N̂_u, N̂_s = new_vector_field_spectral(d), new_scalar_field_spectral(d)
      û_given, ŝ_given = copy(field_data(û)), copy(field_data(ŝ))
      @test rhs!(N̂_u, N̂_s, generator, û, ŝ, deepcopy(u), deepcopy(ω), deepcopy(s), d) === nothing
      @test diffnorm(N̂_u, expected_u) < 50eps(T) * sqrt(sum(abs2, field_data(expected_u)))
      @test diffnorm(N̂_s, expected_s) < 50eps(T) * sqrt(sum(abs2, field_data(expected_s)))
      @test field_data(û) == û_given && field_data(ŝ) == ŝ_given                  # only read
      # Without the supersaturation the velocity's is the same, and its generator refuses the other.
      alone = DNSGenerator(conditions, model, d, nothing, nothing, nothing)
      N̂_alone = new_vector_field_spectral(d)
      rhs!(N̂_alone, nothing, alone, û, nothing, deepcopy(u), deepcopy(ω), nothing, d)
      @test field_data(N̂_alone) == field_data(N̂_u)
      @test_throws ArgumentError rhs!(N̂_u, N̂_s, alone, û, ŝ, deepcopy(u), deepcopy(ω), deepcopy(s), d)
      # What the generator holds: no field under a mask, one spectral vector under PhaseShift.
      held = Base.summarysize(generator.phase_shift)
      vector = sizeof(field_data(N̂_u))
      @test dealiasing isa PhaseShift ? vector < held < 1.2vector : held < 0.01vector
    end
  end

  @testset "temporal convergence order of IFLowStorageRK3" begin
    Tfinal = 0.5; n = 8
    u1, _ = integrate(unforced, û0, nothing, Tfinal / n, n)
    u2, _ = integrate(unforced, û0, nothing, Tfinal / (2n), 2n)
    u4, _ = integrate(unforced, û0, nothing, Tfinal / (4n), 4n)
    @test 5.0 < diffnorm(u1, u2) / diffnorm(u2, u4) < 12.0      # third order ⇒ ≈ 8
  end

  @testset "IFLowStorageRK4: fourth order at RK3's stage arrays" begin
    λ32 = similarity(0.02)                                    # HT's ν = 0.02
    d32 = cube(32, 2π * λ32)
    û = seeded_velocity(d32, λ32)
    model = fields_model(d32, NoForcing(); field_integration_scheme = IFLowStorageRK4())
    Tfinal = 0.5; n = 8
    u1, _ = integrate(model, û, nothing, Tfinal / n, n)
    u2, _ = integrate(model, û, nothing, Tfinal / (2n), 2n)
    u4, _ = integrate(model, û, nothing, Tfinal / (4n), 4n)
    @test 10.0 < diffnorm(u1, u2) / diffnorm(u2, u4) < 26.0    # fourth order ⇒ ≈ 16
    @test recommended_cfl(IFLowStorageRK4(), d32) > 1.8 * recommended_cfl(IFLowStorageRK3(), d32)
    b3 = allocate_buffers(IFLowStorageRK3(), d32); b4 = allocate_buffers(IFLowStorageRK4(), d32)
    @test fieldnames(typeof(b4)) == fieldnames(typeof(b3)) == (:stage1, :nonlinear, :scalar)   # the same 2N arrays
  end

  @testset "forced run: invariants, divergence, allocation" begin
    model = fields_model(box, VarianceRescaling(box; target = 0.5 * λ^2, over = :band))
    sim = fields_run(model, û0, new_scalar_field_spectral(box))
    scheme, cache, û = IFLowStorageRK3(), sim.cache, sim.state.velocity_spectral
    Δx = 2π * λ / N
    cfl = recommended_cfl(scheme, box)
    energies = Float64[]
    for _ in 1:200
      push!(energies, kinetic_energy(velocity_physical(cache)) / λ^2)
      advance!(sim; dt = cfl * Δx / max(max_speed(cache), 1e-6 * λ))
    end
    @test all(isfinite, energies) && 0.05 < energies[end] < 10.0
    @test l2norm(divergence(û, box.multipliers)) / (l2norm(û) + 1e-30) < 1e-8
    dt = cfl * Δx / max(max_speed(cache), 1e-6 * λ)
    advance!(sim; dt)
    bytes = @allocated step!(scheme, sim.state, sim.generator, sim.buffers, cache, dt)
    bytes += @allocated deposit!(cache, sim.state, box, sim.buffers.field)
    @test bytes < length(field_data(û)) * sizeof(eltype(field_data(û)))
    @test recommended_cfl(IFLowStorageRK3(), box) > 0
  end

  @testset "the scheme keeps its order under the rate and source forcing routes" begin
    λ5 = similarity(0.05)                                     # HT's ν = 0.05
    d5 = cube(N, 2π * λ5)
    û = seeded_velocity(d5, λ5)
    Tf = 0.2
    function measured_order(forcing)
      reference = nothing; errors = Float64[]
      for n in (1024, 32, 64)
        u, _ = integrate(fields_model(d5, forcing(d5)), û, nothing, Tf / n, n)
        data = copy(field_data(u))
        n == 1024 ? (reference = data) : push!(errors, maximum(abs, data .- reference))
      end
      return log2(errors[1] / errors[2])
    end
    @test measured_order(d -> Linear(d; rate = 0.5)) ≥ 2.5
    @test measured_order(d -> ConstantPower(d; injection_rate = 0.2 * λ5^2)) ≥ 2.5
    @test measured_order(d -> VarianceController(d; target = 0.5 * λ5^2)) ≥ 2.5
    @test measured_order(d -> VarianceRescaling(d; target = 0.5 * λ5^2, over = :total)) < 1.5   # the projection route, as documented
  end

  @testset "the supersaturation fluctuation: exact diffusion, coupled order, zero mean, dissipation" begin
    ϰ = conditions.ϰ
    φ̂0 = new_scalar_field_spectral(box)
    random_scalar_spectral!(φ̂0, box, 1.0; peak_shell = sqrt(2), rng = MersenneTwister(3))
    dt, nsteps = 0.02, 25
    _, φ̂ = integrate(unforced, new_vector_field_spectral(box), φ̂0, dt, nsteps)
    m = box.multipliers
    κ² = reshape(m.squared_wavenumber_1, :, 1, 1) .+ reshape(m.squared_wavenumber_2, 1, :, 1) .+ reshape(m.squared_wavenumber_3, 1, 1, :)
    expected = field_data(φ̂0) .* complex.(exp.(-ϰ .* κ² .* (dt * nsteps)))
    @test sqrt(sum(abs2, field_data(φ̂) .- expected)) / sqrt(sum(abs2, expected)) < 1e-10

    Tfinal = 0.4; n = 8
    _, p1 = integrate(unforced, û0, φ̂0, Tfinal / n, n)
    _, p2 = integrate(unforced, û0, φ̂0, Tfinal / (2n), 2n)
    _, p4 = integrate(unforced, û0, φ̂0, Tfinal / (4n), 4n)
    @test 5.0 < diffnorm(p1, p2) / diffnorm(p2, p4) < 12.0

    forced = fields_model(box, VarianceRescaling(box; target = 0.5 * λ^2, over = :band))
    _, φ̂ = integrate(forced, û0, φ̂0, 0.02, 30)
    @test field_data(φ̂)[1, 1, 1] === zero(eltype(field_data(φ̂)))   # the conservative form keeps the zero mean exactly

    grad_spectral = new_vector_field_spectral(box); grad_physical = new_vector_field_physical(box)
    gradient!(grad_spectral, φ̂0, box.multipliers); to_physical!(grad_physical, grad_spectral, box.transform_plans)
    @test scalar_dissipation(φ̂0, box, ϰ) ≈ 2 * ϰ * inner(grad_physical, grad_physical)
  end

  @testset "tracers: exact advection, the order and its start, wrapping, sampling, allocation" begin
    X0 = [0.1 0.2 0.3; 1.0 2.0 3.0; 2.0 3.0 4.0]
    for scheme in (AB(1), AB(2), AB(3), AB(4))
      state, generator = tracers_only(domain, copy(X0))
      cache = DNSCache(domain; state.tracers, particle_integration_scheme = scheme)
      advect_in_prescribed_flow!((u, t) -> set_uniform_x!(u, 0.5), scheme, state, generator, domain, cache, fill(0.005, 20))
      X = point_positions(state.tracers.positions)
      @test X[:, 1] ≈ mod.(X0[:, 1] .+ 0.5 * 20 * 0.005, L) && X[:, 2] ≈ X0[:, 2] && X[:, 3] ≈ X0[:, 3]
    end

    # AB(k) starts on the samples present, forward Euler first: full steps from the start leave a
    # global error of second order, and first steps shortened as the DNS model shortens them,
    # τ (Δt/τ)^(k/2) and then doubling, restore the order k. The flow's acceleration is not zero at
    # the start, or the first step's error would vanish with it.
    ω = 3.0; Tfinal = 1.0
    exact_x = 1.0 + (sin(ω * Tfinal + 1) - sin(1)) / ω
    function shortened(Δt, τ, q)
      steps = Float64[]; h = τ * (Δt / τ)^(q / 2); t = 0.0
      while t < Tfinal - 1e-13
        h = min(h, Δt, Tfinal - t); push!(steps, h); t += h; h = 2h
      end
      return steps
    end
    error_at(k, n, start) = begin
      Δt = Tfinal / n
      state, generator = tracers_only(domain, [1.0 1.0 1.0])
      c = DNSCache(domain; state.tracers, particle_integration_scheme = AB(k))
      advect_in_prescribed_flow!((u, t) -> set_uniform_x!(u, cos(ω * t + 1)), AB(k), state, generator, domain, c,
                                 start === :full ? fill(Δt, n) : shortened(Δt, 1 / ω, k))
      abs(point_positions(state.tracers.positions)[1, 1] - exact_x)
    end
    for k in (3, 4)
      @test 3.5 < error_at(k, 128, :full) / error_at(k, 256, :full) < 4.5                  # second order
    end
    @test 6.0 < error_at(3, 128, :shortened) / error_at(3, 256, :shortened) < 10.0          # third
    @test 12.0 < error_at(4, 128, :shortened) / error_at(4, 256, :shortened) < 20.0         # fourth

    near, generator = tracers_only(domain, [6.2 6.2 6.2])
    c = DNSCache(domain; near.tracers, particle_integration_scheme = AB(3))
    advect_in_prescribed_flow!((u, t) -> set_uniform_x!(u, 1.0), AB(3), near, generator, domain, c, fill(0.02, 30))
    @test all(0 .<= point_positions(near.tracers.positions) .< L)

    for scheme in (CatmullRom, LagrangeSpline(2))
      state, generator = tracers_only(domain, rand(MersenneTwister(1), 50, 3) .* L; interpolation_scheme = scheme)
      c = DNSCache(domain; state.tracers, particle_integration_scheme = AB(3))
      advect_in_prescribed_flow!((u, t) -> set_uniform_x!(u, 1.0), AB(3), state, generator, domain, c, fill(0.01, 10))
      X = point_positions(state.tracers.positions)
      @test all(isfinite, X) && all(0 .<= X .< L)
    end

    tr = PhaseParticles(PointSet(rand(MersenneTwister(2), 40, 3) .* L), nothing, nothing)
    samples = new_scalar_point_values(tr)
    interpolate_at_particles!(samples, ScalarFieldPhysical(Array, (x, y, z) -> 2.5, domain.grid), tr, CatmullRom)
    @test all(≈(2.5), point_values(samples))

    # A real flow: the particle step and its closing deposit allocate nothing at the tracer scale.
    λ5 = similarity(0.05)                                     # HT's ν = 0.05
    d5 = cube(N, 2π * λ5)
    model = fields_model(d5, VarianceRescaling(d5; target = 0.5 * λ5^2, over = :band); shortened_first_steps = false)
    tracers = PhaseParticles(PointSet(rand(MersenneTwister(5), 200, 3) .* (2π * λ5)), nothing, nothing)
    sim = fields_run(model, seeded_velocity(d5, λ5), new_scalar_field_spectral(d5); tracers)
    cache, state = sim.cache, sim.state
    for _ in 1:50
      advance!(sim; dt = 0.4 * (2π * λ5 / N) / max(max_speed(cache), 1e-6 * λ5))
    end
    @test all(isfinite, point_positions(state.tracers.positions)) && all(isfinite, point_values(velocity_at_tracers_trail(cache)[0].value))
    bytes = particle_half_bytes(sim, 0.001)
    @test bytes < 4096
  end

  @testset "the Adams weights reduce to the classical coefficients" begin
    weights = GBGCloudPhysics.Propagator._adams_weights
    nodes(k) = ntuple(i -> -(i - 1.0), k)
    @test collect(weights(nodes(2), 1.0)) ≈ [3, -1] ./ 2
    @test collect(weights(nodes(3), 1.0)) ≈ [23, -16, 5] ./ 12
    @test collect(weights(nodes(4), 1.0)) ≈ [55, -59, 37, -9] ./ 24
    @test collect(weights((1.0, nodes(1)...), 1.0)) ≈ [1, 1] ./ 2
    @test sum(weights((0.0, -0.3, -1.2, -1.4), 0.7)) ≈ 0.7
  end

  @testset "the cache refuses stale, taken and never-deposited reads" begin
    @test_throws ErrorException velocity_physical(DNSCache(box; fluct_s_w = true))   # never deposited
    sim = fields_run(unforced, û0, new_scalar_field_spectral(box))
    cache = sim.cache
    @test velocity_physical(cache) === cache.velocity_physical
    step!(IFLowStorageRK3(), sim.state, sim.generator, sim.buffers, cache, 0.01)
    @test_throws ErrorException velocity_physical(cache)                 # stale until the closing deposit
    @test_throws ErrorException max_speed(cache)
    deposit!(cache, sim.state, box, sim.buffers.field)
    @test isfinite(max_speed(cache))
  end
end

end # module TestDNSFields
