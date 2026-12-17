# Standalone: `julia --project=. -e 'include("test/dns_fields.jl")'` runs this file alone; the suite includes it.
module TestDNSFields

using GBGCloudPhysics
using GBGPeriodicFields: divergence, l2norm, field_data, gradient!, to_physical!, inner,
                         VectorFieldPhysical, ScalarFieldPhysical, PointSet, CatmullRom, LagrangeSpline,
                         point_positions, point_values, npoints
using Random
using Test

# The resolved flow lifted from GBGHomogeneousTurbulence (stage 1 of the DNS plan): HT's own oracles
# under the new names, on a hand-assembled run — the temporal order of every scheme (Cauchy
# self-convergence), the forced-run invariants and the allocation bound, the scalar's exact diffusion,
# coupled order and mean conservation, the tracers' exactness, order, wrapping and allocation — and
# and the box is HT's cube, every keyword of `FixedDomain` stated.

# Integrate the velocity from a copy of `û0` with a fixed `dt` for `nsteps`, carrying the scalar `φ̂0`.
function integrate(scheme, domain, û0, φ̂0, conditions, dt, nsteps)
  buffers = allocate_buffers(scheme, domain; scalar = true)
  generator = ResolvedGenerator(domain, conditions; scalar = true)
  cache = ObservablesCache(domain; scalar = true)
  û = new_vector_field_spectral(domain); copyto!(field_data(û), field_data(û0))
  φ̂ = new_scalar_field_spectral(domain); copyto!(field_data(φ̂), field_data(φ̂0))
  state = ResolvedFields(û, φ̂)
  deposit!(cache, state, domain, buffers)                 # the seeding deposit
  for _ in 1:nsteps
    step!(scheme, state, generator, domain, buffers, cache, dt)
    deposit!(cache, state, domain, buffers)               # the closing deposit ends the iteration
  end
  return û, φ̂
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
    advect!(scheme, state, generator, domain, cache, h)
    t += h
    deposit!(cache, state, generator, t)
  end
  return t
end

# A DNS state carrying empty tracers alone, sharing the given fields, with its generator: the
# hand-assembled run the particle schemes' oracles drive. The cloud's numbers are never read.
const tracer_conditions = Conditions(700e2, 258.15, 0.0, DiffusionalGrowth(), DiffusionalGrowth(), 1, 1, 1, 1)
function tracers_only(domain, conditions, positions::Matrix; interpolation_scheme = CatmullRom,
                      û = new_vector_field_spectral(domain), φ̂ = new_scalar_field_spectral(domain))
  state = DNSState(û, φ̂, nothing, nothing, nothing, nothing, PhaseParticles(PointSet(positions), nothing, nothing),
                   0.0, 0.0, 0.0)
  model = DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), interpolation_scheme)
  generator = DNSGenerator(domain, ResolvedGenerator(domain, conditions; scalar = true), tracer_conditions, model, 0.0,
                           nothing, nothing)
  return state, generator
end

diffnorm(a, b) = sqrt(sum(abs2, field_data(a) .- field_data(b)))
set_uniform_x!(uf, cx) = (d = field_data(uf); d .= 0; @views(d[:, :, :, 1] .= cx); uf)

const N = 16
const L = 2π
const ν = 0.1
cube(N, L; element_type = Float64) =
  FixedDomain(; grid_points_per_axis = N, side_length = L, dealiasing = TwoThirds(), element_type, array_family = Array)
const domain = cube(N, L)

@testset "DNSFields" begin
  û0 = new_vector_field_spectral(domain)
  random_solenoidal_velocity_spectral!(û0, domain, 0.5; peak_shell = sqrt(2), rng = MersenneTwister(7))
  truncate_to_band!(û0, domain)
  zero_scalar = new_scalar_field_spectral(domain)
  unforced = FlowConditions(viscosity = ν, diffusivity = ν, velocity_forcing = NoForcing(), scalar_forcing = NoForcing())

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

  @testset "temporal convergence order of IFLowStorageRK3" begin
    Tfinal = 0.5; n = 8
    ratio(scheme) = begin
      u1, _ = integrate(scheme, domain, û0, zero_scalar, unforced, Tfinal / n, n)
      u2, _ = integrate(scheme, domain, û0, zero_scalar, unforced, Tfinal / (2n), 2n)
      u4, _ = integrate(scheme, domain, û0, zero_scalar, unforced, Tfinal / (4n), 4n)
      (diffnorm(u1, u2) / diffnorm(u2, u4), u1, u4)
    end
    rk3, _, _ = ratio(IFLowStorageRK3())
    @test 5.0 < rk3 < 12.0      # third order ⇒ ≈ 8
  end

  @testset "IFLowStorageRK4: fourth order at RK3's registers" begin
    d32 = cube(32, L)
    û = new_vector_field_spectral(d32)
    random_solenoidal_velocity_spectral!(û, d32, 0.5; peak_shell = sqrt(2), rng = MersenneTwister(7))
    truncate_to_band!(û, d32)
    φ̂ = new_scalar_field_spectral(d32)
    conditions = FlowConditions(viscosity = 0.02, diffusivity = 0.02, velocity_forcing = NoForcing(), scalar_forcing = NoForcing())
    Tfinal = 0.5; n = 8
    u1, _ = integrate(IFLowStorageRK4(), d32, û, φ̂, conditions, Tfinal / n, n)
    u2, _ = integrate(IFLowStorageRK4(), d32, û, φ̂, conditions, Tfinal / (2n), 2n)
    u4, _ = integrate(IFLowStorageRK4(), d32, û, φ̂, conditions, Tfinal / (4n), 4n)
    @test 10.0 < diffnorm(u1, u2) / diffnorm(u2, u4) < 26.0    # fourth order ⇒ ≈ 16
    @test recommended_cfl(IFLowStorageRK4(), d32) > 1.8 * recommended_cfl(IFLowStorageRK3(), d32)
    b3 = allocate_buffers(IFLowStorageRK3(), d32); b4 = allocate_buffers(IFLowStorageRK4(), d32)
    @test fieldnames(typeof(b4)) == fieldnames(typeof(b3)) == (:stage1, :nonlinear, :scalar)   # the same 2N arrays
  end

  @testset "forced run: invariants, divergence, allocation" begin
    forced = FlowConditions(viscosity = ν, diffusivity = ν,
                            velocity_forcing = VarianceRescaling(domain; target = 0.5, over = :band),
                            scalar_forcing = NoForcing())
    scheme = IFLowStorageRK3()
    buffers = allocate_buffers(scheme, domain; scalar = true)
    generator = ResolvedGenerator(domain, forced; scalar = true)
    cache = ObservablesCache(domain; scalar = true)
    û = new_vector_field_spectral(domain); copyto!(field_data(û), field_data(û0))
    state = ResolvedFields(û, new_scalar_field_spectral(domain))
    deposit!(cache, state, domain, buffers)
    Δx = L / N
    cfl = recommended_cfl(scheme, domain)
    energies = Float64[]
    for _ in 1:200
      dt = cfl * Δx / max(max_speed(cache), 1e-6)
      push!(energies, kinetic_energy(velocity_physical(cache)))
      step!(scheme, state, generator, domain, buffers, cache, dt)
      deposit!(cache, state, domain, buffers)
    end
    @test all(isfinite, energies) && 0.05 < energies[end] < 10.0
    @test l2norm(divergence(û, domain.multipliers)) / (l2norm(û) + 1e-30) < 1e-8
    dt = cfl * Δx / max(max_speed(cache), 1e-6)
    step!(scheme, state, generator, domain, buffers, cache, dt); deposit!(cache, state, domain, buffers)
    bytes = @allocated step!(scheme, state, generator, domain, buffers, cache, dt)
    bytes += @allocated deposit!(cache, state, domain, buffers)
    @test bytes < length(field_data(û)) * sizeof(eltype(field_data(û)))
    @test recommended_cfl(IFLowStorageRK3(), domain) > 0
  end

  @testset "the scheme keeps its order under the rate and source forcing routes" begin
    Tf = 0.2
    function measured_order(forcing)
      reference = nothing; errors = Float64[]
      for n in (1024, 32, 64)
        conditions = FlowConditions(viscosity = 0.05, diffusivity = 0.05, velocity_forcing = forcing(domain), scalar_forcing = NoForcing())
        u, _ = integrate(IFLowStorageRK3(), domain, û0, zero_scalar, conditions, Tf / n, n)
        data = copy(field_data(u))
        n == 1024 ? (reference = data) : push!(errors, maximum(abs, data .- reference))
      end
      return log2(errors[1] / errors[2])
    end
    @test measured_order(d -> Linear(d; rate = 0.5)) ≥ 2.5
    @test measured_order(d -> ConstantPower(d; injection_rate = 0.2)) ≥ 2.5
    @test measured_order(d -> VarianceController(d; target = 0.5)) ≥ 2.5
    @test measured_order(d -> VarianceRescaling(d; target = 0.5, over = :total)) < 1.5   # the projection route, as documented
  end

  @testset "the scalar: exact diffusion, coupled order, mean conservation, dissipation" begin
    ϰ = ν / 0.7
    φ̂0 = new_scalar_field_spectral(domain)
    random_scalar_spectral!(φ̂0, domain, 1.0; peak_shell = sqrt(2), rng = MersenneTwister(3))
    still = FlowConditions(viscosity = ν, diffusivity = ϰ, velocity_forcing = NoForcing(), scalar_forcing = NoForcing())
    dt, nsteps = 0.02, 25
    _, φ̂ = integrate(IFLowStorageRK3(), domain, new_vector_field_spectral(domain), φ̂0, still, dt, nsteps)
    m = domain.multipliers
    κ² = reshape(m.squared_wavenumber_1, :, 1, 1) .+ reshape(m.squared_wavenumber_2, 1, :, 1) .+ reshape(m.squared_wavenumber_3, 1, 1, :)
    expected = field_data(φ̂0) .* complex.(exp.(-ϰ .* κ² .* (dt * nsteps)))
    @test sqrt(sum(abs2, field_data(φ̂) .- expected)) / sqrt(sum(abs2, expected)) < 1e-10

    Tfinal = 0.4; n = 8
    _, p1 = integrate(IFLowStorageRK3(), domain, û0, φ̂0, unforced, Tfinal / n, n)
    _, p2 = integrate(IFLowStorageRK3(), domain, û0, φ̂0, unforced, Tfinal / (2n), 2n)
    _, p4 = integrate(IFLowStorageRK3(), domain, û0, φ̂0, unforced, Tfinal / (4n), 4n)
    @test 5.0 < diffnorm(p1, p2) / diffnorm(p2, p4) < 12.0

    field_data(φ̂0)[1, 1, 1] = 3.0 + 0.0im                    # a nonzero mean (the κ = 0 mode)
    forced = FlowConditions(viscosity = ν, diffusivity = ν,
                            velocity_forcing = VarianceRescaling(domain; target = 0.5, over = :band), scalar_forcing = NoForcing())
    _, φ̂ = integrate(IFLowStorageRK3(), domain, û0, φ̂0, forced, 0.02, 30)
    @test field_data(φ̂)[1, 1, 1] ≈ 3.0 + 0.0im                # the conservative form keeps the mean

    grad_spectral = new_vector_field_spectral(domain); grad_physical = new_vector_field_physical(domain)
    gradient!(grad_spectral, φ̂0, domain.multipliers); to_physical!(grad_physical, grad_spectral, domain.transform_plans)
    @test scalar_dissipation(φ̂0, domain, ϰ) ≈ 2 * ϰ * inner(grad_physical, grad_physical)
  end

  @testset "tracers: exact advection, the order and its start, wrapping, sampling, allocation" begin
    X0 = [0.1 0.2 0.3; 1.0 2.0 3.0; 2.0 3.0 4.0]
    for scheme in (AB(1), AB(2), AB(3), AB(4))
      state, generator = tracers_only(domain, unforced, copy(X0))
      cache = ObservablesCache(domain; state.tracers, particle_integration_scheme = scheme)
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
      state, generator = tracers_only(domain, unforced, [1.0 1.0 1.0])
      c = ObservablesCache(domain; state.tracers, particle_integration_scheme = AB(k))
      advect_in_prescribed_flow!((u, t) -> set_uniform_x!(u, cos(ω * t + 1)), AB(k), state, generator, domain, c,
                                 start === :full ? fill(Δt, n) : shortened(Δt, 1 / ω, k))
      abs(point_positions(state.tracers.positions)[1, 1] - exact_x)
    end
    for k in (3, 4)
      @test 3.5 < error_at(k, 128, :full) / error_at(k, 256, :full) < 4.5                  # second order
    end
    @test 6.0 < error_at(3, 128, :shortened) / error_at(3, 256, :shortened) < 10.0          # third
    @test 12.0 < error_at(4, 128, :shortened) / error_at(4, 256, :shortened) < 20.0         # fourth

    near, generator = tracers_only(domain, unforced, [6.2 6.2 6.2])
    c = ObservablesCache(domain; near.tracers, particle_integration_scheme = AB(3))
    advect_in_prescribed_flow!((u, t) -> set_uniform_x!(u, 1.0), AB(3), near, generator, domain, c, fill(0.02, 30))
    @test all(0 .<= point_positions(near.tracers.positions) .< L)

    for scheme in (CatmullRom, LagrangeSpline(2))
      state, generator = tracers_only(domain, unforced, rand(MersenneTwister(1), 50, 3) .* L; interpolation_scheme = scheme)
      c = ObservablesCache(domain; state.tracers, particle_integration_scheme = AB(3))
      advect_in_prescribed_flow!((u, t) -> set_uniform_x!(u, 1.0), AB(3), state, generator, domain, c, fill(0.01, 10))
      X = point_positions(state.tracers.positions)
      @test all(isfinite, X) && all(0 .<= X .< L)
    end

    tr = PhaseParticles(PointSet(rand(MersenneTwister(2), 40, 3) .* L), nothing, nothing)
    samples = new_scalar_point_values(tr)
    interpolate_at_particles!(samples, ScalarFieldPhysical(Array, (x, y, z) -> 2.5, domain.grid), tr, CatmullRom)
    @test all(≈(2.5), point_values(samples))


    # A real flow: the particle step and its closing deposit allocate nothing at the tracer scale.
    forced = FlowConditions(viscosity = 0.05, diffusivity = 0.05,
                            velocity_forcing = VarianceRescaling(domain; target = 0.5, over = :band), scalar_forcing = NoForcing())
    fb = allocate_buffers(IFLowStorageRK3(), domain; scalar = true)
    û = new_vector_field_spectral(domain); copyto!(field_data(û), field_data(û0))
    fields = ResolvedFields(û, new_scalar_field_spectral(domain))
    resolved = ResolvedGenerator(domain, forced; scalar = true)
    state, generator = tracers_only(domain, forced, rand(MersenneTwister(5), 200, 3) .* L; û, φ̂ = fields.scalar_spectral)
    cache = ObservablesCache(domain; scalar = true, state.tracers, particle_integration_scheme = AB(3))
    deposit!(cache, fields, domain, fb)
    deposit!(cache, state, generator, 0.0)
    t = 0.0
    for _ in 1:50
      dt = 0.4 * (L / N) / max(max_speed(cache), 1e-6)
      step!(IFLowStorageRK3(), fields, resolved, domain, fb, cache, dt)
      deposit!(cache, fields, domain, fb)
      advect!(AB(3), state, generator, domain, cache, dt)
      t += dt
      deposit!(cache, state, generator, t)
    end
    @test all(isfinite, point_positions(state.tracers.positions)) && all(isfinite, point_values(velocity_at_tracers_trail(cache)[0].value))
    step!(IFLowStorageRK3(), fields, resolved, domain, fb, cache, 0.001)
    deposit!(cache, fields, domain, fb)
    bytes = @allocated (advect!(AB(3), state, generator, domain, cache, 0.001); deposit!(cache, state, generator, t + 0.001))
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
    buffers = allocate_buffers(IFLowStorageRK3(), domain; scalar = true)
    generator = ResolvedGenerator(domain, unforced; scalar = true)
    cache = ObservablesCache(domain; scalar = true)
    @test_throws ErrorException velocity_physical(cache)                 # never deposited
    û = new_vector_field_spectral(domain); copyto!(field_data(û), field_data(û0))
    state = ResolvedFields(û, new_scalar_field_spectral(domain))
    deposit!(cache, state, domain, buffers)
    @test velocity_physical(cache) === cache.velocity_physical
    step!(IFLowStorageRK3(), state, generator, domain, buffers, cache, 0.01)
    @test_throws ErrorException velocity_physical(cache)                 # stale until the closing deposit
    @test_throws ErrorException max_speed(cache)
    deposit!(cache, state, domain, buffers)
    @test isfinite(max_speed(cache))
  end
end

end # module TestDNSFields
