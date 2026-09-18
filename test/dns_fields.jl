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
# what the lift changed: the box is the scenario's `PeriodicBox`, a cuboid of cubic cells.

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

diffnorm(a, b) = sqrt(sum(abs2, field_data(a) .- field_data(b)))
set_uniform_x!(uf, cx) = (d = field_data(uf); d .= 0; @views(d[:, :, :, 1] .= cx); uf)

const N = 16
const L = 2π
const ν = 0.1
const box = PeriodicBox(L)
const domain = Domain(box; grid_points_per_axis = N)      # Float64, Array, TwoThirds by default

@testset "DNSFields" begin
  û0 = new_vector_field_spectral(domain)
  random_solenoidal_velocity_spectral!(û0, domain; kinetic_energy = 0.5, envelope_wavenumber = 2.0, rng = MersenneTwister(7))
  truncate_to_band!(û0, domain)
  zero_scalar = new_scalar_field_spectral(domain)
  unforced = FlowConditions(viscosity = ν, diffusivity = ν, velocity_forcing = NoForcing(), scalar_forcing = NoForcing())

  @testset "the domain is the scenario's box, a cuboid of cubic cells" begin
    @test domain.grid.grid_spacing == (L / N, L / N, L / N)
    tall = Domain(PeriodicBox(1.0, 1.0, 2.0); grid_points_per_axis = (8, 8, 16))
    @test all(tall.grid.grid_spacing .≈ 1 / 8)
    @test tall.grid.domain_size == (1.0, 1.0, 2.0)
    @test_throws ArgumentError Domain(PeriodicBox(1.0, 1.0, 2.0); grid_points_per_axis = 8)       # 2.0/8 ≠ 1.0/8
    @test_throws ArgumentError Domain(PeriodicBox(1.0); grid_points_per_axis = (8, 8, 16))
    @test_throws ArgumentError PeriodicBox(0.0)
    @test_throws ArgumentError PeriodicBox(1.0, -1.0, 1.0)
    # The retained band is the same on every axis: π/Δ, not (N/2)(2π/L) of any one side.
    @test max_retained_wavenumber(tall) ≈ (2 / 3) * π / (1 / 8)
    @test max_retained_wavenumber(domain) ≈ (2 / 3) * (N / 2) * (2π / L)
    # The forcing band is in units of the shortest side's fundamental, and warns of nothing here.
    f = ConstantPower(tall; injection_rate = 0.1)
    @test f isa ConstantPower
    # A cuboid runs: a few steps of forced flow with a scalar stay finite.
    û = new_vector_field_spectral(tall)
    random_solenoidal_velocity_spectral!(û, tall; kinetic_energy = 0.5, envelope_wavenumber = 4.0, rng = MersenneTwister(1))
    φ̂ = new_scalar_field_spectral(tall)
    random_scalar_spectral!(φ̂, tall; scalar_variance = 1.0, envelope_wavenumber = 4.0, rng = MersenneTwister(2))
    conditions = FlowConditions(viscosity = 0.05, diffusivity = 0.05, velocity_forcing = f, scalar_forcing = NoForcing())
    ûT, φ̂T = integrate(IFLowStorageRK3(), tall, û, φ̂, conditions, 0.005, 20)
    @test isfinite(kinetic_energy(ûT)) && isfinite(scalar_variance(φ̂T))
    κ, E = energy_spectrum(ûT, tall)
    @test length(κ) == length(E) && all(isfinite, E)
    # Float32 through the domain's precision keyword.
    d32 = Domain(box; grid_points_per_axis = N, precision = Float32)
    @test eltype(d32.grid.domain_size) === Float32
    @test eltype(field_data(new_scalar_field_physical(d32))) === Float32
  end

  @testset "temporal convergence order of every scheme" begin
    Tfinal = 0.5; n = 8
    ratio(scheme) = begin
      u1, _ = integrate(scheme, domain, û0, zero_scalar, unforced, Tfinal / n, n)
      u2, _ = integrate(scheme, domain, û0, zero_scalar, unforced, Tfinal / (2n), 2n)
      u4, _ = integrate(scheme, domain, û0, zero_scalar, unforced, Tfinal / (4n), 4n)
      (diffnorm(u1, u2) / diffnorm(u2, u4), u1, u4)
    end
    rk3, u1_rk3, u4_rk3 = ratio(IFLowStorageRK3())
    rk2, _, _ = ratio(IFHeun())
    ssp, u1_ssp, u4_ssp = ratio(IFSSPRK3())
    @test 5.0 < rk3 < 12.0      # third order ⇒ ≈ 8
    @test 5.0 < ssp < 12.0      # third order ⇒ ≈ 8 (same order, different error constants)
    @test 3.0 < rk2 < 6.0       # second order ⇒ ≈ 4
    @test rk3 > rk2
    @test diffnorm(u4_rk3, u4_ssp) < diffnorm(u1_rk3, u1_ssp) > 0   # two tableaux, one equation
  end

  @testset "IFLowStorageRK4: fourth order at RK3's registers" begin
    d32 = Domain(box; grid_points_per_axis = 32)
    û = new_vector_field_spectral(d32)
    random_solenoidal_velocity_spectral!(û, d32; kinetic_energy = 0.5, envelope_wavenumber = 2.0, rng = MersenneTwister(7))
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
    @test (b4.stage2 === nothing) == (b3.stage2 === nothing)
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
    @test recommended_cfl(IFLowStorageRK3(), domain) > recommended_cfl(IFHeun(), domain) > 0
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
    random_scalar_spectral!(φ̂0, domain; scalar_variance = 1.0, envelope_wavenumber = 2.0, rng = MersenneTwister(3))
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

  @testset "tracers: exact advection, second order, wrapping, sampling, allocation" begin
    uniform = VectorFieldPhysical(zeros(N, N, N, 3), domain.grid)
    X0 = [0.1 0.2 0.3; 1.0 2.0 3.0; 2.0 3.0 4.0]
    tracers = Tracers(domain; positions = PointSet(copy(X0)), interpolation_scheme = CatmullRom)
    cache = ObservablesCache(domain; number_of_particles = npoints(tracers.positions))
    buffers = allocate_buffers(TrajectoryHeun(), tracers, cache)
    set_uniform_x!(uniform, 0.5)
    for _ in 1:20
      deposit!(cache, tracers, uniform)
      advect!(TrajectoryHeun(), tracers, uniform, domain, buffers, 0.005)
    end
    X = point_positions(tracers.positions)
    @test X[:, 1] ≈ mod.(X0[:, 1] .+ 0.5 * 20 * 0.005, L) && X[:, 2] ≈ X0[:, 2] && X[:, 3] ≈ X0[:, 3]

    ω = 1.0; Tfinal = 0.5
    exact_x = 1.0 + sin(ω * Tfinal) / ω
    final_x(nsteps) = begin
      tr = Tracers(domain; positions = PointSet([1.0 1.0 1.0]), interpolation_scheme = CatmullRom)
      c = ObservablesCache(domain; number_of_particles = 1)
      b = allocate_buffers(TrajectoryHeun(), tr, c)
      u_start = VectorFieldPhysical(zeros(N, N, N, 3), domain.grid); u_end = VectorFieldPhysical(zeros(N, N, N, 3), domain.grid)
      dt = Tfinal / nsteps
      for k in 0:nsteps-1
        set_uniform_x!(u_start, cos(ω * k * dt)); set_uniform_x!(u_end, cos(ω * (k + 1) * dt))
        deposit!(c, tr, u_start); advect!(TrajectoryHeun(), tr, u_end, domain, b, dt)
      end
      point_positions(tr.positions)[1, 1]
    end
    @test 3.0 < abs(final_x(8) - exact_x) / abs(final_x(16) - exact_x) < 6.0

    near = Tracers(domain; positions = PointSet([6.2 6.2 6.2]), interpolation_scheme = CatmullRom)
    c = ObservablesCache(domain; number_of_particles = 1); b = allocate_buffers(TrajectoryHeun(), near, c)
    set_uniform_x!(uniform, 1.0)
    for _ in 1:30; deposit!(c, near, uniform); advect!(TrajectoryHeun(), near, uniform, domain, b, 0.02); end
    @test all(0 .<= point_positions(near.positions) .< L)

    for scheme in (CatmullRom, LagrangeSpline(2))
      tr = Tracers(domain; number_of_particles = 50, interpolation_scheme = scheme, rng = MersenneTwister(1))
      c = ObservablesCache(domain; number_of_particles = 50); b = allocate_buffers(TrajectoryHeun(), tr, c)
      for _ in 1:10; deposit!(c, tr, uniform); advect!(TrajectoryHeun(), tr, uniform, domain, b, 0.01); end
      @test all(isfinite, point_positions(tr.positions)) && all(0 .<= point_positions(tr.positions) .< L)
    end

    tr = Tracers(domain; number_of_particles = 40, interpolation_scheme = CatmullRom, rng = MersenneTwister(2))
    samples = new_scalar_point_values(tr)
    interpolate_at_particles!(samples, ScalarFieldPhysical((x, y, z) -> 2.5, domain.grid), tr)
    @test all(≈(2.5), point_values(samples))

    # In a cuboid the seeding fills the whole box, each coordinate up to its own side.
    tall = Domain(PeriodicBox(1.0, 1.0, 2.0); grid_points_per_axis = (8, 8, 16))
    tr = Tracers(tall; number_of_particles = 2000, interpolation_scheme = CatmullRom, rng = MersenneTwister(3))
    Xt = point_positions(tr.positions)
    @test maximum(Xt[:, 3]) > 1.5 && maximum(Xt[:, 1]) < 1.0 && all(0 .<= Xt)

    # A real flow: the two-verb push allocates nothing at the tracer scale.
    forced = FlowConditions(viscosity = 0.05, diffusivity = 0.05,
                            velocity_forcing = VarianceRescaling(domain; target = 0.5, over = :band), scalar_forcing = NoForcing())
    fb = allocate_buffers(IFLowStorageRK3(), domain; scalar = true)
    û = new_vector_field_spectral(domain); copyto!(field_data(û), field_data(û0))
    state = ResolvedFields(û, new_scalar_field_spectral(domain))
    generator = ResolvedGenerator(domain, forced; scalar = true)
    cache = ObservablesCache(domain; scalar = true, number_of_particles = 200)
    deposit!(cache, state, domain, fb)
    tr = Tracers(domain; number_of_particles = 200, interpolation_scheme = CatmullRom, rng = MersenneTwister(5))
    pb = allocate_buffers(TrajectoryHeun(), tr, cache)
    for _ in 1:50
      dt = 0.4 * (L / N) / max(max_speed(cache), 1e-6)
      deposit!(cache, tr, velocity_physical(cache))
      step!(IFLowStorageRK3(), state, generator, domain, fb, cache, dt)
      deposit!(cache, state, domain, fb)
      advect!(TrajectoryHeun(), tr, velocity_physical(cache), domain, pb, dt)
    end
    @test all(isfinite, point_positions(tr.positions)) && all(isfinite, point_values(cache.velocity_at_particles))
    u = velocity_physical(cache)
    bytes = @allocated (deposit!(cache, tr, u); advect!(TrajectoryHeun(), tr, u, domain, pb, 0.001))
    @test bytes < 4096
  end

  @testset "AdamsBashforth weights reduce to the classical coefficients" begin
    AB(h, steps, k) = GBGCloudPhysics.Particles._adams_bashforth_weights(zeros(k), zeros(k), h, steps, k)
    @test AB(1.0, [1.0, 1.0, 1.0], 4) ≈ [55, -59, 37, -9] ./ 24
    @test AB(1.0, [1.0, 1.0], 3) ≈ [23, -16, 5] ./ 12
    @test AB(1.0, [1.0], 2) ≈ [3, -1] ./ 2
    @test sum(AB(0.7, [0.3, 0.9, 0.2], 4)) ≈ 0.7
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
    fields_modified!(cache)
    @test_throws ErrorException scalar_physical(cache)
  end
end

end # module TestDNSFields
