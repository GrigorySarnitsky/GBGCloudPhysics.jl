# Closed forms for the flow's observables, each derived by hand from a field sampled from a formula or
# summed by a plain loop, never from another operation of the package. From GBGHomogeneousTurbulence's
# tests of the same functions.
#
# The velocity u = (A sin y, B sin z, C sin x) is divergence-free and lies in the first shell, so on the
# 2π box:
#   k   = ½⟨|u|²⟩ = (A² + B² + C²)/4;
#   ω   = −(B cos z, C cos x, A cos y), so ε = ν⟨|ω|²⟩ = ν(A² + B² + C²)/2;
#   E   is all in shell 1, so E(1) Δκ = k with Δκ = 1, and L₁₁ = (3π/4) ∫E/κ / ∫E = 3π/4;
#   max |u| = √(A² + B² + C²), where every sine is ±1, which the 16-point grid samples;
#   S   = 0: the strain has a zero diagonal and off-diagonals ½A cos y, ½B cos z, ½C cos x.
# The scalar φ = D sin x gives ⟨φ²⟩ = D²/2 and ε_φ = 2ϰ⟨|∇φ|²⟩ = ϰD².
#
# Standalone: `julia --project=. -e 'include("test/observables_analytic.jl")'`.
module TestObservablesAnalytic

using GBGCloudPhysics
using GBGPeriodicFields: VectorFieldPhysical, ScalarFieldPhysical, field_data, materialize_kernel, embed_modes!,
                         to_spectral!, to_physical!, multiply!
using Random
using Test

const N = 16
const L = 2π
const A, B, C, D = 0.7, -0.4, 1.1, 0.9
const ν, ϰ = 0.03, 0.05
const SQUARES = A^2 + B^2 + C^2

domain_for(strategy; n = N, element_type = Float64) =
  FixedDomain(; grid_points_per_axis = n, side_length = L, dealiasing = strategy, element_type, array_family = Array)

function analytic_velocity(d)
  u = VectorFieldPhysical(Array, (x, y, z) -> (A * sin(y), B * sin(z), C * sin(x)), d.grid; layout = d.layout)
  return to_spectral!(new_vector_field_spectral(d), u, d.transform_plans)
end
function analytic_scalar(d)
  φ = ScalarFieldPhysical(Array, (x, y, z) -> D * sin(x), d.grid; layout = d.layout)
  return to_spectral!(new_scalar_field_spectral(d), φ, d.transform_plans)
end

@testset "the flow's observables against closed forms" begin
  d = domain_for(TwoThirds())
  û, φ̂ = analytic_velocity(d), analytic_scalar(d)

  @test kinetic_energy(û) ≈ SQUARES / 4 rtol = 1e-13
  @test dissipation(û, d, ν) ≈ ν * SQUARES / 2 rtol = 1e-13
  pair = kinetic_energy_and_dissipation(û, d, ν)
  @test pair.kinetic_energy ≈ SQUARES / 4 rtol = 1e-13
  @test pair.dissipation ≈ ν * SQUARES / 2 rtol = 1e-13
  @test scalar_variance(φ̂) ≈ D^2 / 2 rtol = 1e-13
  @test scalar_dissipation(φ̂, d, ϰ) ≈ ϰ * D^2 rtol = 1e-13
  scalar_pair = scalar_variance_and_dissipation(φ̂, d, ϰ)
  @test scalar_pair.scalar_variance ≈ D^2 / 2 rtol = 1e-13
  @test scalar_pair.scalar_dissipation ≈ ϰ * D^2 rtol = 1e-13

  κ, E = energy_spectrum(û, d)
  @test κ[2] == 1.0
  @test E[2] ≈ SQUARES / 4 rtol = 1e-13                    # all of k in shell 1, Δκ = 1
  @test sum(E) ≈ E[2] rtol = 1e-13                         # and nothing elsewhere
  @test integral_length(û, d) ≈ 3π / 4 rtol = 1e-12
  # From a spectrum written by hand: L₁₁ = (3π/4) Σ(E/κ)/ΣE, the κ = 0 shell left out.
  @test integral_length((; wavenumbers = [0.0, 1.0, 2.0], energy = [5.0, 2.0, 1.0])) ≈
        3π / 4 * (2.0 / 1.0 + 1.0 / 2.0) / (2.0 + 1.0) rtol = 1e-14
  @test_throws ArgumentError integral_length((; wavenumbers = [0.0, 1.0], energy = [5.0, 0.0]))

  u = to_physical!(new_vector_field_physical(d), û, d.transform_plans, new_vector_field_spectral(d))
  @test max_speed(u) ≈ sqrt(SQUARES) rtol = 1e-13

  # The skewness vanishes for this field, and is odd in the velocity for any field.
  @test abs(derivative_skewness(û, d)) < 1e-12
  seeded = new_vector_field_spectral(d)
  random_solenoidal_velocity_spectral!(seeded, d, 1.0; peak_shell = 3.0, rng = Xoshiro(1))
  S = derivative_skewness(seeded, d)
  @test S != 0
  @test derivative_skewness(multiply!(deepcopy(seeded), -1.0, seeded), d) ≈ -S rtol = 1e-12
end

@testset "a spectrum is a density: its value does not depend on the box's units" begin
  # The same field in a box of side ℓ: the shell width is 2π/ℓ, so E(κ) = k ℓ/2π in the first shell.
  ℓ = 0.02
  d = FixedDomain(; grid_points_per_axis = N, side_length = ℓ, dealiasing = TwoThirds(), element_type = Float64, array_family = Array)
  u = VectorFieldPhysical(Array, (x, y, z) -> (A * sin(2π * y / ℓ), B * sin(2π * z / ℓ), C * sin(2π * x / ℓ)), d.grid; layout = d.layout)
  û = to_spectral!(new_vector_field_spectral(d), u, d.transform_plans)
  κ, E = energy_spectrum(û, d)
  @test κ[2] ≈ 2π / ℓ
  @test E[2] ≈ SQUARES / 4 * ℓ / 2π rtol = 1e-13
  @test integral_length(û, d) ≈ 3π / 4 * ℓ / 2π rtol = 1e-12
end

@testset "the cutoffs, the integrating factors and the CFL ceiling" begin
  for (strategy, resolved, retained) in ((TwoThirds(), 2 / 3, 2 / 3), (HouLi(), 4 / 5, 1.0), (PhaseShift(), 2 * sqrt(2) / 3, 2 * sqrt(2) / 3))
    d = domain_for(strategy)
    @test max_resolved_wavenumber(d) ≈ resolved * (N / 2) * (2π / L) rtol = 1e-14
    @test max_retained_wavenumber(d) ≈ retained * (N / 2) * (2π / L) rtol = 1e-14
  end

  # Over a time τ a mode decays by its diffusivity, −ντ and −ϰτ, and a linear forcing adds its rate.
  d = domain_for(TwoThirds())
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  cloud = (; conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 0.1, r = 5e-6), rng = Xoshiro(1))
  unforced = Simulation(DNS(d; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), max_dt = 0.01); cloud...).generator
  τ = 0.01
  for (factor, diffusivity) in ((velocity_integrating_factor(unforced, τ), conditions.ν),
                                (supersaturation_integrating_factor(unforced, τ), conditions.ϰ))
    @test factor.coefficient ≈ -diffusivity * τ && factor.offset_scale ≈ τ && factor.offset === nothing
  end
  # A linear forcing's rate is A on its band and zero elsewhere, and reaches its own field alone.
  rate = steady_linear_rate(Linear(d; rate = 0.7), d)
  values, κ = real.(field_data(materialize_kernel(rate).field)), sqrt.(real.(field_data(materialize_kernel(d.squared_wavenumber_kernel).field)))
  @test all((values .≈ 0.7) .== (0.5 .< κ .< 2.5)) && all(iszero, values[.!(0.5 .< κ .< 2.5)])
  @test steady_linear_rate(NoForcing(), d) === nothing
  forced = Simulation(DNS(d; velocity_forcing = Linear(; rate = 0.7), k = 1.0, supersaturation_forcing = NoForcing(), max_dt = 0.01); cloud...).generator
  @test velocity_integrating_factor(forced, τ).offset !== nothing
  @test supersaturation_integrating_factor(forced, τ).offset === nothing

  # C κ_max Δx is the advective rate times the step: one value under every dealiasing strategy, and
  # inside the stability limit on the imaginary axis, √3 for three stages at third order.
  for (scheme, limit) in ((IFLowStorageRK3(), sqrt(3)), (IFLowStorageRK4(), 3.34))
    products = [recommended_cfl(scheme, domain_for(s)) * max_retained_wavenumber(domain_for(s)) * L / N
                for s in (TwoThirds(), HouLi(), PhaseShift())]
    @test all(p -> p ≈ products[1], products)
    @test products[1] < limit
  end
end

@testset "the scales and the Reynolds numbers, from their definitions" begin
  ε, k, ℓ, ν = 0.37, 1.5, 2π, 0.011
  u′ = sqrt(2k / 3)
  λ = sqrt(15ν * u′^2 / ε)
  @test kolmogorov_length(ε, ν) ≈ (ν^3 / ε)^(1 / 4) rtol = 1e-14
  @test kolmogorov_time(ε, ν) ≈ sqrt(ν / ε) rtol = 1e-14
  @test kolmogorov_velocity(ε, ν) ≈ (ε * ν)^(1 / 4) rtol = 1e-14
  @test taylor_length(k, ε, ν) ≈ λ rtol = 1e-14
  @test reynolds_taylor(k, ε, ν) ≈ u′ * λ / ν rtol = 1e-14
  @test reynolds_box(ℓ, ε, ν) ≈ (ε * ℓ)^(1 / 3) * ℓ / ν rtol = 1e-14
  # What ties them: η = u_η τ_η, u_η η / ν = 1, Re_box = (L/η)^{4/3}.
  η, u_η = kolmogorov_length(ε, ν), kolmogorov_velocity(ε, ν)
  @test u_η * kolmogorov_time(ε, ν) ≈ η rtol = 1e-13
  @test u_η * η / ν ≈ 1 rtol = 1e-13
  @test reynolds_box(ℓ, ε, ν) ≈ (ℓ / η)^(4 / 3) rtol = 1e-13
  # The arguments' own type, and refusals of what has no scale.
  for f in (kolmogorov_length, kolmogorov_time, kolmogorov_velocity)
    @test f(0.37f0, 0.011f0) isa Float32
    for arguments in ((0, ν), (-ε, ν), (Inf, ν), (ε, 0), (ε, -ν), (ε, NaN))
      @test_throws ArgumentError f(arguments...)
    end
  end
  @test taylor_length(1.5f0, 0.37f0, 0.011f0) isa Float32 && taylor_length(0, ε, ν) == 0
  @test reynolds_taylor(1.5f0, 0.37f0, 0.011f0) isa Float32 && reynolds_box(6.0f0, 0.37f0, 0.011f0) isa Float32
  for f in (taylor_length, reynolds_taylor), arguments in ((-k, ε, ν), (k, 0, ν), (k, ε, -ν), (NaN, ε, ν))
    @test_throws ArgumentError f(arguments...)
  end
  for arguments in ((ℓ, -ε, ν), (0, ε, ν), (ℓ, ε, 0), (ℓ, Inf, ν))
    @test_throws ArgumentError reynolds_box(arguments...)
  end
end

# The energy and the dissipation in scales below a box side l, two ways: the spectral sums
# ½Σ(1 − W²)|û|² and νΣ|κ|²(1 − W²)|û|² as a plain loop, W the box average's transfer function; and the
# definition itself, cutting boxes, removing each one's mean and averaging over their positions, on a
# grid eight times finer.
function below_scale_by_loop(û, n, ν)
  c = field_data(û)                                # (n/2 + 1, n, n, 3), the halved axis first
  wave(j) = j - 1 <= n ÷ 2 ? j - 1 : j - 1 - n
  sinc(y) = iszero(y) ? one(y) : sin(y) / y
  k, ε = zeros(n), zeros(n)
  for m in 1:n, iz in 1:n, iy in 1:n, ix in 1:(n ÷ 2 + 1)
    l = m * L / n
    κx, κy, κz = ix - 1, wave(iy), wave(iz)        # L = 2π
    W = sinc(κx * l / 2) * sinc(κy * l / 2) * sinc(κz * l / 2)
    power = sum(abs2, @view c[ix, iy, iz, :]) * (ix == 1 || ix == n ÷ 2 + 1 ? 1 : 2) / n^6
    k[m] += (1 - W^2) * power / 2
    ε[m] += ν * (κx^2 + κy^2 + κz^2) * (1 - W^2) * power
  end
  return k, ε
end
function periodic_box_mean(a, q, dim)
  n = size(a, dim)
  c = cumsum(cat(a, selectdim(a, dim, 1:q); dims = dim); dims = dim)
  lead = selectdim(c, dim, q:(q + n - 1))
  lag = cat(zero(selectdim(a, dim, 1:1)), selectdim(c, dim, 1:(n - 1)); dims = dim)
  return (lead .- lag) ./ q
end
function below_scale_by_definition(û, n; refine = 8)
  fine = domain_for(TwoThirds(); n = refine * n)
  û_fine = new_vector_field_spectral(fine)
  embed_modes!(û_fine, û)
  a = field_data(to_physical!(new_vector_field_physical(fine), û_fine, fine.transform_plans))
  mean_square(x) = sum(abs2, x) / (refine * n)^3 / 2
  return [mean_square(a) - mean_square(foldl((x, dim) -> periodic_box_mean(x, m * refine, dim), 1:3; init = a)) for m in 1:n]
end

@testset "the energy and dissipation below a scale" begin
  n, ν = 12, 0.02
  d = domain_for(TwoThirds(); n)
  û = new_vector_field_spectral(d)
  random_solenoidal_velocity_spectral!(û, d, 1.5; peak_shell = 3.0, rng = Xoshiro(n))
  r = kinetic_energy_and_dissipation_below_scale(û, d, ν)
  @test r.scales ≈ [m * L / n for m in 1:n]
  k, ε = below_scale_by_loop(û, n, ν)
  @test r.kinetic_energy ≈ k rtol = 1e-12
  @test r.dissipation ≈ ε rtol = 1e-12
  # A box of q fine points biases the removed share by about 1/q² of it, so each side has its own bound.
  definition = below_scale_by_definition(û, n)
  @test all(abs.(r.kinetic_energy .- definition) ./ definition .< 2 ./ (8 .* (1:n)) .^ 2)
end

end # module TestObservablesAnalytic
