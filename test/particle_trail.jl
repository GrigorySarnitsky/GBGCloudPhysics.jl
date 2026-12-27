# The trail of samples at the particles and its derivative in time, against closed forms: a
# polynomial's derivatives are exact at every sample, a sine's converge at the stated order.
#
# Standalone: `julia --project=. -e 'include("test/particle_trail.jl")'`.
module TestParticleTrail

using GBGCloudPhysics
using GBGPeriodicFields: point_values
using Random
using Test

const DOMAIN = FixedDomain(; grid_points_per_axis = 8, side_length = 0.02, dealiasing = TwoThirds(),
                           element_type = Float64, array_family = Array)
const PARTICLES = PhaseParticles(DOMAIN, Tracers(; number_of_particles = 5); rng = Xoshiro(1))

fill_with(x) = value -> fill!(point_values(value), x)
# A trail of the given quantity's values, uniform over the particles, at the given times.
function trail_of(f, times; allocator = new_scalar_point_values, capacity = length(times))
  trail = ParticleTrail(allocator, PARTICLES, capacity)
  for t in times
    push!(fill_with(f(t)), trail, t)
  end
  return trail
end

@testset "the trail keeps the newest samples, read by their offset" begin
  trail = trail_of(identity, (0.5, 1.0, 2.0, 3.0); capacity = 3)
  @test length(trail) == 3 && !isempty(trail)
  # By offset (`getindex`) and in order (`iterate`).
  @test (firstindex(trail), lastindex(trail)) == (-2, 0) && collect(keys(trail)) == -2:0
  @test [sample.time for sample in trail] == [1.0, 2.0, 3.0]          # the oldest dropped
  @test all(sample -> all(==(sample.time), point_values(sample.value)), trail)
  @test trail[0].time == 3.0 && trail[-2].time == 1.0
  @test eltype(trail) === typeof(trail[0])
  @test_throws ArgumentError trail[1]
  @test_throws ArgumentError trail[-3]
  @test isempty(ParticleTrail(new_scalar_point_values, PARTICLES, 2))
end

@testset "the middle sample follows the number present" begin
  trail = ParticleTrail(new_scalar_point_values, PARTICLES, 5)
  for (n, middle) in ((1, 1.0), (2, 2.0), (3, 2.0), (4, 3.0), (5, 3.0), (6, 4.0))   # the sixth drops the first
    push!(fill_with(Float64(n)), trail, Float64(n))
    @test trail[:middle].time == middle
    @test all(==(middle), point_values(trail[:middle].value))
    @test time_derivative(trail; order = 0, at = :middle).time == middle
  end
  @test trail[:middle].value === trail[-2].value                      # the trail's own storage, no copy
  @test_throws ArgumentError trail[:newest]
  @test_throws ArgumentError ParticleTrail(new_scalar_point_values, PARTICLES, 3)[:middle]
end

@testset "the time derivative is exact on a polynomial, at every sample and uneven times" begin
  # f(t) = t³ + 2t at five times: the polynomial through them is f itself.
  derivatives(t) = (t^3 + 2t, 3t^2 + 2, 6t, 6.0, 0.0)
  trail = trail_of(t -> derivatives(t)[1], (0.1, 0.25, 0.3, 0.52, 0.6))
  out = new_scalar_point_values(PARTICLES)
  for (at, t) in ((0, 0.6), (-1, 0.52), (-2, 0.3), (-3, 0.25), (-4, 0.1), (:middle, 0.3)), order in 0:4
    derivative = time_derivative!(out, trail; order, at)
    @test derivative.time == t && derivative.value === out
    @test all(isapprox(derivatives(t)[order + 1]; atol = 1e-9), point_values(out))
    fresh = time_derivative(trail; order, at)
    @test fresh.time == t && point_values(fresh.value) == point_values(out) && fresh.value !== out
  end
  @test time_derivative(trail).time == 0.6                            # the newest by default
  @test point_values(time_derivative(trail; order = 0, at = -3).value) == point_values(trail[-3].value)
  # A vector quantity on a trail longer than one pass combines: sin t at eleven samples.
  long = trail_of(sin, 0.05 .* (0:10); allocator = new_vector_point_values)
  @test all(isapprox(cos(0.5); atol = 1e-9), point_values(time_derivative(long).value))
  @test all(isapprox(cos(0.25); atol = 1e-9), point_values(time_derivative(long; at = :middle).value))
end

@testset "the derivative's order in the spacing is the number of samples less its own" begin
  # sin t at d evenly spaced samples; at the middle of an odd d an even derivative gains one order.
  function error_at(d, h; order = 1, at = 0)
    (time, value) = time_derivative(trail_of(sin, 1 .+ h .* (0:d-1)); order, at)
    return abs(point_values(value)[1] - (order == 1 ? cos(time) : -sin(time)))
  end
  rate(d; settings...) = log2(error_at(d, 0.02; settings...) / error_at(d, 0.01; settings...))
  for d in (2, 3, 4)
    @test d - 1.3 < rate(d) < d - 0.7
  end
  @test 0.7 < rate(3; order = 2) < 1.3
  @test 1.7 < rate(3; order = 2, at = :middle) < 2.3
  @test 3.7 < rate(5; order = 2, at = :middle) < 4.3
end

@testset "what the derivative refuses" begin
  trail = ParticleTrail(new_scalar_point_values, PARTICLES, 3)
  out = new_scalar_point_values(PARTICLES)
  @test_throws ArgumentError time_derivative!(out, trail; order = 0)            # no sample at all
  @test_throws ArgumentError time_derivative(trail)
  push!(fill_with(1.0), trail, 1.0)
  @test_throws ArgumentError time_derivative!(out, trail; order = 0, at = -1)   # not present yet
  @test_throws ArgumentError time_derivative!(out, trail)                       # one sample, order 1
  push!(fill_with(2.0), trail, 2.0)
  @test all(≈(1.0), point_values(time_derivative!(out, trail).value))
  for settings in ((; at = 1), (; at = -2), (; at = :best), (; order = 2), (; order = -1))
    @test_throws ArgumentError time_derivative!(out, trail; settings...)
  end
  @test_throws ArgumentError time_derivative!(trail[0].value, trail)            # the trail's own storage
  # A scalar per particle would otherwise broadcast over a vector's components.
  @test_throws ArgumentError time_derivative!(new_vector_point_values(PARTICLES), trail; order = 0)
end

end # module TestParticleTrail
