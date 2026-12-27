# Witness: a direct numerical simulation refuses a step far shorter than the last, whole.
#
# Reported by GBGHomogeneousTurbulence (its decision 136, 2026-12-27) and reproduced here. `AB(k)` from
# k = 2 on divides differences of the sampled velocity by the time between the samples, so after a tiny
# step the next one magnified their roundoff: in Float32 a step of 1e-8 of the last left the particles
# anywhere in the box, and nothing said so. The invariants:
#
#     a step below √ϵ of the last is an `ArgumentError`, and the run stands as it stood and goes on;
#     after a step just above √ϵ of the last the particles keep to the run without it;
#     a scheme that forms no difference, and a run without particles, take any step.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-27-dns-refuses-a-step-far-shorter-than-the-last.jl")'`.
module Regression_2026_12_27_DNSRefusesAStepFarShorterThanTheLast

using GBGCloudPhysics
using GBGPeriodicFields: field_data, point_positions
using Random, Test

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const side, dt = 0.02, 5e-3

function started(element_type, scheme; particles = true)
  domain = FixedDomain(; grid_points_per_axis = 16, side_length = side, dealiasing = TwoThirds(), element_type, array_family = Array)
  model = DNS(domain; velocity_forcing = VarianceController(), k = 4e-3, supersaturation_forcing = VarianceController(),
              var_s_w = 0.02^2, particle_integration_scheme = scheme, shortened_first_steps = false)
  cloud = particles ? (; droplets = CondensedPhase(; n = 20e6, r = 5e-6), ice = CondensedPhase(; n = 1e6, r = 1e-6),
                         tracers = Tracers(; number_of_particles = 50)) : (;)
  sim = Simulation(model; conditions, air = GasPhase(; s_w = 0.0, u_vert = 0.5), cloud..., rng = Xoshiro(1))
  for _ in 1:5
    advance!(sim; dt)
  end
  return sim
end

positions(sim, set) = copy(point_positions(getfield(sim.state, set).positions))
snapshot(sim) = (current_time(sim), current_step(sim), sim.state.mean_s_w, sim.state.h, copy(sim.state.droplets.r),
                 positions(sim, :droplets), positions(sim, :ice), positions(sim, :tracers),
                 copy(field_data(sim.state.velocity_spectral)), copy(field_data(sim.state.fluct_s_w_spectral)))

@testset "a step far shorter than the last: $element_type" for element_type in (Float32, Float64)
  limit = sqrt(Float64(eps(element_type))) * dt

  @testset "refused whole under $scheme" for scheme in (AB(2), AB(3))
    sim = started(element_type, scheme)
    before = snapshot(sim)
    @test_throws ArgumentError advance!(sim; dt = limit / 2)
    @test snapshot(sim) == before
    advance!(sim; dt)
    @test current_step(sim) == 6
  end

  @testset "just above the limit the particles keep to the run without it" begin
    plain, stepped = started(element_type, AB(3)), started(element_type, AB(3))
    advance!(stepped; dt = 2limit)
    advance!(plain; dt)
    advance!(stepped; dt)
    # The uneven samples change the scheme's own error, about 1e-3 of the box side at this step;
    # magnified roundoff displaced particles by half of the side.
    for set in (:droplets, :ice, :tracers)
      shift = positions(stepped, set) .- positions(plain, set)
      @test maximum(abs, shift .- side .* round.(shift ./ side)) < 5e-3 * side
    end
  end

  @testset "taken where no difference is formed" begin
    for sim in (started(element_type, AB(1)), started(element_type, AB(3); particles = false))
      advance!(sim; dt = limit / 2)
      @test current_step(sim) == 6
    end
  end
end

end
