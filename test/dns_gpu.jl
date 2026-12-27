# The cloud's direct numerical simulation on a GPU: the same run as on the CPU, to roundoff.
#
# The oracle is the CPU run, which `dns.jl` and `dns_fields.jl` check against closed forms and orders of
# convergence. Both runs start from the same draws, which are made on the host, and take the same
# steps; they differ in the order of the sums, so they agree to a tolerance, not to the bit. The
# flow is chaotic, so the runs are short: roundoff has no time to grow. In still air the fluctuation is
# made by the small change of the radii between stages, which magnifies roundoff: on the CPU alone,
# starting radii one unit in the last place apart move it by 1e-4 of itself in Float32 and 1e-13 in
# Float64 after these 20 steps. The tolerances stand ten times above that.
#
# A GPU is hardware: without a working one the test is recorded as a skip, never as a pass. The
# suite's own environment holds no GPU package, so there it is always skipped; run it with
#
#     julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'      # once
#     julia --project=test/gpu -e 'include("test/dns_gpu.jl")'
module TestDNSGPU

using GBGCloudPhysics
using GBGPeriodicFields: field_data, point_positions
using Random
using Test

include("device_array.jl")

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# A box of 2 cm with 160 droplets, 8 ice particles and 50 tracers, in still air or forced.
function start(array_family, element_type, dealiasing, field_integration_scheme, forced)
  domain = FixedDomain(; grid_points_per_axis = 16, side_length = 0.02, dealiasing, element_type, array_family)
  forcing = forced ? (; velocity_forcing = VarianceController(), k = 4e-3, supersaturation_forcing = VarianceController(), var_s_w = 0.02^2) :
                     (; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), max_dt = 0.01)
  model = DNS(domain; field_integration_scheme, forcing...)
  return Simulation(model; conditions, air = GasPhase(; s_w = 0.0, u_vert = 0.5), droplets = CondensedPhase(; n = 20e6, r = 5e-6),
                    ice = CondensedPhase(; n = 1e6, r = 1e-6), tracers = Tracers(; number_of_particles = 50), rng = Xoshiro(1))
end

# The largest difference of two arrays over the largest value of the second; a field at rest is zero on both.
function difference(a, b)
  a, b = Array(a), Array(b)
  scale = maximum(abs, b)
  return iszero(scale) ? Float64(maximum(abs, a)) : Float64(maximum(abs, a .- b) / scale)
end

@testset "the cloud DNS on a GPU follows the CPU" begin
  if device_array === nothing
    @test_skip "no working GPU"
  else
    @testset "$T, $(nameof(typeof(dealiasing))), $(nameof(typeof(scheme))), $(forced ? "forced" : "still air")" for
        (T, tolerance) in ((Float64, 1e-12), (Float32, 1e-3)),
        (dealiasing, scheme) in ((TwoThirds(), IFLowStorageRK3()), (HouLi(), IFLowStorageRK3()), (PhaseShift(), IFLowStorageRK3()),
                                 (TwoThirds(), IFLowStorageRK4())),
        forced in (false, true)
      cpu, gpu = start(Array, T, dealiasing, scheme, forced), start(device_array, T, dealiasing, scheme, forced)
      @test field_data(gpu.state.velocity_spectral) isa device_array && gpu.state.droplets.r isa device_array
      for _ in 1:20
        advance!(cpu); advance!(gpu)
      end
      a, b = gpu.state, cpu.state
      @test eltype(a.droplets.r) === T
      @test current_time(gpu) ≈ current_time(cpu) rtol = tolerance
      @test difference(field_data(a.velocity_spectral), field_data(b.velocity_spectral)) < tolerance
      @test difference(field_data(a.fluct_s_w_spectral), field_data(b.fluct_s_w_spectral)) < tolerance
      for set in (:droplets, :ice)
        @test difference(getfield(a, set).r, getfield(b, set).r) < tolerance
      end
      # Wrapped positions: a particle at the box's edge may stand on either side of it.
      for set in (:droplets, :ice, :tracers)
        Δ = Array(point_positions(getfield(a, set).positions)) .- Array(point_positions(getfield(b, set).positions))
        @test maximum(d -> abs(d - 0.02 * round(d / 0.02)), Δ) < 0.02 * tolerance
      end
      @test abs(a.mean_s_w - b.mean_s_w) < 0.02 * tolerance      # against the fluctuations' standard deviation
    end
  end
end

end # module TestDNSGPU
