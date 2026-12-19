# Witness: the DNS refuses the field library's spectral interpolation schemes with a clear message.
#
# Found by following GBGHomogeneousTurbulence's changes since the lift (HT `08bc4268`, 2026-12-17):
# the particles are gathered and scattered with a spline scheme, but `DNS` accepted `DirectDFT` and
# `NUFFT` silently, and the run failed at its first gather, in `Simulation`, with a bare
# `MethodError` from `interpolate!`. The invariant:
#
#     `DNS(…; interpolation_scheme)` with `DirectDFT` or `NUFFT` is an `ArgumentError` naming the
#     spline schemes, and the spline schemes are taken.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-19-dns-refuses-spectral-interpolation.jl")'`.
module Regression_2026_12_19_DNSRefusesSpectralInterpolation

using GBGCloudPhysics
using GBGPeriodicFields: DirectDFT, NUFFT, CatmullRom, LalescuSpline, LagrangeSpline
using Test

@testset "the DNS refuses a spectral interpolation scheme" begin
  domain = FixedDomain(; grid_points_per_axis = 8, side_length = 0.02, dealiasing = TwoThirds(),
                       element_type = Float64, array_family = Array)
  unforced = (; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
  for scheme in (DirectDFT(), NUFFT(Array, domain.grid, Val(1)))
    error = try DNS(domain; unforced..., interpolation_scheme = scheme); nothing catch e; e end
    @test error isa ArgumentError
    @test occursin("spline interpolation scheme", error.msg)
    @test occursin(string(nameof(typeof(scheme))), error.msg)
  end
  for scheme in (CatmullRom, LalescuSpline(6), LagrangeSpline(4))
    @test DNS(domain; unforced..., interpolation_scheme = scheme).interpolation_scheme === scheme
  end
end

end
