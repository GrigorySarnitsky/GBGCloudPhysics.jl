# Witness: a sharp dealiasing mask keeps the closed ball, the modes on its surface included, in
# `Float32` as in `Float64`.
#
# Found by following GBGHomogeneousTurbulence 0.4.0 (HT `2a033ca4`, 2026-12-25): |κ|² was compared with
# the squared cutoff, each rounded on its own, and in `Float32` the modes lying exactly on the cutoff
# were dropped for some sides of the box, with `TwoThirds` and `PhaseShift` both. The invariant, in
# integers: a mode is (2π/L) n with n an integer vector, and the mask keeps it exactly when
#
#     9 |n|² ≤ N²   (`TwoThirds`),      9 |n|² ≤ 2 N²   (`PhaseShift`).
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-26-sharp-mask-keeps-the-cutoff-shell.jl")'`.
module Regression_2026_12_26_SharpMaskKeepsTheCutoffShell

using GBGCloudPhysics
using GBGCloudPhysics.SimulationDomain: new_scalar_field_spectral
using GBGPeriodicFields: convolve!, field_data
using Test

in_ball(::TwoThirds, n², N) = 9n² <= N^2
in_ball(::PhaseShift, n², N) = 9n² <= 2N^2
signed(i, N) = i - 1 <= N ÷ 2 ? i - 1 : i - 1 - N

function misjudged_modes(dealiasing, N, side_length, element_type)
  domain = FixedDomain(; grid_points_per_axis = N, side_length, dealiasing, element_type, array_family = Array)
  f̂ = new_scalar_field_spectral(domain)
  field_data(f̂) .= 1
  convolve!(f̂, f̂, domain.dealias)
  return count(CartesianIndices(field_data(f̂))) do mode
    n² = (mode[1] - 1)^2 + signed(mode[2], N)^2 + signed(mode[3], N)^2
    !iszero(field_data(f̂)[mode]) != in_ball(dealiasing, n², N)
  end
end

@testset "the closed ball is kept: $(nameof(typeof(dealiasing))), $element_type" for
    dealiasing in (TwoThirds(), PhaseShift()), element_type in (Float32, Float64)
  for N in (12, 16, 24, 32, 48), side_length in (2π, 1.0, 0.7, 0.2, 0.1, 0.02)
    @test misjudged_modes(dealiasing, N, side_length, element_type) == 0
  end
end

end
