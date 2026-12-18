# Witness: a supersaturation profile given to the DNS is truncated to the retained band.
#
# Found by the sweep of the target against the code (2026-12-18): the air's `fluct_s_w`, a
# `ScalarFieldPhysical` on the model's grid, was transformed and its mean dropped, but not truncated,
# so its modes beyond the dealiasing band entered the run (on 8³ points, modes at shells 3 and 4
# survived whole), though the specification says the run truncates it, as every field the run seeds
# and every step's right-hand side is. The invariant:
#
#     the run's supersaturation fluctuation, from a given profile, is unchanged by `truncate_to_band!`.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-18-dns-given-profile-truncated-to-the-band.jl")'`.
module Regression_2026_12_18_DNSGivenProfileTruncated

using GBGCloudPhysics
using GBGPeriodicFields: ScalarFieldPhysical, field_data
using Random: Xoshiro
using Test

@testset "a given supersaturation profile is truncated to the retained band" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  dns = DNS(; grid_points_per_axis = 8, side_length = 0.02, dealiasing = TwoThirds(), velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
  domain = dns.domain
  L = 0.02
  # Shell 1 is kept by the two-thirds rule on 8³ points; shells 3 and 4 are not.
  profile = ScalarFieldPhysical(Array, (x_1, x_2, x_3) -> 1e-3 * (sin(2π * x_1 / L) + sin(2π * 3 * x_1 / L) + sin(2π * 4 * x_2 / L) * sin(2π * 4 * x_3 / L)),
                                domain.grid; layout = domain.layout)
  sim = Simulation(dns; conditions, air = GasPhase(; s_w = 0.0, fluct_s_w = profile), rng = Xoshiro(1))
  given = copy(field_data(sim.state.fluct_s_w_spectral))
  @test maximum(abs, given) > 0                                   # the retained mode survives
  truncate_to_band!(sim.state.fluct_s_w_spectral, domain)
  @test field_data(sim.state.fluct_s_w_spectral) == given
end

end # module
