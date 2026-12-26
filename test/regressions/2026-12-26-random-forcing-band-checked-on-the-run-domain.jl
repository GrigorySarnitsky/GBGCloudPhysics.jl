# Witness: a `StochasticOU` whose band passes the dealiasing cutoff of the run's own domain is refused,
# wherever the forcing was built.
#
# Found by following GBGHomogeneousTurbulence 0.4.0 (HT `1813c6bd`, 2026-12-25): the band was checked
# only on the domain given to the forcing's constructor, so a forcing built on a finer domain was
# accepted by a run on a coarser one and filled modes the dealiasing holds empty. The oracle is the
# documented contract, worked by hand: at N = 16 the 2/3 rule keeps shells to 16/3; the band 1–6
# reaches 6.5, the band 1–2 reaches 2.5.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-26-random-forcing-band-checked-on-the-run-domain.jl")'`.
module Regression_2026_12_26_RandomForcingBandCheckedOnTheRunDomain

using GBGCloudPhysics
using GBGCloudPhysics.Forcing: initial_forcing_state, prepare_forcing!
using GBGPeriodicFields: field_data
using Random, Test

const conditions = Conditions(; p_0 = 800e2, T_0 = 263.15, s_w_0 = 0.0)
make_domain(N) = FixedDomain(; grid_points_per_axis = N, side_length = 0.02, dealiasing = TwoThirds(),
                             element_type = Float64, array_family = Array)
const fine, coarse = make_domain(48), make_domain(16)

forcing(domain, highest_shell) =
  StochasticOU(domain; forcing_variance = 1e-4, correlation_time = 0.5, highest_shell, seed = 1)
make_run(velocity_forcing) =
  Simulation(DNS(coarse; velocity_forcing, k = 1e-4, supersaturation_forcing = NoForcing()); conditions, rng = Xoshiro(1))

refusal(f) = try f(); nothing catch e; e end
names_the_cutoff(e) = e isa ArgumentError && occursin("past the dealias cutoff", e.msg)

@testset "a band past the run's cutoff is refused" begin
  too_high = forcing(fine, 6)
  @test names_the_cutoff(refusal(() -> make_run(too_high)))
  # A run assembled by hand may carry a state started on another domain, and reaches the step with it.
  velocity = make_run(forcing(coarse, 2)).state.velocity_spectral
  started = initial_forcing_state(too_high, velocity, fine)
  @test names_the_cutoff(refusal(() -> prepare_forcing!(too_high, started, velocity, coarse, 0.01)))
end

@testset "a band the run retains is taken as one built on its domain" begin
  elsewhere, here = make_run(forcing(fine, 2)), make_run(forcing(coarse, 2))
  for _ in 1:5
    advance!(elsewhere; dt = 0.01)
    advance!(here; dt = 0.01)
  end
  @test field_data(elsewhere.state.velocity_spectral) == field_data(here.state.velocity_spectral)
end

end
