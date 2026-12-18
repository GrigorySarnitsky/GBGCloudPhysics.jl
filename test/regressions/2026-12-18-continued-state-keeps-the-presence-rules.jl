# Witness: a state given to continue a run is checked against the rules of an absent phase.
#
# Found by the sweep of the target against the code (2026-12-18): the parcel's continued state was
# checked, but on the Langevin models and the DNS only the state's type, the tracers against the
# model and the grid were. A phase present with no concentration or no particle, a set of radii in
# the tracers' place, and a DNS state holding a mean supersaturation without its field were taken
# as they were (an empty sample failed later on an unrelated error), though the specification says a
# run refuses a state that breaks the rules. The invariant:
#
#     a continued state whose present phase has n ≤ 0 or no particle, whose tracers carry radii or a
#     concentration, or (DNS) whose mean and fluctuation of the supersaturation are not present
#     together, is refused with an `ArgumentError`; a state that keeps the rules is taken.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-18-continued-state-keeps-the-presence-rules.jl")'`.
module Regression_2026_12_18_ContinuedStatePresenceRules

using GBGCloudPhysics
using GBGCloudPhysics: PhaseSample, LangevinState, PhaseParticles, DNSState
using Random: Xoshiro
using Test

@testset "a continued state keeps the rules of an absent phase" begin
  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
  continued(model, state) = Simulation(model; conditions, state)

  slm = StationaryLangevin(; var_s_w = 1e-4, τ_s_w = 1.0, dt = 0.1)
  sample(n; N = 4) = PhaseSample(fill(5e-6, N), zeros(N), n)
  langevin(w; i = nothing, tracers = nothing) = LangevinState(w, i, tracers, 0.0, 0.0, 0.0)
  @test continued(slm, langevin(sample(20e6))) isa Simulation              # the rules kept
  @test_throws ArgumentError continued(slm, langevin(sample(0.0)))         # present with no concentration
  @test_throws ArgumentError continued(slm, langevin(sample(20e6; N = 0))) # present with no particle
  @test_throws ArgumentError continued(slm, langevin(PhaseSample(nothing, zeros(4), nothing)))   # no radii
  @test_throws ArgumentError continued(slm, langevin(sample(20e6); i = sample(-1.0)))

  nslm = NonstationaryLangevin(; τ_s_w = 1.0, τ_ε_s_w = 10.0, closure = ConditionalRatesLinear(), dt = 0.1)
  air_sample = PhaseSample(nothing, [-0.01, 0.01, -0.01, 0.01], nothing)
  @test continued(nslm, langevin(sample(20e6); tracers = air_sample)) isa Simulation
  @test_throws ArgumentError continued(nslm, langevin(sample(20e6); tracers = sample(1.0)))      # tracers with radii

  dns = DNS(; grid_points_per_axis = 8, side_length = 0.02, velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing())
  x = Simulation(dns; conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 4),
                 rng = Xoshiro(1)).state
  dns_state(w, i, tr; field = x.fluct_s_w_spectral, mean = x.mean_s_w) =
    DNSState(x.velocity_spectral, field, x.velocity_forcing_state, x.supersaturation_forcing_state, w, i, tr, mean, x.h, x.u_vert)
  @test continued(dns, dns_state(x.droplets, nothing, nothing)) isa Simulation
  @test_throws ArgumentError continued(dns, dns_state(PhaseParticles(x.droplets.positions, x.droplets.r, 0.0), nothing, nothing))
  @test_throws ArgumentError continued(dns, dns_state(nothing, nothing, x.droplets))              # tracers with radii
  @test_throws ArgumentError continued(dns, DNSState(x.velocity_spectral, nothing, x.velocity_forcing_state, nothing,
                                                     nothing, nothing, nothing, x.mean_s_w, x.h, x.u_vert))   # a mean without its field
end

end # module
