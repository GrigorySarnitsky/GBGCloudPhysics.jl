# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-17-composed-law-keeps-the-element-type.jl")'`.
module Regression20261217ComposedLawKeepsTheElementType

# A composed growth law returned `Float64` at `Float32` arguments: `KöhlerKelvin` and
# `AccommodationCorrection` hold their parameters as given, `Float64` from a literal, and the
# arithmetic promoted. A Float32 nonstationary Langevin run with either correction then threw under
# both closures (the conditional-rate estimate typed by the run's element type met rates in
# `Float64`), and the Float32 parcel and stationary runs evaluated the law in `Float64`, rounding
# afterwards. Fixed by taking the parameters in the radius's type where the law is evaluated.

using GBGCloudPhysics
using Random
using Test

const kohler = KöhlerKelvin(0.6, 1e-7, 1.2e-9)
const accommodation = AccommodationCorrection(2e-6)

@testset "a composed law keeps the element type" begin
  for law in (DiffusionalGrowth(kohler, nothing), DiffusionalGrowth(nothing, accommodation), DiffusionalGrowth(kohler, accommodation))
    @test growth_rate(law, 1f-10, 0.01f0, 5f-6) isa Float32
    @test growth_rate(law, 1e-10, 0.01, 5e-6) isa Float64
  end
  @test equilibrium_supersaturation(kohler, 5f-6) isa Float32
  @test accommodation_factor(accommodation, 5f-6) isa Float32

  conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0, droplet_growth = DiffusionalGrowth(kohler, accommodation))
  for closure in (ConditionalRatesKDE(; bins = 64, query_points = 16), ConditionalRatesLinear())
    model = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 300.0, closure, dt = 0.05, element_type = Float32)
    sim = Simulation(model; conditions, air = GasPhase(; s_w = -0.05, var_s_w = 0.02^2, number_of_tracers = 200),
                     droplets = CondensedPhase(; n = 50e6, r = 5e-6, number_of_particles = 300), rng = Xoshiro(3))
    run!(s -> current_step(s) < 5, sim)
    @test current_step(sim) == 5 && eltype(sim.state.droplets.r) === Float32 && all(isfinite, sim.state.droplets.r)
  end
end

end # module
