# Witness: a Langevin model and the parcel stop when a particle's radius is not a number.
#
# Found beside the same defect of the DNS (2026-12-28): a step kept a squared radius only where it was
# greater than zero, which NaN is not, so a particle whose growth rate was NaN was recorded as
# completely evaporated and the run went on; the parcel did so where its step was given by hand.
# Fixed in decision 91. The invariant:
#
#     a growth rate that is not a number, at the start of a step or at a later stage of it, stops the
#     run with an error;
#     a particle that evaporates completely still ends the step at a radius of exactly zero.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-28-langevin-and-parcel-stop-on-a-radius-that-is-not-a-number.jl")'`.
module Regression_2026_12_28_LangevinAndParcelStopOnNaN

using GBGCloudPhysics
using Random
using Test

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# The check after the step, or the kernel closure refusing a histogram over a range that is not a number.
const Stopped = Union{ErrorException, ArgumentError}

langevin_models(scheme) = (StationaryLangevin(; var_s_w = 1e-6, τ_s_w = 1.0, dt = 0.01, integration_scheme = scheme),
                           (NonstationaryLangevin(; τ_s_w = 1.0, τ_ε_s_w = 1.0, dt = 0.01, integration_scheme = scheme, closure)
                            for closure in (ConditionalRatesLinear(), ConditionalRatesKDE()))...)
run_at(model, s_w; r = 5e-6, conditions = conditions) =
  Simulation(model; conditions,
             air = model isa StationaryLangevin ? GasPhase(; s_w) : GasPhase(; s_w, var_s_w = 1e-6, number_of_tracers = 200),
             droplets = CondensedPhase(; n = 20e6, r, number_of_particles = 20),
             ice = CondensedPhase(; n = 0.1e6, r = 5e-6, number_of_particles = 20), rng = Xoshiro(1))
parcel_at(s_w; r = 5e-6, conditions = conditions) =
  Simulation(ParcelModel(); conditions, air = GasPhase(; s_w), droplets = CondensedPhase(; n = 20e6, r), ice = CondensedPhase(; n = 0.1e6, r = 5e-6))

# A growth law whose rate is NaN below a radius [m]: finite at the start, NaN at the stage that gets there.
struct UndefinedBelow
  radius :: Float64
end
GBGCloudPhysics.Processes.equilibrium_supersaturation(e::UndefinedBelow, r) = r < e.radius ? oftype(r, NaN) : zero(r)
const partial_law = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0,
                               droplet_growth = DiffusionalGrowth(; equilibrium_supersaturation = UndefinedBelow(4.9999e-6)))

@testset "a radius that is not a number stops a Langevin model and the parcel" begin
  @testset "Langevin: a growth rate that is not a number stops the run, a complete evaporation does not" begin
    for scheme in (IFHeun(), IFEuler()), model in langevin_models(scheme)
      for phase in (:droplets, :ice)
        sim = run_at(model, 0.0)
        growth_rates(sim.cache)[phase][3] = NaN
        @test_throws Stopped advance!(sim)                      # was: the particle at radius zero, no error
      end
      sim = run_at(model, -0.3; conditions = partial_law)
      @test_throws Stopped for _ in 1:20 advance!(sim) end
      sim = run_at(model, -0.3; r = [1e-8; fill(5e-6, 19)])
      advance!(sim)
      @test sim.state.droplets.r[1] === 0.0 && all(>(0), sim.state.droplets.r[2:end])
    end
  end

  @testset "the parcel, its step given by hand" begin
    sim = parcel_at(0.0)
    sim.state.s_w = NaN
    deposit!(sim.cache, sim.state, sim.generator)
    @test_throws ErrorException advance!(sim; dt = 0.1)           # was: both radii zero, no error
    @test_throws ErrorException advance!(parcel_at(-0.3; conditions = partial_law); dt = 0.1)
    sim = parcel_at(-0.3; r = 1e-7)
    advance!(sim; dt = 0.1)
    @test sim.state.r_w === 0.0 && sim.state.r_i > 0
  end
end

end # module
