# Witness: the parcel shortens a step that gives NaN, and the errors of NaN name it.
#
# Found while reading what the errors of decision 91 tell a user (2026-12-28). A trial step
# whose error estimate was NaN made the next step length NaN too, so the step control never tried a
# shorter one, failed after 10⁴ attempts and blamed the tolerances; the estimate of the first step became
# NaN in the same way. The kernel closure met NaN with a histogram's complaint about its range. Fixed in
# decision 92. The invariant:
#
#     where a shorter step has a value the parcel takes it;
#     where none has, and where the kernel closure meets NaN, the error says so.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-28-parcel-shortens-a-step-that-gives-not-a-number.jl")'`.
module Regression_2026_12_28_ParcelShortensOnNaN

using GBGCloudPhysics
using Random
using Test

# A growth law without a value below a radius [m].
struct UndefinedBelow
  radius :: Float64
end
GBGCloudPhysics.Processes.equilibrium_supersaturation(e::UndefinedBelow, r) = r < e.radius ? oftype(r, NaN) : zero(r)
law(radius) = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0,
                         droplet_growth = DiffusionalGrowth(; equilibrium_supersaturation = UndefinedBelow(radius)))
parcel(radius, T) = Simulation(ParcelModel(; element_type = T); conditions = law(radius), air = GasPhase(; s_w = -0.3),
                               droplets = CondensedPhase(; n = 20e6, r = 5e-6))
message(f) = try f(); "no error" catch e; sprint(showerror, e) end

@testset "the parcel shortens a step that gives NaN: $T" for T in (Float64, Float32)
  sim = parcel(4.99e-6, T)                                       # was: "the timestep must be positive, got NaN"
  advance!(sim)
  @test 4.99e-6 < sim.state.r_w < 5e-6
  sim = parcel(4.99e-6, T)
  sim.step_policy.dt = 0.1                                       # carries the droplets below the radius
  advance!(sim)                                                  # was: 10⁴ attempts, "the tolerances are unreasonable"
  @test 4.99e-6 < sim.state.r_w < 5e-6 && 0 < current_time(sim) < 0.1
  @test occursin("not a number at every step", message(() -> for _ in 1:10^4 advance!(sim) end))
  @test sim.state.r_w > 4.99e-6                                  # left at the last state with a value
  @test occursin("growth rates there are not finite", message(() -> advance!(parcel(6e-6, T))))
end

@testset "the kernel closure names what is not a number" begin
  model = NonstationaryLangevin(; τ_s_w = 1.0, τ_ε_s_w = 1.0, dt = 0.01, closure = ConditionalRatesKDE())
  ensemble() = Simulation(model; conditions = law(0.0), air = GasPhase(; s_w = 0.0, var_s_w = 1e-6, number_of_tracers = 200),
                          droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = 20), rng = Xoshiro(1))
  sim = ensemble()
  growth_rates(sim.cache).droplets[3] = NaN
  @test occursin("rate is not finite", message(() -> advance!(sim)))
  sim = ensemble()
  sim.state.tracers.fluct_s_w[3] = NaN
  @test occursin("fluctuation is not finite", message(() -> deposit!(sim.cache, sim.state, sim.generator)))
end

end # module
