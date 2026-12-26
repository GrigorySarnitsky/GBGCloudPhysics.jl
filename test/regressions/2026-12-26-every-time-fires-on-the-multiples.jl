# Witness: a cadence in time fires on the steps that stand on its multiples, and the clock reads the
# sum of the steps taken.
#
# Found by following GBGHomogeneousTurbulence 0.4.0 (HT `e4057425`, 2026-12-25). `every_time` compared
# the clock exactly with a rounded multiple of the period, and on the DNS and the parcel the clock was a
# plain sum of steps, whose rounding error grows: with a fixed step dividing the period the test fired
# twice for one multiple, a step late, or not at all. On the Langevin models the clock was the step count times the
# model's `dt`, which forgot every step of another size given by hand. The invariants:
#
#     with m steps to a period, `every_time` fires at the steps 0, m, 2m, …;
#     the clock reads the sum of the steps taken, to its last digits, whatever their sizes;
#     a step of T − t given by hand still lands on T exactly;
#     a restored run's clock continues to the last bit.
#
# The oracles are the step count, exact in integers, and the sum of the steps in `BigFloat`.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-26-every-time-fires-on-the-multiples.jl")'`,
# in an environment with `HDF5`.
module Regression_2026_12_26_EveryTimeFiresOnTheMultiples

using GBGCloudPhysics
using HDF5, Random, Test

const conditions = Conditions(; p_0 = 800e2, T_0 = 263.15, s_w_0 = 0.0)
const droplets = CondensedPhase(; n = 1e8, r = 10e-6, number_of_particles = 2)

langevin(dt) = Simulation(StationaryLangevin(; var_s_w = 1e-6, τ_s_w = 1.0, dt);
                          conditions, air = GasPhase(; s_w = 0.0), droplets, rng = Xoshiro(1))
parcel(dt) = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0), droplets)
function dns(dt)
  domain = FixedDomain(; grid_points_per_axis = 8, side_length = 0.02, dealiasing = TwoThirds(),
                       element_type = Float64, array_family = Array)
  return Simulation(DNS(domain; velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), max_dt = dt);
                    conditions)
end

function firing_steps(sim, dt, m, periods)
  fires, fired = every_time(m * dt), Int[]
  run!(sim; dt) do s
    fires(s) && push!(fired, current_step(s))
    current_step(s) < m * periods
  end
  return fired
end

@testset "every_time fires at the steps on its multiples: $(nameof(make))" for make in (langevin, parcel, dns)
  for (dt, m) in ((0.01, 10), (0.001, 10), (0.02, 5), (0.005, 20), (0.1, 10), (0.001, 7))
    @test firing_steps(make(dt), dt, m, 60) == 0:m:60m
  end
end

@testset "the clock reads the sum of the steps: $(nameof(make))" for make in (langevin, parcel)
  sim, total = make(0.1), big(0.0)
  for i in 1:300
    dt = isodd(i) ? 0.01 : 0.1
    advance!(sim; dt)
    total += dt
  end
  before = current_time(sim)
  advance!(sim)                                     # the run's own step, after steps given by hand
  make === langevin && (total += 0.1)
  make === langevin ? (@test abs(current_time(sim) - total) ≤ eps(current_time(sim))) :
                      (@test abs(before - total) ≤ eps(before))
end

@testset "a step given by hand lands on the instant" begin
  rng = Xoshiro(3)
  for T in (1.0, 0.3, 10.0, 7.0), _ in 1:50
    sim = langevin(0.1)
    while current_time(sim) < T
      dt = 0.1T * rand(rng)
      advance!(sim; dt = min(dt, T - current_time(sim)))
    end
    @test current_time(sim) == T
  end
end

@testset "a restored run's clock continues to the last bit" begin
  sim = langevin(0.01)
  for _ in 1:37
    advance!(sim; dt = 0.013)
  end
  path = tempname() * ".h5"
  h5open(file -> write_simulation(file, "run", sim), path, "w")
  copy = h5open(file -> read_simulation(file, "run"), path)
  h5open(file -> haskey(attributes(file["run"]), "time_carry") && delete_attribute(file["run"], "time_carry"), path, "r+")
  earlier = h5open(file -> read_simulation(file, "run"), path)    # as version 0.1.0 wrote it
  rm(path)
  @test current_time(earlier) === current_time(sim)
  @test all(1:200) do _
    advance!(sim; dt = 0.013)
    advance!(copy; dt = 0.013)
    current_time(copy) === current_time(sim)
  end
end

end
