# Standalone: `julia --project=. -e 'include("test/precision.jl")'` runs this file alone; the suite includes it.
module TestPrecision

using GBGCloudPhysics
using GBGCloudPhysics.Cache: growth_rates, conditional_rates, mean_s_w, mean_s_i
using GBGCloudPhysics.Generator: fluctuation_transition
using Random
using Statistics
using Test

# The element type is a numerical setting of the model value (decision 46, stage 4; before it, of the
# run, decision 41): `element_type = Float32` or `Float64` on `ParcelModel`, `StationaryLangevin`,
# `NonstationaryLangevin`, and the run is in that type throughout — the state, the turbulence's
# numbers as the generator reads them, every cached observable, every recorded series and every
# interpolated value — with the clock in `Float64`, as HT keeps time, and the conditions in
# `Float64`. The descriptions are written once, in whatever type their numbers come in. Pinned over
# both types on every model, and the two must agree to Float32's own accuracy.

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const air = GasPhase(; s_w = 0.0)
droplets(N = nothing) = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = N)
ice(N = nothing) = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = N)
slm(T) = StationaryLangevin(; var_s_w = 0.02^2, τ_s_w = 60.0, dt = 0.05, element_type = T)
nslm(T, closure) = NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure, dt = 0.05, element_type = T)
nslm_air(N) = GasPhase(; s_w = 0.0, var_s_w = 0.02^2, number_of_tracers = N)

@testset "the element type is the model's, and is preserved end to end" begin
  results = Dict{DataType, Any}()
  for T in (Float32, Float64)
    @testset "$T: the compiled conditions and the parcel run" begin
      sim = Simulation(ParcelModel(; element_type = T); conditions, air, droplets = droplets(), ice = ice())
      p = sim.generator.conditions
      @test p isa GBGCloudPhysics.Generator.Conditions                      # the conditions are Float64 whatever the run's type
      @test typeof(p.A_3_w) === Float64 && typeof(p.λ_3_w) === Float64 && typeof(p.g) === Float64
      @test typeof(sim.generator.s_w_inv) === T && typeof(sim.state.n_w) === T
      @test sim.state isa GBGCloudPhysics.State.ParcelState{T}
      @test typeof(growth_rates(sim.cache).droplets) === T && typeof(mean_s_w(sim.cache)) === T
      @test typeof(sim.cache.jacobian.ww) === T
      @test typeof(current_time(sim)) === Float64                           # the clock is Float64 on every model
      ps = simulate(ParcelModel(; element_type = T); conditions, air, droplets = droplets(), ice = ice())
      @test eltype(ps.r_w) === T && eltype(ps.mean_s_w) === T && eltype(ps.dr²_w) === T && eltype(ps.t) === Float64
      mid = ps(ps.t[end] / 2)
      @test typeof(mid.r_w) === T && typeof(mid.mean_s_w) === T                  # the interpolant too
      @test sim.state.r_w > 0 && ps.r_w[end] == 0
      results[T] = ps.t[end]
    end

    @testset "$T: the Langevin models" begin
      a = simulate(slm(T); conditions, air, droplets = droplets(300), ice = ice(30), t_stop = 20.0, dt_save = 10.0, rng = Xoshiro(1))
      @test eltype(a.r_w) === T && eltype(a.fluct_s_w_w) === T && eltype(a.mean_s_w) === T && eltype(a.t) === Float64
      @test typeof(a(10.0).mean_s_w) === T && eltype(a(10.0).r_w) === T
      sim = Simulation(slm(T); conditions, air, droplets = droplets(10), ice = ice(10))
      τ = fluctuation_transition(sim.generator, sim.state, 0.0, T(0.05))
      @test typeof(sim.state.mean_s_w) === T && typeof(sim.state.h) === T && typeof(sim.state.u_vert) === T
      @test typeof(τ.decay) === T && typeof(τ.noise) === T
      for fast in (true, false)
        closure = fast ? ConditionalRatesLinear() : ConditionalRatesKDE()
        b = simulate(nslm(T, closure); conditions, air = nslm_air(200), droplets = droplets(100), ice = ice(100),
                     t_stop = 5.0, dt_save = 5.0, rng = Xoshiro(2))
        @test eltype(b.r_w) === T && eltype(b.fluct_s_w) === T && eltype(b.mean_s_w) === T
        nsim = Simulation(nslm(T, closure); conditions, air = nslm_air(40), droplets = droplets(20), ice = ice(20))
        closure = conditional_rates(nsim.cache)
        @test typeof(closure.A_2_w) === T                                    # the closure estimate's numbers
        fast || @test eltype(closure.C_w) === T                              # and the KDE tables
      end
    end
  end

  # The default is double precision, and the descriptions' own types do not decide: numbers given in
  # Float32 still run in Float64 unless the model says otherwise.
  f32 = (air = GasPhase(; s_w = 0f0), droplets = CondensedPhase(; n = 20f6, r = 5f-6), ice = CondensedPhase(; n = 0.1f6, r = 1f-6))
  c32 = Conditions(; p_0 = 700f2, T_0 = 258.15f0, s_w_0 = 0f0)
  @test typeof(Simulation(ParcelModel(); conditions = c32, f32...).state.r_w) === Float64
  @test typeof(Simulation(ParcelModel(; element_type = Float32); conditions = c32, f32...).state.r_w) === Float32
  @test_throws ArgumentError ParcelModel(; element_type = Float16)          # Float32 and Float64 only

  # The two precisions agree to Float32's own accuracy: the glaciation time, a 137 s integral of
  # the whole coupled run, within 1e-5 (measured 1.5e-7).
  @test results[Float32] ≈ results[Float64] rtol = 1e-5
end

end # module TestPrecision
