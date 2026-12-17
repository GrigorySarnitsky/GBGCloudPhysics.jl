# Standalone: `julia --project=. -e 'include("test/precision.jl")'` runs this file alone; the suite includes it.
module TestPrecision

using GBGCloudPhysics
using GBGCloudPhysics.Cache: growth_rates, conditional_rates, mean_s_w, mean_s_i
using GBGCloudPhysics.Generator: fluctuation_transition
using Random
using Statistics
using Test

# The precision is a setting of the run (decision 41): `precision = Float32` or `Float64` on
# `Simulation`/`simulate`/`initial_state`, and the run is in that type throughout — the state, the
# compiled conditions, the turbulence, every cached observable, every recorded series and every
# interpolated value — with the clock in `Float64`, as HT keeps time. The scenario is written once,
# in whatever type its numbers come in. Pinned over both types on every rung, and the two precisions
# must agree to Float32's own accuracy.

const system = CloudSystem(
  reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air                           = GasPhase(s_w = 0.0, turbulence = SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0)),
  droplets                      = CondensedPhase(n = 20e6,  r = 5e-6),
  ice                           = CondensedPhase(n = 0.1e6, r = 1e-6))

@testset "the precision is the run's, and is preserved end to end" begin
  results = Dict{DataType, Any}()
  for T in (Float32, Float64)
    @testset "$T: the compiled conditions and the parcel run" begin
      sim = Simulation(ParcelModel(), system; precision = T)
      p = sim.generator.conditions
      @test p isa GBGCloudPhysics.Generator.Conditions                      # the conditions are Float64 whatever the run's type
      @test typeof(p.A_3_w) === Float64 && typeof(p.λ_3_w) === Float64 && typeof(p.g) === Float64
      @test typeof(sim.generator.s_w_inv) === T && typeof(sim.state.n_w) === T
      @test sim.state isa GBGCloudPhysics.State.ParcelState{T}
      @test typeof(growth_rates(sim.cache).droplets) === T && typeof(mean_s_w(sim.cache)) === T
      @test typeof(sim.cache.jacobian.ww) === T
      @test typeof(current_time(sim)) === Float64                           # the clock is Float64 on every rung
      ps = simulate(ParcelModel(), system; precision = T)
      @test eltype(ps.r_w) === T && eltype(ps.mean_s_w) === T && eltype(ps.dr²_w) === T && eltype(ps.t) === Float64
      mid = ps(ps.t[end] / 2)
      @test typeof(mid.r_w) === T && typeof(mid.mean_s_w) === T                  # the interpolant too
      @test sim.state.r_w > 0 && ps.r_w[end] == 0
      results[T] = ps.t[end]
    end

    @testset "$T: the Langevin rungs" begin
      Random.seed!(1)
      a = simulate(StationaryLangevin(), system; precision = T, N_w = 300, N_i = 30,
                   t_stop = 20.0, dt_save = 10.0, dt = 0.05)
      @test eltype(a.r_w) === T && eltype(a.fluct_s_w_w) === T && eltype(a.mean_s_w) === T && eltype(a.t) === Float64
      @test typeof(a(10.0).mean_s_w) === T && eltype(a(10.0).r_w) === T
      @test typeof(a.generator.turbulence.σ_s_w) === T && typeof(a.generator.turbulence.τ_s_w) === T   # the turbulence converted in
      sim = Simulation(StationaryLangevin(), system; precision = T, N_w = 10, N_i = 10, dt = 0.05)
      τ = fluctuation_transition(sim.generator, sim.state, 0.0, T(0.05))
      @test typeof(sim.state.mean_s_w) === T && typeof(sim.state.h) === T && typeof(sim.state.u_vert) === T
      @test typeof(τ.decay) === T && typeof(τ.noise) === T
      for fast in (true, false)
        Random.seed!(2)
        closure = fast ? ConditionalRatesLinear() : ConditionalRatesKDE()
        b = simulate(NonstationaryLangevin(closure = closure), system; precision = T,
                     N_w = 100, N_i = 100, N_tracers = 200, t_stop = 5.0, dt_save = 5.0, dt = 0.05)
        @test eltype(b.r_w) === T && eltype(b.fluct_s_w) === T && eltype(b.mean_s_w) === T
        nsim = Simulation(NonstationaryLangevin(closure = closure), system; precision = T, N_w = 20, N_i = 20, N_tracers = 40, dt = 0.05)
        closure = conditional_rates(nsim.cache)
        @test typeof(closure.A_2_w) === T                                    # the closure estimate's numbers
        fast || @test eltype(closure.C_w) === T                              # and the KDE tables
      end
    end
  end

  # The default is double precision, and the scenario's own types do not decide: a scenario given in
  # Float32 still runs in Float64 unless the run says otherwise.
  f32 = CloudSystem(reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700f2, T_0 = 258.15f0, s_w_0 = 0f0),
                    air = GasPhase(s_w = 0f0), droplets = CondensedPhase(n = 20f6, r = 5f-6), ice = CondensedPhase(n = 0.1f6, r = 1f-6))
  @test typeof(Simulation(ParcelModel(), f32).state.r_w) === Float64
  @test typeof(Simulation(ParcelModel(), f32; precision = Float32).state.r_w) === Float32

  # The two precisions agree to Float32's own accuracy: the glaciation time, a 137 s integral of
  # the whole coupled run, within 1e-5 (measured 1.5e-7).
  @test results[Float32] ≈ results[Float64] rtol = 1e-5
end

end # module TestPrecision
