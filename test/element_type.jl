# Standalone: `julia --project=. -e 'include("test/element_type.jl")'` runs this file alone; the suite includes it.
module TestElementType

using GBGCloudPhysics
using GBGCloudPhysics.Cache: growth_rates, conditional_rates, mean_s_w, mean_s_i
using GBGCloudPhysics.Generator: fluctuation_transition
using Random
using Statistics
using Test

# Element type is preserved end to end (docs/ARCHITECTURE.md §2, §8; decision 27): a run is `Float32`
# or `Float64` throughout — the state, the compiled conditions, every cached observable, every
# recorded series and every interpolated value in the element type of the system's reference
# state — with the clock in `Float64`, as IT keeps time. Pinned over both types on every rung, and
# the two precisions must agree to Float32's own accuracy.

system_of(T) = CloudSystem(
  reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = T(700e2), T_0 = T(258.15), s_w_0 = T(0)),
  air                           = GasPhase(s_w = T(0)),
  droplets                      = CondensedPhase(n = T(20e6),  r = T(5e-6)),
  ice                           = CondensedPhase(n = T(0.1e6), r = T(1e-6)))

@testset "element type is preserved end to end" begin
  results = Dict{DataType, Any}()
  for T in (Float32, Float64)
    system = system_of(T)
    @test element_type(system) === T

    @testset "$T: the compiled conditions and the parcel run" begin
      sim = Simulation(ParcelModel(), system)
      p = sim.generator.conditions
      @test p isa GBGCloudPhysics.Generator.Conditions{T}
      @test typeof(p.A_3_w) === T && typeof(sim.generator.s_w_inv) === T && typeof(p.n_w) === T && typeof(p.rate_scale_w) === T
      @test typeof(p.g) === T && typeof(p.ρ_w) === T                        # even the constants
      @test sim.state isa GBGCloudPhysics.State.ParcelState{T}
      @test typeof(growth_rates(sim.cache).droplets) === T && typeof(mean_s_w(sim.cache)) === T
      @test typeof(sim.cache.jacobian.ww) === T
      @test typeof(current_time(sim)) === Float64                           # the clock is Float64 on every rung
      ps = simulate(ParcelModel(), system)
      @test eltype(ps.r_w) === T && eltype(ps.mean_s_w) === T && eltype(ps.dr²_w) === T && eltype(ps.t) === Float64
      mid = ps(ps.t[end] / 2)
      @test typeof(mid.r_w) === T && typeof(mid.mean_s_w) === T                  # the interpolant too
      @test sim.state.r_w > 0 && ps.r_w[end] == 0
      results[T] = ps.t[end]
    end

    @testset "$T: the Langevin rungs" begin
      Random.seed!(1)
      a = simulate(StationaryLangevin(N_w = 300, N_i = 30, σ_s_w = 0.02, τ_s_w = 60.0), system;
                   t_stop = 20.0, dt_save = 10.0, dt = 0.05)
      @test eltype(a.r_w) === T && eltype(a.fluct_s_w_w) === T && eltype(a.mean_s_w) === T && eltype(a.t) === Float64
      @test typeof(a(10.0).mean_s_w) === T && eltype(a(10.0).r_w) === T
      @test typeof(a.generator.conditions.σ_s_w) === T && typeof(a.generator.conditions.τ_s_w) === T   # the model's parameters converted in
      sim = Simulation(StationaryLangevin(N_w = 10, N_i = 10, σ_s_w = 0.02, τ_s_w = 60.0), system; dt = 0.05)
      τ = fluctuation_transition(sim.generator, nothing, T(0.05))
      @test typeof(τ.decay) === T && typeof(τ.noise) === T
      for fast in (true, false)
        Random.seed!(2)
        closure = fast ? ConditionalRatesLinear() : ConditionalRatesKDE()
        b = simulate(NonstationaryLangevin(N_w = 100, N_i = 100, N = 200, σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = closure),
                     system; t_stop = 5.0, dt_save = 5.0, dt = 0.05)
        @test eltype(b.r_w) === T && eltype(b.fluct_s_w) === T && eltype(b.mean_s_w) === T
        nsim = Simulation(NonstationaryLangevin(N_w = 20, N_i = 20, N = 40, σ_s_w = 0.02, τ_s_w = 60.0, τ_ε_s_w = 60.0, closure = closure),
                          system; dt = 0.05)
        closure = conditional_rates(nsim.cache)
        @test typeof(closure.A_2_w) === T                                    # the closure estimate's numbers
        fast || @test eltype(closure.C_w) === T                              # and the KDE tables
      end
    end
  end

  # The two precisions agree to Float32's own accuracy: the glaciation time, a 137 s integral of
  # the whole coupled run, within 1e-5 (measured 1.5e-7).
  @test results[Float32] ≈ results[Float64] rtol = 1e-5
end

end # module TestElementType
