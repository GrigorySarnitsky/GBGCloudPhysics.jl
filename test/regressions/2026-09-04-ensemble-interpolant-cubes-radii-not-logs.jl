# Witness: the ensemble recording's interpolant must return radii, and reconstruct the mean
# supersaturation from them — not from the cube of something else.
#
# Found by the IT-fidelity audit of 2026-09-04: after the state became the radius itself
# (decision 22), the Langevin solutions' `sol(t)` still built its state as `PhaseSamples(log.(r_w), …)`,
# so the mean supersaturation between stored instants was reconstructed from ⟨(ln r)³⟩. The suite
# had let it through because the interpolant was tested by shape (`haskey`), not by value. The
# invariant, stated without prescribing the mechanism:
#
#     at a stored instant the interpolant returns the stored columns and the stored means exactly;
#     between instants the mean supersaturation is the reconstruction from the interpolated radii.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-09-04-ensemble-interpolant-cubes-radii-not-logs.jl")'`.
module Regression_2026_09_04_EnsembleInterpolant

using GBGCloudPhysics
using GBGCloudPhysics.Observables: mean_water_supersaturation, liquid_water_mixing_ratio, ice_water_mixing_ratio
using Test
using Random

@testset "the ensemble interpolant returns radii and reconstructs the mean from them" begin
  system = CloudSystem(
    reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
    air                           = GasPhase(s_w = 0.0, turbulence = SupersaturationFluctuations(σ_s_w = 0.02, τ_s_w = 60.0)),
    droplets                      = CondensedPhase(n = 20e6,  r = 5e-6),
    ice                           = CondensedPhase(n = 0.1e6, r = 1e-6))
  Random.seed!(42)
  a = simulate(StationaryLangevin(), system; N_w = 1000, N_i = 1000,
               t_stop = 50.0, dt_save = 10.0, dt = 0.05)
  k = 3
  at = a(a.t[k])
  @test at.r_w == a.r_w[:, k] && at.r_i == a.r_i[:, k]
  @test at.mean_s_w ≈ a.mean_s_w[k] rtol = 1e-12
  @test at.mean_s_i ≈ a.mean_s_i[k] rtol = 1e-12
  mid = a(a.t[end] / 2)
  @test length(mid.r_w) == 1000 && all(mid.r_w .≥ 0)
  @test abs(mid.mean_s_w) < 1                                          # a supersaturation, not (ln r)³
  p = a.generator.conditions
  s_w_expected = mean_water_supersaturation(a.generator.s_w_inv, liquid_water_mixing_ratio(a.n_w, mid.r_w, p),
                                            ice_water_mixing_ratio(a.n_i, mid.r_i, p), p.u_vert * a.t[end] / 2, p)   # h = u_vert t
  @test mid.mean_s_w ≈ s_w_expected rtol = 1e-12
end

end # module
