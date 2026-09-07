# The parcel benchmark — run before and after any change to the parcel's loop, scheme or kernels,
# and quote the two in the commit (docs/ARCHITECTURE.md §10, the coverage contract): the parcel is
# run by the million, so a ms/run regression is a defect.
#
#     julia --project=. bench/parcel.jl
#
# Reports, for the reference glaciation run: accepted steps, ms/run (best of 20), KiB/run, and the
# glaciation time; then a tolerance sweep, to see whether the defaults sit where they should.
using GBGCloudPhysics

system = CloudSystem(
  reference_thermodynamic_state = ReferenceThermodynamicState(p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0),
  air                           = GasPhase(s_w = 0.0),
  droplets                      = CondensedPhase(n = 20e6,  r = 5e-6),
  ice                           = CondensedPhase(n = 0.1e6, r = 1e-6))

simulate(ParcelModel(), system)                                          # warm up
ms = 1e3 * minimum(@elapsed(simulate(ParcelModel(), system)) for _ in 1:20)
kib = @allocated(simulate(ParcelModel(), system)) / 1024
sol = simulate(ParcelModel(), system)
println("parcel glaciation run:  ", length(sol.t), " accepted steps   ", round(ms, digits = 3), " ms/run   ",
        round(kib, digits = 1), " KiB/run   t_glaciation = ", sol.t[end], " s")
println("tolerance sweep (reltol, abstol → steps, t_glaciation):")
for (reltol, abstol) in ((1e-6, 1e-12), (1e-8, 1e-14), (1e-10, 1e-16))
  s = simulate(ParcelModel(), system; reltol, abstol)
  println("  ", lpad(reltol, 7), "  ", lpad(abstol, 7), " → ", lpad(length(s.t), 5), "   ", s.t[end])
end
