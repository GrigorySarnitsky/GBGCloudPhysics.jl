# The parcel benchmark — run before and after any change to the parcel's loop, scheme or kernels,
# and quote the two in the commit (docs/ARCHITECTURE.md §10, the coverage contract): the parcel is
# run by the million, so a ms/run regression is a defect.
#
#     julia --project=. benchmark/parcel.jl
#
# Reports, for the reference glaciation run: accepted steps, ms/run (best of 20), KiB/run, and the
# glaciation time; then a tolerance sweep, to see whether the defaults sit where they should. A run
# is built and driven to glaciation by `run!` with the criterion's negation as its callback; it
# collects nothing, so the KiB are the run's own.
using GBGCloudPhysics

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const cloud = (air      = GasPhase(; s_w = 0.0),
               droplets = CondensedPhase(; n = 20e6,  r = 5e-6),
               ice      = CondensedPhase(; n = 0.1e6, r = 1e-6))
const glaciated = GlaciationCriterion(; ice_fraction = 1)
unglaciated(sim) = !glaciated(sim)
glaciate(model = ParcelModel()) = run!(unglaciated, Simulation(model; conditions, cloud...))

glaciate()                                                               # warm up
ms = 1e3 * minimum(@elapsed(glaciate()) for _ in 1:20)
kib = @allocated(glaciate()) / 1024
sim = glaciate()
println("parcel glaciation run:  ", current_step(sim), " accepted steps   ", round(ms, digits = 3), " ms/run   ",
        round(kib, digits = 1), " KiB/run   t_glaciation = ", current_time(sim), " s")
println("tolerance sweep (reltol, abstol → steps, t_glaciation):")
for (reltol, abstol) in ((1e-6, 1e-12), (1e-8, 1e-14), (1e-10, 1e-16))
  s = glaciate(ParcelModel(; reltol, abstol))
  println("  ", lpad(reltol, 7), "  ", lpad(abstol, 7), " → ", lpad(current_step(s), 5), "   ", current_time(s))
end
