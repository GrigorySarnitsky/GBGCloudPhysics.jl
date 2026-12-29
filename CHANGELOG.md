# Changelog

## 0.2.0 — 2026-12-30

A direct numerical simulation with a cloud takes less memory and less time per step. Several defects
are fixed, among them runs that went on after a number had become `NaN`. Three changes break code: a
new right-hand side of the flow, new verbs for the water the particles take, and time derivatives
that return their time. Files written by 0.1.0 can still be read and continued.

Breaking changes:

- `rhs!` replaces `velocity_rhs!` and `supersaturation_rhs!`: it evaluates both right-hand sides of
  the resolved flow in one call.
- `scatter_supersaturation_depletion!` and `remove_supersaturation_depletion!` replace
  `advance_supersaturation_depletion!`. `DNSBuffers` and `PhaseBuffers` have one field less each.
- `time_derivative` and `time_derivative!` return the pair `(time, value)`; code that used the
  derivative directly takes its `.value`. They also take `at`, the sample of the trail at whose time
  to differentiate, and `trail[:middle]` reads the middle sample.
- GBGStreamingStatistics is required from 0.3.1 and GBGPeriodicFields from 0.1.2, which removes long
  waits on AMD GPUs.

The direct numerical simulation:

- The water the droplets and the ice take in a step is removed from the supersaturation field by one
  transfer to the grid instead of one per stage. This coupling is now second order in the time step;
  it was between second and third. The flow and the motion of the particles stay third order with the
  default schemes.
- That change alone shortens a step by a third to a half on an RTX 5070 Ti in Float32: from 8.2 to
  5.5 ms on 128³ points with 0.3 million droplets, from 119 to 60 ms on 192³ with 7 million.
- A run with a cloud holds 163 bytes per grid point instead of 196 under `TwoThirds`, and 188 instead
  of 294 under `PhaseShift`, in Float64 and without the particles; half of each in Float32.
- A step far shorter than the last, below `sqrt(eps(T))` of it in the element type `T`, is refused
  when the particle scheme is `AB(2)` or higher. It used to ruin the particles' positions silently.
  The documentation no longer offers landing such a run on a given instant.
- Fixed: in Float32 the `TwoThirds` and `PhaseShift` masks dropped the modes lying exactly on the
  cutoff for some box sides.
- Fixed: a `StochasticOU` forcing whose band passes the cutoff of the run's own domain is refused.
- Fixed: `read_state` on a GPU returned the state of a `StochasticOU` forcing on the CPU, and a run
  could not continue from it.

All models:

- Fixed: with a fixed time step, `every_time` could fire twice for one multiple of its period, a step
  late, or not at all. The clock now carries its rounding error, and a file stores it.
- Fixed: a particle whose growth rate became `NaN` was recorded as evaporated and the run went on. The
  run now stops with an error.
- The parcel model shortens a step that gives `NaN` and tries again. Where that cannot help, the error
  says that a growth rate is not finite, instead of blaming the tolerances.
- Fixed: under `ConditionalRatesLinear` the slope of the condensation rate was too small by one part in
  the number of particles, 0.1 % at 1000.

Known limitation: a nonstationary Langevin run under `ConditionalRatesKDE` can go astray when it has few
particles; with 256 of each kind, 1 run in 16 did. Compare runs with different numbers of particles.

The tests now compare more results with closed forms and published fits, and check the memory and the
cost of a step. A test of the direct numerical simulation on a GPU exists but is run by hand; the
automatic tests still cover the CPU only.

## 0.1.0 — 2026-12-22

The first release: simulation of mixed-phase cloud microphysics, water droplets and ice particles that
exchange water through the vapor, with models of different detail. The parcel model takes the air as
well mixed; the stationary and the nonstationary Langevin models give each particle turbulent
supersaturation fluctuations of its own; the direct numerical simulation resolves the turbulent
velocity and supersaturation in a periodic box and carries the particles through them. All of them
share the thermodynamic relations and the growth laws, which are diffusional growth with optional
curvature, solute and accommodation corrections. A run can be stored in an HDF5 file and continued.

The direct numerical simulation can run on a GPU through GBGPeriodicFields, but the test suite covers
the CPU only; the other models run on the CPU. Large-eddy simulation is not included.

The package is installed by name from GBGRegistry, which brings GBGPeriodicFields and
GBGStreamingStatistics with it.
