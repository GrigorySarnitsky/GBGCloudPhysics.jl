# Changelog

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
