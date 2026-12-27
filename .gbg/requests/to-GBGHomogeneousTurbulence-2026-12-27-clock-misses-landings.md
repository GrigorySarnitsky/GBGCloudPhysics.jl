# To GBGHomogeneousTurbulence: the 0.4.0 clock misses an instant a run is landed on by hand

Status: approved by the owner on 2026-12-27, sent to the GBGHomogeneousTurbulence session the same day.

## What happens

A run is landed on a time `T` by giving its last step by hand, `advance!(sim; dt = T - current_time(sim))`.
In 0.4.0 the clock can then read a unit or so in the last place below or above `T`. When it reads
below, a loop `while current_time(sim) < T` takes one step more.

Measured on the released 0.4.0 (`27c57f3d`), 8³ grid, `T` one of 0.3, 1, 7 and 10, each earlier step
uniform in (0, T/10) and the last given by hand: of 51 407 runs, 388 ended below `T` and 380 above.
One of them read `0.29999999999999993` for `T = 0.3`.

## Why

`advance!` (`src/SimulationRun.jl`) takes the carry off every step:

```julia
increment = Float64(Δt) - sim.clock.carry
t_new = sim.clock.time + increment
```

A step computed as `T - current_time(sim)` is measured from the reading, not from the exact sum, so
taking the carry off it moves the clock off `T`. A plain sum does not miss: 0 of 10⁶ trials of the
clock rule alone, against 14 298 with the carry.

## What is suggested

GBGCloudPhysics leaves the carry waiting when the addition is exact, and takes it off the next step
that rounds (`_time_after` in its `src/SimulationRun.jl`, decision 83):

```julia
t = clock.time + Δt
(t - clock.time == Δt && t - Δt == clock.time) && return t, clock.carry
increment = Δt - clock.carry
t = clock.time + increment
return t, (t - clock.time) - increment
```

In the same 10⁶ trials it misses none, and after 10⁶ equal steps its error is that of the 0.4.0 rule,
0.38 units in the last place at most over steps of 0.001, 0.01, 0.1 and 0.3. The witness is the third
test set of `test/regressions/2026-12-26-every-time-fires-on-the-multiples.jl` in GBGCloudPhysics.

This is a suggestion; whether landing by hand is promised, and how, is HT's to decide.
