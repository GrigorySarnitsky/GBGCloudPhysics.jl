# What a step of the direct numerical simulation costs, measured and held to what it needs.
#
# The step is written out below as a list of operations, each with the fields it reads and the fields
# it writes. The list is not trusted: the run is made on arrays that count (`counted_arrays.jl`), and
# every field's reads and writes, and the number of transforms, must be the list's. From the list so
# checked three bounds are derived that take neither the order of the operations nor their storage
# from the code:
#
#   transforms  what the rotational form, the flux form and the depletion need per evaluation;
#   storage     the fewest arrays of each kind with which the operations can run in any order their
#               data allow, found by search;
#   passes      the reads and writes left if the operations between two transforms ran as one kernel.
#
# Where the code is above a bound, the difference is frozen with its reason, so that a change that
# costs more, or that removes the reason, fails here. A change of `step!` changes the list with it.
#
# Standalone: `julia --project=. -e 'include("test/step_audit.jl")'`.
module TestStepAudit

using GBGCloudPhysics
using GBGPeriodicFields: field_data
using Random
using Test

include("counted_arrays.jl")
using .CountedArrays: Counted, TRANSFORMS, reset!, traffic

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const N = 16
const SUPPORT = 6^3                      # grid points one particle is interpolated from: LalescuSpline(6)
const SETS = (droplets = 100, ice = 4, tracers = 10)

# ---------------------------------------------------------------- the runs

# `carries`: the velocity alone, the supersaturation with it, or the cloud too.
function build(family; carries = :cloud, scheme = IFLowStorageRK3(), dealiasing = TwoThirds(), forced = false)
  domain = FixedDomain(; grid_points_per_axis = N, side_length = 0.02, dealiasing, element_type = Float64, array_family = family)
  forcing = !forced ? (velocity_forcing = NoForcing(),) : (velocity_forcing = VarianceController(), k = 4e-3)
  levels = !forced || carries === :velocity ? (supersaturation_forcing = NoForcing(),) :
           (supersaturation_forcing = VarianceController(), var_s_w = 4e-4)
  dns = DNS(domain; forcing..., levels..., field_integration_scheme = scheme, max_dt = 1e-3, shortened_first_steps = false)
  start = carries === :velocity ? (;) :
          carries === :supersaturation ? (air = GasPhase(; s_w = 0.01),) :
          (air = GasPhase(; s_w = 0.01), droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = SETS.droplets),
           ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = SETS.ice), tracers = Tracers(; number_of_particles = SETS.tracers))
  sim = Simulation(dns; conditions, start..., rng = Xoshiro(1))
  for _ in 1:4                           # past the filling of the trails
    advance!(sim)
  end
  return sim
end

# The fields a run holds, by the names the list below uses.
function fields(sim)
  x, b, c = sim.state, sim.buffers, sim.cache
  held = Dict{Symbol, Any}(:û => x.velocity_spectral, :h => b.field.stage1, :n => b.field.nonlinear,
                           :u => c.velocity_physical, :ω => c.vorticity_physical)
  if x.fluct_s_w_spectral !== nothing
    merge!(held, Dict(:Σ => x.fluct_s_w_spectral, :hΣ => b.field.scalar.stage1, :nΣ => b.field.scalar.nonlinear, :s => c.fluct_s_w_physical))
  end
  b.supersaturation_depletion_spectral === nothing ||
    merge!(held, Dict(:D => b.supersaturation_depletion_spectral, :ŝ => b.stage_fluct_s_w_spectral))
  sim.generator.phase_shift === nothing || (held[:shift] = sim.generator.phase_shift.product_spectral)
  return Dict(name => field_data(field) for (name, field) in held)
end

# ---------------------------------------------------------------- the step as a list of operations

# `kind`: `:mode` works entry by entry and could share a kernel with its neighbours; `:transform` is a
# Fourier transform of `transforms` components; `:reduction` ends in a number the host reads; `:points`
# is the particles' scatter or gather; `:planes` touches two planes of the half-spectrum.
struct Op
  name::String
  reads::Vector{Symbol}
  writes::Vector{Symbol}
  kind::Symbol
  transforms::Int
end
Op(name, reads, writes, kind = :mode; transforms = 0) = Op(name, reads, writes, kind, transforms)
transform(name, from, to, components) = Op(name, [from], [to], :transform, components)

# û → u, ω through `work`, and the scalar `ŝ` → s through `work_s`.
function recoveries(û, ŝ, work, work_s)
  ops = [Op("copy û", [û], [work]), transform("recover u", work, :u, 3), Op("curl û", [û], [work]), transform("recover ω", work, :ω, 3)]
  ŝ === nothing || append!(ops, [Op("copy ŝ", [ŝ], [work_s]), transform("recover s", work_s, :s, 1)])
  return ops
end

function right_hand_sides(û, ŝ, out, out_s; shifted, forced)
  ops = [Op("cross u×ω", [:u, :ω], [:ω])]
  if ŝ !== nothing
    push!(ops, Op("flux us", [:u, :s], [:u]))
    shifted && append!(ops, [Op("shift ŝ", [ŝ], [out_s]), transform("recover shifted s", out_s, :s, 1)])
    append!(ops, [transform("flux", :u, out, 3), Op("divergence", [out], [out_s])])
  end
  append!(ops, [transform("Lamb vector", :ω, out, 3), Op("projection", [out], [out])])
  if shifted
    append!(ops, [Op("shift û", [û], [:shift]), transform("recover shifted u", :shift, :u, 3), Op("curl û", [û], [:shift]),
                  Op("shift ω̂", [:shift], [:shift]), transform("recover shifted ω", :shift, :ω, 3), Op("cross u×ω", [:u, :ω], [:ω])])
    ŝ === nothing || append!(ops, [Op("flux us", [:u, :s], [:u]), transform("flux", :u, :shift, 3),
                                   Op("average the divergences", [out_s, :shift], [out_s])])
    append!(ops, [transform("Lamb vector", :ω, :shift, 3), Op("average the projections", [out, :shift], [out])])
  end
  if forced
    append!(ops, [Op("the forced band's energy", [û], Symbol[], :reduction), Op("add the source", [out, û], [out])])
    ŝ === nothing || append!(ops, [Op("the forced band's variance", [ŝ], Symbol[], :reduction), Op("add the source", [out_s, ŝ], [out_s])])
  end
  return ops
end

function step_ops(; carries = :cloud, stages = 3, shifted = false, forced = false)
  scalar, cloud = carries !== :velocity, carries === :cloud
  ops = cloud ? [Op("D ← 0", Symbol[], [:D])] : Op[]
  h, n, hΣ, nΣ = :h, :n, :hΣ, :nΣ
  for i in 1:stages
    stage_s = !scalar ? nothing : cloud && i > 1 ? :ŝ : :Σ
    if i > 1
      cloud && push!(ops, Op("ŝ ← Σ − D", [:Σ, :D], [:ŝ]))
      append!(ops, recoveries(:û, stage_s, n, nΣ))
    end
    append!(ops, right_hand_sides(:û, stage_s, n, nΣ; shifted, forced))
    i > 1 && push!(ops, Op("accumulate", [n, h], [n]))
    push!(ops, Op("advance û", [:û, n], [:û]))
    h, n = n, h
    if scalar
      i > 1 && push!(ops, Op("accumulate", [nΣ, hΣ], [nΣ]))
      push!(ops, Op("advance Σ", [:Σ, nΣ], [:Σ]))
      hΣ, nΣ = nΣ, hΣ
    end
    cloud && append!(ops, [Op("carry D", [:D], [:D]), Op("s ← 0", Symbol[], [:s]),
                           Op("scatter droplets", [:s], [:s], :points), Op("scatter ice", [:s], [:s], :points),
                           transform("water taken", :s, :ŝ, 1), Op("weigh by φ₁", [:ŝ], [:ŝ]), Op("D ← D + ŝ", [:D, :ŝ], [:D])])
  end
  cloud && push!(ops, Op("Σ ← Σ − D", [:Σ, :D], [:Σ]))
  append!(ops, [Op("project û", [:û], [:û]), Op("make û real", [:û], [:û], :planes)])
  scalar && push!(ops, Op("make Σ real", [:Σ], [:Σ], :planes))
  # The closing deposit, which the next step's first stage reads: the fields through the arrays of
  # the scheme (the first of each pair, whichever role it ended in), the largest speed, the gathers.
  append!(ops, recoveries(:û, scalar ? :Σ : nothing, :n, :nΣ))
  push!(ops, Op("largest speed", [:u], Symbol[], :reduction))
  cloud && append!(ops, [Op("gather u", [:u], Symbol[], :points), Op("gather s", [:s], Symbol[], :points)])
  scalar && push!(ops, Op("check Σ is finite", [:Σ], Symbol[], :reduction))      # its variance
  return ops
end

# ---------------------------------------------------------------- what the list predicts

# The particles' share of a field's traffic, in units of the field's length: SUPPORT points each.
const POINTS = Dict("scatter droplets" => SETS.droplets, "scatter ice" => SETS.ice, "gather u" => sum(SETS), "gather s" => SETS.droplets + SETS.ice)
# The scatter multiplies the whole field by β = 1 before it adds (GBGPeriodicFields' `anterpolate!`).
const RESCALE = 1

function predicted(ops)
  reads, writes = Dict{Symbol, Float64}(), Dict{Symbol, Float64}()
  for op in ops
    share = op.kind === :planes ? 2 / (N ÷ 2 + 1) : op.kind === :points ? POINTS[op.name] * SUPPORT / N^3 : 1.0
    startswith(op.name, "scatter") && (share += RESCALE)
    op.name == "check Σ is finite" && (share += 2 / (N ÷ 2 + 1))       # a variance reads two planes again
    for f in op.reads;  reads[f] = get(reads, f, 0.0) + share; end
    for f in op.writes; writes[f] = get(writes, f, 0.0) + share; end
  end
  return Dict(f => (reads = get(reads, f, 0.0), writes = get(writes, f, 0.0)) for f in union(keys(reads), keys(writes)))
end

const SCHEMES = ((IFLowStorageRK3(), 3), (IFLowStorageRK4(), 5))
const CONFIGURATIONS = [(; carries, scheme, stages, dealiasing, forced)
                        for carries in (:velocity, :supersaturation, :cloud), (scheme, stages) in SCHEMES,
                            dealiasing in (TwoThirds(), PhaseShift()), forced in (false, true)
                        if stages == 3 || (!forced && dealiasing isa TwoThirds)]
ops_of(c) = step_ops(; c.carries, c.stages, shifted = c.dealiasing isa PhaseShift, c.forced)

@testset "the counting arrays change no number of the run" begin
  a, b = build(Array), build(Counted)
  @test field_data(a.state.velocity_spectral) == field_data(b.state.velocity_spectral).data
  @test field_data(a.state.fluct_s_w_spectral) == field_data(b.state.fluct_s_w_spectral).data
  @test a.state.droplets.r == b.state.droplets.r.data && a.state.ice.r == b.state.ice.r.data
end

@testset "the list is the step: every field's reads and writes, and the transforms" begin
  for c in CONFIGURATIONS
    sim = build(Counted; c.carries, c.scheme, c.dealiasing, c.forced)
    held = fields(sim)
    foreach(reset!, values(held)); TRANSFORMS[] = 0
    advance!(sim)
    ops = ops_of(c)
    expected = predicted(ops)
    @test Set(keys(expected)) == Set(keys(held))
    for (name, array) in held
      measured = traffic(array)
      # A mean mode set by hand is one entry per component, below the tolerance.
      agrees = isapprox(measured.reads, expected[name].reads; atol = 0.005) && isapprox(measured.writes, expected[name].writes; atol = 0.005)
      agrees || @info "a field's traffic is not the list's" c name measured expected[name]
      @test agrees
    end
    @test TRANSFORMS[] == sum(op.transforms for op in ops)
  end
end

@testset "transforms: no more than the equations need" begin
  # Per evaluation: u and ω to the grid and their product back, nine; the supersaturation to the grid
  # and its flux back, four; under phase shifting all of it on two grids; the water taken, one, on one.
  # The first evaluation reads what the last step's end recovered, so no step recovers more.
  for c in CONFIGURATIONS
    per_evaluation = (9 + 4 * (c.carries !== :velocity)) * (c.dealiasing isa PhaseShift ? 2 : 1) + (c.carries === :cloud)
    @test sum(op.transforms for op in ops_of(c)) == c.stages * per_evaluation
  end
end

# ---------------------------------------------------------------- the storage bound

const KINDS = (:spectral_vector, :physical_vector, :spectral_scalar, :physical_scalar)
const KIND = Dict(:û => 1, :h => 1, :n => 1, :shift => 1, :u => 2, :ω => 2, :Σ => 3, :hΣ => 3, :nΣ => 3, :D => 3, :ŝ => 3, :s => 4)
const KEPT = (:û, :u, :ω, :Σ, :s)         # what the next step reads

# Every write makes a new value, so the search is free of the code's choice of arrays: value v has a
# kind, the operation that writes it (0: there at the start) and the operations that read it.
function values_of(ops)
  now, kind, writer = Dict{Symbol, Int}(), Int[], Int[]
  fresh(name, i) = (push!(kind, KIND[name]); push!(writer, i); now[name] = length(kind))
  reads, writes = Vector{Int}[], Vector{Int}[]
  for (i, op) in enumerate(ops)
    for name in op.reads
      haskey(now, name) || (name in KEPT ? fresh(name, 0) : error("$(op.name) reads $name before it is written"))
    end
    push!(reads, unique([now[name] for name in op.reads]))
    push!(writes, [fresh(name, i) for name in op.writes])
  end
  kept = Set(now[name] for name in KEPT if haskey(now, name))
  readers = [findall(r -> v in r, reads) for v in eachindex(kind)]
  return (; kind, writer, reads, writes, readers, kept)
end

# Whether the operations can run, in some order their data allow, with at most `limit[k]` arrays of
# kind k. An operation may write over what it is the last to read. One that raises no count is taken
# at once, since taking it can only help; the others are tried in turn, each set of done operations once.
function runs_within(ops, limit)
  v = values_of(ops)
  spent(x, done) = !(x in v.kept) && all(i -> done[i], v.readers[x])
  ready(i, done) = !done[i] && all(x -> v.writer[x] == 0 || done[v.writer[x]], v.reads[i])
  function after(i, done, live)
    next, held = copy(done), copy(live)
    next[i] = true
    foreach(x -> spent(x, next) && (held[v.kind[x]] -= 1), v.reads[i])
    foreach(x -> held[v.kind[x]] += 1, v.writes[i])
    return next, held
  end
  live = zeros(Int, length(KINDS))
  foreach(x -> v.writer[x] == 0 && (live[v.kind[x]] += 1), eachindex(v.kind))
  all(live .<= limit) || return false
  seen, pending = Set{BitVector}(), [(falses(length(ops)), live)]
  while !isempty(pending)
    done, live = pop!(pending)
    done in seen && continue
    push!(seen, done)
    all(done) && return true
    branches = eltype(pending)[]
    for i in eachindex(ops)
      ready(i, done) || continue
      next, held = after(i, done, live)
      all(held .<= limit) || continue
      all(held .<= live) && (branches = [(next, held)]; break)
      push!(branches, (next, held))
    end
    append!(pending, branches)
  end
  return false
end

# The least number of arrays of each kind, the other kinds unlimited.
function storage_bound(ops)
  most = [count(==(k), values_of(ops).kind) for k in eachindex(KINDS)]
  return Tuple(findfirst(m -> runs_within(ops, [j == k ? m : most[j] for j in eachindex(KINDS)]), 0:most[k]) - 1 for k in eachindex(KINDS))
end
held_by(ops) = Tuple(count(name -> KIND[name] == k, unique(vcat((vcat(op.reads, op.writes) for op in ops)...))) for k in eachindex(KINDS))

@testset "the search finds a bound worked out by hand" begin
  # b = f(a), c = g(a), d = h(b, c), with a and d kept nowhere: a, b, then c over a. Two arrays.
  names = (:h, :n, :shift)
  ops = [Op("a", Symbol[], [:h]), Op("b", [:h], [:n]), Op("c", [:h], [:shift]), Op("û", [:n, :shift], [:û])]
  @test storage_bound(ops)[1] == 2
  @test runs_within(ops, [2, 0, 0, 0]) && !runs_within(ops, [1, 0, 0, 0])
end

# What the step holds above the bound, per kind, and why.
#   The stage's fluctuation ŝ = Σ − D has an array of its own. Under a mask, with the supersaturation
#   not forced, only its recovery on the grid reads it, so it could be formed in the scheme's free
#   array, and the water taken transformed there too: one spectral scalar, 8 (1 + 2/N) bytes per grid
#   point in Float64 of the 173 a run with a cloud holds. A forcing or the shifted grid reads ŝ again.
above_bound(c) = c.carries === :cloud && !c.forced && c.dealiasing isa TwoThirds ? (0, 0, 1, 0) : (0, 0, 0, 0)

@testset "storage: the fields held against the fewest the operations can run in" begin
  for c in CONFIGURATIONS
    c.forced && c.dealiasing isa PhaseShift && continue        # the longest search, and the masks' forced run covers the source
    ops = ops_of(c)
    @test held_by(ops) .- storage_bound(ops) == above_bound(c)
  end
end

# ---------------------------------------------------------------- the passes

# The passes over scalar fields the mode-by-mode operations make, a vector counted as three, and those
# left if each unbroken run of them were one kernel: every field the run needs read once, every field
# something later needs written once.
components(name) = KIND[name] <= 2 ? 3 : 1
function passes(ops)
  made = joined = 0
  later(name, i) = begin
    for j in i:length(ops)
      name in ops[j].reads && return true
      name in ops[j].writes && return false
    end
    return name in KEPT
  end
  i = 1
  while i <= length(ops)
    ops[i].kind === :mode || (i += 1; continue)
    j = i
    while j < length(ops) && ops[j + 1].kind === :mode; j += 1; end
    needed, written = Set{Symbol}(), Set{Symbol}()
    for op in ops[i:j]
      made += sum(components, vcat(op.reads, op.writes))
      union!(needed, setdiff(op.reads, written)); union!(written, op.writes)
    end
    joined += sum(components, needed; init = 0) + sum(components, (f for f in written if later(f, j + 1)); init = 0)
    i = j + 1
  end
  return (; made, joined)
end

@testset "passes: made, and left if neighbouring operations were joined" begin
  # A kernel that writes two fields is what joining needs, which GBGPeriodicFields does not have, so
  # the difference is its to close. The scatter's rescaling by β = 1 is beside it: `RESCALE` sweeps
  # of the physical supersaturation per phase and stage, read and written, for no change of a value;
  # the first of them would be saved here, by letting the first scatter overwrite (β = 0) in place of
  # the fill before it, the second by an `anterpolate!` that skips a factor of one.
  # The velocity alone under a mask, by hand: the first stage makes 24 (cross 9, projection 6, advance
  # 9), each later one 12 more to recover and 9 to accumulate, the end 18: 24 + 2·45 + 18 = 132.
  frozen = Dict((:velocity, false) => (made = 132, joined = 96), (:supersaturation, false) => (made = 186, joined = 138),
                (:cloud, false) => (made = 220, joined = 174), (:velocity, true) => (made = 240, joined = 186),
                (:supersaturation, true) => (made = 336, joined = 261), (:cloud, true) => (made = 370, joined = 297))
  for c in CONFIGURATIONS
    c.stages == 3 && !c.forced || continue
    @test passes(ops_of(c)) == frozen[(c.carries, c.dealiasing isa PhaseShift)]
  end
end

@testset "passes: what an observable reads of its field" begin
  # One pass answers each, and these take more: the variance and the kinetic energy read the two planes
  # of the half-spectrum that stand for themselves a second time; on the grid a square is read as two
  # factors; the skewness forms two gradients, and transforms the nine components of one; the energies
  # below every scale weigh the spectrum by 2N windows, four at a time after the first two weights.
  domain = FixedDomain(; grid_points_per_axis = N, side_length = 2π, dealiasing = TwoThirds(), element_type = Float64, array_family = Counted)
  û, ŝ = new_vector_field_spectral(domain), new_scalar_field_spectral(domain)
  random_solenoidal_velocity_spectral!(û, domain, 1.0; peak_shell = 2.0, rng = Xoshiro(1))
  random_scalar_spectral!(ŝ, domain, 1.0; peak_shell = 2.0, rng = Xoshiro(1))
  u, ω, work = new_vector_field_physical(domain), new_vector_field_physical(domain), new_vector_field_spectral(domain)
  planes = 2 / (N ÷ 2 + 1)
  for (field, call, passes, transforms) in (
      (û, () -> kinetic_energy(û), 1 + planes, 0), (u, () -> kinetic_energy(u), 2, 0),
      (û, () -> dissipation(û, domain, 0.1), 1, 0), (ω, () -> dissipation(ω, 0.1), 2, 0),
      (û, () -> kinetic_energy_and_dissipation(û, domain, 0.1), 1, 0),
      (û, () -> kinetic_energy_and_dissipation_below_scale(û, domain, 0.1), 1 + N ÷ 2, 0),
      (ŝ, () -> scalar_variance(ŝ), 1 + planes, 0), (ŝ, () -> scalar_dissipation(ŝ, domain, 0.1), 1, 0),
      (ŝ, () -> scalar_variance_and_dissipation(ŝ, domain, 0.1), 1, 0),
      (û, () -> energy_spectrum(û, domain), 1, 0), (û, () -> integral_length(û, domain), 1, 0),
      (u, () -> max_speed(u), 1, 0), (û, () -> derivative_skewness(û, domain), 2, 9),
      (û, () -> vorticity_physical!(ω, û, domain, work), 1, 3))
    reset!(field_data(field)); TRANSFORMS[] = 0
    call()
    @test traffic(field_data(field)).reads ≈ passes && traffic(field_data(field)).writes == 0
    @test TRANSFORMS[] == transforms
  end
end

end # module TestStepAudit
