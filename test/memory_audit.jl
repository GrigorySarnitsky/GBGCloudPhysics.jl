# What a run holds in memory: every array it can reach, counted and accounted for.
#
# A walk through the run visits each array once and names what it is: a field of the grid, a column of
# values at a set of particles, or a small array whose size does not follow either. The counts are
# held to a formula, term by term what the model, the schemes and the sets present ask for, so that
# an array added anywhere, or left behind, fails here. How few fields a step could do with is derived
# in step_audit.jl; that the operations allocate nothing more is allocations.jl's.
#
# Standalone: `julia --project=. -e 'include("test/memory_audit.jl")'`.
module TestMemoryAudit

using GBGCloudPhysics
using Random
using Test

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)

# ---------------------------------------------------------------- the walk

include("held_arrays.jl")

# The fields of an N³ grid among the arrays, by kind; the columns at each set, a set known by its count.
const NO_FIELDS = (spectral_vector = 0, physical_vector = 0, spectral_scalar = 0, physical_scalar = 0)
fields(arrays, N) = (spectral_vector = count(a -> size(a) == (N ÷ 2 + 1, N, N, 3), arrays), physical_vector = count(a -> size(a) == (N, N, N, 3), arrays),
                     spectral_scalar = count(a -> size(a) == (N ÷ 2 + 1, N, N), arrays), physical_scalar = count(a -> size(a) == (N, N, N), arrays))
columns(arrays, M, T) = sum(a -> size(a, 1) == M && eltype(a) === T ? length(a) ÷ M : 0, arrays; init = 0)
of_grid(a, N) = size(a)[1:min(3, ndims(a))] in ((N ÷ 2 + 1, N, N), (N, N, N))

# ---------------------------------------------------------------- a direct numerical simulation

const N = 8
const SETS = (droplets = 101, ice = 53, tracers = 37)       # each count is no other size of the run

function dns_run(; carries = :cloud, tracers = true, scheme = IFLowStorageRK3(), dealiasing = TwoThirds(), k = 3, N = N, element_type = Float64,
                 velocity_forcing = NoForcing(), supersaturation_forcing = NoForcing(), unwrapped = false)
  levels = merge(velocity_forcing isa NoForcing ? (;) : (; k = 4e-3),
                 supersaturation_forcing isa NoForcing || supersaturation_forcing isa Linear ? (;) : (; var_s_w = 4e-4))
  dns = DNS(; grid_points_per_axis = N, side_length = 0.02, dealiasing, element_type, velocity_forcing, supersaturation_forcing, levels...,
            field_integration_scheme = scheme, particle_integration_scheme = AB(k), unwrapped)
  start = carries === :velocity ? (;) : carries === :supersaturation ? (air = GasPhase(; s_w = 0.01),) :
          (air = GasPhase(; s_w = 0.01), droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = SETS.droplets),
           ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = SETS.ice))
  tracers && (start = merge(start, (tracers = Tracers(; number_of_particles = SETS.tracers),)))
  return Simulation(dns; conditions, start..., rng = Xoshiro(1))
end

# What the run holds of the grid's size.
#   velocity          û, and the scheme's two arrays; u and ω on the grid
#   supersaturation   ŝ′, and the scheme's two arrays; s′ on the grid
#   cloud             the depletion D̂ and the stage's fluctuation
#   phase shifting    one spectral vector on the shifted grid
# Nothing depends on the number of stages, the forcings or the particles.
function expected_fields(; carries, dealiasing)
  scalar, cloud = carries !== :velocity, carries === :cloud
  return (spectral_vector = 3 + (dealiasing isa PhaseShift), physical_vector = 2, spectral_scalar = 3scalar + 2cloud, physical_scalar = 0 + scalar)
end

@testset "the fields a direct numerical simulation holds" begin
  for carries in (:velocity, :supersaturation, :cloud), dealiasing in (TwoThirds(), HouLi(), PhaseShift())
    arrays = reached(dns_run(; carries, dealiasing))
    @test fields(arrays, N) == expected_fields(; carries, dealiasing)
  end
  base = expected_fields(; carries = :cloud, dealiasing = TwoThirds())
  @test fields(reached(dns_run(; scheme = IFLowStorageRK4())), N) == base              # five stages, no more arrays
  @test fields(reached(dns_run(; tracers = false)), N) == base
  # The domain alone holds no field: its masks and wavenumbers are evaluated mode by mode.
  for dealiasing in (TwoThirds(), HouLi(), PhaseShift())
    domain = FixedDomain(; grid_points_per_axis = N, side_length = 0.02, dealiasing, element_type = Float64, array_family = Array)
    @test fields(reached(domain), N) == NO_FIELDS
  end
end

const FORCINGS = (Linear(), Linear(; highest_shell = Inf), ConstantPower(), VarianceController(), VarianceRescaling(; over = :total),
                  StochasticOU(; correlation_time = 0.1, seed = 1))

@testset "a forcing holds no field" begin
  base = expected_fields(; carries = :cloud, dealiasing = TwoThirds())
  for velocity_forcing in FORCINGS
    @test fields(reached(dns_run(; velocity_forcing)), N) == base
  end
  for supersaturation_forcing in (ConstantPower(; injection_rate = 1e-3), VarianceController(), VarianceRescaling(; over = :total))
    @test fields(reached(dns_run(; velocity_forcing = VarianceController(), supersaturation_forcing)), N) == base
  end
end

# The columns of numbers held per droplet and per ice particle under AB(k):
#   state     the position, 3, and the radius, 1
#   cache     k samples of the velocity and of the supersaturation there, 4k: what AB(k) integrates over
#   buffers   the radius's accumulator and its square, the square a stage earlier, the supersaturation
#             extrapolated, the growth rate (then the water taken), and the position scattered at, 3
# and per tracer the position and k samples of the velocity. A set's order holds an index, a cell and
# a mark besides, 13 bytes a particle. Of the buffers the square a stage earlier and the extrapolated
# supersaturation could be spared by kernels that write two arrays: eight columns held, six needed.
@testset "the columns a direct numerical simulation holds per particle" begin
  for k in (1, 3, 4), element_type in (Float64, Float32)
    arrays = reached(dns_run(; k, element_type))
    @test columns(arrays, SETS.droplets, element_type) == 4 + 4k + 8
    @test columns(arrays, SETS.ice, element_type) == 4 + 4k + 8
    @test columns(arrays, SETS.tracers, element_type) == 3 + 3k
    for M in SETS
      @test sum(a -> size(a, 1) == M && eltype(a) !== element_type ? sizeof(a) : 0, arrays) == 13M
    end
  end
  unwrapped = reached(dns_run(; unwrapped = true))                          # one more position
  @test columns(unwrapped, SETS.droplets, Float64) == 4 + 12 + 8 + 3
  @test columns(unwrapped, SETS.tracers, Float64) == 3 + 9 + 3
end

@testset "nothing else grows with the grid or the particles" begin
  # What is left once the fields, the columns and the particles' cell counters are taken out — two
  # arrays per set of one entry per block of 4³ points and two more — is the wavenumbers along an
  # axis, a trail's times and weights, and the random forcing's few modes.
  function left_over(N)
    arrays = reached(dns_run(; N, velocity_forcing = StochasticOU(; correlation_time = 0.1, seed = 1)))
    counters = filter(a -> a isa Vector{Int32} && length(a) == (N ÷ 4)^3 + 2, arrays)
    @test length(counters) == 2 * length(SETS)
    return sum(sizeof, filter(a -> !of_grid(a, N) && !(size(a, 1) in SETS) && !any(c -> c === a, counters), arrays))
  end
  small, large = left_over(16), left_over(32)
  @test small < large <= 2small && large < 32 * 1024
end

@testset "the walk finds an array wherever it hangs" begin
  a, b, c = zeros(N, N, N), zeros(ComplexF64, N ÷ 2 + 1, N, N, 3), zeros(SETS.ice, 3)
  arrays = reached((; deep = (x = [a, a],), wide = Ref((b, c)), again = b, none = nothing))
  @test length(arrays) == 3                                                    # each once
  @test fields(arrays, N) == (spectral_vector = 1, physical_vector = 0, spectral_scalar = 0, physical_scalar = 1)
  @test columns(arrays, SETS.ice, Float64) == 3
end

# ---------------------------------------------------------------- the Langevin models

# The columns held per droplet or ice particle, and per tracer. IFHeun: the state (r, s′), its rate at
# the step's start, the predictor (r, s′), the noise and the predictor's rate: seven. IFEuler has no
# predictor and no second rate: four. The nonstationary model adds the two conditional rates at the
# step's start and the sink formed from them, three; its tracers carry s′, those two rates, the
# predictor's s′ under IFHeun, the noise and the sink.
@testset "the columns a Langevin model holds per particle" begin
  M_tracers = 307
  condensed = (droplets = CondensedPhase(; n = 20e6, r = 5e-6, number_of_particles = SETS.droplets),
               ice = CondensedPhase(; n = 0.1e6, r = 1e-6, number_of_particles = SETS.ice))
  for (scheme, stationary, nonstationary, tracers) in ((IFHeun(), 7, 10, 6), (IFEuler(), 4, 7, 5)), element_type in (Float64, Float32)
    slm = reached(Simulation(StationaryLangevin(; var_s_w = 4e-4, τ_s_w = 60.0, dt = 0.05, integration_scheme = scheme, element_type);
                             conditions, air = GasPhase(; s_w = 0.0), condensed...))
    @test columns(slm, SETS.droplets, element_type) == columns(slm, SETS.ice, element_type) == stationary
    @test sum(sizeof, slm) == sizeof(element_type) * stationary * (SETS.droplets + SETS.ice)                 # and nothing else
    for closure in (ConditionalRatesLinear(), ConditionalRatesKDE())
      nslm = reached(Simulation(NonstationaryLangevin(; τ_s_w = 60.0, τ_ε_s_w = 60.0, closure, dt = 0.05, integration_scheme = scheme, element_type);
                                conditions, air = GasPhase(; s_w = 0.0, var_s_w = 4e-4, number_of_tracers = M_tracers), condensed...))
      @test columns(nslm, SETS.droplets, element_type) == columns(nslm, SETS.ice, element_type) == nonstationary
      @test columns(nslm, M_tracers, element_type) == tracers
      @test sum(sizeof, nslm) == sizeof(element_type) * (nonstationary * (SETS.droplets + SETS.ice) + tracers * M_tracers)
    end
  end
end

@testset "a parcel holds no array" begin
  parcel = Simulation(ParcelModel(); conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6),
                      ice = CondensedPhase(; n = 0.1e6, r = 1e-6))
  @test isempty(reached(parcel))
end

end # module TestMemoryAudit
