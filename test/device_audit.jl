# What a direct numerical simulation costs on a GPU, and that a seed means the same there.
#
# The memory the run holds and frees is read off the GPU's own pool, so what a walk through the run
# cannot see would show. The suite's environment has no GPU package: there every part is recorded as
# skipped, never as passed. Run it, after a change to the direct numerical simulation, with
#
#     julia --project=test/gpu -e 'include("test/device_audit.jl")'
#
# The readings of the pool are CUDA's; on another GPU only the seeds are compared.
module TestDeviceAudit

using GBGCloudPhysics
using GBGCloudPhysics.Forcing: prepare_forcing!
using GBGPeriodicFields: field_data, point_positions
using Random
using Test
import GBGCodingTools

include("device_array.jl")
include("held_arrays.jl")

const conditions = Conditions(; p_0 = 700e2, T_0 = 258.15, s_w_0 = 0.0)
const cuda = device_array === nothing || nameof(device_array) !== :CuArray ? nothing : Base.require(Base.identify_package("CUDA"))

domain_of(family, N, T; dealiasing = TwoThirds()) =
  FixedDomain(; grid_points_per_axis = N, side_length = 0.02, dealiasing, element_type = T, array_family = family)
function start(domain; M = 1000, cloud = true, velocity_forcing = VarianceController(), scheme = IFLowStorageRK3(), k = 3)
  dns = DNS(domain; velocity_forcing, k = 4e-3, supersaturation_forcing = VarianceController(), var_s_w = 4e-4,
            field_integration_scheme = scheme, particle_integration_scheme = AB(k), shortened_first_steps = false)
  set(n, r) = CondensedPhase(; n, r, number_of_particles = M)
  particles = cloud ? (droplets = set(20e6, 5e-6), ice = set(0.1e6, 1e-6), tracers = Tracers(; number_of_particles = M)) : (;)
  return Simulation(dns; conditions, air = GasPhase(; s_w = 0.0), particles..., rng = Xoshiro(1))
end

# ---------------------------------------------------------------- one seed, one start

# The positions are drawn on the host and only copied, so they are equal to the bit; the fields and
# the forcing pass through transforms, whose roundoff differs.
function draws(seed, family, T)
  domain = domain_of(family, 32, T)
  sim = Simulation(DNS(domain; velocity_forcing = VarianceController(), k = 4e-3, supersaturation_forcing = VarianceController(), var_s_w = 4e-4);
                   conditions, air = GasPhase(; s_w = 0.0), droplets = CondensedPhase(; n = 20e6, r = 5e-6),
                   tracers = Tracers(; number_of_particles = 64), rng = Xoshiro(seed))
  ou = StochasticOU(domain; forcing_variance = 0.1, correlation_time = 0.5, seed)
  state = initial_forcing_state(ou, sim.state.velocity_spectral, domain)
  foreach(_ -> prepare_forcing!(ou, state, sim.state.velocity_spectral, domain, 1e-2), 1:5)
  return (exact = (; droplets = point_positions(sim.state.droplets.positions), tracers = point_positions(sim.state.tracers.positions)),
          rounded = (; velocity = field_data(sim.state.velocity_spectral), supersaturation = field_data(sim.state.fluct_s_w_spectral),
                       forcing = field_data(state.process)))
end

@testset "one seed gives one start on the CPU and on the GPU, $T" for T in (Float64, Float32)
  GBGCodingTools.TestHarness.seed_parity((seed, family) -> draws(seed, family, T), device_array === nothing ? [Array] : [Array, device_array];
                                         seed = 2026, other_seed = 2126, bound = 8)
end

# ---------------------------------------------------------------- the pool

if cuda === nothing
  @testset "the memory and the readings of a run on a GPU" begin
    @test_skip "no working CUDA GPU"
  end
else

cuda.zeros(Float32, 1)                                     # the pool exists once something is allocated
const POOL = cuda.memory_pool(cuda.device())
used() = Int(cuda.attribute(UInt64, POOL, cuda.MEMPOOL_ATTR_USED_MEM_CURRENT))
peak() = Int(cuda.attribute(UInt64, POOL, cuda.MEMPOOL_ATTR_USED_MEM_HIGH))
reset_peak!() = cuda.attribute!(POOL, cuda.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
settle!() = (cuda.synchronize(); GC.gc(true); cuda.reclaim(); cuda.synchronize())
# The macro is looked up here, where CUDA is known to be loaded.
allocated_on_device(f) = Core.eval(@__MODULE__, :($cuda.@allocated $f()))
held_on_device(x) = sum(sizeof, reached(x; family = device_array); init = 0)

const CONFIGURATIONS = ((name = "the cloud",), (name = "no particles", cloud = false), (name = "phase shifting", dealiasing = PhaseShift()),
                        (name = "five stages", scheme = IFLowStorageRK4()), (name = "random forcing", velocity_forcing = StochasticOU(; correlation_time = 0.1, seed = 1)),
                        (name = "AB(4), many particles", k = 4, M = 100_000))

@testset "a run holds on the GPU what the walk finds, and a step nothing more" begin
  for T in (Float32, Float64), configuration in CONFIGURATIONS
    options = Base.structdiff(configuration, NamedTuple{(:name, :dealiasing)})
    settle!(); before = used()
    sim = start(domain_of(device_array, 64, T; dealiasing = get(configuration, :dealiasing, TwoThirds())); options...)
    foreach(_ -> advance!(sim), 1:4)
    settle!(); held = used() - before
    reset_peak!()
    allocated = allocated_on_device(() -> foreach(_ -> advance!(sim), 1:3))
    cuda.synchronize()
    excess = peak() - before - held
    predicted = held_on_device(sim)
    @info "on the GPU, $(configuration.name), 64³ $T" predicted_MiB = predicted / 2^20 held_MiB = held / 2^20 step_excess_KiB = excess / 2^10 allocated_KiB_per_step = allocated / 3 / 2^10
    @test held ≈ predicted rtol = 0.01
    # What a step allocates is the reductions' working storage, a kilobyte or so each however many
    # numbers they sum: 24 KiB a step with 100 000 particles of each set and with three million.
    @test allocated / 3 <= 32 * 1024
    @test excess <= allocated                              # not yet collected after three steps, and nothing else
    sim = nothing
  end
end

# Garbage on the GPU, in numbers per grid point, as temporary_audit.jl measures it on the host.
@testset "what a call takes on the GPU beyond what it keeps" begin
  function garbage(call)
    call(); settle!(); before = used(); reset_peak!()
    result = call()
    cuda.synchronize(); high = peak() - before
    settle!(); kept = used() - before
    Base.donotdelete(result)
    return high - kept
  end
  for T in (Float32, Float64), N in (64, 128)
    domain = domain_of(device_array, N, T)
    û = start(domain; cloud = false).state.velocity_spectral
    for (name, expected, call) in (("the domain", 2.03, () -> domain_of(device_array, N, T)), ("a run's start", 4, () -> start(domain)),
                                   ("the skewness", 18.3, () -> derivative_skewness(û, domain)), ("the spectrum", 0, () -> energy_spectrum(û, domain)),
                                   ("the dissipation", 0, () -> dissipation(û, domain, 1e-5)))
      measured = garbage(call) / (sizeof(T) * N^3)
      @info "garbage on the GPU, $name, $(N)³ $T" measured expected
      @test measured ≈ expected atol = 0.4
    end
  end
end

end # if cuda

end # module TestDeviceAudit
