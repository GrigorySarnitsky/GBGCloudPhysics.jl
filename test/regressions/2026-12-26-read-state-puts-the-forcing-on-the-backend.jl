# Witness: `read_state` returns the state of a random forcing on the domain's backend, so that a run
# continues from the state read, on a GPU as on the CPU.
#
# Found by following GBGHomogeneousTurbulence 0.4.0 (HT `4974868d`, 2026-12-25): the process of a
# `StochasticOU` came back in host memory whatever backend the domain lives on, and `Simulation`
# refused the state on a GPU, blaming the forcing. The oracle is the uninterrupted run, bit for bit.
# A state that does live on another backend is refused for that reason.
#
# A GPU is hardware: without a working one the GPU half is recorded as a skip, never as a pass.
#
# Standalone: `julia --project=. -e 'include("test/regressions/2026-12-26-read-state-puts-the-forcing-on-the-backend.jl")'`,
# in an environment with `HDF5`, and `CUDA` or `AMDGPU` for the GPU half.
module Regression_2026_12_26_ReadStatePutsTheForcingOnTheBackend

using GBGCloudPhysics
using GBGPeriodicFields: field_data
using HDF5, Random, Test

# Found when the file is included: a package loaded inside a function is invisible to it.
const device_array = let found = nothing
  for (package, array) in (("CUDA", :CuArray), ("AMDGPU", :ROCArray))
    id = Base.identify_package(package)
    id === nothing && continue
    loaded = try Base.require(id) catch; nothing end
    loaded === nothing && continue
    working = try Base.invokelatest(getproperty(loaded, :functional)) catch; false end
    working && (found = getproperty(loaded, array); break)
  end
  found
end

const conditions = Conditions(; p_0 = 800e2, T_0 = 263.15, s_w_0 = 0.0)
make_domain(array_family) = FixedDomain(; grid_points_per_axis = 16, side_length = 0.02, dealiasing = TwoThirds(),
                                        element_type = Float64, array_family)
make_model(domain) =
  DNS(domain; k = 1e-4, var_s_w = 1e-6,
      velocity_forcing = StochasticOU(domain; forcing_variance = 1e-4, correlation_time = 0.5, seed = 2),
      supersaturation_forcing = StochasticOU(domain; forcing_variance = 1e-6, correlation_time = 0.5, seed = 3))
start(domain) = Simulation(make_model(domain); conditions, air = GasPhase(; s_w = 0.0), rng = Xoshiro(4))

function written_and_read(state, domain)
  path = tempname() * ".h5"
  h5open(file -> write_state(file, "s", state), path, "w")
  back = h5open(file -> read_state(file, "s", domain), path)
  rm(path)
  return back
end

host(field) = Array(field_data(field))

function continues_to_the_bit(array_family)
  domain = make_domain(array_family)
  uninterrupted = start(domain)
  for _ in 1:3
    advance!(uninterrupted; dt = 0.01)
  end
  continued = Simulation(make_model(domain); conditions, state = written_and_read(uninterrupted.state, domain), rng = Xoshiro(5))
  for _ in 1:3
    advance!(uninterrupted; dt = 0.01)
    advance!(continued; dt = 0.01)
  end
  a, b = uninterrupted.state, continued.state
  return host(a.velocity_spectral) == host(b.velocity_spectral) &&
         host(a.fluct_s_w_spectral) == host(b.fluct_s_w_spectral) &&
         host(a.velocity_forcing_state.process) == host(b.velocity_forcing_state.process) &&
         host(a.supersaturation_forcing_state.process) == host(b.supersaturation_forcing_state.process)
end

@testset "a run continues from a state read back, its forcings included" begin
  @test continues_to_the_bit(Array)
  device_array === nothing ? (@test_skip "no working GPU") : @test continues_to_the_bit(device_array)
end

@testset "a forcing's state on another backend is refused for that reason" begin
  if device_array === nothing
    @test_skip "no working GPU"
  else
    domain = make_domain(device_array)
    state = start(domain).state
    mixed = DNSState(state.velocity_spectral, state.fluct_s_w_spectral, start(make_domain(Array)).state.velocity_forcing_state,
                     state.supersaturation_forcing_state, nothing, nothing, nothing, state.mean_s_w, state.h, state.u_vert)
    refusal = try Simulation(make_model(domain); conditions, state = mixed); nothing catch e; e end
    @test refusal isa ArgumentError && occursin("storage backend", refusal.msg)
  end
end

end
