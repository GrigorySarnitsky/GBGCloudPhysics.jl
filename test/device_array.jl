# The array type of a working GPU in the active environment, or `nothing`. Included by the tests that
# run on a GPU, at their top level: a package loaded inside a function is invisible to it.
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
