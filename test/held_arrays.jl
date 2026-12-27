# Which arrays an object holds. Included by the tests that account for memory.

# Every array of numbers of the type `family` that `x` reaches through fields, tuples and arrays of
# arrays, each storage once, leaving out the storage any of `shared` reaches.
function reached(x, shared = (); family = Array)
  found, seen = AbstractArray[], Set{UInt}()
  first_visit(key) = !(key in seen) && (push!(seen, key); true)
  function walk(x)
    x isa Union{Number, Symbol, AbstractString, Module, Type, Nothing, Random.AbstractRNG} && return
    if x isa family && isbitstype(eltype(x))
      isempty(x) || !first_visit(UInt(pointer(x))) || push!(found, x)
    elseif x isa Array
      isbitstype(eltype(x)) || !first_visit(objectid(x)) || foreach(i -> isassigned(x, i) && walk(x[i]), eachindex(x))
    elseif isstructtype(typeof(x))
      ismutable(x) && !first_visit(objectid(x)) && return
      foreach(name -> isdefined(x, name) && walk(getfield(x, name)), fieldnames(typeof(x)))
    end
    return
  end
  foreach(walk, shared)
  empty!(found)
  walk(x)
  return found
end
