# An array family that counts. `Counted` is a plain array whose element reads and writes are counted,
# and the transform plans made for it count their transforms, so a `FixedDomain` built with
# `array_family = Counted` runs the package's own code on storage that says how often it was touched.
# Included, inside a module of its own, by the tests that measure a step's work.
module CountedArrays

using LinearAlgebra
import GBGPeriodicFields

# What the field library itself uses, reached through it: the backend a kernel runs on, the atomic
# update its scatter accumulates with, and the transform planner.
const KernelAbstractions = GBGPeriodicFields.Interpolation.KernelAbstractions
const Atomix = GBGPeriodicFields.Interpolation.Atomix
const FFTW = GBGPeriodicFields.Fields.FFTW

struct Counted{T, N} <: AbstractArray{T, N}
  data::Array{T, N}
  reads::Threads.Atomic{Int}
  writes::Threads.Atomic{Int}
end
Counted(a::Array) = Counted(a, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))
Counted(a::AbstractArray) = Counted(Array(a))
Counted{T}(::UndefInitializer, dims::Int...) where {T} = Counted(Array{T}(undef, dims...))
Counted{T}(::UndefInitializer, dims::Tuple) where {T} = Counted(Array{T}(undef, dims))
Counted{T, N}(::UndefInitializer, dims...) where {T, N} = Counted(Array{T, N}(undef, dims...))

Base.size(a::Counted) = size(a.data)
Base.IndexStyle(::Type{<:Counted}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(a::Counted, i::Int) = (Threads.atomic_add!(a.reads, 1); a.data[i])
Base.@propagate_inbounds Base.setindex!(a::Counted, value, i::Int) = (Threads.atomic_add!(a.writes, 1); a.data[i] = value; a)
Base.similar(::Counted, ::Type{T}, dims::Dims) where {T} = Counted{T}(undef, dims)
Base.dataids(a::Counted) = Base.dataids(a.data)

KernelAbstractions.get_backend(::Counted) = KernelAbstractions.CPU()

# The scatter's atomic `a[i] += x` reads the entry and writes it.
@inline function Atomix.modify!(ref::Atomix.Internal.IndexableRef{<:Counted}, op::OP, x, order) where {OP}
  Threads.atomic_add!(ref.data.reads, 1)
  Threads.atomic_add!(ref.data.writes, 1)
  return Atomix.modify!(Atomix.Internal.referenceable(ref.data.data)[ref.indices...], op, x, order)
end

# A transform of one component reads its source once and writes its destination once.
const TRANSFORMS = Threads.Atomic{Int}(0)
struct CountedPlan{P}
  plan::P
end
FFTW.AbstractFFTs.plan_rfft(a::Counted, region; kw...) = CountedPlan(FFTW.plan_rfft(a.data, region; kw...))
FFTW.AbstractFFTs.plan_irfft(a::Counted, n::Integer, region; kw...) = CountedPlan(FFTW.plan_irfft(a.data, n, region; kw...))
_plain(a::Counted) = a.data
_plain(a::SubArray) = view(_plain(parent(a)), parentindices(a)...)
_counted(a::Counted) = a
_counted(a::SubArray) = _counted(parent(a))
function LinearAlgebra.mul!(y::AbstractArray, p::CountedPlan, x::AbstractArray)
  mul!(_plain(y), p.plan, _plain(x))
  Threads.atomic_add!(TRANSFORMS, 1)
  Threads.atomic_add!(_counted(x).reads, length(x))
  Threads.atomic_add!(_counted(y).writes, length(y))
  return y
end

# The reads and writes of an array since `reset!`, in units of its own length.
reset!(a::Counted) = (a.reads[] = 0; a.writes[] = 0; a)
traffic(a::Counted) = (reads = a.reads[] / length(a), writes = a.writes[] / length(a))

end # module CountedArrays
