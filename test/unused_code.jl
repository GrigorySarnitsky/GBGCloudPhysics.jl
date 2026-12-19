# Standalone: needs `HDF5` beside the package (it is a test dependency), as test/checkpoint.jl does,
# so that the extension's code is judged too. The suite includes it.
#
# Code that nothing uses: a function or type no line of the package calls, an argument no method of
# its function reads, a name imported and never used. Each was found here once, left behind when the
# code that used it went (decisions 56, 78), and nothing checked for it (decision 80).
module TestUnusedCode

using GBGCloudPhysics
using HDF5
using Test

const ROOT = pkgdir(GBGCloudPhysics)

function package_modules()
  modules = Module[GBGCloudPhysics]
  for name in names(GBGCloudPhysics; all = true)
    isdefined(GBGCloudPhysics, name) || continue
    x = getfield(GBGCloudPhysics, name)
    x isa Module && parentmodule(x) === GBGCloudPhysics && x !== GBGCloudPhysics && push!(modules, x)
  end
  extension = Base.get_extension(GBGCloudPhysics, :GBGCloudPhysicsHDF5Ext)
  extension === nothing && error("the HDF5 extension did not load: run with `HDF5` in the environment")
  return push!(modules, extension)
end

source_files() = [joinpath(root, file) for dir in ("src", "ext") for (root, _, files) in walkdir(joinpath(ROOT, dir))
                  for file in files if endswith(file, ".jl")]
ours(m::Method) = startswith(String(m.file), ROOT)
escaped(s) = join(c in "\\^\$.|?*+()[]{}!" ? "\\" * c : string(c) for c in s)
word(s) = Regex("(?<![\\w!])" * escaped(s) * "(?![\\w!])")

# The source with its docstrings and comment lines removed: a name a docstring mentions is not used.
function code_lines(file)
  text = replace(read(file, String), r"\"\"\"(?s:.*?)\"\"\"" => "\"\"")
  return [line for line in split(text, '\n') if !startswith(lstrip(line), "#")]
end

# ————————————————————————————————————————————————————————————————————————————————————————————————
# Every function and type the package defines, neither exported nor public, is named somewhere in
# src/ or ext/ other than on the lines that define it.

function uncalled()
  lines = [line for file in source_files() for line in code_lines(file)]
  found = String[]
  for M in package_modules(), name in names(M; all = true)
    s = string(name)
    (startswith(s, "#") || s in ("eval", "include") || isdefined(Base, name)) && continue
    isdefined(M, name) || continue
    x = getfield(M, name)
    (x isa Function || x isa Type) && !(x isa Module) || continue
    (x isa Union || x isa UnionAll && !(Base.unwrap_unionall(x) isa DataType)) && continue   # an alias
    parentmodule(x) === M || continue
    (Base.isexported(M, name) || Base.ispublic(M, name)) && continue
    pattern, e = word(s), escaped(s)
    definition = Regex("^\\s*(function\\s+|(mutable\\s+)?struct\\s+|abstract\\s+type\\s+|const\\s+)" * e * "\\b")
    one_line = Regex("^\\s*" * e * "\\(.*\\)\\s*(where.*)?=[^=]")
    uses = count(line -> occursin(pattern, line) && !occursin(definition, line) && !occursin(one_line, line), lines)
    uses == 0 && push!(found, "$M.$s")
  end
  return sort(found)
end

# ————————————————————————————————————————————————————————————————————————————————————————————————
# Every argument is read by at least one method of its function: a positional argument by its
# position, a keyword by its name. A method with keywords is judged by its body, to which the method
# called only forwards. An argument left unnamed (`::Type`) is dispatch alone and is not judged.

# The arguments kept unread, each with its reason.
const KEPT = Dict(
  ("initial_forcing_state", 3) => "HT's forcing protocol: the domain, for a forcing that needs the grid",
  ("prepare_forcing!", 4) => "HT's forcing protocol: the domain, for a forcing that needs the grid",
  ("fluctuation_transition", 3) => "the time, for mixing parameters that depend on it (ARCHITECTURE §12)",
  ("FixedDomain", "element_type") => "read through its type parameter `T`",
  ("PhaseSample", "element_type") => "read through its type parameter `T`",
)

function unread()
  read_by_any = Dict{Tuple{String, Any}, Bool}()
  where_ = Dict{Tuple{String, Any}, String}()
  seen = Set{Method}()
  for M in package_modules(), name in names(M; all = true)
    isdefined(M, name) || continue
    f = getfield(M, name)
    (f isa Function || f isa Type) || continue
    for m in methods(f)
      (ours(m) && !(m in seen)) || continue
      push!(seen, m)
      owner = string(m.name)
      (startswith(owner, "#") || occursin('#', owner)) && continue      # a body or a closure: judged below
      keywords = Base.kwarg_decl(m)
      if isempty(keywords)
        ci = Base.uncompressed_ast(m)
        slots = [(i - 1, i) for i in 2:m.nargs]
      else
        body = only(methods(Base.bodyfunction(m)))
        ci = Base.uncompressed_ast(body)
        n = length(keywords)
        slots = vcat([(string(keywords[j]), j + 1) for j in 1:n],
                     [(i - 1, n + 1 + i) for i in 2:m.nargs])           # after the keywords, the method's own arguments
      end
      for (key, slot) in slots
        slot <= length(ci.slotnames) || continue
        s = string(ci.slotnames[slot])
        (isempty(s) || startswith(s, "#") || endswith(s, "...")) && continue
        k = (owner, key)
        read_by_any[k] = get(read_by_any, k, false) | (ci.slotflags[slot] & 0x08 != 0)
        get!(where_, k, "`$s` of $owner, $(relpath(String(m.file), ROOT)):$(m.line)")
      end
    end
  end
  unread = sort([where_[k] for (k, read) in read_by_any if !read && !haskey(KEPT, k)])
  stale = sort([string(k) for k in keys(KEPT) if get(read_by_any, k, true)])
  return unread, stale
end

# ————————————————————————————————————————————————————————————————————————————————————————————————
# Every name a `using M: a, b` list brings in is used in its file.

function unused_imports()
  found = String[]
  statement = r"^[ \t]*(?:using|import)[ \t]+[^\n:]+:((?:[^\n]*,[ \t]*(?:#[^\n]*)?\n)*[^\n]*)"m
  for file in source_files()
    text = read(file, String)
    body = join([line for line in split(replace(text, statement => ""), '\n') if !startswith(lstrip(line), "#")], '\n')
    for list in eachmatch(statement, text), item in split(replace(list.captures[1], r"#[^\n]*" => ""), ',')
      name = strip(last(split(strip(item), " as ")))
      isempty(name) && continue
      occursin(word(name), body) || push!(found, "$name in $(relpath(file, ROOT))")
    end
  end
  return sort(found)
end

@testset "unused code" begin
  @testset "every function and type is called" begin
    @test uncalled() == String[]
  end
  @testset "every argument is read by some method" begin
    unread_arguments, stale = unread()
    @test unread_arguments == String[]
    @test stale == String[]                   # an argument kept unread that is now read: drop it from KEPT
  end
  @testset "every imported name is used" begin
    @test unused_imports() == String[]
  end
end

end # module TestUnusedCode
