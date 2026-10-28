# Synchronize the lifted files in src/dns/ with GBGHomogeneousTurbulence (decision 42).
#
#   julia tools/sync_from_ht.jl [checkout] [--to <commit>] [--output <dir>] [--record]
#
# `checkout` is a git checkout of HT (default: the study clone under inspiration/); `--to` the HT
# commit to synchronize with (default: that checkout's HEAD). Each file in src/dns/UPSTREAM.toml is
# merged three-way with `git merge-file`: ours, against HT at the recorded commit (the base) and at
# the target, both first passed through the manifest's substitutions (the systematic part of the
# lift, so that only our hand-made changes can collide). HT's changes since the base land on our file; where both sides changed the same lines
# the file keeps conflict markers for a hand to resolve, and nothing is recorded until every file is
# clean. With `--output` the merged files are written there instead of in place and nothing is
# recorded — the dry run. After resolving conflict markers by hand, `--record` writes the target
# commit into the manifest without merging again (a second merge from the old base would only
# reopen the same conflicts). The report names each file's state and the number of HT commits taken.
using TOML

const ROOT = normpath(joinpath(@__DIR__, ".."))
const MANIFEST = joinpath(ROOT, "src", "dns", "UPSTREAM.toml")

function parse_args(args)
  checkout = joinpath(ROOT, "inspiration", "Packages", "GBGHomogeneousTurbulence.jl")
  target, output, record = "HEAD", nothing, false
  i = 1
  while i ≤ length(args)
    if args[i] == "--to";         target = args[i + 1]; i += 2
    elseif args[i] == "--output"; output = args[i + 1]; i += 2
    elseif args[i] == "--record"; record = true;        i += 1
    else                          checkout = args[i];   i += 1
    end
  end
  return (; checkout, target, output, record)
end

git(checkout, args...) = read(`git -C $checkout $args`, String)

# HT's text in this package's names: every systematic modification of the lift, in the manifest's
# order, so that only a genuine edit of ours can collide with a change of HT's. A rule's scope is
# "raw" (the whole text), "prose" (the lines of a docstring and the `#` tail of a code line) or
# "code" (what is left of a line) — so a word swept from the prose is never swept from an identifier.
function normalize(text, rules)
  for rule in rules
    if rule.scope == "raw"
      text = replace(text, rule.pair)
      continue
    end
    lines = split(text, "\n"; keepempty = true)
    in_docstring = false
    for (i, line) in enumerate(lines)
      if in_docstring
        code, prose = "", line
        occursin("\"\"\"", line) && (in_docstring = false)
      elseif startswith(lstrip(line), "\"\"\"")
        code, prose = "", line
        in_docstring = count("\"\"\"", line) == 1
      else
        at = findfirst('#', line)
        code, prose = at === nothing ? (line, "") : (line[1:prevind(line, at)], line[at:end])
      end
      rule.scope == "prose" ? (prose = replace(prose, rule.pair)) : (code = replace(code, rule.pair))
      lines[i] = code * prose
    end
    text = join(lines, "\n")
  end
  return text
end

function main(args)
  (; checkout, target, output, record) = parse_args(args)
  isdir(joinpath(checkout, ".git")) || error("$checkout is not a git checkout of GBGHomogeneousTurbulence")
  manifest = TOML.parsefile(MANIFEST)
  base = manifest["commit"]
  substitutions = [(; pair = Regex(r["from"]) => SubstitutionString(r["to"]), scope = get(r, "scope", "raw"))
                   for r in get(manifest, "substitutions", [])]
  target = strip(git(checkout, "rev-parse", target))
  behind = parse(Int, strip(git(checkout, "rev-list", "--count", "$base..$target")))
  println("base $(base[1:8]) → target $(target[1:8]): $behind HT commits to take")
  if record
    for ours in keys(manifest["files"])
      occursin(r"^<<<<<<< "m, read(joinpath(ROOT, "src", ours), String)) &&
        error("src/$ours still carries conflict markers; nothing recorded")
    end
    write(MANIFEST, replace(read(MANIFEST, String), r"^commit = .*$"m => "commit = \"$target\""))
    println("UPSTREAM.toml now records $(target[1:8])")
    return 0
  end
  behind == 0 && return 0
  conflicted = String[]
  for (ours, theirs) in manifest["files"]
    ours_path = joinpath(ROOT, "src", ours)
    base_text = normalize(git(checkout, "show", "$base:src/$theirs"), substitutions)
    target_text = normalize(git(checkout, "show", "$target:src/$theirs"), substitutions)
    mktempdir() do dir
      base_file, target_file = joinpath(dir, "base.jl"), joinpath(dir, "target.jl")
      write(base_file, base_text); write(target_file, target_text)
      merged = output === nothing ? ours_path : (mkpath(joinpath(output, dirname(ours))); joinpath(output, ours))
      output === nothing || cp(ours_path, merged; force = true)
      # merge-file exits with the number of conflicts (capped at 127), 0 when clean.
      status = run(ignorestatus(`git merge-file -L ours -L "HT $(base[1:8])" -L "HT $(target[1:8])" $merged $base_file $target_file`))
      state = status.exitcode == 0 ? "clean" : "$(status.exitcode) conflict(s)"
      status.exitcode == 0 || push!(conflicted, ours)
      # `git diff --no-index` exits 1 whenever the files differ, which is the expected case.
      numstat = read(ignorestatus(`git diff --no-index --numstat -- $base_file $target_file`), String)
      added, removed = isempty(strip(numstat)) ? (0, 0) : parse.(Int, split(numstat)[1:2])
      println(rpad(ours, 26), rpad(state, 16), "HT: +$added −$removed lines since the base")
    end
  end
  if output !== nothing
    println("dry run: merged files under $output; UPSTREAM.toml not touched")
  elseif isempty(conflicted)
    text = replace(read(MANIFEST, String), r"^commit = .*$"m => "commit = \"$target\"")
    write(MANIFEST, text)
    println("every file clean; UPSTREAM.toml now records $(target[1:8])")
  else
    println("conflict markers in: ", join(conflicted, ", "), " — resolve them, then `--record` the commit")
    return 1
  end
  return 0
end

exit(main(ARGS))
