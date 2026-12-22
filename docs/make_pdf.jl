# Build the documentation as one PDF, on demand: `julia --project=docs docs/make_pdf.jl`.
# The PDF lands in docs/build-pdf/. Nothing calls this script: the site build and the push hook use
# docs/make.jl alone.
#
# The modules, the page list and the setup are read from docs/make.jl rather than repeated here, so a
# page added to the site reaches the PDF without a second edit. The PDF leaves out the decision log,
# §13 of the Architecture page: it is append-only history, and stays on the website.
#
# After GBGHomogeneousTurbulence's docs/make_pdf.jl, whose decision log is a page of its own.

using Documenter

const DOCS = @__DIR__
const SITE_SCRIPT = joinpath(DOCS, "make.jl")
const DECISION_LOG_URL = "https://grigorysarnitsky.github.io/GBGCloudPhysics.jl/dev/architecture/#13.-Decision-log"


# ---- what docs/make.jl sets up -------------------------------------------------------------------

# Run every top-level statement of docs/make.jl except its two builds, and keep the arguments of its
# makedocs call.
iscall(ex, name) = ex isa Expr && ex.head === :call &&
                   (ex.args[1] === name || (ex.args[1] isa Expr && ex.args[1].head === :. &&
                                            ex.args[1].args[end] == QuoteNode(name)))

site_arguments = Dict{Symbol,Any}()
for ex in Meta.parseall(read(SITE_SCRIPT, String); filename = SITE_SCRIPT).args
  if iscall(ex, :makedocs)
    for arg in ex.args[2:end]
      arguments = arg isa Expr && arg.head === :parameters ? arg.args : [arg]
      for kw in arguments
        kw isa Expr && kw.head === :kw && (site_arguments[kw.args[1]] = kw.args[2])
      end
    end
  elseif !iscall(ex, :deploydocs)
    Core.eval(Main, ex)
  end
end
for name in (:sitename, :modules, :pages)
  haskey(site_arguments, name) || error("docs/make.jl: its makedocs call has no `$name` to reuse")
end

# The decision log of the Architecture page gives way to a link to the website. The page is the
# build-time copy docs/make.jl writes, regenerated at every build and restored below.
let path = joinpath(DOCS, "src", "architecture.md")
  text = read(path, String)
  log  = findfirst(r"^## 13\. Decision log$"m, text)
  next = findfirst(r"^## 14\. "m, text)
  (log === nothing || next === nothing) &&
    error("docs/ARCHITECTURE.md: the decision log is no longer §13, before §14; update docs/make_pdf.jl")
  write(path, text[1:last(log)] * "\n\nThe decision log is on the [website]($DECISION_LOG_URL).\n\n" *
              text[first(next):end])
end


# ---- links to a whole page -----------------------------------------------------------------------

# Documenter's LaTeX writer turns a link to a whole page into \href{page.md}, a link to a file that
# leads nowhere in a PDF. Point it at the page's first heading instead, which the writer labels.
const LaTeXWriter = Documenter.LaTeXWriter
function LaTeXWriter.latex(io::LaTeXWriter.Context, node::Documenter.MarkdownAST.Node,
                           link::Documenter.PageLink)
  io.in_header && return LaTeXWriter.latex(io, node.children)
  fragment = link.fragment
  if isempty(fragment)
    for child in link.page.mdast.children
      if child.element isa Documenter.AnchoredHeader
        fragment = Documenter.anchor_label(child.element.anchor)
        break
      end
    end
  end
  if isempty(fragment)
    LaTeXWriter.wrapinline(() -> LaTeXWriter.latexesc(io, Documenter.pagekey(io.doc, link.page)), io, "href")
  else
    LaTeXWriter.wrapinline(() -> LaTeXWriter._print(io, LaTeXWriter._hash(fragment)), io, "hyperlinkref")
  end
  LaTeXWriter._print(io, "{")
  LaTeXWriter.latex(io, node.children)
  LaTeXWriter._print(io, "}")
  return
end


# ---- SVG figures ---------------------------------------------------------------------------------

# LaTeX reads no SVG: a figure in it is converted to PDF, still a vector drawing, with Inkscape. The
# writer runs in a temporary copy of the build, so the converted file never reaches the repository.
Sys.which("inkscape") === nothing && error("docs/make_pdf.jl converts the SVG figures with Inkscape, which is not installed")
function LaTeXWriter.latex(io::LaTeXWriter.Context, node::Documenter.MarkdownAST.Node,
                           image::Documenter.LocalImage)
  path = replace(image.path, "\\" => "/")
  if endswith(path, ".svg")
    drawing = path
    path = replace(path, r"\.svg$" => ".pdf")
    run(pipeline(`inkscape $drawing --export-type=pdf --export-filename=$path`; stdout = devnull, stderr = devnull))
  end
  LaTeXWriter.wrapblock(io, "figure") do
    LaTeXWriter._println(io, "\\centering")
    LaTeXWriter.wrapinline(io, "includegraphics[max width=\\linewidth]") do
      LaTeXWriter._print(io, path)
    end
    LaTeXWriter._println(io)
    LaTeXWriter.wrapinline(() -> LaTeXWriter.latex(io, node.children), io, "caption")
    LaTeXWriter._println(io)
  end
  return
end


# ---- the build -----------------------------------------------------------------------------------

try
  makedocs(;
    root      = DOCS,
    build     = joinpath(DOCS, "build-pdf"),
    sitename  = Core.eval(Main, site_arguments[:sitename]),
    modules   = Core.eval(Main, site_arguments[:modules]),
    pages     = Core.eval(Main, site_arguments[:pages]),
    format    = Documenter.LaTeX(platform = "native"),
    remotes   = nothing,
    checkdocs = :none,   # the site build checks the docstrings; this one only typesets them
    doctest   = false,
    warnonly  = true,    # the site build is the one that must be clean
  )
finally
  copy_rationale_pages()               # the Architecture page whole again, as docs/make.jl leaves it
end
