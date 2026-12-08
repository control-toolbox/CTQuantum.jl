# The documentation, from the root of the repository:
#
#     julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#     julia --project=docs docs/make.jl
#
# The site is in docs/build/1. The pages on `solve` and the tutorial run their code. The examples of the gallery do not: they
# need a GPU or a long time. Their results are in docs/results, written by examples/gallery/run.jl.
using Documenter, DocumenterVitepress, Literate, TOML, Printf
using quOC, Plots

const SRC = joinpath(@__DIR__, "src")
const RESULTS = joinpath(@__DIR__, "results")
const REPO = "github.com/control-toolbox/quOC.jl"

# only SVG figures
Base.showable(::MIME"image/png", ::Plots.Plot) = false

# the page of the options, from `option_table()`
write(joinpath(SRC, "solve", "options.md"), quOC._options_page())

# the pages of the gallery: the script, then its results on each device
duration(t) = t < 120 ? @sprintf("%.1f s", t) : t < 7200 ? @sprintf("%.0f min", t / 60) : @sprintf("%.1f h", t / 3600)
function results(name)
    rows = [d => TOML.parsefile(joinpath(RESULTS, "$name-$d.toml")) for d in ("cpu", "gpu") if isfile(joinpath(RESULTS, "$name-$d.toml"))]
    isempty(rows) && return "\n## Results\n\n*To come: this example has not been run yet.*\n"
    io = IOBuffer()
    println(io, "\n## Results\n\n| `device` | Machine | Status | Cost | Cost checked | Iterations | Time |\n| --- | --- | --- | --- | --- | --- | --- |")
    for (d, r) in rows
        @printf(io, "| `:%s` | %s | `:%s` | %.1e | %.1e | %d | %s |\n", d, r["hardware"], r["status"], r["cost"], r["checked"], r["iterations"], duration(r["time"]))
    end
    println(io, "\nOn the GPU, the calls are `using CUDA`, then `solve(qu; options..., device = :gpu)`. The cost checked is `r.verification.g_exact`, ",
            "computed by a more accurate propagation of the controls found. The time is that of a second call, without the compilation. ",
            "Another machine can follow another path: rounding differs, and these problems have many solutions.")
    isfile(joinpath(RESULTS, "$name.svg")) || return String(take!(io))
    println(io, "\n![The controls found, constant on each interval of the grid.](/gallery/$name.svg)")
    println(io, "\n*The controls found, in the units of the model: they are constant on each interval of the grid.*")
    return String(take!(io))
end
const PUBLIC = joinpath(SRC, "public")
mkpath(joinpath(PUBLIC, "gallery"))
const GALLERY = ["two-spins", "nv-centre", "transmons", "detuning", "large-register", "heisenberg"]
for name in GALLERY
    file = joinpath(@__DIR__, "..", "examples", "gallery", name * ".jl")
    Literate.markdown(file, joinpath(SRC, "examples"); name, execute = false, flavor = Literate.CommonMarkFlavor(), credit = false,
                      postprocess = s -> s * results(name))
    svg = joinpath(RESULTS, name * ".svg")
    isfile(svg) && cp(svg, joinpath(PUBLIC, "gallery", name * ".svg"); force = true)
end
for logo in ("logo.svg", "logo-dark.svg")
    cp(joinpath(SRC, "assets", logo), joinpath(PUBLIC, logo); force = true)
end

# No deployment while the repository is private: the site is built, and the CI keeps it as an artifact of the run
makedocs(;
    sitename = "quOC.jl", modules = [quOC], checkdocs = :exports, remotes = nothing,
    format = DocumenterVitepress.MarkdownVitepress(; repo = REPO, devbranch = "main", devurl = "dev", sidebar_drawer = true,
                                                   deploy_decision = Documenter.DeployDecision(; all_ok = true, branch = "gh-pages",
                                                                                               is_preview = false, repo = REPO, subfolder = get(ENV, "QUOC_DOCS_BASE", ""))),
    pages = [
        "Getting started" => ["Installation" => "getting-started/installation.md", "Tutorial" => "getting-started/tutorial.md",
                              "Examples" => "examples/gallery.md"],
        "Modelling" => ["Defining a problem" => "problem.md"],
        "Solve" => ["Overview" => "solve/overview.md", "Options" => "solve/options.md", "GPU" => "solve/gpu.md",
                    "When a solve fails" => "solve/failures.md", "With an agent" => "solve/agents.md"],
        "Reference" => ["Method" => "method.md", "API" => "api.md"],
    ])
