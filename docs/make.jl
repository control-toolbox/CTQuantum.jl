# The documentation, from the root of the repository:
#
#     julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
#     julia --startup-file=no --project=docs docs/make.jl
#
# The site is in docs/build/1; to read it: python3 docs/serve.py, then http://localhost:8000. The pages on `solve` and the
# tutorial run their code. The examples of the gallery do not: they need a GPU or a long time. Their results are in
# docs/results, written by examples/gallery/run.jl. The pages are made by pages.jl, which another site can use too.
using Documenter, DocumenterVitepress
using CTQuantum, MadNLP, Mooncake, NLPModelsIpopt, Plots

include("pages.jl")

const REPO = "github.com/control-toolbox/CTQuantum.jl"
const PLOTS_EXT = Base.get_extension(CTQuantum, :CTQuantumPlotsExt)   # it has the help text of `plot`

# only SVG figures
Base.showable(::MIME"image/png", ::Plots.Plot) = false

const PAGES = Dict(last(p) => p for p in QuantumPages.write_pages(joinpath(@__DIR__, "src")))

# where the site is deployed, decided once: a pull request deploys its preview only with the label
# `documentation push preview`, which sets DOCUMENTER_PUSH_PREVIEW (CTActions)
const PUSH_PREVIEW = get(ENV, "DOCUMENTER_PUSH_PREVIEW", "false") == "true"
const DECISION = Documenter.deploy_folder(Documenter.auto_detect_deploy_system(); repo = REPO, devbranch = "main", devurl = "dev",
                                          push_preview = PUSH_PREVIEW)

makedocs(;
    sitename = "quOC", modules = [CTQuantum, PLOTS_EXT], checkdocs = :exports, checkdocs_ignored_modules = [CTQuantum.Layers, PLOTS_EXT], remotes = nothing,
    format = DocumenterVitepress.MarkdownVitepress(; repo = REPO, devbranch = "main", devurl = "dev", sidebar_drawer = true,
                                                   deploy_decision = DECISION),
    pages = [
        "Getting started" => ["Installation" => "getting-started/installation.md", PAGES["getting-started/tutorial.md"], PAGES["examples/gallery.md"]],
        "Modelling" => [PAGES["problem.md"]],
        "Solve" => ["Overview" => "solve/overview.md", (PAGES["solve/$p.md"] for p in ("solution", "options", "gpu", "failures", "agents"))...],
        "Reference" => [PAGES["method.md"], PAGES["api.md"]],
    ])

if DECISION.all_ok && isfile(joinpath(@__DIR__, "build", "bases.txt"))
    DocumenterVitepress.deploydocs(; repo = REPO * ".git", devbranch = "main", push_preview = PUSH_PREVIEW)
else
    @info "The site is not deployed"
end
