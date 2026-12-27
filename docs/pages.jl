# The pages of the documentation, for the site of CTQuantum.jl (make.jl) and for another site that shows them, as that of
# OptimalControl.jl: a package is installed with its folder docs, so that site takes the pages of the version it uses,
# without a copy to maintain. In its make.jl:
#
#     import CTQuantum                     # not `using`: its names can be those of the other package
#     include(joinpath(pkgdir(CTQuantum), "docs", "pages.jl"))
#     quantum = QuantumPages.write_pages(joinpath(@__DIR__, "src"); folder = "quantum", load = "OptimalControl.quOC")
#     makedocs(; pages = [..., "Quantum" => quantum], ...)
#
# It needs Literate in its environment, the component QuantumGallery in its theme (docs/src/components, copied there by
# `write_pages`), and the packages that the pages load: MadNLP, Mooncake, NLPModelsIpopt and Plots.
module QuantumPages

using CTQuantum, Literate, TOML, Printf

export write_pages

include("illustrations.jl")
using .Illustrations

const RESULTS = joinpath(@__DIR__, "results")
const REPO = "github.com/control-toolbox/CTQuantum.jl"

# the devices on which an example was run, and the figures of the last one, whose variable is shown too: the figure
# NAME-DEVICE-k.svg of the results is NAME-k.svg on the site, and NAME.svg is the first one
devices(name) = [d for d in ("cpu", "gpu") if isfile(joinpath(RESULTS, "$name-$d.toml"))]
figures(name) = isempty(devices(name)) ? Pair{String,String}[] :
    [f => (k == 1 ? "$name.svg" : "$name-$k.svg") for k in 1:9 for f in ("$name-$(last(devices(name)))-$k.svg",) if isfile(joinpath(RESULTS, f))]
# the figure of the amplitude, for the examples whose controls are limited by a disk
amplitude(name) = isempty(devices(name)) ? Pair{String,String}[] :
    [f => "$name-amplitude.svg" for f in ("$name-$(last(devices(name)))-amplitude.svg",) if isfile(joinpath(RESULTS, f))]
# what it shows, from the table [amplitude] of the result
function activity(a)
    limit, share = @sprintf("%g", a["limit"]), a["active"]
    share == 0 && return "The constraint is not active in this solution: the amplitude is at most $(@sprintf("%.2f", a["max"])), below its limit $limit."
    share == 1 && return "The constraint is active on the whole time interval: the amplitude is within 1 % of its limit, $limit, at every time."
    return "The constraint is active $(share >= 0.95 ? "almost everywhere" : "on a part of the time only"): $(@sprintf("%.1f", 100share)) % of the values are within 1 % of the limit, $limit, and the smallest is $(@sprintf("%.2f", a["min"]))."
end
# a small cost as a power of ten, a time or an energy with its digits
cost(x) = abs(x) < 1e-2 ? @sprintf("%.1e", x) : @sprintf("%.5g", x)

# The statement of the problem, before the first block of code: the illustration (illustrations.jl), then the text of
# docs/problems/NAME.md. The image is in raw HTML, with a real `alt`, so that the dark theme does not invert it.
function with_problem(name, page)
    text = read(joinpath(@__DIR__, "problems", "$name.md"), String)
    image = "```@raw html\n<img class=\"oc-illustration\" src=\"./$name-problem.svg\" alt=\"Illustration of the problem: $(title(name))\" />\n```"
    k = findfirst(r"^`{3,}julia"m, page)
    k === nothing && error("no code in the page $name")
    return page[1:prevind(page, first(k))] * "## The problem\n\n$image\n\n$text\n## The program\n\n" * page[first(k):end]
end

# the model as Julia displays it
function model(name)
    file = joinpath(RESULTS, "$name-model.txt")
    return isfile(file) ? "\n## The model\n\nWhat Julia displays for `qu`: the sites, and the terms of the Hamiltonian found by the modeller, each on its own sites.\n\n```text\n$(read(file, String))\n```\n" : ""
end

# the pages of the gallery: the script, then its results on each device
duration(t) = t < 120 ? @sprintf("%.1f s", t) : t < 7200 ? @sprintf("%.0f min", t / 60) : @sprintf("%.1f h", t / 3600)
found(v) = length(v) == 1 ? string(round(only(v); digits = 3)) : "[" * join(round.(v; digits = 3), ", ") * "]"
# a second result, after that of the page: the same example with other sizes (SIZES of examples/gallery/run.jl), or a larger
# problem of the same kind, with a program of its own, shown before the result
program(name) = "```julia\n" * strip(read(joinpath(@__DIR__, "..", "examples", "gallery", "$name.jl"), String)) * "\n```"
const AGAIN = Dict(
    "minimum-time" => ("minimum-time-eight", "With eight spins", """
        The same transfer along a chain of eight spins: dimension 256, 16 controls and, with 200 intervals, 1600 disk constraints. The
        first solve, in the fixed time 32, starts from `seed = 2`; the final time is then free in ``[1, 50]``.

        $(program("minimum-time-eight"))

        At this size the solver needs many iterations to meet its tolerance: the program loosens it to `tol = 1e-6`, the largest allowed,
        and raises `max_iter`. The final time falls from 32 to 5.610, and the amplitude of the controls is at its limit almost everywhere.
        Only this start was tried with this program: the time found is a local minimum, and another start or the other solver can end
        at another one."""),
    "heisenberg" => ("heisenberg-ten", "With ten spins", "The same program with `p, tf, N = 10, 20, 400`: dimension 1024, and 20 controls."),
    "ground-state" => ("ground-state-ten", "With ten spins", """
        The same program with `p, tf, N = 10, 4, 100`: dimension 1024, 20 controls, and 1000 disk constraints. The initial energy is
        ``-2.25``, and the ground state has ``-4.2580``. The energy reached depends on the start. Three were tried, and all converge: `seed = 2`,
        shown here, gives the lowest energy, ``-3.8233``, against ``-3.8093`` for `seed = 1`, the default, and ``-3.8086`` for `seed = 3`."""),
    "eight-spins" => ("eight-spins-time", "In minimum time", """
        The same gate, now in minimum time: the final time is a variable and the cost, and the infidelity becomes a constraint,
        at most ``10^{-3}``. The controls that made the target take the time 20; the first solve, in this time from `seed = 3`, gives the start.

        $(program("eight-spins-time"))

        As for the transfer in minimum time on eight spins, the program loosens the tolerance to `tol = 1e-6`, the largest allowed, and
        raises `max_iter`: with `max_iter = 40_000`, the solve stopped at its limit with the same time to six digits. The final time is
        19.854, 0.7 % below that of the known controls: in this problem, these controls are already close to a minimum time. The bounds
        are reached on a few intervals only, 12 of the 3200 values being above 0.99 in absolute value. Only this start was tried with
        this program."""),
    "detuning" => ("detuning-seven", "With seven nuclei", """
        The same two unknowns with seven nuclear spins in place of two: dimension 384, a final time 50 and 1000 intervals. The target is
        now made with ``\\delta = 0`` and ``\\varphi = 0``, and the solve starts from `v0 = [0.3, 1.0]`.

        $(program("detuning-seven"))

        This problem needs the option `vscale`, the scale of the variables. With the default, `vscale = 1`, none of the five starts tried
        (`seed = 1, 2, 3, 12, 13`) reaches the gate in 3000 iterations: the infidelity is still above 0.4. With `vscale = 0.03`, starts 2, 3
        and 12 converge, to infidelities below 1e-9, and starts 1 and 13 end on a plateau at 0.125. The result shown is that of start 12."""))
function results(name)
    haskey(AGAIN, name) || return outcome(name)
    other, heading, text = AGAIN[name]
    return outcome(name) * outcome(other; heading = heading, text = text * "\n\n")
end
# how to run the example again, from what examples/gallery/run.jl wrote with the result
function reproduce(p)
    p["clean"] || error("a result of the gallery comes from a modified checkout: run it again from a commit")
    seed = p["seed"] < 0 ? "The start is the one given by `u0` in the program." : "The start is `seed = $(p["seed"])`$(p["seed"] == 1 ? ", the default" : "")."
    project = get(p, "project", "test/gpu")             # the only environment whose manifest is in the repository
    pinned = project == "test/gpu" ? "the manifest of `test/gpu` gives the same versions of all the packages" :
        "install the environment, which has no manifest in the repository: the versions of the other packages can differ"
    apart = get(p, "check_apart", false) ? " At this commit, the file written by the run gives the time of the check (`verification`) apart, and not in `time`; the table has their sum." : ""
    # results from before the check by refinement at every size (no entry `check`): the check was the exact propagation
    haskey(p, "check") || (apart *= " At this commit, the check was an exact propagation of the controls up to dimension 1024; that of the present version takes about three propagations.")
    return """
        **To reproduce this result.** $seed The run was made on $(p["date"]) with Julia $(p["julia"]), $(join(p["versions"], ", ")), on a machine with an $(p["cpu"]), from the commit
        [`$(p["commit"][1:7])`](https://$REPO/tree/$(p["commit"])) of CTQuantum.jl. At the root of this commit, $pinned.$apart

        ```bash
        git checkout $(p["commit"][1:7])
        julia --startup-file=no --project=$project -e 'using Pkg; Pkg.instantiate()'
        $(p["command"])
        ```"""
end
function outcome(name; heading = "Results", text = "")
    rows = [d => TOML.parsefile(joinpath(RESULTS, "$name-$d.toml")) for d in devices(name)]
    isempty(rows) && return "\n## $heading\n\n*To come: this example has not been run yet.*\n"
    io = IOBuffer()
    println(io, "\n## $heading\n\n$text| `device` | Machine | Status | Cost | Cost checked | Iterations | Time | of which the check |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    for (d, r) in rows
        @printf(io, "| `:%s` | %s | `:%s` | %s | %s | %d | %s | %s |\n", d, r["hardware"], r["status"], cost(r["cost"]), cost(r["checked"]), r["iterations"], duration(r["time"]), duration(r["verification"]))
    end
    heading == "Results" && println(io, "\nOn the GPU, the calls are `using CUDA`, then `solve(qu; options..., device = :gpu)`. The cost checked is `infos(sol)[:verification].g_exact`, ",
            "computed by a more accurate propagation of the controls found. This check is a part of the solve, since it decides whether more substeps are needed, so the time includes it. The time is that of a second call, without the compilation. ",
            "Another machine can follow another path: rounding differs, and these problems have many solutions.")
    haskey(last(rows)[2], "provenance") && println(io, "\n", reproduce(last(rows)[2]["provenance"]))
    isempty(last(rows)[2]["v"]) || println(io, "\nThe variable found: `variable(sol) = ", found(last(rows)[2]["v"]), "`.")
    isempty(figures(name)) && return String(take!(io))
    foreach(f -> println(io, "\n![The controls found, constant on each interval of the grid.]($(last(f)))"), figures(name))
    println(io, "\n*The controls found, in the units of the model: they are constant on each interval of the grid.*")
    for (_, svg) in amplitude(name)
        println(io, "\n![The amplitude of the controls against the time, and its limit.]($svg)\n\n*The amplitude of each pair of controls, ``\\sqrt{u_1^2 + u_2^2}`` for the first one, and its limit (dashed). ",
                activity(last(rows)[2]["amplitude"]), "*")
    end
    return String(take!(io))
end
const GALLERY = ["two-spins", "minimum-time", "transmons", "nv-centre", "detuning", "heisenberg", "multi-nvc", "cavity", "ground-state", "eight-spins", "large-register", "transmon-chain", "hadamard"]
# the links to the previous and the next example, at the bottom of each page, with the titles of their scripts
title(name) = strip(chopprefix(readline(joinpath(@__DIR__, "..", "examples", "gallery", name * ".jl")), "# #"))
function neighbours(name)
    k = findfirst(==(name), GALLERY)
    links = String[]
    k > 1 && push!(links, "← Previous: [$(title(GALLERY[k-1]))]($(GALLERY[k-1]).md)")
    push!(links, "[All the examples](@ref quoc-examples-gallery)")
    k < length(GALLERY) && push!(links, "Next: [$(title(GALLERY[k+1]))]($(GALLERY[k+1]).md) →")
    return "\n---\n\n" * join(links, " · ") * "\n"
end

# The pages in the order of the menu, without the home page and the installation, which are those of each site
const MENU = ["Tutorial" => "getting-started/tutorial.md", "Examples" => "examples/gallery.md", "Defining a problem" => "problem.md",
              "Solve" => "solve/overview.md", "The solution" => "solve/solution.md", "Options" => "solve/options.md", "GPU" => "solve/gpu.md",
              "When a solve fails" => "solve/failures.md", "With an agent" => "solve/agents.md", "Method" => "method.md", "API" => "api.md"]

"""
    write_pages(src; folder = "", load = "CTQuantum") -> pages

Writes the pages in `src/folder`, where `src` is the folder of the sources of a site, and returns those of the menu, as
`makedocs` takes them. With `folder = ""`, for the site of CTQuantum.jl, the pages written by hand are already there, and only
those made from the options and from the examples are written. `load` is what the programs of the pages load, in
`using CTQuantum, MadNLP`; with another name than `CTQuantum`, the names that are not exported are read from `quOC`.
"""
function write_pages(src; folder = "", load = "CTQuantum")
    dest, public, base = joinpath(src, folder), joinpath(src, "public", folder, "gallery"), isempty(folder) ? "" : "/$folder"
    foreach(mkpath, (joinpath(dest, "examples"), joinpath(dest, "solve"), public))
    rename(text) = load == "CTQuantum" ? text :
        replace(text, r"\busing CTQuantum\b(?!\.)" => "using $load", r"\bCTQuantum\.(?!jl\b)" => "quOC.")
    adapt(text) = replace(rename(text), "<QuantumGallery />" => "<QuantumGallery base=\"$base\" />")
    if !isempty(folder)
        for page in last.(MENU)
            page == "solve/options.md" && continue
            mkpath(dirname(joinpath(dest, page)))
            write(joinpath(dest, page), adapt(read(joinpath(@__DIR__, "src", page), String)))
        end
        mkpath(joinpath(src, "components"))
        for file in ("QuantumGallery.vue", "quantum-examples.ts")
            write(joinpath(src, "components", file), read(joinpath(@__DIR__, "src", "components", file)))
        end
    end
    write(joinpath(dest, "solve", "options.md"), adapt(CTQuantum._options_page()))
    for name in GALLERY
        file = joinpath(@__DIR__, "..", "examples", "gallery", name * ".jl")
        Literate.markdown(file, joinpath(dest, "examples"); name, execute = false, flavor = Literate.CommonMarkFlavor(), credit = false,
                          postprocess = s -> adapt(with_problem(name, s) * model(name) * results(name) * neighbours(name)))
        for other in (haskey(AGAIN, name) ? (name, first(AGAIN[name])) : (name,)), (result, svg) in [figures(other); amplitude(other)]
            write(joinpath(dest, "examples", svg), read(joinpath(RESULTS, result)))
        end
        # on the page of the example, and on its card in the gallery
        write(joinpath(public, "$name.svg"), illustration(name))
        write(joinpath(dest, "examples", "$name-problem.svg"), illustration(name))
    end
    return [title => (isempty(folder) ? page : "$folder/$page") for (title, page) in MENU]
end

end
