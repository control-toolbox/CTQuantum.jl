# The table of the benchmark runs, dataset.tsv, from the records of `solve` (runs/*.json) and the runs made before the
# records existed (logs.tsv, which does not change any more):
#
#     julia --startup-file=no --project=bench/dataset bench/dataset/build.jl
#
# The columns are described in README.md.
using JSON

const COLUMNS = ["source", "benchmark", "p", "problem", "n", "m", "N", "device", "gpu", "cpu", "threads", "solver", "barrier",
                 "barrier_run", "linear_solver", "options", "start", "retry", "status", "converged", "g", "iterations", "time_s",
                 "job", "commit", "file"]

# The options given. run.jl writes them in the tag. The records of qOC, the proof of concept, have all the options: those
# that differ from the defaults of their commit are kept (the retry was off by default at the first of the two commits).
function given_options(d)
    tag, o = d["tag"], d["options"]
    if haskey(d["versions"], "qOC_commit")
        retry = startswith(d["versions"]["qOC_commit"], "8a3477e") ? "none" : "multistart"
        defaults = ("fallback" => "none", "multistart" => 1, "retry" => retry, "barrier" => "quality_function",
                    "solver" => "madnlp", "lbfgs_history" => 100)
        given = join(("$k=$(o[k])" for (k, v) in defaults if o[k] != v), " ")
    else
        given = tag["options"]
    end
    return isempty(given) ? "default" : given
end

# what the retry of `solve` did: none (switched off), not run, or run with the attempt kept (2: the multistart)
function retry(d)
    d["options"]["retry"] == "none" && return "none"
    i = findfirst(h -> haskey(h, "retry"), d["outcome"]["history"])
    return i === nothing ? "not run" : "run, kept $(d["outcome"]["history"][i]["kept"])"
end

function row(file)
    d = JSON.parsefile(file)
    tag, o, out, machine, v = d["tag"], d["options"], d["outcome"], d["machine"], d["versions"]
    needed = haskey(v, "qOC_commit") ? ("benchmark", "p", "problem") : ("benchmark", "p", "problem", "options")
    tag isa AbstractDict && all(k -> haskey(tag, k), needed) ||
        error("$file: the tag must have the keys $(join(needed, ", ")) (bench/run.jl writes them)")
    resolved = get(d, "resolved", Dict())
    madnlp = o["solver"] == "madnlp"
    gpu = machine["gpu"]
    r = Dict("source" => "record", "benchmark" => tag["benchmark"], "p" => tag["p"], "problem" => tag["problem"],
             "n" => prod(d["problem"]["dims"]), "m" => d["problem"]["m"], "N" => d["problem"]["N"], "device" => o["device"],
             "gpu" => gpu === nothing ? "" : gpu["name"], "cpu" => machine["cpu"], "threads" => machine["julia_threads"],
             "solver" => o["solver"], "barrier" => o["barrier"], "barrier_run" => get(resolved, "barrier", ""),
             "linear_solver" => madnlp ? get(resolved, "linear_solver", "mumps") : "", "options" => given_options(d),
             "start" => d["start"]["from_seed"] ? o["seed"] : "given", "retry" => retry(d), "status" => out["status"],
             "converged" => out["converged"], "g" => out["g"], "iterations" => out["total_iterations"],
             "time_s" => round(out["timings"]["preprocessing"] + out["timings"]["solver"]; digits = 1),
             "job" => get(tag, "job", ""), "commit" => haskey(v, "quOC_commit") ? v["quOC_commit"] : v["qOC_commit"],
             "file" => basename(file))
    return join((replace(string(r[c]), r"\s" => " ") for c in COLUMNS), '\t')
end

function build(dir = @__DIR__)
    logs = readlines(joinpath(dir, "logs.tsv"))
    logs[1] == join(COLUMNS, '\t') || error("logs.tsv: other columns than build.jl")
    records = sort(filter(endswith(".json"), readdir(joinpath(dir, "runs"))); by = f -> split(f, "run-")[end])
    return join([logs[1]; [row(joinpath(dir, "runs", f)) for f in records]; logs[2:end]], '\n') * '\n'
end

abspath(PROGRAM_FILE) == @__FILE__() && write(joinpath(@__DIR__, "dataset.tsv"), build())
