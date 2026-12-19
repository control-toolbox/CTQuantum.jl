# Runs the examples of this folder and stores what the documentation shows: the outcome on a device and the controls.
#
#     julia --startup-file=no --project -t 16 examples/gallery/run.jl cpu [name ...]
#     julia --startup-file=no --project=test/gpu -t 16 examples/gallery/run.jl gpu [name ...]
#
# An example is evaluated up to the line `sol = solve(...)`. A short solve comes first, so that the time has no compilation.
using quOC, Printf
const DEVICE = Symbol(ARGS[1])
DEVICE in (:cpu, :gpu) || error("the device is cpu or gpu, not $DEVICE")
DEVICE === :gpu && @eval using CUDA
include(joinpath(@__DIR__, "..", "plots.jl"))
const NAMES = length(ARGS) > 1 ? ARGS[2:end] : ["two-spins", "minimum-time", "transmons", "nv-centre", "detuning", "heisenberg", "multi-nvc", "cavity", "ground-state", "eight-spins", "large-register", "transmon-chain", "hadamard", "heisenberg-ten", "ground-state-ten", "detuning-seven"]
const OUT = mkpath(get(ENV, "QUOC_GALLERY_DIR", joinpath(@__DIR__, "..", "..", "docs", "results")))
const DISKS = ("two-spins", "cavity", "multi-nvc")        # two controls in a disk: their amplitude is drawn too
# an example again, with other values of p, tf and N
const SIZES = Dict("heisenberg-ten" => ("heisenberg", (10, 20, 400)), "ground-state-ten" => ("ground-state", (10, 4, 100)))
hardware() = DEVICE === :gpu ? CUDA.name(CUDA.device()) : "$(strip(Sys.cpu_info()[1].model)), $(Threads.nthreads()) threads"

function definition(name)
    M = Module(Symbol(name))
    Core.eval(M, :(include(f) = Base.include($M, f)))
    script, sizes = get(SIZES, name, (name, nothing))
    file = joinpath(@__DIR__, script * ".jl")
    for ex in Meta.parseall(read(file, String); filename = file).args
        ex isa Expr && ex.head === :(=) && ex.args[1] === :sol && break
        sizes !== nothing && ex isa Expr && ex.head === :(=) && ex.args[1] == :((p, tf, N)) && (ex = :((p, tf, N) = $sizes))
        Core.eval(M, ex)
    end
    return M
end

function run(name)
    M = definition(name)
    qu, options = Base.invokelatest(() -> (M.qu, M.options))
    Base.invokelatest(run, name, qu, options)        # the functions of the model have just been defined
end

function run(name, qu, options)
    # both kinds of first solve are compiled: without and with the stop on a stall, which comes with the retry of MadNLP
    # (where the retry applies: stall_window is refused elsewhere)
    short = (; device = DEVICE, max_iter = 3, substeps = 1, verify = false)
    solve(qu; options..., short...)
    autotune(qu; options..., device = DEVICE).retry === :multistart && solve(qu; options..., short..., stall_window = 500)
    sol = solve(qu; options..., device = DEVICE)
    d = infos(sol)
    time = d[:timings][:preprocessing] + d[:timings][:solver]
    v = d[:verification]
    w = something(variable(sol), ())                  # nothing, a number or a vector
    open(joinpath(OUT, "$name-$DEVICE.toml"), "w") do io
        @printf(io, "hardware = \"%s\"\nstatus = \"%s\"\nconverged = %s\ncost = %.9e\nchecked = %.9e\niterations = %d\nsubsteps = %d\ntime = %.1f\nverification = %.1f\n",
                hardware(), status(sol), successful(sol), objective(sol), v.g_exact, iterations(sol), d[:substeps], time, v.time)
        println(io, "v = [", join(w, ", "), "]\nconstraints = {", join(("$k = $(maximum(x))" for (k, x) in d[:constraints]), ", "), "}")
    end
    write(joinpath(OUT, "$name-model.txt"), sprint(show, MIME("text/plain"), qu))
    print(name, " ", DEVICE, "\n", read(joinpath(OUT, "$name-$DEVICE.toml"), String), "\n")
    successful(sol) || @warn "$name does not converge on $DEVICE" status(sol)
    t, u = time_grid(sol), values(control(sol))
    u = u isa AbstractVector ? reshape(u, 1, :) : u
    for (k, I) in enumerate(Iterators.partition(axes(u, 1), 4))          # at most four controls on a figure
        series = Any[("u$i", t, u[i, :], true) for i in I]
        name in DISKS && push!(series, ("|u|", t, hypot.(u[1, :], u[2, :]), true))
        svg_plot(joinpath(OUT, "$name-$DEVICE-$k.svg"), series; title = "Controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))
    end
end
foreach(run, NAMES)
