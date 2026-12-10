# Runs the examples of this folder and stores what the documentation shows: the outcome on a device and the controls.
#
#     julia --startup-file=no --project -t 16 examples/gallery/run.jl cpu [name ...]
#     julia --startup-file=no --project=test/gpu -t 16 examples/gallery/run.jl gpu [name ...]
#
# An example is evaluated up to the line `r = solve(...)`. A short solve comes first, so that the time has no compilation.
using quOC, Printf
const DEVICE = Symbol(ARGS[1])
DEVICE in (:cpu, :gpu) || error("the device is cpu or gpu, not $DEVICE")
DEVICE === :gpu && @eval using CUDA
include(joinpath(@__DIR__, "..", "plots.jl"))
const NAMES = length(ARGS) > 1 ? ARGS[2:end] : ["two-spins", "minimum-time", "transmons", "nv-centre", "detuning", "heisenberg", "multi-nvc", "cavity", "ground-state", "eight-spins", "large-register"]
const OUT = mkpath(get(ENV, "QUOC_GALLERY_DIR", joinpath(@__DIR__, "..", "..", "docs", "results")))
const DISKS = ("two-spins", "cavity", "multi-nvc")        # two controls in a disk: their amplitude is drawn too
hardware() = DEVICE === :gpu ? CUDA.name(CUDA.device()) : "$(strip(Sys.cpu_info()[1].model)), $(Threads.nthreads()) threads"

function definition(name)
    M = Module(Symbol(name))
    Core.eval(M, :(include(f) = Base.include($M, f)))
    file = joinpath(@__DIR__, name * ".jl")
    for ex in Meta.parseall(read(file, String); filename = file).args
        ex isa Expr && ex.head === :(=) && ex.args[1] === :r && break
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
    r = solve(qu; options..., device = DEVICE)
    time = r.timings[:preprocessing] + r.timings[:solver]
    v = r.verification
    open(joinpath(OUT, "$name-$DEVICE.toml"), "w") do io
        @printf(io, "hardware = \"%s\"\nstatus = \"%s\"\nconverged = %s\ncost = %.9e\nchecked = %.9e\niterations = %d\nsubsteps = %d\ntime = %.1f\nverification = %.1f\n",
                hardware(), r.status, r.converged, r.g, v.g_exact, r.total_iterations, r.substeps, time, v.time)
        println(io, "v = [", join(r.v, ", "), "]\nconstraints = {", join(("$k = $(maximum(x))" for (k, x) in r.constraints), ", "), "}")
    end
    write(joinpath(OUT, "$name-model.txt"), sprint(show, MIME("text/plain"), qu))
    print(name, " ", DEVICE, "\n", read(joinpath(OUT, "$name-$DEVICE.toml"), String), "\n")
    r.converged || @warn "$name does not converge on $DEVICE" r.status
    for (k, I) in enumerate(Iterators.partition(axes(r.u, 1), 4))          # at most four controls on a figure
        series = Any[("u$i", r.t, r.u[i, :], true) for i in I]
        name in DISKS && push!(series, ("|u|", r.t, hypot.(r.u[1, :], r.u[2, :]), true))
        svg_plot(joinpath(OUT, "$name-$DEVICE-$k.svg"), series; title = "Controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))
    end
end
foreach(run, NAMES)
