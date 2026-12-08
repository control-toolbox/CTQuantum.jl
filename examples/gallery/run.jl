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
const NAMES = length(ARGS) > 1 ? ARGS[2:end] : ["two-spins", "nv-centre", "transmons", "detuning", "large-register", "heisenberg"]
const OUT = mkpath(get(ENV, "QUOC_GALLERY_DIR", joinpath(@__DIR__, "..", "..", "docs", "results")))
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
    solve(qu; options..., device = DEVICE, max_iter = 3, substeps = 1, verify = false)
    r = solve(qu; options..., device = DEVICE)
    time = r.timings[:preprocessing] + r.timings[:solver]
    v = r.verification
    open(joinpath(OUT, "$name-$DEVICE.toml"), "w") do io
        @printf(io, "hardware = \"%s\"\nstatus = \"%s\"\nconverged = %s\ncost = %.3e\nchecked = %.3e\niterations = %d\nsubsteps = %d\ntime = %.1f\nverification = %.1f\n",
                hardware(), r.status, r.converged, r.g, v.g_exact, r.total_iterations, r.substeps, time, v.time)
        println(io, "v = [", join(r.v, ", "), "]\nconstraints = {", join(("$k = $(maximum(x))" for (k, x) in r.constraints), ", "), "}")
    end
    print(name, " ", DEVICE, "\n", read(joinpath(OUT, "$name-$DEVICE.toml"), String), "\n")
    r.converged || @warn "$name does not converge on $DEVICE" r.status
    svg_plot(joinpath(OUT, name * ".svg"), [("u$i", r.t, r.u[i, :], true) for i in axes(r.u, 1)];
             title = "Controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))
end
foreach(run, NAMES)
