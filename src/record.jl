# The run record of `solve` (option `record`): one JSON file per solve, with what is needed to reproduce the run: the
# versions, the machine, every option, the options as resolved, the problem (dimensions, terms, horizon, bounds, cost
# and target), the start and the outcome (status, g, iterations, timings, final controls). Arrays above RECORD_INLINE
# entries go to a binary side file (`<name>.bin`, Float64 or ComplexF64 little-endian, column major), referenced from
# the JSON by offset, element type, dimensions and an FNV-1a checksum. The coefficient map `coef` and the functions of a
# problem (a user `g`, `c`, `h`, point constraints) are Julia code: the record keeps their printed form only, so a run
# is reproduced from the record with the user's script that defines them.

# FNV-1a, 64 bits: the checksum of a side-file array (no dependency)
function _fnv1a(bytes::AbstractVector{UInt8})
    h = 0xcbf29ce484222325
    @inbounds for b in bytes
        h = (h ⊻ b) * 0x00000100000001b3
    end
    return string(h; base = 16, pad = 16)
end
_stamp(fmt) = Libc.strftime(fmt, time())

const RECORD_INLINE = 4096
# The format of the records. 1: qOC.jl, the proof of concept, until 8 December 2026. 2: the GPU settings that are not
# options are in `resolved.gpu_internal`; no options `fallback` and `propagator`; no `attempts` and `kept` in the history
# entries of the stages. 3: `model`, what the model of OptimalControlModels says (`nothing` for a problem written with the
# internal types): its statements when it is written with `@def`, the labels of the terms and of the constraints, the
# criterion and the times. `problem` and `outcome` are those of the internal problem: a cost to maximise has the opposite
# sign there, and with a free final time the horizon is 1. No option `columns`. 4: the times in `outcome.timings` are `layers`, `optimisation`, `check` (before: `preprocessing`,
# `solver`, `verification`) and `total`, their sum; the check compares `s` with `2s` substeps at every size; option `exact_check`.
const RECORD_FORMAT = 4

# a minimal JSON writer: Dict, NamedTuple, vectors, numbers, strings, symbols, Bool, nothing
_json(io, x::Nothing) = print(io, "null")
_json(io, x::Bool) = print(io, x ? "true" : "false")
_json(io, x::Integer) = print(io, x)
_json(io, x::AbstractFloat) = isfinite(x) ? print(io, repr(Float64(x))) : print(io, "\"", x, "\"")
_json(io, x::Symbol) = _json(io, string(x))
function _json(io, s::AbstractString)
    print(io, '"')
    for c in s
        c == '"' ? print(io, "\\\"") : c == '\\' ? print(io, "\\\\") : c == '\n' ? print(io, "\\n") :
        c == '\t' ? print(io, "\\t") : c < ' ' ? print(io, "\\u", string(UInt16(c); base = 16, pad = 4)) : print(io, c)
    end
    print(io, '"')
end
function _json(io, v::Union{AbstractVector,Tuple})
    print(io, '[')
    for (i, x) in enumerate(v)
        i > 1 && print(io, ',')
        _json(io, x)
    end
    print(io, ']')
end
function _json(io, d::Union{AbstractDict,NamedTuple})
    print(io, '{')
    for (i, (k, x)) in enumerate(pairs(d))
        i > 1 && print(io, ',')
        _json(io, string(k)); print(io, ':'); _json(io, x)
    end
    print(io, '}')
end
_json(io, x) = _json(io, sprint(show, x))

# an array: inline (real, or as the pair of real and imaginary parts, column major) or in the side file
mutable struct _Side
    io::Union{Nothing,IOStream}
    path::String
    offset::Int
end
function _arr(side::_Side, A::AbstractArray)
    A = Array(A)
    T = eltype(A) <: Complex ? ComplexF64 : Float64
    A = convert(Array{T}, A)
    if length(A) <= RECORD_INLINE
        return T === ComplexF64 ? (; dims = collect(size(A)), re = vec(real(A)), im = vec(imag(A))) :
                                  (; dims = collect(size(A)), data = vec(A))
    end
    side.io === nothing && (side.io = open(side.path, "w"))
    bytes = reinterpret(UInt8, vec(A))
    off = side.offset
    write(side.io, bytes)
    side.offset += length(bytes)
    return (; file = basename(side.path), offset = off, eltype = string(T), dims = collect(size(A)), fnv1a64 = _fnv1a(bytes))
end

_pkgversion(m) = (v = pkgversion(m); v === nothing ? "" : string(v))
function _git_commit(dir)
    isdir(joinpath(dir, ".git")) || isfile(joinpath(dir, ".git")) || return ""
    try
        return readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr = devnull))
    catch
        return ""
    end
end

# filled by the CUDA extension: the name, memory and compute capability of the device
const _GPU_INFO = Ref{Function}(() -> nothing)

function _machine(device)
    cpu = Sys.cpu_info()
    return (; os = string(Sys.KERNEL), arch = string(Sys.ARCH),
            cpu = isempty(cpu) ? "" : strip(cpu[1].model), cpu_threads = Sys.CPU_THREADS,
            julia_threads = Threads.nthreads(), blas_threads = LinearAlgebra.BLAS.get_num_threads(),
            gpu = device === :gpu ? _GPU_INFO[]() : nothing)
end

function _git_dirty(dir)
    (dir === nothing || _git_commit(dir) == "") && return nothing
    try
        return !isempty(readchomp(pipeline(`git -C $dir status --porcelain --untracked-files=no -- src ext Project.toml`;
                                           stderr = devnull)))
    catch
        return nothing
    end
end

# "" for a solver that is not loaded
_solver_versionstring(s::Symbol) = (v = _solver_version(Val(s)); v === nothing ? "" : string(v))

function _versions()
    dir = pkgdir(@__MODULE__)
    return (; quOC = _pkgversion(@__MODULE__), quOC_commit = dir === nothing ? "" : _git_commit(dir),
            quOC_modified = _git_dirty(dir), julia = string(VERSION),
            MadNLP = _solver_versionstring(:madnlp), NLPModelsIpopt = _solver_versionstring(:ipopt))
end

function _functional(side, f)
    f isa GateFunctional && return (; kind = "GateInfidelity", phase = f.free ? "free" : "fixed", target = _arr(side, f.V))
    f isa StateTransfer && return (; kind = "StateTransfer", target = _arr(side, f.Φ))
    f isa Population && return (; kind = "Population", P = _arr(side, f.P))
    return (; kind = "user", printed = sprint(show, f))
end

function _problem(side, prob::quProblem)
    m = prob.model
    terms = [(; sites = t.sites, drift = t.drift, mat = _arr(side, t.mat)) for t in m.terms]
    return (; dims = m.dims, m = m.m, q = m.q, terms, coef = sprint(show, m.coef), N = prob.N, tf = prob.tf,
            cost = _functional(side, prob.g),
            points = [(; tau = p.tau, lo = p.lo, up = p.up, d = _functional(side, p.d)) for p in prob.points],
            c = prob.c === nothing ? nothing : (; printed = sprint(show, prob.c), lo = prob.clo, up = prob.cup),
            h = prob.h === nothing ? nothing : (; printed = sprint(show, prob.h), lo = prob.hlo, up = prob.hup),
            ulo = prob.ulo, uup = prob.uup, vlo = prob.vlo, vup = prob.vup, columns = prob.columns)
end

function _options(side, o::SolveOptions)
    d = Dict{String,Any}()
    for k in fieldnames(SolveOptions)
        x = getfield(o, k)
        k in (:record, :record_tag) && continue
        d[string(k)] = x isa AbstractArray ? _arr(side, x) : x isa Union{Number,Symbol,AbstractString,Bool,Nothing} ? x :
                       sprint(show, x)
    end
    return d
end

# the resolved options of the result, without the caller's record and tag (in `tag` already); a record
# written by an earlier version may have no `resolved` key, and readers treat it as optional
_resolved_json(ro::ResolvedOptions) = Base.structdiff(NamedTuple(ro), NamedTuple{(:record, :record_tag)})

function _outcome(side, r::SolveResult)
    return (; status = r.status, converged = r.converged, solver_status = sprint(show, r.solver_status), g = r.g,
            iterations = r.iterations, total_iterations = r.total_iterations, optimality = r.optimality,
            primal_infeasibility = r.primal_infeasibility, substeps = r.substeps, refined = r.refined, drift = r.drift,
            layout = r.layout, timings = r.timings, exact_check = r.exact_check === nothing ? nothing : (; r.exact_check.g_exact, r.exact_check.Δ, r.exact_check.violation), passes = r.passes,
            history = [Dict(string(k) => (x isa Number || x isa Symbol || x isa Bool || x === nothing ? x : sprint(show, x))
                            for (k, x) in pairs(h)) for h in r.history],
            u = _arr(side, r.u), v = r.v)
end

# the directory of the option: true means the current directory
_record_dir(rec) = rec === true ? "." : String(rec)

"""
    write_record(dir, prob, o, r; start, model = nothing) -> path

Write the run record of the solve of `prob` under the options `o` with result `r` into the directory `dir`
(created if needed): `quoc-run-<yyyymmddTHHMMSS>-<pid>-<k>.json`, and `.bin` beside it when an array is large.
`start` is the start actually used (`u0`, `v0`), `model` the section of the model (`model_record`). Returns the path of the JSON file.
"""
function write_record(dir::AbstractString, prob::quProblem, o::SolveOptions, r::SolveResult; start, model = nothing)
    mkpath(dir)
    stamp = _stamp("%Y%m%dT%H%M%S")
    k = 0
    base = ""
    while true
        base = joinpath(dir, "quoc-run-$stamp-$(getpid())-$k")
        isfile(base * ".json") || break
        k += 1
    end
    side = _Side(nothing, base * ".bin", 0)
    rec = try
        (; format = RECORD_FORMAT, created = _stamp("%Y-%m-%dT%H:%M:%S"), tag = o.record_tag, versions = _versions(), machine = _machine(o.device),
         options = _options(side, o), resolved = _resolved_json(r.options), model, problem = _problem(side, prob),
         start = (; u0 = _arr(side, start.u0), v0 = start.v0, from_seed = o.u0 === nothing),
         outcome = _outcome(side, r))
    finally
        side.io === nothing || close(side.io)
    end
    open(io -> (_json(io, rec); println(io)), base * ".json", "w")
    return base * ".json"
end
