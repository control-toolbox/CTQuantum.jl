"""Ipopt extension of CTQuantum: the calls of `solve` to Ipopt (`solver = :ipopt`), through NLPModelsIpopt. The rules of the
options are in `src/solve.jl`."""
module CTQuantumIpoptExt

using CTQuantum: CTQuantum, SolveOptions, quNLPModel, _UserCallback, _ipopt_passthrough, _solver_prints, _wall_kw
using NLPModelsIpopt: NLPModelsIpopt

CTQuantum._solver_loaded(::Val{:ipopt}) = true
CTQuantum._solver_version(::Val{:ipopt}) = pkgversion(NLPModelsIpopt)

const _Ipopt = NLPModelsIpopt.Ipopt
# Each key and value of `ipopt_options` set on a small problem of Ipopt, as NLPModelsIpopt sets them (by the type of the
# value): a key or a value that Ipopt refuses is an ArgumentError with Ipopt's own message, before any solve. Ipopt
# prints that message on the standard output of C; it is captured.
_ipopt_unused(args...) = error("CTQuantum: not called")
function _check_ipopt_keys(d::AbstractDict)
    isempty(d) && return d
    p = _Ipopt.CreateIpoptProblem(1, [0.0], [1.0], 0, Float64[], Float64[], 0, 0, _ipopt_unused, _ipopt_unused,
                                  _ipopt_unused, _ipopt_unused, _ipopt_unused)
    for k in sort!(collect(keys(d)))
        v = d[k]
        Libc.flush_cstdio(); flush(stdout)          # what is pending goes out first, not into the capture
        ok, msg = mktemp() do path, io
            ok = redirect_stdout(io) do
                ok = try
                    v isa Integer ? _Ipopt.AddIpoptIntOption(p, string(k), v) :
                    v isa Float64 ? _Ipopt.AddIpoptNumOption(p, string(k), v) : _Ipopt.AddIpoptStrOption(p, string(k), v)
                    true
                catch e
                    e isa ErrorException || rethrow()
                    false
                end
                Libc.flush_cstdio()
                ok
            end
            close(io)
            ok, read(path, String)
        end
        ok && continue
        text = strip(first(split(msg, "\n\n")))
        throw(ArgumentError("ipopt_options: Ipopt refuses `$k` = $(repr(v))" * (isempty(text) ? "" : ": $text")))
    end
    return d
end
CTQuantum._check_solver_keys(::Val{:ipopt}, d) = _check_ipopt_keys(d)

# `stall` is for MadNLP (solve_options refuses stall_window > 0 with Ipopt)
function CTQuantum._run_once(::Val{:ipopt}, nlp::quNLPModel, o::SolveOptions, warm, clock; z, stall::Int = 0)
    user = o.callback === nothing && o.g_target === nothing ? nothing : _UserCallback(o, clock.t0)
    kw = warm === nothing ? (;) : (; x0 = warm.x, y0 = warm.y, zL0 = warm.zL, zU0 = warm.zU)
    flush(stdout)                                                # Ipopt prints from C
    ckw = user === nothing ? (;) : (; callback = user)
    st = NLPModelsIpopt.ipopt(nlp; _ipopt_passthrough(o)..., _wall_kw(clock)..., ckw...,
                              hessian_approximation = "limited-memory", limited_memory_max_history = o.lbfgs_history,
                              limited_memory_initialization = string(o.lbfgs_init),
                              tol = o.tol, acceptable_tol = o.tol, acceptable_iter = 1_000_000, max_iter = o.max_iter,
                              mu_init = o.mu_init, bound_mult_init_val = z,
                              print_level = _solver_prints(o, clock) ? 5 : 0, kw...)
    status = st.status === :first_order ? :converged : st.status === :user ? :user_stop : st.status
    user !== nothing && user.stopped[] && (status = :user_stop)
    user !== nothing && user.reached[] && (status = :target)
    raw = get(st.solver_specific, :internal_msg, st.status)      # Ipopt's own message, e.g. :Restoration_Failed
    return (status = status, raw = raw, x = copy(st.solution), y = copy(st.multipliers),
            zL = copy(st.multipliers_L), zU = copy(st.multipliers_U), iter = st.iter,
            dual = Float64(st.dual_feas), primal = Float64(st.primal_feas), f = Float64(st.objective), init_value = nothing)
end

end
