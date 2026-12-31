"""MadNLP extension of CTQuantum: the calls of `solve` to MadNLP (`solver = :madnlp`). The rules of the options are in
`src/solve.jl`, which does not name MadNLP."""
module CTQuantumMadNLPExt

using CTQuantum: CTQuantum, SolveOptions, quNLPModel, LBFGS_RESET_AFTER, MADNLP_SET_BY_QUOC, _WARM_MU_INIT, _UserCallback, _barrier,
            _check_madnlp_internals, _lbfgs_init_value, _linear_solver, _near_key, _passthrough, _solver_prints, _user_stop!, _wall_kw
using MadNLP: MadNLP

CTQuantum._solver_loaded(::Val{:madnlp}) = true
CTQuantum._solver_version(::Val{:madnlp}) = pkgversion(MadNLP)

# the initial scaling σ of the limited-memory matrix, as MadNLP names it
_madnlp_init(s::Symbol) = s === :scalar1 ? MadNLP.SCALAR1 : s === :scalar2 ? MadNLP.SCALAR2 :
                          s === :scalar3 ? MadNLP.SCALAR3 : MadNLP.SCALAR4

# MadNLP's barrier update: built as MadNLP builds its default
# (mu_min = min(1e-4, tol) / (barrier_tol_factor + 1), barrier_tol_factor = 10), with mu_init
function _madnlp_barrier(o::SolveOptions, barrier::Symbol)
    B = barrier === :monotone ? MadNLP.MonotoneUpdate : barrier === :quality_function ? MadNLP.QualityFunctionUpdate :
        barrier === :loqo ? MadNLP.LOQOUpdate : throw(ArgumentError("barrier :$barrier is not resolved"))
    return B{Float64}(; mu_min = min(1e-4, o.tol) / 11, mu_init = o.mu_init)
end
_madnlp_warm_barrier(o::SolveOptions) =
    (o.barrier === :loqo ? MadNLP.LOQOUpdate : MadNLP.MonotoneUpdate){Float64}(; mu_min = min(1e-4, o.tol) / 11, mu_init = _WARM_MU_INIT)

# The stall stop (stall_window, and the first solve of the retry): false (stop) once the objective has not
# fallen below half its value `window` iterations earlier and is above 1e-6
struct _StallStop <: MadNLP.AbstractUserCallback
    window::Int
    hist::Vector{Float64}
    stalled::Base.RefValue{Bool}
end
_StallStop(w) = _StallStop(w, Float64[], Ref(false))
function (cb::_StallStop)(solver, ::MadNLP.AbstractUserCallbackStatus)
    push!(cb.hist, MadNLP.get_obj_val(solver))
    k = length(cb.hist)
    if k > cb.window && cb.hist[k] > 1e-6 && cb.hist[k] > 0.5 * cb.hist[k - cb.window]
        cb.stalled[] = true
        return false
    end
    return true
end

# the reset of the L-BFGS diagonal (lbfgs_reset): the comment of LBFGS_RESET_AFTER (src/solve.jl)
mutable struct _LBFGSReset
    after::Int          # LBFGS_RESET_AFTER at the start of the solve
    empty::Int          # regular iterations in a row with an empty memory
    pending::Bool       # the diagonal was set at the last regular iteration
    resets::Int         # the iterations factorised with the diagonal set (an accepted update overwrites it)
end
_LBFGSReset() = (_check_madnlp_internals("lbfgs_reset = :auto", "Use lbfgs_reset = :none");
                 _LBFGSReset(LBFGS_RESET_AFTER[], 0, false, 0))
function _lbfgs_reset!(r::_LBFGSReset, solver, mode)
    mode isa MadNLP.UserCallbackRegular && MadNLP.get_cnt(solver).k >= 2 || return nothing
    kkt = MadNLP.get_kkt(solver)
    qn = kkt.quasi_newton
    qn isa MadNLP.CompactLBFGS || return nothing
    empty = qn.current_mem == 0
    r.pending && empty && (r.resets += 1)       # the update after the last reset was skipped: it was factorised
    r.empty = empty ? r.empty + 1 : 0
    h = kkt.hess
    o = one(eltype(h))
    r.pending = r.empty >= r.after && any(!=(o), h)  # a diagonal already at 1 is left as it is, and not counted
    r.pending && fill!(h, o)
    return nothing
end

# MadNLP's intermediate callback: the stall stop (stall_window), the user callback (with the target) and the reset of
# the L-BFGS diagonal (lbfgs_reset); each may be nothing
struct _MadNLPCallback{S,U,R} <: MadNLP.AbstractUserCallback
    stall::S
    user::U
    reset::R
end
function (cb::_MadNLPCallback)(solver, mode::MadNLP.AbstractUserCallbackStatus)
    cb.reset === nothing || _lbfgs_reset!(cb.reset, solver, mode)
    cb.user !== nothing &&
        _user_stop!(cb.user, mode isa MadNLP.UserCallbackRegular, MadNLP.get_cnt(solver).k,
                    MadNLP.unpack_obj(MadNLP.get_cb(solver), MadNLP.get_obj_val(solver)),
                    MadNLP.get_inf_pr(solver), MadNLP.get_inf_du(solver), MadNLP.get_mu(solver)) && return false
    return cb.stall === nothing || cb.stall(solver, mode)
end

# MadNLP with the bound multipliers started at z. z = 1 is MadNLP's own start. A MadNLP with the option
# bound_mult_init_val (madsuite-org/MadNLP.jl#759) gets it; otherwise the solver is built and initialised, zl = zu
# = z are written, and solve! goes on through reinitialize!, which keeps zl, zu and resets x to the model's x0:
# x0 is set for that call to the point initialize! pushed inside the bounds, so the iterates are those of the
# option on problems with bounds only (with constraints, y is estimated with z = 1).
function _madnlp_z(nlp, z; kwargs...)
    z == 1 && return MadNLP.madnlp(nlp; kwargs...)
    hasfield(MadNLP.MadNLPOptions, :bound_mult_init_val) && return MadNLP.madnlp(nlp; kwargs..., bound_mult_init_val = z)
    _check_madnlp_internals("bound_mult_init = $z with MadNLP (no option bound_mult_init_val)", "Use bound_mult_init = 1 or solver = :ipopt")
    solver = MadNLP.MadNLPSolver(nlp; kwargs...)
    st = MadNLP.initialize!(solver)
    T = eltype(MadNLP.get_zl_r(solver))
    fill!(MadNLP.get_zl_r(solver), T(z)); fill!(MadNLP.get_zu_r(solver), T(z))
    MadNLP.set_status!(solver, st)
    x0 = copy(nlp.meta.x0)
    nlp.meta.x0 .= MadNLP.variable(MadNLP.get_x(solver))
    try
        return Base.invokelatest(MadNLP.solve!, solver)
    finally
        nlp.meta.x0 .= x0
    end
end

# MadNLP's linear solver: with bounds only (no constraint) the sparse part of the compact L-BFGS KKT matrix is
# diagonal, and MadNLP solves the 2 lbfgs_history columns of its low-rank update one call at a time; LDLSolver
# (pure Julia) costs 14 to 18 times less than MUMPS per iteration there. With constraints it takes the same iterations
# as MUMPS in less time (the text of the option): MUMPS, MadNLP's default, is used when asked for, or when madnlp_options
# sets options of MUMPS.
_madnlp_linear_solver(choice) = choice === :mumps ? MadNLP.MumpsSolver : MadNLP.LDLSolver
# whether the key k of madnlp_options is an option of MUMPS that LDLSolver does not have
function CTQuantum._mumps_only(::Val{:madnlp}, k)
    mumps = fieldnames(typeof(MadNLP.default_options(MadNLP.MumpsSolver)))
    ldl = fieldnames(typeof(MadNLP.default_options(MadNLP.LDLSolver)))
    return Symbol(k) in mumps && !(Symbol(k) in ldl)
end

# The keys MadNLP 0.11 reads (`MadNLP.load_options`): its primary options, the fields of
# `MadNLPOptions`, of the options of the linear solver and of the iterative refinement. MadNLP ignores any other
# key, and names it only in its log above print_level 0, so a misspelled key would leave an agent comparing runs
# that did not differ: CTQuantum rejects it. `LS === nothing`: the linear solver is not known yet (`solve_options`), the
# keys of both linear solvers that CTQuantum uses are accepted; the precise check runs when the solver is called.
const _MADNLP_PRIMARY_KEYS = (:tol, :linear_solver, :callback, :kkt_system)
_madnlp_known_keys(LS = nothing, iterator = nothing) = union!(Set{Symbol}(_MADNLP_PRIMARY_KEYS), keys(_madnlp_types(LS, iterator)))
# these keys, but the primary ones that are in no structure, with the type of their value
function _madnlp_types(LS = nothing, iterator = nothing)
    types = Dict{Symbol,Any}()
    add!(T) = foreach(k -> types[k] = fieldtype(T, k), fieldnames(T))
    # the refinement options are those of the iterator MadNLP builds (`default_options(iterator, tol)`), Richardson
    # unless `madnlp_options` sets `iterator`
    it = iterator === nothing ? MadNLP.RichardsonOptions : typeof(MadNLP.default_options(iterator, 1e-8))
    add!(MadNLP.MadNLPOptions isa UnionAll ? MadNLP.MadNLPOptions{Float64} : MadNLP.MadNLPOptions)
    add!(it)
    for L in (LS === nothing ? (MadNLP.LDLSolver, MadNLP.MumpsSolver) : (LS,))
        add!(typeof(MadNLP.default_options(L)))
    end
    return types
end
# the values, converted to the type of the option as MadNLP 0.12 does (MadNLP 0.11 refuses an integer for a real): a value
# that cannot be is an error here, and not a MethodError of MadNLP once the solve has started
function _madnlp_values(d::AbstractDict, types)
    out = Dict{Symbol,Any}(d)
    for k in sort!(collect(keys(d)))
        v, T = d[k], get(types, k, Any)
        v isa T && continue
        T === Module && v isa AbstractString && continue        # MadNLP reads the name of a module
        x = T <: Real && v isa Real || T <: Enum && v isa Integer ? (try; Some(T(v)); catch; nothing; end) : nothing
        x === nothing && throw(ArgumentError("madnlp_options: `$k` = $(repr(v)) is not a value of this option of MadNLP, of type $T"))
        out[k] = something(x)
    end
    return out
end
function _check_madnlp_keys(d::AbstractDict, LS = nothing)
    it = get(d, :iterator, nothing)
    known = _madnlp_known_keys(LS, it)
    bad = sort!([k for k in keys(d) if !(k in known)])
    isempty(bad) && return _madnlp_values(d, _madnlp_types(LS, it))
    k = first(bad)
    if LS !== nothing && k in _madnlp_known_keys(nothing, it)
        throw(ArgumentError("madnlp_options: `$k` is an option of the other linear solver, not of $(nameof(LS)) " *
                            "(set linear_solver accordingly)"))
    end
    near = sort!([string(c) for c in known if _near_key(string(k), string(c))])
    throw(ArgumentError("madnlp_options: `$k` is not an option of MadNLP $(pkgversion(MadNLP))" *
                        (isempty(near) ? "" : "; did you mean $(join(near, ", "))?") *
                        (length(bad) > 1 ? " (also unknown: $(join(bad[2:end], ", ")))" : "")))
end
CTQuantum._check_solver_keys(::Val{:madnlp}, d) = _check_madnlp_keys(d)

# The feasibility fallback of MadNLP 0.12 (a descent on the constraint violation after a failed restoration, up to 3 times
# 10000 iterations) is off unless madnlp_options sets it: its iterations are not counted, so max_iter would not bound a
# solve, and the callback would be called for each of them with the same iteration. MadNLP 0.11 does not have it
const _NO_FALLBACK = hasfield(MadNLP.MadNLPOptions, :feasibility_fallback) ? (; feasibility_fallback = false) : (;)

function CTQuantum._run_once(::Val{:madnlp}, nlp::quNLPModel, o::SolveOptions, warm, clock; z, stall::Int = 0)
    user = o.callback === nothing && o.g_target === nothing ? nothing : _UserCallback(o, clock.t0)
    callback = stall > 0 ? _StallStop(stall) : nothing
    reset = o.lbfgs_reset === :auto ? _LBFGSReset() : nothing
    cbkw = callback === nothing && user === nothing && reset === nothing ? (;) :
           (; intermediate_callback = _MadNLPCallback(callback, user, reset))
    iv = _lbfgs_init_value(nlp, o, nlp.meta.x0)
    LS = _madnlp_linear_solver(_linear_solver(o))
    pt = _check_madnlp_keys(_passthrough(o.madnlp_options, :madnlp_options, MADNLP_SET_BY_QUOC), LS)
    st = _madnlp_z(nlp, z; _NO_FALLBACK..., pt..., _wall_kw(clock)...,
                       cbkw..., hessian_approximation = MadNLP.CompactLBFGS, kkt_system = MadNLP.SparseKKTSystem,
                       linear_solver = LS,
                       tol = o.tol, acceptable_tol = o.tol, acceptable_iter = typemax(Int) ÷ 2,
                       max_iter = o.max_iter,
                       quasi_newton_options = MadNLP.QuasiNewtonOptions(; max_history = o.lbfgs_history,
                                                                        init_strategy = _madnlp_init(o.lbfgs_init),
                                                                        init_value = iv),
                       barrier = warm === nothing ? _madnlp_barrier(o, _barrier(nlp.prob, o)) : _madnlp_warm_barrier(o),
                       dual_initialized = warm !== nothing,
                       print_level = _solver_prints(o, clock) ? MadNLP.INFO : MadNLP.ERROR)
    status = st.status == MadNLP.SOLVE_SUCCEEDED ? :converged :
             st.status == MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL ? :acceptable :
             st.status == MadNLP.MAXIMUM_ITERATIONS_EXCEEDED ? :max_iter :
             st.status == MadNLP.MAXIMUM_WALLTIME_EXCEEDED ? :max_time : Symbol(lowercase(string(st.status)))
    callback !== nothing && callback.stalled[] && (status = :stalled)        # the stall stop
    user !== nothing && user.stopped[] && (status = :user_stop)             # the user callback
    user !== nothing && user.reached[] && (status = :target)                # g_target
    return (status = status, raw = st.status, x = copy(st.solution), y = copy(st.multipliers),
            zL = copy(st.multipliers_L), zU = copy(st.multipliers_U), iter = st.iter,
            dual = Float64(st.dual_feas), primal = Float64(st.primal_feas), f = Float64(st.objective), init_value = iv,
            resets = reset === nothing ? nothing : reset.resets)
end

end
