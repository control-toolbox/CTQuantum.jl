# The entry point `solve`: the NLP model solved by
# MadNLP or Ipopt, the initial guess, the
# verification and the `:auto` refinement, the result.

using Random
import MadNLP
import NLPModelsIpopt

"""
    initial_guess(prob; u0 = nothing, v0 = nothing, seed = 1) -> (u, v)

The initial guess. Default controls: for each component, a sum of three
low-frequency sinusoids (`sin` and `cos` of `2π k t/t_f`, `k = 1, 2, 3`, at the
midpoints of the intervals) with Gaussian coefficients from `Xoshiro(seed)`: when
both bounds are finite, centred on their midpoint with an amplitude of a sixth of
their width (inside the bounds); otherwise centred on zero with an amplitude of a
third of `κ_{u,i}` (`control_scales`) and clipped into the bounds. Default `v`: the reference point of the bounds (their midpoint when
both are finite). A given `u0` (`m × N` or the vector) or `v0` is used as it is.
"""
function initial_guess(prob::quProblem; u0 = nothing, v0 = nothing, seed::Integer = 1)
    m, N = prob.model.m, prob.N
    if u0 === nothing
        rng = Xoshiro(seed)
        κ = control_scales(prob)
        t = ((1:N) .- 0.5) ./ N                    # midpoints, in units of t_f
        U = zeros(m, N)
        for i in 1:m
            a, b = randn(rng, 3), randn(rng, 3)
            w = [sum(a[k] * sinpi(2k * tj) + b[k] * cospi(2k * tj) for k in 1:3) for tj in t]
            lo, up = prob.ulo[i], prob.uup[i]
            # both bounds finite: around their midpoint, so that bounds that do not contain zero still give one start per
            # seed (for symmetric bounds, the same start as below: centre 0, amplitude κ/3)
            c, a = isfinite(lo) && isfinite(up) ? ((lo + up) / 2, (up - lo) / 6) : (0.0, κ[i] / 3)
            U[i, :] .= clamp.(c .+ a .* w ./ max(maximum(abs, w), eps()), lo, up)
        end
    else
        U = Matrix{Float64}(_control_matrix(u0, m, N))
    end
    v = v0 === nothing ? _reference_point(prob.vlo, prob.vup) : collect(Float64, v0)
    length(v) == prob.model.q || throw(DimensionMismatch("v0 has length $(length(v)), expected q = $(prob.model.q)"))
    return U, v
end

# The code that mirrors MadNLP internals: `lbfgs_init_value = :auto` inverts MadNLP 0.11.0's start of the compact
# L-BFGS, and `_madnlp_z` without the option bound_mult_init_val writes the bound multipliers between initialize!
# and solve!. The first was checked against MadNLP 0.11.0 and 0.12.0 (the same start), the second is used with 0.11.0
# only (0.12 has the option). Project.toml accepts these two versions only; this
# check stops a solve that would run them on another version (a compat bumped without re-checking them) instead of
# letting it mis-scale silently.
const _MADNLP_CHECKED = (v"0.11.0", v"0.12.0")
const _MADNLP_VERSION = pkgversion(MadNLP)          # nothing for a MadNLP without a version (a source tree): unchecked
function _check_madnlp_internals(what::AbstractString, remedy::AbstractString; loaded::Union{Nothing,VersionNumber} = _MADNLP_VERSION)
    loaded in _MADNLP_CHECKED && return nothing
    loaded = something(loaded, "(no version)")
    throw(ErrorException("quOC: $what mirrors the internals of MadNLP $(join(_MADNLP_CHECKED, " and ")), and MadNLP $loaded is loaded. " *
                         "$remedy, or re-check that code against MadNLP $loaded and update _MADNLP_CHECKED."))
end

# the initial scaling σ of the limited-memory matrix, as MadNLP names it
_madnlp_init(s::Symbol) = s === :scalar1 ? MadNLP.SCALAR1 : s === :scalar2 ? MadNLP.SCALAR2 :
                          s === :scalar3 ? MadNLP.SCALAR3 : MadNLP.SCALAR4

# MadNLP's `init_value`. MadNLP (0.11.0 and 0.12.0) starts its compact L-BFGS at B0 = 2 ρ0 init_value I with ρ0 = |f0|/‖g0‖²
# (the Gilbert-Lemaréchal scaling of the inverse Hessian, used as the Hessian), on its scaled problem: f0 and
# g0 times the objective scale min(1, 100/‖g0‖∞). Near g = 1 with a small gradient B0 is huge, every update
# then fails the curvature test and the solve stalls (madsuite-org/MadNLP.jl#751). `:auto` inverts the same
# rule at x0, so that B0 = I, as Ipopt's first matrix (B0 ≈ I when MadNLP's push of x0 into the bounds moves
# it). _backward! caches on x, so MadNLP's first evaluation at x0 costs nothing more; the counters are not
# touched.
function _lbfgs_init_value(nlp::quNLPModel, o::SolveOptions, x0::AbstractVector)
    o.lbfgs_init_value === :auto || return Float64(o.lbfgs_init_value)
    _check_madnlp_internals("lbfgs_init_value = :auto", "Pass a positive lbfgs_init_value")
    e = _backward!(nlp, x0)
    f, g = Float64(e.f), e.g
    gi = norm(g, Inf)
    s = gi > 100 ? 100 / gi : 1.0                    # MadNLP's objective scale (nlp_scaling_max_gradient = 100)
    fs, gg = s * f, s^2 * dot(g, g)
    ρ0 = gg < sqrt(eps()) ? 1.0 : fs ≈ 0 ? 1 / gg : abs(fs) / gg
    return 1 / (2ρ0)
end

# barrier = :auto: the monotone update for a minimum time or a constraint at the final time, and for the gates (every
# column of the propagator) of a small system without constraints; the quality function for the rest. The rule looks at
# the problem, not at the type of its cost: one state written with gate_infidelity is a state. The measurements behind
# it are in the text of the option (OPTION_SPECS)
const MONOTONE_MAX_N = 192
# a free final time: the coefficients of a model of OptimalControlModels scaled by the variable of the final time
_free_final_time(prob::quProblem) = (c = prob.model.coef; c isa _Coefficients && c.index !== nothing)
_final_constraint(prob::quProblem) = _free_final_time(prob) || any(i -> point_index(prob, i) == prob.N, eachindex(prob.points))
_gate(prob::quProblem) = prob.columns === :all && _infidelity(prob)
_auto_barrier(prob::quProblem) =
    _final_constraint(prob) ? :monotone :
    _gate(prob) && isempty(prob.points) && prob.c === nothing && prob.h === nothing &&
        dimension(prob.model) <= MONOTONE_MAX_N ? :monotone : :quality_function
_barrier(prob::quProblem, o::SolveOptions) = o.barrier === :auto ? _auto_barrier(prob) : o.barrier

# MadNLP's barrier update: built as MadNLP builds its default
# (mu_min = min(1e-4, tol) / (barrier_tol_factor + 1), barrier_tol_factor = 10), with mu_init
function _madnlp_barrier(o::SolveOptions, barrier::Symbol)
    B = barrier === :monotone ? MadNLP.MonotoneUpdate : barrier === :quality_function ? MadNLP.QualityFunctionUpdate :
        barrier === :loqo ? MadNLP.LOQOUpdate : throw(ArgumentError("barrier :$barrier is not resolved"))
    return B{Float64}(; mu_min = min(1e-4, o.tol) / 11, mu_init = o.mu_init)
end
# The barrier of a warm-started refinement stage: monotone, from a small barrier parameter, as the continuation
# of multistart. With dual_initialized MadNLP 0.11.0 skips the only factorisation before its loop, and the
# quality-function update then solves with a matrix that has no factors yet: every warm start throws at
# iteration 0 (madsuite-org/MadNLP.jl#764). LOQOUpdate is not affected (MadNLP#764): barrier = :loqo keeps its
# own update, also from mu_init = 1e-6. With 0.12.0 the quality function runs, and monotone stays the better choice:
# on 77 refined solves (CPU, n <= 64) the quality function takes 22% more iterations in the warm stages, for the
# same costs; with mu_max and the bound multipliers at 1e-4 it takes 6% fewer, but not less time.
const _WARM_MU_INIT = 1e-6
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

# The user callback of the option `callback`: `f(info)` once per solver iteration with info = (; iteration, objective,
# inf_pr, inf_du, mu, time), `time` in seconds since the start of `solve`; `true` stops. The same object serves Ipopt
# (NLPModelsIpopt 0.11.4 calls `(nlp, solver, stats)`, 0.11.3 the Ipopt-style 11 arguments) and, wrapped in
# _MadNLPCallback, MadNLP. It also holds the stop of the option `g_target`: at the first iterate with g ≤ target and the
# constraints met to `tol`, outside the restoration phases (where the solvers minimise something else).
struct _UserCallback{F}
    f::F                                # nothing: no user callback
    t0::Float64
    target::Float64                     # -Inf: no target
    tol::Float64
    stopped::Base.RefValue{Bool}        # by the user
    reached::Base.RefValue{Bool}        # by the target
end
_UserCallback(o::SolveOptions, t0) =
    _UserCallback(o.callback, Float64(t0), _target(o), o.tol, Ref(false), Ref(false))
_target(o::SolveOptions) = o.g_target === nothing ? -Inf : Float64(o.g_target)
function _user_stop!(u::_UserCallback, regular::Bool, iteration, objective, inf_pr, inf_du, mu)
    if u.f !== nothing
        info = (; iteration = Int(iteration), objective = Float64(objective), inf_pr = Float64(inf_pr),
                inf_du = Float64(inf_du), mu = Float64(mu), time = time() - u.t0)
        u.f(info) === true && return u.stopped[] = true
    end
    regular && objective <= u.target && inf_pr <= u.tol && return u.reached[] = true
    return false
end
(u::_UserCallback)(nlp, solver, stats) =
    !_user_stop!(u, solver.alg_mod == 0, stats.iter, stats.objective, stats.primal_feas, stats.dual_feas, solver.mu)
(u::_UserCallback)(alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr,
                   ls_trials) = !_user_stop!(u, alg_mod == 0, iter_count, obj_value, inf_pr, inf_du, mu)

# lbfgs_reset = :auto: the diagonal of MadNLP's compact L-BFGS set to 1 (B0 = I on its scaled problem, as
# lbfgs_init_value = :auto at the start) once the memory has been empty at LBFGS_RESET_AFTER regular iterations in a
# row. MadNLP (0.11.0 and 0.12.0)
# skips a pair with sᵀy < √ε ‖s‖ ‖y‖, and after two skips `_reset!` empties the memory but keeps the diagonal
# `kkt.hess` at its last σ; if every later pair is skipped (constraints keep sᵀy < 0), the solve is a steepest descent
# with a fixed small step until max_iter (madsuite-org/MadNLP.jl#751). The intermediate callback runs at the
# convergence test of an iteration, before the update of the matrix and the factorisation: an empty memory there
# (k ≥ 2: an update was tried) means that the last update was skipped. A skipped update leaves `kkt.hess` as it is,
# and it is the diagonal of the KKT matrix (SparseKKTSystem: a view of its values), so the reset is factorised at
# this iteration; an accepted update overwrites it with its own σ, and the reset had no effect. Regular iterations only
# (the restoration phase has its own problem). The diagonal is set only if it differs from 1 (once set, it stays at 1
# while the updates are skipped). `resets` counts the resets that were factorised: those followed by a skipped update,
# seen at the next iteration (`lbfgs_resets` in the history of the result).
# the empty memory must last this many regular iterations in a row before the reset: a short spell ends with the next
# accepted update, and a reset then would only move the path (measured: see the text of the option)
const LBFGS_RESET_AFTER = Ref(10)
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

# the wall-clock time a solver run may take (option max_time): `max_wall_time` for MadNLP and Ipopt
_wall_kw(clock) = (r = clock.deadline - time(); isfinite(r) ? (; max_wall_time = max(r, 1e-3)) : (;))
_stopped(status) = status === :user_stop || status === :max_time
# the solver did what was asked: it met `tol`, or reached `g_target`
_solved(status) = status === :converged || status === :target

# With g_target, a start that already meets it (the controls of a probe or of the previous stage, or a u0) is kept as
# it is: a solver would first push it inside the bounds, away from the target. The bounds hold within the relaxation
# of the solvers (1e-8, relative above 1). One gradient is evaluated all the same, as at the start of a solver, so that
# the kernels and init_value of the resolved options are those of the solve. Returns the result of a run of 0 iterations,
# with the multipliers of the previous stage if there is one (else zeros), or nothing.
function _start_at_target(nlp::quNLPModel, o::SolveOptions, warm)
    o.g_target === nothing && return nothing
    x, meta = copy(nlp.meta.x0), nlp.meta
    all(i -> meta.lvar[i] - 2e-8 * max(1, abs(meta.lvar[i])) <= x[i] <= meta.uvar[i] + 2e-8 * max(1, abs(meta.uvar[i])),
        eachindex(x)) || return nothing
    e = _forward!(nlp, x)
    primal = maximum(i -> max(meta.lcon[i] - e.c[i], e.c[i] - meta.ucon[i], 0.0), 1:meta.ncon; init = 0.0)
    e.f <= _target(o) && primal <= o.tol || return nothing
    primal, f = Float64(primal), Float64(e.f)
    _backward!(nlp, x)
    init_value = o.solver === :madnlp ? _lbfgs_init_value(nlp, o, x) : nothing
    y, zL, zU = warm === nothing ? (zeros(meta.ncon), zeros(length(x)), zeros(length(x))) : (warm.y, warm.zL, warm.zU)
    return (status = :target, raw = :start_at_target, x, y = copy(y), zL = copy(zL), zU = copy(zU), iter = 0,
            dual = warm === nothing ? NaN : get(warm, :dual, NaN), primal, f, init_value)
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

# The rank of an attempt, lowest first, for the retry and among the probes of multistart: a feasible attempt
# (converged, at g_target, or with a primal infeasibility at most tol) by the lower objective, converged or not (a solve
# can converge at a worse point than an unconverged one: a plateau, a stationary start), then an infeasible one by the
# lower primal infeasibility (among infeasible attempts the objective says nothing: a minimum time is lowest where the
# constraint is most violated); a NaN counts as Inf. r: anything with fields status, primal and f.
_nan_inf(x) = isnan(x) ? Inf : x
_attempt_rank(r, tol) = _solved(r.status) || r.primal <= tol ? (0, _nan_inf(r.f)) : (1, _nan_inf(r.primal))

# one solve of the NLP by the solver of the options, from (x0, y0, zL0, zU0); without `clock`
# (benches, tests), the clock starts now with the max_time of `o`
_new_clock(o::SolveOptions) = (t = time(); (t0 = t, deadline = t + o.max_time))
_run_solver(nlp::quNLPModel, o::SolveOptions, warm) = _run_solver(nlp, o, warm, _new_clock(o))
function _run_solver(nlp::quNLPModel, o::SolveOptions, warm, clock)
    r0 = _start_at_target(nlp, o, warm)
    r0 === nothing || return r0
    o.solver === :madnlp && o.stall_window > 0 &&
        return _run_once(nlp, o, warm, clock; z = o.bound_mult_init, callback = _StallStop(o.stall_window))
    return _run_once(nlp, o, warm, clock; z = o.bound_mult_init)
end
# MadNLP's linear solver: with bounds only (no constraint) the sparse part of the compact L-BFGS KKT matrix is
# diagonal, and MadNLP solves the 2 lbfgs_history columns of its low-rank update one call at a time; LDLSolver
# (pure Julia) costs 14 to 18 times less than MUMPS per iteration there. With constraints it takes the same iterations
# as MUMPS in less time (the text of the option): MUMPS, MadNLP's default, is used when asked for, or when madnlp_options
# sets options of MUMPS.
#
# The keys MadNLP 0.11 reads (`MadNLP.load_options`): its primary options, the fields of
# `MadNLPOptions`, of the options of the linear solver and of the iterative refinement. MadNLP ignores any other
# key, and names it only in its log above print_level 0, so a misspelled key would leave an agent comparing runs
# that did not differ: quOC rejects it. `LS === nothing`: the linear solver is not known yet (`solve_options`), the
# keys of both linear solvers that quOC uses are accepted; the precise check runs when the solver is called.
const _MADNLP_PRIMARY_KEYS = (:tol, :linear_solver, :callback, :kkt_system)
function _madnlp_known_keys(LS = nothing, iterator = nothing)
    ks = Set{Symbol}(_MADNLP_PRIMARY_KEYS)
    # the refinement options are those of the iterator MadNLP builds (`default_options(iterator, tol)`), Richardson
    # unless `madnlp_options` sets `iterator`
    it = iterator === nothing ? MadNLP.RichardsonOptions : typeof(MadNLP.default_options(iterator, 1e-8))
    union!(ks, fieldnames(MadNLP.MadNLPOptions), fieldnames(it))
    for L in (LS === nothing ? (MadNLP.LDLSolver, MadNLP.MumpsSolver) : (LS,))
        union!(ks, fieldnames(typeof(MadNLP.default_options(L))))
    end
    return ks
end
function _check_madnlp_keys(d::AbstractDict, LS = nothing)
    it = get(d, :iterator, nothing)
    known = _madnlp_known_keys(LS, it)
    bad = sort!([k for k in keys(d) if !(k in known)])
    isempty(bad) && return d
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
# a close name: at most two edits apart (Levenshtein), or one name a prefix of the other of at least 4 characters
function _near_key(a::String, b::String)
    (length(a) >= 4 && startswith(b, a)) && return true
    (length(b) >= 4 && startswith(a, b)) && return true
    x, y = collect(a), collect(b)
    abs(length(x) - length(y)) > 2 && return false
    prev = collect(0:length(y))
    for i in eachindex(x)
        cur = similar(prev); cur[1] = i
        for j in eachindex(y)
            cur[j+1] = min(prev[j+1] + 1, cur[j] + 1, prev[j] + (x[i] == y[j] ? 0 : 1))
        end
        prev = cur
    end
    return prev[end] <= 2
end
# Ipopt (NLPModelsIpopt) takes an `Integer`, a `Float64` (`AddIpoptNumOption`) or a `String`; it warns and drops any
# other value (a Symbol, a SubString), so quOC converts the other strings and reals and rejects the rest. The keys and
# the values are then checked by Ipopt itself (`_check_ipopt_keys`).
function _check_ipopt_values(d::AbstractDict)
    out = Dict{Symbol,Any}()
    for (k, v) in d
        out[k] = v isa Integer ? v : v isa Real ? Float64(v) : v isa AbstractString ? String(v) :
            throw(ArgumentError("ipopt_options: `$k` = $(repr(v)) must be an integer, a real or a string " *
                                "(Ipopt would ignore it" * (v isa Symbol ? "; write \"$v\")" : ")")))
    end
    return out
end
# Each key and value of `ipopt_options` set on a small problem of Ipopt, as NLPModelsIpopt sets them (by the type of the
# value): a key or a value that Ipopt refuses is an ArgumentError with Ipopt's own message, before any solve. Ipopt
# prints that message on the standard output of C; it is captured.
const _Ipopt = NLPModelsIpopt.Ipopt
_ipopt_unused(args...) = error("quOC: not called")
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

# the options of Ipopt given by the user, with `sb = "yes"` unless given: no banner of Ipopt, which it otherwise prints
# at the first solve of a process, whatever its print_level
function _ipopt_passthrough(o::SolveOptions)
    pt = _check_ipopt_values(_passthrough(o.ipopt_options, :ipopt_options, IPOPT_SET_BY_QUOC))
    haskey(pt, :sb) || (pt[:sb] = "yes")
    return pt
end

# linear_solver = :auto: LDLSolver, with constraints as well (the measurements are in the text of the option), unless
# madnlp_options sets options of MUMPS only
_madnlp_linear_solver(nlp, choice = :auto) = choice === :mumps ? MadNLP.MumpsSolver : MadNLP.LDLSolver
# whether the key k of madnlp_options is an option of MUMPS that LDLSolver does not have
function _mumps_only(k)
    mumps = fieldnames(typeof(MadNLP.default_options(MadNLP.MumpsSolver)))
    ldl = fieldnames(typeof(MadNLP.default_options(MadNLP.LDLSolver)))
    return Symbol(k) in mumps && !(Symbol(k) in ldl)
end
_mumps_keys(o::SolveOptions) = o.madnlp_options !== nothing && any(_mumps_only, keys(o.madnlp_options))
# madnlp_options without the options of MUMPS only (a NamedTuple or a Dict, as given)
function _without_mumps_keys(d)
    d === nothing && return nothing
    d isa NamedTuple && return NamedTuple(k => v for (k, v) in pairs(d) if !_mumps_only(k))
    return filter(kv -> !_mumps_only(first(kv)), d)
end
_linear_solver(o::SolveOptions) = o.linear_solver === :auto ? (_mumps_keys(o) ? :mumps : :ldl) : o.linear_solver

# The warm start of a first solve: a minimum time (or a constraint at the final time) from a feasible u0 of the user, with
# MadNLP, barrier = :auto and the default mu_init, starts from the barrier parameter of a warm start, so that the solve
# stays near its start instead of leaving it (the measurements are in the text of mu_init). Decided by the value of
# mu_init, not by whether it was given, so that a run repeated from its record with all its options does the same.
const _DEFAULT_MU_INIT = 0.1
function _warm_start(prob::quProblem, o::SolveOptions, nlp)
    (o.solver === :madnlp && o.barrier === :auto && o.u0 !== nothing && o.mu_init == _DEFAULT_MU_INIT &&
     _final_constraint(prob)) || return false
    nlp.meta.ncon == 0 && return false
    return _feasible(nlp, nlp.meta.x0)
end
# whether the point x (of the scaled variables of nlp) meets the bounds and the constraints, to 1e-6 relative
function _feasible(nlp, x)
    meta = nlp.meta
    tol(b) = 1e-6 * max(1.0, abs(b))
    inside(a, lo, up) = all(i -> lo[i] - tol(lo[i]) <= a[i] <= up[i] + tol(up[i]), eachindex(a))
    inside(x, meta.lvar, meta.uvar) || return false
    meta.ncon == 0 && return true
    k = deepcopy(nlp.counters)               # an evaluation of the rule, not of the solver: the counters are kept
    c = NLPModels.cons(nlp, x)
    foreach(f -> setfield!(nlp.counters, f, getfield(k, f)), fieldnames(typeof(k)))
    return inside(c, meta.lcon, meta.ucon)
end
const _WARM_START_RULE = "a feasible u0 in minimum time (or with a constraint at the final time): the warm start, from 1e-6 " *
                         "(MadNLP, barrier = :auto)"
# A false infeasibility: MadNLP 0.11 can stop with infeasible_problem_detected at a point that meets every
# constraint, with its stationarity not met (seen in minimum time, from random and from feasible starts). From that
# point, the warm start (:monotone, or :loqo when given, from mu_init = 1e-6) then converges, to a lower cost; at a true
# infeasibility the point fails the test of _feasible and nothing is done. Returns the second solve, or nothing.
# The second solve has the iterations left of max_iter, and uses LDLSolver whatever the linear solver of the first one:
# after a first solve with MUMPS, a second one with MUMPS stopped falsely again from 3 of 14 such points (and a third
# one, MUMPS again, from 1 of these 3, without moving), while LDLSolver converged from all of them; the options of
# MUMPS only of madnlp_options are not passed to it. The options of the first solve are kept in the result, so that a
# run repeated from its record does the same; the rule says what was done.
_second_barrier(o::SolveOptions) = o.barrier === :loqo ? :loqo : :monotone
_second_options(o::SolveOptions, st) =
    _set(o; barrier = _second_barrier(o), mu_init = _WARM_MU_INIT, max_iter = o.max_iter - st.iter,
         linear_solver = :ldl, madnlp_options = _without_mumps_keys(o.madnlp_options))
_false_infeasible_rule(o::SolveOptions) =
    "after infeasible_problem_detected at a point that meets the constraints: a second solve from that point, " *
    "warm-started ($(_second_barrier(o)), mu_init = $(_WARM_MU_INIT), LDLSolver" *
    (_mumps_keys(o) ? ", without the options of MUMPS of madnlp_options" : "") * ")"
function _second_solve(nlp::quNLPModel, o::SolveOptions, st, clock)
    (o.solver === :madnlp && st !== nothing && st.status === :infeasible_problem_detected &&
     st.iter < o.max_iter && time() < clock.deadline && _feasible(nlp, st.x)) || return nothing
    x0 = copy(nlp.meta.x0)
    copyto!(nlp.meta.x0, st.x)
    ow = _second_options(o, st)
    try
        return _run_solver(nlp, ow, nothing, clock)
    finally
        copyto!(nlp.meta.x0, x0)            # the start of the stage stays that of the first solve
    end
end
# the second solve is kept when it converges, or ends at a feasible point at a cost no higher
_keep_second(nlp, st, st2) = st2 !== nothing &&
    (_solved(st2.status) || (_feasible(nlp, st2.x) && st2.f <= st.f))
# The feasibility fallback of MadNLP 0.12 (a descent on the constraint violation after a failed restoration, up to 3 times
# 10000 iterations) is off unless madnlp_options sets it: its iterations are not counted, so max_iter would not bound a
# solve, and the callback would be called for each of them with the same iteration. MadNLP 0.11 does not have it
const _NO_FALLBACK = hasfield(MadNLP.MadNLPOptions, :feasibility_fallback) ? (; feasibility_fallback = false) : (;)
function _run_once(nlp::quNLPModel, o::SolveOptions, warm, clock; z, callback = nothing)
    user = o.callback === nothing && o.g_target === nothing ? nothing : _UserCallback(o, clock.t0)
    if o.solver === :madnlp
        reset = o.lbfgs_reset === :auto ? _LBFGSReset() : nothing
        cbkw = callback === nothing && user === nothing && reset === nothing ? (;) :
               (; intermediate_callback = _MadNLPCallback(callback, user, reset))
        iv = _lbfgs_init_value(nlp, o, nlp.meta.x0)
        LS = _madnlp_linear_solver(nlp, _linear_solver(o))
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
                           print_level = o.print_level == 0 ? MadNLP.ERROR : MadNLP.INFO)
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
    kw = warm === nothing ? (;) : (; x0 = warm.x, y0 = warm.y, zL0 = warm.zL, zU0 = warm.zU)
    ckw = user === nothing ? (;) : (; callback = user)
    st = NLPModelsIpopt.ipopt(nlp; _ipopt_passthrough(o)..., _wall_kw(clock)..., ckw...,
                              hessian_approximation = "limited-memory", limited_memory_max_history = o.lbfgs_history,
                              limited_memory_initialization = string(o.lbfgs_init),
                              tol = o.tol, acceptable_tol = o.tol, acceptable_iter = 1_000_000, max_iter = o.max_iter,
                              mu_init = o.mu_init, bound_mult_init_val = z,
                              print_level = o.print_level == 0 ? 0 : 5, kw...)
    status = st.status === :first_order ? :converged : st.status === :user ? :user_stop : st.status
    user !== nothing && user.stopped[] && (status = :user_stop)
    user !== nothing && user.reached[] && (status = :target)
    raw = get(st.solver_specific, :internal_msg, st.status)      # Ipopt's own message, e.g. :Restoration_Failed
    return (status = status, raw = raw, x = copy(st.solution), y = copy(st.multipliers),
            zL = copy(st.multipliers_L), zU = copy(st.multipliers_U), iter = st.iter,
            dual = Float64(st.dual_feas), primal = Float64(st.primal_feas), f = Float64(st.objective), init_value = nothing)
end

# a usable GPU: set by the CUDA extension to CUDA.functional
const _GPU_AVAILABLE = Ref{Function}(() -> false)

"""
    gpu_available() -> Bool

True when a GPU can run the passes: the CUDA extension is loaded (`using CUDA`) and `CUDA.functional()` holds.
"""
gpu_available() = _GPU_AVAILABLE[]()::Bool

# the thread count advised for the CPU: Julia's threads are set when Julia starts
_advised_threads(n) = n < 96 ? 8 : min(Sys.CPU_THREADS, 32)


# the checks of the device and the thread advice, shared by solve and autotune
function _check_device(prob::quProblem, o::SolveOptions)
    o.device === :gpu && !gpu_available() &&
        throw(ArgumentError("device = :gpu needs a usable GPU: load CUDA (`using CUDA`) on a machine where CUDA.functional() " *
                            "holds, or use device = :cpu"))
    if o.device === :cpu
        n, t = dimension(prob.model), _advised_threads(dimension(prob.model))
        Threads.nthreads() < t && n >= 96 &&
            @warn "solve on the CPU with $(Threads.nthreads()) Julia thread(s); $t are advised at n = $n " *
                  "(start Julia with -t $t)" maxlog = 1
    end
    return nothing
end

# the checks of the options against the problem, shared by solve and autotune: the start inside the bounds (beyond a
# relative 1e-6: the solvers relax the bounds by 1e-8, and a previous result can be on them), a target that an
# infidelity can reach
function _check_start(prob::quProblem, o::SolveOptions)
    # the solvers relax a bound by 1e-8 of the scale of the component (at least the largest finite bound): a result fed
    # back as a start (u0 = r.u, the continuation of multistart) is inside this tolerance
    scale(lo, up) = max(1.0, (abs(x) for x in (lo, up) if isfinite(x))...)
    outside(x, lo, up, κ = 1.0) = (s = max(κ, scale(lo, up)); x < lo - 1e-6 * s || x > up + 1e-6 * s)
    if o.u0 !== nothing
        U = _control_matrix(o.u0, prob.model.m, prob.N)
        for j in axes(U, 2), i in axes(U, 1)
            outside(U[i, j], prob.ulo[i], prob.uup[i]) &&
                throw(ArgumentError("u0[$i, $j] = $(U[i, j]) is outside the bounds [$(prob.ulo[i]), $(prob.uup[i])] of the " *
                                    "control $i (clamp it into them, or change the bounds)"))
        end
    end
    if o.v0 !== nothing
        v = o.v0 isa Real ? [o.v0] : o.v0
        length(v) == prob.model.q || throw(DimensionMismatch("v0 has length $(length(v)), expected q = $(prob.model.q)"))
        for (i, x) in enumerate(v)
            outside(x, prob.vlo[i], prob.vup[i], Float64(o.vscale isa Real ? o.vscale : o.vscale[i])) &&
                throw(ArgumentError("v0[$i] = $x is outside the bounds [$(prob.vlo[i]), $(prob.vup[i])] of the variable $i"))
        end
    end
    o.g_target isa Real && o.g_target < 0 && prob.g isa Union{GateFunctional,StateTransfer} &&
        throw(ArgumentError("g_target = $(o.g_target): the cost is an infidelity, which is never negative"))
    return nothing
end

"""
    solve_problem(prob; solver = :madnlp, options...) -> SolveResult

Solves the problem `prob`: the NLP model (`quNLPModel`) with
MadNLP (`CompactLBFGS`, `SparseKKTSystem`; `LDLSolver` unless `linear_solver = :mumps`, option
`linear_solver`) or Ipopt (limited memory) at `tol`,
with tuned limited-memory settings (initial
scaling `lbfgs_init = :scalar2`, history `lbfgs_history = 100`), from the initial guess, then the verification (`s` against
`2s` substeps, extrapolated). With
`substeps = :auto` (the default): solve with `s = 1`, verify, and while the
discrepancy `Δ > refine_tol` and fewer than `max_doublings` doublings, double `s`
and solve again warm-started from the previous primal and dual solution (if that
solve does not converge, once more from the previous primal values only). With
MadNLP a warm-started stage uses the monotone barrier from `mu_init = 1e-6`
(under `barrier = :loqo`, LOQO's own update from the same `mu_init`). An
unconverged stage is not refined; a refinement stage that throws or does not
converge returns the previous stage, with `refined = false`. The
options and their defaults are those of `SolveOptions`. Returns a
`SolveResult`; its `status` is `:converged` only when the solver met
`tol`. With `g_target` the solve stops as soon as `g` is at
the target instead, refines and verifies that result, and `converged` says whether the target is reached (status
`:target`, or `:target_missed`). `max_time` bounds the wall time of the
whole solve (status `:max_time`), `callback` is called once per solver iteration (`true` stops it,
status `:user_stop`), and `SolveResult.options` holds the options as resolved, every `:auto` replaced
by what was chosen, with the rule behind each choice; `autotune(prob; device, options...)` gives
the same without solving and `option_table()` lists every option. `exact_check = true` compares the result
returned, once, with the exact propagation.
"""
function solve_problem(prob::quProblem; _clock = nothing, _notes = nothing, _model = nothing, _note_start::Bool = true,
                       _kept = nothing, kwargs...)
    # `_clock` (internal): the start and the deadline of the outermost solve (option max_time), passed to the
    # inner solves of the retry and of multistart. `_notes` (internal): the warnings about the result, which an inner
    # solve leaves to the outermost one, so that only those about the result returned are shown. `_model` (internal): what
    # the run record says of the model of OptimalControlModels. `_note_start` (internal): false for the continuation of
    # multistart, whose start is a solution already (no note when it converges where it started). `_kept` (internal): a
    # vector that gets the warnings shown
    o = solve_options(; kwargs...)
    _check_device(prob, o)
    _check_start(prob, o)
    _check_stall(prob, o)
    clock = _clock === nothing ? _new_clock(o) : _clock
    notes = _notes === nothing ? String[] : _notes
    _notes === nothing && o.solver === :ipopt && (ign = filter(k -> getfield(o, k) !== :auto, _MADNLP_ONLY); !isempty(ign)) &&
        push!(notes, "solver = :ipopt: " * join(ign, ", ") * " (MadNLP only) not used; see ipopt_options for the options of Ipopt")
    r = _solve(prob, o, clock, notes, _note_start; kwargs..., record = false)
    _notes === nothing && o.exact_check && (r = _exact_check(prob, o, r, notes))       # once, on the result returned
    _notes === nothing && foreach(n -> (@warn n), notes)
    _kept === nothing || append!(_kept, notes)
    o.record === false && return r
    U0, v0 = initial_guess(prob; u0 = o.u0, v0 = o.v0, seed = o.seed)
    write_record(_record_dir(o.record), prob, o, r; start = (; u0 = U0, v0 = v0), model = _model)
    return r
end

# the option exact_check: the report of the exact propagation; a success that it contradicts is none
# the solve is done: an error there, or an interrupt, loses the report and not the result
function _exact_check(prob::quProblem, o::SolveOptions, r::SolveResult, notes; report = _exact_report)
    rep = try
        report(prob, r)
    catch e
        push!(notes, "exact_check: not done, the result is returned without it ($(first(sprint(showerror, e), 400)))")
        return r
    end
    r.timings[:exact_check] = rep.time
    r = _with(r; exact_check = rep)
    if rep.Δ > o.refine_tol && r.refined !== false
        push!(notes, "exact_check: Δ = $(rep.Δ) against the exact propagation, above refine_tol = $(o.refine_tol) (raise substeps)")
        o.substeps === :auto && (r = _with(r; converged = false))
    end
    if r.status === :target && rep.g_exact > _target(o)
        push!(notes, "exact_check: g = $(prob.maximised ? -rep.g_exact : rep.g_exact) by the exact propagation misses g_target")
        r = _with(r; status = :target_missed, converged = false)
    end
    return r
end

# the options with some fields replaced
_set(o::SolveOptions; kw...) = SolveOptions(; (k => (haskey(kw, k) ? kw[k] : getfield(o, k)) for k in fieldnames(SolveOptions))...)

# the result with some fields replaced; its resolved options with some values and rules replaced
_with(r::SolveResult; kw...) = SolveResult((haskey(kw, f) ? kw[f] : getfield(r, f) for f in fieldnames(SolveResult))...)
_with_options(r::SolveResult, vals::NamedTuple, rules::NamedTuple = NamedTuple()) =
    _with(r; options = _merge_options(r.options, vals, rules))
_merge_options(ro::ResolvedOptions, vals::NamedTuple, rules::NamedTuple = NamedTuple()) =
    ResolvedOptions(merge(NamedTuple(ro), vals, (; rules = merge(ro.rules, rules))))

# the model of one stage of the :auto loop (and of autotune)
_stage_model(prob, o::SolveOptions, U, v, s, y0, knobs) =
    quNLPModel(prob; substeps = s, vscale = o.vscale, x0 = vcat(vec(U), v), y0,
                functional_backend = o.functional_backend, composition = o.composition,
                layout = o.layout, class_order = o.class_order, grouping = o.grouping,
                dense_max = o.dense_max, dense_max_verify = o.dense_max_verify,
                layout_intervals = o.layout_intervals, checks = o.checks, threaded = o.threaded,
                v_measure = v, device = o.device, backward_kernel = o.backward_kernel, gpu_knobs = knobs)

# the options of MadNLP that Ipopt ignores (stall_window is refused with Ipopt, by solve_options)
const _MADNLP_ONLY = (:barrier, :linear_solver, :lbfgs_init_value, :lbfgs_reset)

# a solve that converges at the cost of its start: its start is stationary (a plateau, zero controls), the result may be
# no minimum; the retry treats such a solve as unconverged (_solve_retry looks for this note)
const _STATIONARY_NOTE = "the solve converged at the cost of its start"
_stationary(notes) = any(n -> startswith(n, _STATIONARY_NOTE), notes)

# the time of the solve: the layers, the optimisation and the check, which is a part of the stopping criterion
_total!(t) = (t[:total] = t[:layers] + t[:optimisation] + t[:check]; t)

# the report of `f()`, a verification; `nothing`, with a note, when the device has not enough memory for it (for the
# propagator itself: a check that does not fit runs on the CPU): the result is kept, and _solve says whether it is a success
function _verified(f, notes)
    try
        return f()
    catch e
        _out_of_device_memory(e) || rethrow()
        push!(notes, "the verification does not fit on the GPU, and the result is returned unverified " *
                     "(infos(sol)[:verification] is nothing): $(first(sprint(showerror, e), 400))")
        return nothing
    end
end

function _solve(prob::quProblem, o::SolveOptions, clock, notes, check_start::Bool = true; kwargs...)
    o.retry === :multistart && return _solve_retry(prob, o, clock, notes; kwargs...)
    o.multistart > 1 && return _solve_multistart(prob, o, clock, notes; kwargs...)
    explicit = keys(kwargs)
    knobs = _gpu_knobs(o, explicit)
    m, N, q = prob.model.m, prob.N, prob.model.q
    U, v = initial_guess(prob; u0 = o.u0, v0 = o.v0, seed = o.seed)
    s = o.substeps === :auto ? 1 : Int(o.substeps)
    warm = nothing
    history = NamedTuple[]
    timings = Dict(:layers => 0.0, :optimisation => 0.0, :check => 0.0, :total => 0.0, :forward => 0.0, :backward => 0.0)
    passes = Dict(:forward => 0, :backward => 0)
    total = 0
    local nlp, st, rep
    doublings = 0
    drift = 0.0
    prev = nothing                          # the last converged stage (or at g_target), returned when a refinement stage fails
    stagefailed = false
    stopped = :none                         # :user_stop or :max_time once the solve is stopped
    ranwarm = false                         # whether the solve of the stage returned was warm-started
    warmstart = false                       # whether the first stage starts from a small barrier (_warm_start)
    secondsolve = false                     # whether the first stage is the second solve of _second_solve
    f0 = nothing                            # the cost at the start (check_start)
    # a start that may be stationary: a seeded one, or zero controls; a u0 of the user's own is often a previous solution
    check_start &= o.u0 === nothing || all(iszero, o.u0)
    while true
        # a refinement stage that throws, in its model or its solve, fails: the previous stage is returned
        # (below); an exception in the first stage propagates, and so does an interrupt or an out-of-memory error
        # in any stage
        failed = false
        stagefail(e) = (warm === nothing || e isa InterruptException || e isa OutOfMemoryError) ? rethrow(e) :
                       (push!(notes, "substeps = :auto: the refinement stage s = $s failed ($(first(sprint(showerror, e), 400))); " *
                              "the stage s = $(prev.s) is returned, not refined"); failed = true; nothing)
        tp = @elapsed nlp_s = try
            _stage_model(prob, o, U, v, s, warm === nothing ? nothing : warm.y, knobs)
        catch e
            stagefail(e)
        end
        timings[:layers] += tp
        retried = false
        it = 0                              # the iterations of this stage, its retry included
        if !failed
            nlp = nlp_s
            # the cost at the start, from the cache of the model, where the solver finds it again
            check_start && warm === nothing && f0 === nothing && (f0 = Float64(_forward!(nlp, nlp.meta.x0).f))
            # the warm start of the first stage only (_warm_start): a later cold retry keeps the options as given
            firststage = warm === nothing && doublings == 0
            firststage && !warmstart && _warm_start(prob, o, nlp) && (warmstart = true)
            ow = warmstart && firststage ? _set(o; mu_init = _WARM_MU_INIT) : o
            ts = @elapsed st = try
                _run_solver(nlp, ow, warm, clock)
            catch e
                # a warm-started solve that throws is retried from the primal values, below
                warm === nothing || e isa InterruptException || e isa OutOfMemoryError ? rethrow() : nothing
            end
            st === nothing || (it += st.iter)
            st !== nothing && _stopped(st.status) && (stopped = st.status)
            # a false infeasibility of the first stage (_second_solve): once more from its point
            if warm === nothing && stopped === :none
                # a second solve that throws is no second solve: the first one is returned, as without the rule
                thrown = nothing
                ts += @elapsed st2 = try
                    _second_solve(nlp, o, st, clock)
                catch e
                    e isa InterruptException || e isa OutOfMemoryError ? rethrow() : (thrown = e; nothing)
                end
                found = "the solver stopped with infeasible_problem_detected at a point that meets the constraints (to 1e-6)"
                thrown === nothing ||
                    push!(notes, found * "; a second solve from it threw ($(first(sprint(showerror, thrown), 200))); the " *
                                 "point is returned, and is no minimum (try it as the start u0, v0, or solver = :ipopt)")
                if st2 !== nothing
                    it += st2.iter
                    if _keep_second(nlp, st, st2)
                        # one entry of history per solve: the first one here, the second one as the stage, below
                        push!(history, (substeps = s, status = st.status, iterations = st.iter, Δ = NaN, retried = false,
                                         lbfgs_resets = get(st, :resets, nothing)))
                        push!(notes, found * "; a second solve from it, warm-started, with LDLSolver, ended $(st2.status) and is returned")
                        _stopped(st2.status) && (stopped = st2.status)
                        st = st2
                        secondsolve = true
                    else
                        push!(history, (substeps = s, status = st2.status, iterations = st2.iter, Δ = NaN, retried = true,
                                         lbfgs_resets = get(st2, :resets, nothing)))
                        push!(notes, found * ", and is no minimum; a second solve from it, with LDLSolver, ended $(st2.status) " *
                                     "and is not kept; the point is returned (try it as the start u0, v0, or solver = :ipopt)")
                    end
                end
            end
            if warm !== nothing && (st === nothing || !_solved(st.status)) && stopped === :none &&
               time() < clock.deadline
                # a warm-started refinement that throws or does not converge (seen once with Ipopt,
                # Error_In_Step_Computation near the optimum, depending on rounding): once more from
                # the primal values of the previous solution only
                ts += @elapsed st = try
                    _run_solver(nlp, o, nothing, clock)
                catch e
                    stagefail(e)
                end
                st === nothing || (it += st.iter)
                st !== nothing && _stopped(st.status) && (stopped = st.status)
                retried = true
            end
            timings[:optimisation] += ts
            timings[:forward] += nlp.timers[:forward]
            timings[:backward] += nlp.timers[:backward]
            passes[:forward] += nlp.passes[:forward]
            passes[:backward] += nlp.passes[:backward]
        end
        total += it
        if warm !== nothing && (failed || st === nothing || !_solved(st.status))
            # a refinement stage that fails or does not converge, also from the primal values:
            # the previous stage, converged with Δ > refine_tol, is returned, so `refined` is false.
            # The timings, passes and total iterations count the failed stage; `counters` are those of the stage returned.
            failed || st === nothing ||
                push!(notes, "substeps = :auto: the refinement stage s = $s ended $(st.status); the stage " *
                             "s = $(prev.s) is returned, not refined")
            push!(history, (substeps = s, status = failed || st === nothing ? :failed : st.status, iterations = it,
                            Δ = NaN, retried = retried, lbfgs_resets = st === nothing ? nothing : get(st, :resets, nothing)))
            (; nlp, st, rep, s, U, v, ranwarm) = prev
            doublings -= 1
            stagefailed = true
            break
        end
        ranwarm = warm !== nothing && !retried
        drift = max(drift, nlp.drift_max[])
        U = reshape(st.x[1:m*N] .* repeat(nlp.κu, N), m, N)
        v = st.x[m*N+1:end] .* nlp.κv
        rep = o.verify ? _verified(() -> verification(nlp.P, U, v; notes), notes) : nothing
        rep === nothing || (timings[:check] += rep.time)
        nlp.tables_valid[] = false          # verification ran on the propagator of the model
        push!(history, (substeps = s, status = st.status, iterations = st.iter, Δ = rep === nothing ? NaN : rep.Δ,
                        retried = retried, lbfgs_resets = get(st, :resets, nothing)))
        # no refinement after an unconverged stage: its duals are no start, and Δ of an
        # unconverged solve says little. With g_target, also while the model is at the target and the reference is not
        if o.substeps === :auto && rep !== nothing && _solved(st.status) && doublings < o.max_doublings &&
           (rep.Δ > o.refine_tol || rep.g_model <= _target(o) < rep.g_exact)
            if time() < clock.deadline
                prev = (; nlp, st, rep, s, U, v, ranwarm)
                s *= 2
                doublings += 1
                warm = (x = st.x, y = st.y, zL = st.zL, zU = st.zU, dual = st.dual)
                continue
            end
            # max_time spent: no new stage
            stopped = :max_time
            push!(notes, "substeps = :auto: max_time = $(o.max_time) s spent; the refinement stage s = $(2s) is not " *
                         "started (the result is not refined)")
        end
        break
    end
    # the model values at the solution, from the cache of the last model
    x = st.x
    e = _forward!(nlp, x)
    nc = nlp.nc
    c = reshape(e.c[1:nc*N], nc, N)
    d = [collect(Float64, e.c[nc*N+first(r)-1:nc*N+last(r)-1]) for r in nlp.OD.rows[2:end]]
    h = e.c[nc*N+nlp.nd+1:end]
    active = count(i -> abs(e.c[i] - nlp.meta.ucon[i]) <= 1e-6 || abs(e.c[i] - nlp.meta.lcon[i]) <= 1e-6, 1:nc*N)
    refined = rep === nothing ? nothing : rep.Δ <= o.refine_tol
    if refined === false && !stagefailed && stopped === :none      # a failed or stopped stage has said so
        # only the :auto loop promises Δ ≤ refine_tol; with a fixed s the solve stands, Δ is reported
        push!(notes, o.substeps === :auto ?
            "substeps = :auto: Δ = $(rep.Δ) above refine_tol = $(o.refine_tol) after $(doublings) doublings (s = $s); " *
            "the result is not refined (raise max_doublings, or refine_tol)" :
            "substeps = $s (fixed): Δ = $(rep.Δ) above refine_tol = $(o.refine_tol) (reported in `infos(sol)[:refined]`" *
            (o.g_target === nothing ? "; `successful(sol)` follows the solver)" : ")"))
    elseif refined === false && !stagefailed && stopped === :user_stop
        push!(notes, _user_stop_note(rep, o))
    end
    an = nlp.P.analysis
    cand = an.candidates[an.selected]
    layout = cand.family.kind === :dense ? "dense (L = 1)" : "L = $(cand.L), $(cand.family.kind), candidate $(an.selected)"
    status = stopped === :none ? st.status : stopped
    if o.g_target !== nothing && _solved(status)
        # at the target by the reference (by the model without verification), whatever ended the solver
        gref = rep === nothing ? e.f : rep.g_exact
        shown(x) = prob.maximised ? -x : x
        status = gref <= _target(o) ? :target : :target_missed
        status === :target_missed &&
            push!(notes, "g_target = $(shown(o.g_target)) is missed: g = $(shown(gref))" * (e.f <= _target(o) ?
                  " by the verification, $(shown(e.f)) for the model with s = $s substeps (raise substeps, or max_doublings)" :
                  ", where the solver converged (a local minimum: try another seed, multistart, or a longer duration)"))
    end
    # substeps = :auto and g_target promise a result that the verification has checked: without it (_verified), no success
    unchecked = o.verify && rep === nothing && (o.substeps === :auto || o.g_target !== nothing)
    unchecked && _solved(status) && push!(notes, "`successful(sol)` is false: " * (o.g_target === nothing ?
        "substeps = :auto could not check that the result is refined" : "g_target is reached by the model, and could not be checked"))
    if f0 !== nothing && status === :converged && e.f >= f0 - 1e-8 * max(1.0, abs(f0)) && !(_infidelity(prob) && e.f <= o.retry_tol)
        push!(notes, _STATIONARY_NOTE * " ($(prob.maximised ? -e.f : e.f)): the start is stationary (a plateau, zero controls), " *
                     "and the result may be no minimum; try another seed, u0" * (prob.model.q > 0 ? ", v0" : "") * " or multistart")
    end
    ro = _resolved_options(prob, o, nlp, explicit; s, warm = ranwarm, init_value = get(st, :init_value, nothing))
    warmstart && !ranwarm && (ro = _merge_options(ro, (; mu_init = _WARM_MU_INIT), (; mu_init = _WARM_START_RULE)))
    # the options are those of the first solve (a record repeats the run); the rule says that a second solve followed
    secondsolve && (ro = _merge_options(ro, NamedTuple(), (; barrier = string(ro.rules.barrier, "; ", _false_infeasible_rule(o)),
                                                            linear_solver = string(ro.rules.linear_solver, "; the second solve, " *
                                                                                   "returned: LDLSolver"))))
    return SolveResult(collect(range(0, prob.tf; length = N + 1)), Matrix(U), collect(v), e.f, Dict{Symbol,Array{Float64}}(),
                       Matrix(c), d, collect(h), rep, nothing, s, history, status,
                       _solved(status) && !unchecked && (o.substeps !== :auto || refined !== false), st.raw, st.iter, total,
                       st.dual, st.primal,
                       (y = st.y, zL = st.zL, zU = st.zU), active, _total!(timings), deepcopy(nlp.counters), passes,
                       refined, drift, an, layout, ro)
end

_user_stop_note(rep, o::SolveOptions) =
    "stopped by the callback: Δ = $(rep.Δ) above refine_tol = $(o.refine_tol), and the result is not refined (the option " *
    "g_target stops at a value of g and refines)"

# The iterations, times and passes of `first` added to `r`, `hist` before r's history: the combined result
function _combined(r::SolveResult, first::AbstractVector{SolveResult}, hist::AbstractVector)
    for p in first, k in keys(p.timings)
        r.timings[k] = get(r.timings, k, 0.0) + p.timings[k]
    end
    for p in first, k in keys(p.passes)
        r.passes[k] = get(r.passes, k, 0) + p.passes[k]
    end
    return _with(r; history = vcat(hist, r.history),
                 total_iterations = r.total_iterations + sum((p.total_iterations for p in first); init = 0))
end

# a solve stopped by the user or by max_time: the result kept says so, and is not converged (the
# rule of _solve, where a converged stage whose refinement is not started is :max_time too)
_mark_stopped(r::SolveResult, stop::Symbol) = stop === :none ? r : _with(r; status = stop, converged = false)
_stop_of(rs...) = (i = findfirst(r -> _stopped(r.status), rs); i === nothing ? :none : rs[i].status)

# retry = :multistart: for a retryable problem (a built-in infidelity, no constraint; any other problem is solved as
# with retry = :none), the solve as asked; if it ends unconverged with g > retry_tol (with g_target: if it misses the
# target, converged or not), a multistart solve from the
# seeded starts, and the better of the two by _attempt_rank. The result is the one kept, with the iterations, times
# and passes of both, and a history entry (retry, kept) before the entries of both. Variables v (a time-scaled
# model, for instance) are allowed: the cost is still an infidelity that goes to zero
_infidelity(prob::quProblem) = (prob.g isa GateFunctional || prob.g isa StateTransfer) && !prob.maximised
_retryable(prob::quProblem) = _infidelity(prob) && isempty(prob.points) && prob.c === nothing && prob.h === nothing

# stall_window assumes a cost that goes to zero, as the retry: refused where the retry does not apply (a minimum time stops
# at the first check, a maximised or negative cost is never below half its value of k iterations earlier)
_check_stall(prob::quProblem, o::SolveOptions) = o.stall_window == 0 || _retryable(prob) ||
    throw(ArgumentError("stall_window is for a built-in infidelity to minimise with no constraint other than bounds " *
                        "(a cost that goes to zero): use callback"))

# whether the retry applies to the solve of `prob` under `o`, and the rule (SolveResult.options, autotune)
function _retry_rule(prob::quProblem, o::SolveOptions, explicit)
    o.retry === :none && return :none, "given"
    o.max_iter < o.retry_after && return :none, "off: max_iter < retry_after (a deliberate cap)"
    o.multistart > 1 && return :none, "off: multistart > 1 is given"
    _retryable(prob) || return :none, "off: the cost is not a built-in infidelity without constraints"
    return :multistart, _src(:retry, explicit, "a multistart from the seeded starts if the solve " *
                             (o.g_target === nothing ? "ends unconverged with g > retry_tol" : "misses g_target"))
end

# the stall window of the first solve of the retry (MadNLP), so that the retry starts early: retry_after, unless
# stall_window > 0; the option and its rule, empty when nothing is changed. By the value, not by whether it was given:
# the options of a run record, which hold the default 0, replay the same solve
function _retry_stall(o::SolveOptions)
    (o.solver !== :madnlp || o.stall_window > 0) && return (;), (;)
    return (; stall_window = o.retry_after), (; stall_window = "the first solve of the retry stops on a stall over retry_after")
end

# whether the solve needs no retry: converged, or converged without the verification that would make it a success
# (_verified): another start would lack the same memory
_solver_converged(r::SolveResult) = r.converged || (r.verification === nothing && _solved(r.status))

function _solve_retry(prob::quProblem, o::SolveOptions, clock, notes; kwargs...)
    retry, rule = _retry_rule(prob, o, keys(kwargs))
    # a max_iter below retry_after is a deliberate cap (warm-up and probe calls, short tests): no retry
    # and a multistart asked by the user is not repeated; the retry, its stall stop and its threshold retry_tol assume
    # an infidelity that goes to zero: only a built-in gate or state-transfer infidelity with no point, c or h
    # constraint is retried. A minimum time or a population is solved as asked.
    retry === :none &&
        return _with_options(solve_problem(prob; kwargs..., _clock = clock, _notes = notes, retry = :none), (; retry), (; retry = rule))
    stall, srule = _retry_stall(o)
    n1, n2 = String[], String[]                        # the warnings of each solve: those of the one kept are shown
    r1 = _with_options(solve_problem(prob; kwargs..., _clock = clock, _notes = n1, retry = :none, stall...), (; retry), (; retry = rule, srule...))
    # a solve that converged where it started is retried (with g_target, a converged solve has reached it)
    solved = _solver_converged(r1)
    done = (solved && !_stationary(n1)) || r1.g <= something(o.g_target, o.retry_tol) || _stopped(r1.status)
    if done || time() >= clock.deadline                                      # no time left for the retry
        append!(notes, n1)
        return done || solved ? r1 : _mark_stopped(r1, :max_time)
    end
    r2 = solve_problem(prob; kwargs..., _clock = clock, _notes = n2, retry = :none, u0 = nothing, multistart = o.retry_multistart)
    rank(r) = _attempt_rank((; r.status, primal = r.primal_infeasibility, f = r.g), o.tol)
    kept = rank(r2) < rank(r1) ? 2 : 1
    r, other = kept == 2 ? (r2, r1) : (r1, r2)
    append!(notes, kept == 2 ? n2 : n1)
    hist = NamedTuple[(retry = :multistart, kept = kept, g = (r1.g, r2.g), status = (r1.status, r2.status))]
    hist = vcat(hist, kept == 2 ? r1.history : NamedTuple[])
    r = _combined(r, [other], hist)
    kept == 1 && append!(r.history, other.history)
    ranrule = rule == "given" ? rule : rule * "; the retry was run and kept"      # the history says it in both cases
    r = kept == 2 ? _with_options(r, (; retry), (; retry = ranrule)) : r
    return _mark_stopped(r, _stop_of(r2))
end

# multistart: probes from the seeded starts, multistart_iter iterations each (s = 1 or the given substeps, no
# verification), stopped at the first feasible probe below multistart_tol; the best probe (feasible
# by g, converged or not, then infeasible by the violation) is continued with a small barrier under the other options (a probe at
# g_target is the last one, and its continuation only verifies and refines it, see _start_at_target). The result
# is the continuation's, with the probes' iterations, times and passes added and one history entry per probe before its
# own. Once max_time is spent or the user stops, no new probe or continuation starts and the best probe is returned, verified if asked.
function _solve_multistart(prob::quProblem, o::SolveOptions, clock, notes; kwargs...)
    sp = o.substeps === :auto ? 1 : o.substeps
    probes = SolveResult[]
    stop = :none
    for k in 0:o.multistart-1
        k > 0 && time() >= clock.deadline && (stop = :max_time; break)
        # the variable: from the seed as well after the first probe, when it is not given
        vk = k > 0 && o.v0 === nothing ? (; v0 = _drawn_variable(prob.vlo, prob.vup, Xoshiro(o.seed + k))) : (;)
        r = solve_problem(prob; kwargs..., vk..., _clock = clock, _notes = String[], multistart = 1, seed = o.seed + k,
                          max_iter = o.multistart_iter, substeps = sp, verify = false)
        push!(probes, r)
        _stopped(r.status) && (stop = r.status; break)
        r.status === :target && break
        # the threshold is for a cost that goes to zero: a built-in infidelity (an energy or the opposite of a cost to
        # maximise can be below it at any probe)
        _infidelity(prob) && r.g < o.multistart_tol && r.primal_infeasibility <= o.tol && break
    end
    # the best probe: feasible (converged or not) by g, then infeasible by the violation
    best = probes[argmin([_attempt_rank((; r.status, primal = r.primal_infeasibility, f = r.g), o.tol) for r in probes])]
    hist = NamedTuple[(probe = o.seed + k - 1, status = p.status, iterations = p.total_iterations, g = p.g)
                      for (k, p) in enumerate(probes)]
    vals = (; multistart = o.multistart, multistart_iter = o.multistart_iter, seed = o.seed, u0 = nothing, v0 = _brief(o.v0))
    rule = "probes of multistart_iter iterations from the seeded starts, the best continued with barrier = :monotone (:loqo when given), mu_init = 1e-6"
    if stop === :none && time() >= clock.deadline
        stop = :max_time
    end
    if stop !== :none
        r = _combined(best, [p for p in probes if p !== best], hist)
        if o.verify
            rep = _verified(notes) do
                r.timings[:layers] += @elapsed P =
                    _stage_model(prob, o, r.u, r.v, r.substeps, nothing, _gpu_knobs(o, keys(kwargs))).P
                verification(P, r.u, r.v; notes)
            end
            rep === nothing || (r.timings[:check] += rep.time)
            _total!(r.timings)
            if rep !== nothing
                r = _with(r; verification = rep, refined = rep.Δ <= o.refine_tol)
                r.refined || stop !== :user_stop || push!(notes, _user_stop_note(rep, o))
            end
        end
        # the probe ran with max_iter = multistart_iter, no verification: the options say the caller's
        vals = merge(vals, (; max_iter = o.max_iter, verify = o.verify))
        return _mark_stopped(_with_options(r, vals, (; multistart = rule * "; stopped before the continuation (the result is the best probe)")), stop)
    end
    r = solve_problem(prob; kwargs..., _clock = clock, _notes = notes, _note_start = false, multistart = 1, u0 = best.u, v0 = best.v,
                      barrier = _second_barrier(o), mu_init = _WARM_MU_INIT)
    # the best probe was at g_target and no solver ran after it: its multipliers and optimality
    r.total_iterations == 0 && r.solver_status === :start_at_target &&
        (r = _with(r; multipliers = best.multipliers, optimality = best.optimality))
    r = _with_options(_combined(r, probes, hist), vals,
                      (; multistart = rule, barrier = "the continuation of the best probe", mu_init = "the continuation of the best probe"))
    return _mark_stopped(r, _stop_of(r))
end

# ---------------------------------------------------------------------------------------------------------------------
# The resolved options (SolveResult.options, autotune)

# filled by the CUDA extension: the GPU choices of a propagator (gpu_resolved)
const _GPU_RESOLVE = Ref{Function}(P -> nothing)

_brief(x) = x === nothing || x isa Symbol || x isa Number ? x :
            x isa AbstractVector && length(x) <= 16 ? collect(x) : (; given = string(typeof(x)), size = size(x))

# the rule behind a choice: "given" for an option the caller set, else the rule
_src(k, explicit, rule) = k in explicit ? "given" : rule

"""
    _resolved_options(prob, o, nlp, explicit; s, warm, init_value) -> ResolvedOptions

The options of the solve of `prob` under `o` on the model `nlp` (its last stage), every `:auto` replaced by what
was chosen: one entry per field of `SolveOptions` (in its order), then `n`, `ncol`, `column_blocks`, `forward_kernel`,
`forward_rows`, `backward_shape`, `gpu_device`, `gpu_internal`, and `rules`, the rule behind each choice
(`"given"` for an option the caller set). `explicit`: the options the caller set; `s`: the final substeps;
`warm`: whether the stage returned was warm-started; `init_value`: MadNLP's `init_value`.
"""
function _resolved_options(prob::quProblem, o::SolveOptions, nlp, explicit; s::Integer, warm::Bool, init_value)
    P = nlp.P
    an = P.analysis
    cand = an.candidates[an.selected]
    madnlp = o.solver === :madnlp
    cpu = o.device === :cpu
    g = cpu ? nothing : _GPU_RESOLVE[](P)
    ipo = _passthrough(o.ipopt_options, :ipopt_options, IPOPT_SET_BY_QUOC)
    kern(launched) = cpu ? :cpu : launched === nothing ? :none : launched.kernel
    fwd = g === nothing ? nothing : g.forward
    bwd = g === nothing ? nothing : g.backward
    DT = P.dtables
    knob(k, ref) = DT === nothing ? nothing : _knob(DT, k, ref)
    vals = Dict{Symbol,Any}(k => getfield(o, k) for k in fieldnames(SolveOptions))
    vals[:substeps] = Int(s)
    vals[:u0] = _brief(o.u0)
    vals[:v0] = _brief(o.v0)
    vals[:vscale] = _brief(o.vscale)
    vals[:functional_backend] = sprint(show, o.functional_backend)
    vals[:callback] = o.callback === nothing ? nothing : :given
    vals[:layout] = (; candidate = an.selected, L = cand.L, family = cand.family.kind)
    vals[:class_order] = o.class_order === nothing ? nothing : collect(Int, o.class_order)
    vals[:threaded] = length(P.blocks) > 1
    vals[:backward_kernel] = kern(bwd)
    vals[:lbfgs_init_value] = madnlp ? init_value : nothing
    vals[:lbfgs_reset] = madnlp ? o.lbfgs_reset : nothing
    vals[:linear_solver] = madnlp ? _linear_solver(o) :
                           Symbol(get(ipo, :linear_solver, "mumps"))
    vals[:barrier] = madnlp ? (warm ? (o.barrier === :loqo ? :loqo : :monotone) : _barrier(prob, o)) :
                     Symbol(get(ipo, :mu_strategy, "monotone"))
    vals[:mu_init] = madnlp && warm ? _WARM_MU_INIT : o.mu_init
    vals[:gpu_threads_forward] = fwd === nothing ? nothing : fwd.threads
    vals[:gpu_threads_backward] = bwd === nothing || bwd.kernel !== :k2b ? nothing : bwd.threads
    vals[:k2a_skip_max_D] = g === nothing ? nothing : knob(:k2a_skip_max_D, K2A_SKIP_MAX_D[])
    gpurule(k, rule) = cpu ? "device = :cpu: not used" : _src(k, explicit, rule)
    rules = (;
        solver = _src(:solver, explicit, "default"),
        substeps = o.substeps === :auto ? "s = 1, doubled while Δ > refine_tol, up to max_doublings, warm-started" : "given",
        composition = _src(:composition, explicit, "default: BM4, of order 4"),
        device = "the user's choice",
        layout = o.layout === :auto ? "the cheapest candidate by the cost model, tie-break $(an.tiebreak)" : "given",
        threaded = o.threaded === :auto ? "blocks of columns when they pay (more than one thread, ncol ≥ 4, n ncol large enough)" : "given",
        forward_kernel = cpu ? "device = :cpu: the CPU passes" : !FORWARD_2B_ON[] ? "forced to :k2a by FORWARD_2B_ON" :
                         ":k2b when the column fits in shared memory, D ≤ 16 and the phase angles are bounded, else :k2a",
        backward_kernel = cpu ? "device = :cpu: the CPU passes" :
                          o.backward_kernel === :auto ? ":k2b when every block has a path and the columns and accumulators fit, else :k2a" : "given",
        gpu_threads_forward = gpurule(:gpu_threads_forward, "k2b_threads(n, Dmax) for :k2b; the workgroup size for :k2a"),
        gpu_threads_backward = gpurule(:gpu_threads_backward, "k2b_bwd_threads, k2b_bwd_threads_shared, k2b_bwd_threads_owner"),
        k2a_skip_max_D = gpurule(:k2a_skip_max_D, "drift-only sums skipped for D ≤ 12 on the warp kernel"),
        lbfgs_history = _src(:lbfgs_history, explicit, "default: 100"),
        lbfgs_init = _src(:lbfgs_init, explicit, "default: :scalar2"),
        lbfgs_init_value = !madnlp ? "Ipopt: not used" : o.lbfgs_init_value === :auto ? "B0 = I on MadNLP's scaled problem at the start" : "given",
        lbfgs_reset = !madnlp ? "Ipopt: not used" :
                      o.lbfgs_reset === :auto ? "the diagonal set to 1 when the memory has been empty at $(LBFGS_RESET_AFTER[]) iterations in a row" : "given",
        linear_solver = !madnlp ? "Ipopt: its default unless ipopt_options sets it" :
                        o.linear_solver === :auto ? (_mumps_keys(o) ? "MUMPS: madnlp_options sets options of MUMPS" : "LDLSolver") : "given",
        barrier = !madnlp ? "Ipopt: its mu_strategy (monotone unless ipopt_options sets it)" :
                  warm ? "the warm-started refinement stage" :
                  o.barrier === :auto ? ":monotone for a minimum time or a constraint at the final time, and for a gate without " *
                                       "constraints up to n = $MONOTONE_MAX_N, else the quality function" : "given",
        mu_init = madnlp && warm ? "the warm-started refinement stage" : _src(:mu_init, explicit, "default: 0.1"),
        retry = _src(:retry, explicit, "where it applies: a multistart from the seeded starts after an unconverged solve"),
        stall_window = _src(:stall_window, explicit, "default: off"),
        multistart = _src(:multistart, explicit, "default: off"),
        max_time = _src(:max_time, explicit, "default: no limit"))
    n, k = size(P.E)
    # the GPU settings that are not options, as used (for the run records)
    internal = g === nothing ? nothing :
        (; g.forward_rows_min_D, g.backward_shared_min_D, g.backward_owner_min_D, g.k2a_workgroup,
         k2a_cols_per_item = knob(:k2a_cols_per_item, BWD_CPW[]),
         k2a_warp_kernel = knob(:k2a_warp_kernel, BWD_GATE_GPU_ON[]) && BWD_GATE_GPU[] !== nothing,
         g.k2a_warp_threads, g.k2a_warp_cols)
    extra = (; n, ncol = k, column_blocks = length(P.blocks), forward_kernel = kern(fwd),
             forward_rows = fwd === nothing || fwd.kernel !== :k2b ? nothing : fwd.rows,
             backward_shape = bwd === nothing || bwd.kernel !== :k2b ? nothing : (; bwd.DMIN, bwd.DOWN, bwd.VS),
             gpu_device = g === nothing ? nothing : g.device, gpu_internal = internal, rules)
    return ResolvedOptions(merge(NamedTuple{fieldnames(SolveOptions)}(Tuple(vals[k] for k in fieldnames(SolveOptions))), extra))
end

"""
    autotune(prob; device = :cpu, options...) -> ResolvedOptions

The options `solve_problem(prob; device, options...)` would use for this problem on this host and device, without solving:
the preprocessing of the first stage is built (the layer analysis and its layout, the
blocks of columns, the gate tables and, with `device = :gpu`, the device tables), one gradient is evaluated at the
start (as the solver's first evaluation, on the device: the forward and backward kernels are selected and launched
by their rules), and every `:auto` is resolved. The options given override the defaults, as in `solve`. The result
has the fields of `infos(sol)[:options]` after a solve: one per option of `SolveOptions`, then `n`, `ncol`, `column_blocks`,
`forward_kernel`, `forward_rows`, `backward_shape`, `gpu_device`, `gpu_internal` (the settings of the kernels that are
not options) and `rules` (the rule behind each choice); it is read as a `NamedTuple`
(`a.barrier`, `a.rules.barrier`) and displayed as a table of the choices.

What depends on the solve itself is resolved for its first stage: `substeps = :auto` gives `1` (the loop doubles it
while `Δ > refine_tol`; `infos(sol)[:substeps]` is the final one), a warm-started stage changes MadNLP's
barrier (`:monotone` from `mu_init = 1e-6`, see the option `barrier`), and with `multistart > 1` the barrier given is
that of the continuation of the best probe.
"""
function autotune(prob::quProblem; device = :cpu, kwargs...)
    o = solve_options(; device, kwargs...)
    _check_device(prob, o)
    _check_start(prob, o)
    _check_stall(prob, o)
    explicit = keys(kwargs)
    retry, rrule = _retry_rule(prob, o, explicit)
    # the options of the solve that runs first: the retry's first solve stops on a stall (MadNLP), a multistart
    # continues with the monotone barrier (:loqo when given, as the other warm starts) from a small parameter
    ol = _set(o; retry = :none)
    stall, srule = retry === :multistart ? _retry_stall(o) : ((;), (;))
    ol = _set(ol; stall...)
    o.multistart > 1 && (ol = _set(ol; barrier = _second_barrier(o), mu_init = _WARM_MU_INIT))
    U, v = initial_guess(prob; u0 = o.u0, v0 = o.v0, seed = o.seed)
    s = o.substeps === :auto ? 1 : Int(o.substeps)
    nlp = _stage_model(prob, ol, U, v, s, nothing, _gpu_knobs(ol, explicit))
    warmstart = _warm_start(prob, ol, nlp)
    warmstart && (ol = _set(ol; mu_init = _WARM_MU_INIT))
    x0 = copy(nlp.meta.x0)
    iv = ol.solver === :madnlp ? _lbfgs_init_value(nlp, ol, x0) : nothing
    _backward!(nlp, x0)                       # one gradient at the start: the kernels selected and launched
    ro = _resolved_options(prob, ol, nlp, explicit; s, warm = false, init_value = iv)
    ro = _merge_options(ro, (; retry), (; retry = rrule, srule...))
    warmstart && (ro = _merge_options(ro, (; mu_init = _WARM_MU_INIT), (; mu_init = _WARM_START_RULE)))
    if o.multistart > 1
        rule = "probes of multistart_iter iterations from the seeded starts, the best continued with barrier = :monotone (:loqo when given), mu_init = 1e-6"
        ro = _merge_options(ro, (; multistart = o.multistart, u0 = nothing),
                            (; multistart = rule, barrier = "the continuation of the best probe",
                             mu_init = "the continuation of the best probe"))
        # init_value is computed at the start of each probe and of the continuation, which a solve only knows
        ol.solver === :madnlp && o.lbfgs_init_value === :auto &&
            (ro = _merge_options(ro, (; lbfgs_init_value = :auto),
                                 (; lbfgs_init_value = "B0 = I at the start of each probe and of the continuation")))
    end
    return ro
end
