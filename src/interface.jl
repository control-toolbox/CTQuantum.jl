# The public functions, on the quantum models of OptimalControlModels: `solve`, `autotune`, `propagate`,
# `propagate_exact`. Each converts the model (ocm.jl), calls the internal function and gives its result in the terms of the
# model: the sign of the cost, the time, the labels of the constraints.

const DEFAULT_N = 250

_maximised(qu::quModel) = OCM.criterion(qu) === :max

# the options of the model as options of the converted problem; the internal keywords of solve_problem are not options
function _problem_options(qu::quModel, prob::quProblem, options)
    for k in keys(options)
        startswith(string(k), "_") && throw(ArgumentError("unknown option $k: option_table() lists the options"))
    end
    kw = Dict{Symbol,Any}(pairs(options))
    haskey(kw, :v0) && kw[:v0] isa Real && (kw[:v0] = [Float64(kw[:v0])])
    if OCM.has_free_final_time(qu)
        v0 = get(kw, :v0, nothing)
        if v0 !== nothing
            shooting_grid(qu, v0, 1)                     # its length, and a final time after the initial one
        elseif _reference_point(prob.vlo, prob.vup)[OCM.final_time_index(qu)] <= OCM.initial_time(qu)
            throw(ArgumentError("the final time is free, without a bound from which to choose a start: give bounds for it in " *
                                "the model, or the start `v0` of the variable"))
        end
    end
    if _maximised(qu)
        get(kw, :stall_window, 0) == 0 ||
            throw(ArgumentError("stall_window is for a cost to minimise that goes to zero, and this one is maximised: use callback"))
        t, f = get(kw, :g_target, nothing), get(kw, :callback, nothing)
        t isa Bool && throw(ArgumentError("g_target must be a number, got $t"))
        t isa Real && (kw[:g_target] = -t)
        f === nothing || !hasmethod(f, Tuple{NamedTuple}) || (kw[:callback] = s -> f(merge(s, (; objective = -s.objective))))
    end
    return (; (k => kw[k] for k in keys(options))...)        # in the order given
end

# the options resolved, with the target as it was given
_model_options(qu, ro::ResolvedOptions) =
    _maximised(qu) && ro.g_target !== nothing ? _merge_options(ro, (; g_target = -ro.g_target)) : ro

function _model_result(qu::quModel, r::SolveResult)
    # not `shooting_grid`, which refuses a final time that is not after t0: a solve that fails can end there
    N, t0, tf = size(r.u, 2), Float64(OCM.initial_time(qu, r.v)), Float64(OCM.final_time(qu, r.v))
    t = isfinite(tf) ? collect(range(t0, tf; length = N + 1)) : fill(NaN, N + 1)
    r = _with(r; t, constraints = labelled_constraints(qu, r.c, r.d, r.h, r.u, r.v),
              options = _model_options(qu, r.options))
    _maximised(qu) || return r
    opposite(x) = map(-, x)                          # a number, or one per attempt
    rep = r.verification
    rep === nothing || (rep = merge(rep, (; g_model = -rep.g_model, g_exact = -rep.g_exact)))
    return _with(r; g = -r.g, verification = rep,
                 history = NamedTuple[haskey(h, :g) ? merge(h, (; g = opposite(h.g))) : h for h in r.history])
end

"""
    solve(qu; N = $DEFAULT_N, options...) -> SolveResult

Solves the quantum optimal control problem `qu`, a model of OptimalControlModels written with `@def` (or with its
functional interface), for controls that are constant on each of the `N` intervals of a uniform grid.

```julia
using quOC

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
qu = @def begin
    t ∈ [0, 10], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    q̇(t) == -im * (Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    gate_infidelity(q(10), CNOT) → min
end
r = solve(qu)
r.converged, r.g          # r.t and r.u have the grid and the controls
```

The main options; `option_table()` lists them all, as data, and `?quOC.SolveOptions` as a page:

- `N`: the number of intervals. A long or fast-varying problem may need more than the default;
- `device = :gpu`: the propagation on an NVIDIA GPU, after `using CUDA`;
- `g_target`: stop as soon as the cost is at this value;
- `max_time`, `max_iter`: limits on the seconds and on the iterations;
- `u0`, `v0`, `seed`: the start, given (`u0` of size `m × N`, `v0` in the terms of the model) or drawn from a seed;
- `multistart`: the number of starts tried;
- `solver`: `:madnlp` or `:ipopt`.

The result is a `SolveResult`, in the terms of the model. Its controls are checked by a more accurate propagation, and the
substeps of the integration are doubled when needed. `converged` says that the solver met its tolerance, or that the target
is reached when there is one: a local minimum converges too, so look at `g` as well.

**Scope.** The terms of the Hamiltonian act on one or two sites and do not depend explicitly on the time; the cost is a
final cost; the state can be constrained at given instants. The final time can be free. Any other model is refused, with the
reasons. A constraint on the state is imposed at the nearest instant of the grid, with a warning when its own is not on it.

See also `autotune`, `propagate`, `propagate_exact`.
"""
function solve(qu::quModel; N::Integer = DEFAULT_N, options...)
    prob = convert_problem(qu; N)
    return _model_result(qu, solve_problem(prob; _problem_options(qu, prob, options)..., _model = model_record(qu)))
end

"""
    autotune(qu; N = $DEFAULT_N, device = :cpu, options...) -> ResolvedOptions

The options that `solve(qu; N, device, options...)` would use on this machine, without solving: every `:auto` is replaced by
what is chosen, and `rules` gives the reason of each choice. The result is read as a `NamedTuple` (`a.barrier`,
`a.rules.barrier`) and displayed as a table. `SolveResult.options` has the same fields after a solve.
"""
function autotune(qu::quModel; N::Integer = DEFAULT_N, device = :cpu, options...)
    prob = convert_problem(qu; N)
    return _model_options(qu, autotune(prob; device, _problem_options(qu, prob, options)...))
end

# the problem of the propagation of the controls u, with the state stored at every instant or at the end only
function _propagation(qu::quModel, u, v, trajectory)
    m = OCM.control_dimension(qu)
    U = u isa AbstractVector && m == 1 ? reshape(u, 1, :) : u
    U isa AbstractMatrix && size(U, 1) == m ||
        throw(DimensionMismatch("u must be a matrix with $m row(s), one per control, and one column per interval"))
    N = size(U, 2)
    w = v isa Real ? [Float64(v)] : collect(Float64, v)
    t = shooting_grid(qu, w, N)
    p = convert_problem(qu; N, warn = false)
    points = [PointCondition(j * p.tf / N, (v, Q) -> [0.0], [0.0], [0.0]) for j in 1:(trajectory ? N - 1 : 0)]
    prob = quProblem(p.model; p.N, p.tf, g = (v, Q) -> 0.0, points, p.vlo, p.vup, p.columns, check = false)
    return prob, U, w, t
end
function _trajectory(qu::quModel, r, t, trajectory)
    state(Q) = OCMQuantum.state_shape(qu) === :state ? vec(Array(Q)) : Array(Q)
    trajectory || return (; t = t[end:end], q = [state(r.qN)])
    return (; t, q = [OCMQuantum.initial_state(qu), map(state, r.qj)..., state(r.qN)])
end

# the keywords of `propagate` passed to the propagator (those of `Propagator`, but v_measure and gpu_knobs)
const PROPAGATE_KEYWORDS = (:device, :composition, :layout, :class_order, :grouping, :dense_max, :dense_max_verify,
                            :layout_intervals, :threaded, :backward_kernel, :checks, :columns, :merge, :nblocks, :backend,
                            :workgroupsize, :verify_columns)

"""
    propagate(qu, u, v = Float64[]; trajectory = true, substeps = 4, device = :cpu, ...) -> (; t, q)
    propagate(qu, r::SolveResult; ...)

The state of the model `qu` under the controls `u`, constant on each interval of a uniform grid, and the variable `v`: the
`N + 1` instants `t`, in the time of the model, and the state `q[j]` at `t[j]`. `u` has one row per control and one column
per interval, and gives the number `N` of intervals. With `trajectory = false`, `t` and `q` have the final time only, which
saves memory on a large problem.

The propagation is that of `solve`, with `substeps` steps of splitting per interval. When a result is given, its steps, its
composition and its layers are used, unless keywords say otherwise. See `propagate_exact` for a reference without splitting.
"""
function propagate(qu::quModel, u, v = Float64[]; trajectory::Bool = true, substeps::Integer = 4, kwargs...)
    for k in keys(kwargs)
        k in PROPAGATE_KEYWORDS || throw(ArgumentError("unknown keyword $k of propagate; the keywords are trajectory, substeps, " *
                                                       join(PROPAGATE_KEYWORDS, ", ")))
    end
    prob, U, w, t = _propagation(qu, u, v, trajectory)
    return _trajectory(qu, propagate(prob, U, w; substeps, v_measure = w, kwargs...), t, trajectory)
end
function propagate(qu::quModel, r::SolveResult; kwargs...)
    o = r.options                                    # the same layers and composition as in the solve
    return propagate(qu, r.u, r.v; r.substeps, o.composition, o.grouping, o.dense_max, layout = o.layout.candidate, o.class_order, kwargs...)
end

"""
    propagate_exact(qu, u, v = Float64[]; trajectory = true) -> (; t, q)
    propagate_exact(qu, r::SolveResult; trajectory = true)

As `propagate`, with the exponential of the full matrix of the Hamiltonian on each interval: exact up to rounding, for a
check on a problem of moderate dimension (the cost grows as the cube of the dimension).
"""
function propagate_exact(qu::quModel, u, v = Float64[]; trajectory::Bool = true)
    prob, U, w, t = _propagation(qu, u, v, trajectory)
    return _trajectory(qu, propagate_exact(prob, U, w), t, trajectory)
end
propagate_exact(qu::quModel, r::SolveResult; kwargs...) = propagate_exact(qu, r.u, r.v; kwargs...)
