# The public functions, on the quantum models of OptimalControlModels: `solve`, `autotune`, `propagate`,
# `propagate_exact`. Each converts the model (ocm.jl), calls the internal function and gives its result in the terms of the
# model: the sign of the cost, the time, the labels of the constraints.

const DEFAULT_N = 250

_maximised(qu::quModel) = OCM.criterion(qu) === :max

# the options of the model, as `_route` gives them (routing.jl), as options of the converted problem
function _problem_options(qu::quModel, prob::quProblem, options)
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
    t = _grid(qu, r.v, size(r.u, 2))
    r = _with(r; t, constraints = labelled_constraints(qu, r.c, r.d, r.h, r.u, r.v),
              options = _model_options(qu, r.options))
    _maximised(qu) || return r
    opposite(x) = map(-, x)                          # a number, or one per attempt
    report(x) = x === nothing ? nothing : merge(x, (; g_model = -x.g_model, g_exact = -x.g_exact))
    return _with(r; g = -r.g, verification = report(r.verification), exact_check = report(r.exact_check),
                 history = NamedTuple[haskey(h, :g) ? merge(h, (; g = opposite(h.g))) : h for h in r.history])
end

"""
    solve(qu, [solver, device]; N = $DEFAULT_N, options...) -> Solution

Solves the quantum optimal control problem `qu`, a model of OptimalControlModels written with `@def` (or with its
functional interface), for controls that are constant on each of the `N` intervals of a uniform grid.

```julia
using OptimalControl.quOC, MadNLP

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
sol = solve(qu)
successful(sol), objective(sol)      # control(sol) and state(sol) are functions of the time
```

The main options; `option_table()` lists them all, as data, and `?CTQuantum.SolveOptions` as a page:

- `N`: the number of intervals. A long or fast-varying problem may need more than the default;
- `device = :gpu`: the propagation on an NVIDIA GPU, after `using CUDA`;
- `g_target`: stop as soon as the cost is at this value;
- `max_time`, `max_iter`: limits on the seconds and on the iterations;
- `u0`, `v0`, `seed`: the start, given (`u0` of size `m × N`, `v0` in the terms of the model) or drawn from a seed;
- `multistart`: the number of starts tried;
- `solver`: `:madnlp` or `:ipopt`;
- `display`: `false` prints nothing but the warnings.

The call has the form of that of OptimalControl.jl:

```julia
solve(qu, :ipopt; grid_size = 50, mu_strategy = "adaptive")
solve(qu, :madnlp, :gpu; bound_push = 1e-3)
```

The symbols `:madnlp`, `:ipopt`, `:cpu` and `:gpu`, in any order, are the options `solver` and `device`. A keyword that is not
in `option_table()` is an option of the solver, checked with it before the solve; `madnlp_options` and `ipopt_options` take
the same options as a `NamedTuple`. A solver and its options also make an object, to be used in several solves:
`solver = quOC.Ipopt(mu_strategy = "adaptive")`. `route_to(madnlp = value)` says that an option is meant for the solver. `grid_size` is
another name of `N`, and `init` (or `initial_guess`) gives the start: `(u = ..., v = ...)`, or a solution, whose controls are
put on the new grid.

The result is a `Solution` of OptimalControlModels, read with its functions: `time_grid(sol)`, `control(sol)`, `state(sol)`,
`costate(sol)`, `variable(sol)`, `objective(sol)`, `status(sol)`, `successful(sol)`, `iterations(sol)`, `multiplier(sol, label)`.
`values(control(sol))` has the controls on the intervals, one column each. The state and the costate are computed when they are
read, with the propagation of the solve.

The controls are checked by a more accurate propagation, and the substeps of the integration are doubled when needed.
`successful(sol)` says that the solver met its tolerance, or that the target is reached when there is one: a local minimum
converges too, so look at the cost as well. `infos(sol)` is a dictionary of what is specific to CTQuantum.jl:

- `:verification`: the check, where `g_exact` is the cost by the more accurate propagation, the value to report;
- `:timings`: in seconds, `:layers` (the analysis of the layers), `:optimisation` (the solver), `:check` (the verification)
  and `:total`, their sum, the time of the solve: the check is a part of it, since it decides on the refinement and on the stop;
- `:constraints`: the values of the constraints, by label;
- `:options`: the options used, each `:auto` replaced by the choice made, with the `rules` behind them;
- `:refined`, `:substeps`, `:history`, `:solver_status`, `:last_iterations`, `:optimality`, `:primal_infeasibility`,
  `:exact_check`, `:passes`, `:counters`, `:drift`, `:layout`, `:analysis`, `:active_path`, `:solver_multipliers`: how it went.

A solve that stops early, or fails, gives a solution too, with `successful(sol) == false`. It is an error only when it ends at
a final time that is not after the initial one: give it a lower bound strictly after the initial time.

**Scope.** The terms of the Hamiltonian act on one or two sites and do not depend explicitly on the time; the cost is a
final cost; the state can be constrained at given instants. The final time can be free. Any other model is refused, with the
reasons. A constraint on the state is imposed at the nearest instant of the grid, with a warning when its own is not on it.

See also `autotune`, `propagate`, `propagate_exact`.
"""
function CommonSolve.solve(qu::quModel, description::Symbol...; kwargs...)
    N, options = _route(description, kwargs)
    notes = String[]
    prob = convert_problem(qu; N, notes)
    r = solve_problem(prob; _problem_options(qu, prob, options)..., _model = model_record(qu), _kept = notes,
                      _log = (; sign = _maximised(qu) ? -1 : 1))
    return build_solution(qu, prob, r; notes, vscale = get(options, :vscale, 1.0),
                          functional_backend = get(options, :functional_backend, DEFAULT_FUNCTIONAL_BACKEND))
end

"""
    autotune(qu, [solver, device]; N = $DEFAULT_N, options...) -> ResolvedOptions

The options that `solve`, called in the same way, would use on this machine, without solving: every `:auto` is replaced by
what is chosen, and `rules` gives the reason of each choice. The result is read as a `NamedTuple` (`a.barrier`,
`a.rules.barrier`) and displayed as a table. `infos(sol)[:options]` has the same fields after a solve.
"""
function autotune(qu::quModel, description::Symbol...; kwargs...)
    N, options = _route(description, kwargs)
    prob = convert_problem(qu; N)
    return _model_options(qu, autotune(prob; _problem_options(qu, prob, options)...))
end

# the problem of the propagation of the controls u, with the state stored at every instant or at the end only
function _propagation(qu::quModel, u, v, trajectory)
    m = OCM.control_dimension(qu)
    U = u isa AbstractVector && m == 1 ? reshape(u, 1, :) : u
    U isa AbstractMatrix && size(U, 1) == m ||
        throw(DimensionMismatch("u must be a matrix with $m row(s), one per control, and one column per interval"))
    N = size(U, 2)
    w = v === nothing ? Float64[] : v isa Real ? [Float64(v)] : collect(Float64, v)       # as `variable(sol)` gives it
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
    propagate(sol::Solution; ...)

The state of the model `qu` under the controls `u`, constant on each interval of a uniform grid, and the variable `v`: the
`N + 1` instants `t`, in the time of the model, and the state `q[j]` at `t[j]`. `u` has one row per control and one column
per interval, and gives the number `N` of intervals. With `trajectory = false`, `t` and `q` have the final time only, which
saves memory on a large problem. To read the state of a solution at a few instants, `state(sol)(t)` is enough.

The propagation is that of `solve`, with `substeps` steps of splitting per interval. For a solution of `solve`, its
steps, its composition and its layers are used, unless keywords say otherwise. See `propagate_exact` for a reference without splitting.
"""
function propagate(qu::quModel, u, v = Float64[]; trajectory::Bool = true, substeps::Integer = 4, kwargs...)
    for k in keys(kwargs)
        k in PROPAGATE_KEYWORDS || throw(ArgumentError("unknown keyword $k of propagate; the keywords are trajectory, substeps, " *
                                                       join(PROPAGATE_KEYWORDS, ", ")))
    end
    prob, U, w, t = _propagation(qu, u, v, trajectory)
    return _trajectory(qu, propagate(prob, U, w; substeps, v_measure = w, kwargs...), t, trajectory)
end
function propagate(sol::OCM.Solution; kwargs...)
    qu, u, v = _solved_controls(sol)
    o = _solved_options(sol)                         # the same layers and composition as in the solve
    o === nothing && return propagate(qu, u, v; kwargs...)
    return propagate(qu, u, v; o.substeps, o.composition, o.grouping, o.dense_max, layout = o.layout.candidate, o.class_order, kwargs...)
end

# the model, the controls and the variable of a solution, as `propagate` takes them
function _solved_controls(sol::OCM.Solution)
    qu = OCM.model(sol)
    qu isa quModel || throw(ArgumentError("the solution is not that of a quantum model"))
    v = OCM.variable(sol)
    v = v === nothing ? Float64[] : v isa Real ? [Float64(v)] : collect(Float64, v)
    OCM.control_dimension(qu) == 0 && return qu, zeros(0, length(OCM.time_grid(sol)) - 1), v
    X = OCM.control(sol)
    u = values(X)
    X isa OCM.Trajectories.SampledTrajectory && OCM.Trajectories.interpolation(X) isa OCM.Trajectories.PiecewiseConstant ||
        throw(ArgumentError("the control of the solution is not given as constant on each interval of a grid"))
    U = u isa AbstractMatrix ? Matrix{Float64}(u) : reshape(collect(Float64, u), 1, :)
    t, t0, tf = OCM.time_grid(X), OCM.initial_time(sol), OCM.final_time(sol)
    U = t[end] == tf ? U[:, 1:end-1] : U             # the value at the final time is of no interval
    N = size(U, 2)
    all(j -> abs(t[j] - (t0 + (j - 1) * (tf - t0) / N)) <= 1e-9 * (tf - t0), 1:N) ||
        throw(ArgumentError("the grid of the control of the solution is not uniform"))
    return qu, U, v
end
function _solved_options(sol)
    d = OCM.infos(sol)
    o = d isa AbstractDict ? get(d, :options, nothing) : nothing
    return o isa ResolvedOptions ? o : nothing
end

"""
    propagate_exact(qu, u, v = Float64[]; trajectory = true) -> (; t, q)
    propagate_exact(sol::Solution; trajectory = true)

As `propagate`, with the exponential of the full matrix of the Hamiltonian on each interval: exact up to rounding, for a
check on a problem of moderate dimension (the cost grows as the cube of the dimension).
"""
function propagate_exact(qu::quModel, u, v = Float64[]; trajectory::Bool = true)
    prob, U, w, t = _propagation(qu, u, v, trajectory)
    return _trajectory(qu, propagate_exact(prob, U, w), t, trajectory)
end
propagate_exact(sol::OCM.Solution; kwargs...) = propagate_exact(_solved_controls(sol)...; kwargs...)
