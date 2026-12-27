# The result of a solve as a `Solution` of OptimalControlModels (OCM): the multipliers of the constraints in its
# conventions, the largest violation, and the solution itself. Nothing here is exported.

"""
    solution_multipliers(qu, prob, r; vscale = 1) -> NamedTuple

The multipliers of the constraints of the model `qu`, by kind, as `OptimalControlModels.Solution` takes them, from those
of the solver in the result `r` of `solve_problem(prob)`, `prob` being the conversion of `qu`. Every kind of the model is
there, also when its multipliers are zero.

The solvers minimise `f` (the opposite of the cost for a criterion `:max`) over the scaled variables
`x = (u/κ_u, v/κ_v)`, with

    ∇f + J'y - zL + zU = 0,

and OCM has one multiplier per row: signed for a row with two finite bounds (equalities included), positive at the upper
one, as `y`; non-negative for a row with one finite bound. The normalisation is -1 for `:min`, +1 for `:max`. Both criteria
give the same formulas, with `h` the true step of the grid:

- a bound on the control: `(zU - zL)/(κ_u h)` for two finite bounds, `zL/(κ_u h)` or `zU/(κ_u h)` for one;
- a bound on the variable: the same with `κ_v` and without `h`;
- a constraint on the control (`:input`): `y/h` for two finite bounds, `max(-y, 0)/h` for a lower one only, `max(y, 0)/h`
  for an upper one only;
- a constraint on the variable (`:static`) or on the state at an instant (`:point`): the same without `h`.

The multipliers of the constraints at all times are densities, one value per interval, given as `(instants, values)`. That
of a row without a finite bound is exactly zero, as OCM asks.
"""
function solution_multipliers(qu::OCMQuantum.quModel, prob::quProblem, r; vscale = 1.0)
    m, N, q = prob.model.m, prob.N, prob.model.q
    κu, κv = control_scales(prob), vscale isa Number ? fill(Float64(vscale), q) : collect(Float64, vscale)
    nc, nh, nd = length(prob.clo), length(prob.hlo), sum(p -> length(p.lo), prob.points; init = 0)
    y, zL, zU = r.multipliers
    # Ipopt gives empty multipliers for a problem without bounds
    bound(z) = isempty(z) ? zeros(m * N + q) : z
    zL, zU = bound(zL), bound(zU)
    length(zL) == length(zU) == m * N + q && length(y) == nc * N + nd + nh ||
        throw(DimensionMismatch("the multipliers are not those of this problem"))
    t = _grid(qu, r.v, N)
    h = (t[end] - t[1]) / N
    # a solve that fails can end there, with a free final time
    h > 0 || throw(ArgumentError("the final time $(t[end]) is not after the initial time $(t[1]): the multipliers have no meaning"))
    density(A) = (t[1:N], size(A, 1) == 1 ? vec(A) : A)
    number(x) = length(x) == 1 ? x[1] : x

    out = Pair{Symbol,Any}[]
    if OCM.has_constraints(qu, :control)
        b = OCM.control_constraints_box(qu)
        i = OCM.component_indices(b)
        z(z) = reshape(view(z, 1:m*N), m, N)[i, :] ./ (κu[i] .* h)
        push!(out, :control => density(_bound_multipliers(z(zL), z(zU), OCM.lower_bounds(b), OCM.upper_bounds(b))))
    end
    if OCM.has_constraints(qu, :variable)
        b = OCM.variable_constraints_box(qu)
        i = OCM.component_indices(b)
        lo = OCM.lower_bounds(b)
        w(z) = z[m*N.+i] ./ κv[i]
        # a free final time has the lower bound t0 in `prob`: where it replaces that of the model, its multiplier is dropped
        l = ifelse.(prob.vlo[i] .== lo, w(zL), 0.0)
        push!(out, :variable => number(_bound_multipliers(l, w(zU), lo, OCM.upper_bounds(b))))
    end
    if OCM.has_constraints(qu, :input)
        push!(out, :input => density(_row_multipliers(reshape(y[1:nc*N], nc, N) ./ h, prob.clo, prob.cup)))
    end
    if OCM.has_constraints(qu, :point)
        b = OCM.constraint_block(qu, :point)
        yb, k = zeros(nd), nc * N
        for (l, p) in zip(_point_labels(qu), prob.points)
            yb[OCM.rows(b, l)] = y[k+1:k+length(p.lo)]
            k += length(p.lo)
        end
        push!(out, :point => number(_row_multipliers(yb, OCM.lower_bounds(b), OCM.upper_bounds(b))))
    end
    if OCM.has_constraints(qu, :static)
        push!(out, :static => number(_row_multipliers(y[nc*N+nd+1:end], prob.hlo, prob.hup)))
    end
    return (; out...)
end

# the instants of the grid in the time of the model, also when the final time is not after the initial one (a solve that
# fails can end there), which `shooting_grid` refuses
function _grid(qu, v, N)
    t0, tf = Float64(OCM.initial_time(qu, v)), Float64(OCM.final_time(qu, v))
    return isfinite(tf) ? collect(range(t0, tf; length = N + 1)) : fill(NaN, N + 1)
end

# the multiplier of each row, in the convention of OCM, from those of its two bounds; the solvers can leave a small value on
# an infinite bound, and one of the wrong sign
function _bound_multipliers(l, u, lo, up)
    one = ifelse.(isfinite.(lo), max.(l, 0.0), ifelse.(isfinite.(up), max.(u, 0.0), 0.0))
    return ifelse.(isfinite.(lo) .& isfinite.(up), u .- l, one)
end
# the same from one signed multiplier per row, y ≥ 0 at the upper bound
_row_multipliers(y, lo, up) = _bound_multipliers(max.(-y, 0.0), max.(y, 0.0), lo, up)
# the inverse: from the multipliers of OCM, the signed ones, y ≥ 0 at the upper bound
_signed_multipliers(μ, lo, up) = ifelse.(isfinite.(lo) .& isinf.(up), .-μ, μ)

"""
    largest_violation(qu, prob, r) -> Float64

The largest violation of the constraints of the model `qu`, bounds included, at the result `r` of a solve, in the units of
the model: 0 when all hold. The constraints on the state are those of the split propagation, at the instants of the grid.
"""
function largest_violation(qu::OCMQuantum.quModel, prob::quProblem, r)
    worst = 0.0
    function add(x, lo, up)
        for j in axes(x, 2), i in axes(x, 1)
            worst = max(worst, lo[i] - x[i, j], x[i, j] - up[i])        # NaN stays NaN
        end
    end
    for (b, x) in ((OCM.control_constraints_box(qu), r.u), (OCM.variable_constraints_box(qu), r.v))
        b === nothing || add(x[OCM.component_indices(b), :], OCM.lower_bounds(b), OCM.upper_bounds(b))
    end
    add(r.c, prob.clo, prob.cup)
    foreach((p, d) -> add(d, p.lo, p.up), prob.points, r.d)
    add(r.h, prob.hlo, prob.hup)
    return worst
end

"""
    build_solution(qu, prob, r; vscale = 1, functional_backend, notes = String[]) -> OptimalControlModels.Solution

The result `r` of `solve_problem(prob)`, `prob` being the conversion of the model `qu`, as a solution of this model. The
state and the costate are propagated when they are read (`PropagatedTrajectory`): no pass runs here. What OCM has no field
for is in `infos` (`solution_infos`). `vscale` and `functional_backend` are the options of the solve, `notes` its warnings.

A solution has a final time after the initial one: when the solver stops elsewhere, with a free final time, this is an error.
"""
function build_solution(qu::OCMQuantum.quModel, prob::quProblem, r; vscale = 1.0, functional_backend = DEFAULT_FUNCTIONAL_BACKEND,
                        notes = String[])
    t = _grid(qu, r.v, prob.N)
    t[1] < t[end] ||
        throw(ErrorException("the solve ended ($(r.status), $(r.solver_status)) at a final time that is not after the initial " *
                             "time $(t[1]): variable = $(r.v). Give the final time a lower bound strictly after the initial one in the model, or another start"))
    m, q = prob.model.m, prob.model.q
    P = costate_trajectory(qu, prob, r; functional_backend)
    sol = OCM.Solution(qu; state = state_trajectory(qu, prob, r), costate = P,
                       (m == 0 ? (;) : (; control = (t[1:end-1], m == 1 ? vec(r.u) : r.u)))...,
                       (q == 0 ? (;) : (; variable = q == 1 ? r.v[1] : r.v))...,
                       multipliers = solution_multipliers(qu, prob, r; vscale),
                       objective = _maximised(qu) ? -r.g : r.g, successful = r.converged, r.status,
                       message = _solution_message(r, notes), iterations = r.total_iterations,
                       constraints_violation = largest_violation(qu, prob, r), infos = solution_infos(qu, r))
    P.start.built = true
    return sol
end

# the status of the solver and the warnings of the solve; `refined = false` says why a solve that converged is no success
function _solution_message(r, notes)
    s = string(r.options.solver === :ipopt ? "Ipopt: " : "MadNLP: ", r.solver_status)
    r.refined === false && isempty(notes) && (s *= "; not refined: the error of the splitting is above refine_tol")
    return join([s; notes], "; ")
end

"""
    solution_infos(qu, r) -> Dict{Symbol,Any}

What CTQuantum says of a solve beyond the fields of a solution, in the terms of the model (the sign of the cost, the labels):
the fields of `SolveResult` under their names, but for `:solver_multipliers`, those of the solver as it returns them,
`:last_iterations`, the iterations of the last solve, and `:constraints`, the values of the constraints by label.
"""
function solution_infos(qu::OCMQuantum.quModel, r)
    x = _model_result(qu, r)
    infos = Dict{Symbol,Any}(k => getfield(x, k) for k in (:verification, :exact_check, :substeps, :refined, :history, :solver_status, :optimality,
                                                          :primal_infeasibility, :options, :timings, :passes, :counters, :drift,
                                                          :layout, :analysis, :active_path, :constraints))
    infos[:last_iterations] = x.iterations
    infos[:solver_multipliers] = x.multipliers
    return infos
end
