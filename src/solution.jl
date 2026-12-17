# The result of a solve in the conventions of OptimalControlModels (OCM): the multipliers of the constraints, and the
# largest violation. Nothing here is exported.

"""
    solution_multipliers(qu, prob, r; vscale = 1) -> NamedTuple

The multipliers of the constraints of the model `qu`, by kind, as `OptimalControlModels.Solution` takes them, from those
of the solver in the result `r` of `solve_problem(prob)`, `prob` being the conversion of `qu`. Every kind of the model is
there, also when its multipliers are zero.

The solvers minimise `f` (the opposite of the cost for a criterion `:max`) over the scaled variables
`x = (u/κ_u, v/κ_v)`, with

    ∇f + J'y - zL + zU = 0,

and OCM writes the maximum principle with non-negative `lower` and `upper` parts and the normalisation -1 for `:min`, +1
for `:max`. Both criteria give the same formulas, with `h` the true step of the grid:

- a bound on the control: `zL/(κ_u h)`, `zU/(κ_u h)`, and `(zL - zU)/(κ_u h)` when the two bounds are equal;
- a bound on the variable: the same with `κ_v` and without `h`;
- a constraint on the control (`:input`): `max(-y, 0)/h`, `max(y, 0)/h`, and `-y/h` for an equality;
- a constraint on the variable (`:static`) or on the state at an instant (`:point`): the same without `h`.

The multipliers of the constraints at all times are densities, one value per interval, given as `(instants, values)`. A
part is exactly zero where OCM asks for it: on an infinite bound, and on a row of the other type.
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
    density(p) = map(A -> (t[1:N], size(A, 1) == 1 ? vec(A) : A), p)
    number(p) = map(x -> length(x) == 1 ? x[1] : x, p)

    out = Pair{Symbol,Any}[]
    if OCM.has_constraints(qu, :control)
        b = OCM.control_constraints_box(qu)
        i = OCM.component_indices(b)
        z(z) = reshape(view(z, 1:m*N), m, N)[i, :] ./ (κu[i] .* h)
        push!(out, :control => density(_bound_parts(z(zL), z(zU), OCM.lower_bounds(b), OCM.upper_bounds(b))))
    end
    if OCM.has_constraints(qu, :variable)
        b = OCM.variable_constraints_box(qu)
        i = OCM.component_indices(b)
        lo = OCM.lower_bounds(b)
        w(z) = z[m*N.+i] ./ κv[i]
        # a free final time has the lower bound t0 in `prob`: where it replaces that of the model, its multiplier is dropped
        l = ifelse.(prob.vlo[i] .== lo, w(zL), 0.0)
        push!(out, :variable => number(_bound_parts(l, w(zU), lo, OCM.upper_bounds(b))))
    end
    if OCM.has_constraints(qu, :input)
        push!(out, :input => density(_row_parts(reshape(y[1:nc*N], nc, N) ./ h, prob.clo, prob.cup)))
    end
    if OCM.has_constraints(qu, :point)
        b = OCM.constraint_block(qu, :point)
        yb, k = zeros(nd), nc * N
        for (l, p) in zip(_point_labels(qu), prob.points)
            yb[OCM.rows(b, l)] = y[k+1:k+length(p.lo)]
            k += length(p.lo)
        end
        push!(out, :point => number(_row_parts(yb, OCM.lower_bounds(b), OCM.upper_bounds(b))))
    end
    if OCM.has_constraints(qu, :static)
        push!(out, :static => number(_row_parts(y[nc*N+nd+1:end], prob.hlo, prob.hup)))
    end
    return (; out...)
end

# the instants of the grid in the time of the model, also when the final time is not after the initial one (a solve that
# fails can end there), which `shooting_grid` refuses
function _grid(qu, v, N)
    t0, tf = Float64(OCM.initial_time(qu, v)), Float64(OCM.final_time(qu, v))
    return isfinite(tf) ? collect(range(t0, tf; length = N + 1)) : fill(NaN, N + 1)
end

# the parts (lower, upper, equality) from the multipliers of the two bounds, one row per bound; the solvers can leave a
# small value on an infinite bound, and one of the wrong sign
function _bound_parts(l, u, lo, up)
    eq = lo .== up
    return (lower = ifelse.(eq .| isinf.(lo), 0.0, max.(l, 0.0)), upper = ifelse.(eq .| isinf.(up), 0.0, max.(u, 0.0)),
            equality = ifelse.(eq, l .- u, 0.0))
end
# the same from one signed multiplier per row, y ≥ 0 at the upper bound
_row_parts(y, lo, up) = _bound_parts(max.(-y, 0.0), max.(y, 0.0), lo, up)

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
