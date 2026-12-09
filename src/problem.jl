# Problem: point constraints, the problem with its bounds
# and user functions, the columns E = q_0 and the grid indices j_i, and the checks
# at construction.

using LinearAlgebra, Random

"""
    PointCondition(tau, d, lo, up)

Point constraint: `lo ≤ d(v, Q) ≤ up` at the instant `tau`,
imposed at the grid index `j_i = min(N, max(1, round(tau/h)))`
(`point_index`). `d(v, Q)` returns a real vector of the length of `lo`; `Q` is
the complex `n × ncol` state. `d` may also be a built-in functional
(`GateFunctional`, `StateTransfer`, `Population`), with one component. Bounds may be infinite; an equality is a pair of
equal bounds. `tau ∈ (0, tf]` is checked by `quProblem`.
"""
struct PointCondition{F}
    tau::Float64
    d::F
    lo::Vector{Float64}
    up::Vector{Float64}
    function PointCondition(tau::Real, d::F, lo, up) where {F}
        isfinite(tau) || throw(ArgumentError("point constraint: tau = $tau is not finite"))
        l, r = _bounds(lo, up, "point constraint")
        return new{F}(Float64(tau), d, l, r)
    end
end

"""
    quProblem(model; N, tf, g, points = PointCondition[], c = nothing, clo, cup,
             h = nothing, hlo, hup, ulo, uup, vlo, vup, columns = :all, check = true)

The discretised problem on the uniform grid of `N` intervals of
`[0, tf]`, step `tf/N`:

- `g(v, Q)`, the Mayer cost (a real), at `Q = q_N`;
- `points`, the point constraints;
- `c(u, v)` with bounds `clo`, `cup` (path constraints, on each interval), `h(v)` with bounds
  `hlo`, `hup` (constraints on the variables); `nothing` for none, then their bounds are empty;
- the bounds of `u` (length `m`, default unbounded) and of `v` (length `q`);
- `columns`, the initial states `E = q_0` (`initial_states`): `:all` for the
  identity, a vector of distinct indices for columns of the identity, or an
  `n × ncol` matrix with `E'E = I` to `1e-12`.

The checks run at construction. With `check = true` (default) the
user functions are also evaluated once, at `v_0` and `u_0` (the bounds' midpoint
when both are finite, else the finite bound, else zero) and `Q = E`, to check the
lengths and values they return.
"""
struct quProblem{Mo<:quHamiltonian,G,C,Hf,Cols}
    model::Mo
    N::Int
    tf::Float64
    g::G
    points::Vector{PointCondition}
    c::C
    clo::Vector{Float64}
    cup::Vector{Float64}
    h::Hf
    hlo::Vector{Float64}
    hup::Vector{Float64}
    ulo::Vector{Float64}
    uup::Vector{Float64}
    vlo::Vector{Float64}
    vup::Vector{Float64}
    columns::Cols
    maximised::Bool               # g is the opposite of a cost to maximise: see the multistart and the warnings of solve
end

function quProblem(model::quHamiltonian; N::Integer, tf::Real, g, points = PointCondition[],
                  c = nothing, clo = nothing, cup = nothing,
                  h = nothing, hlo = nothing, hup = nothing,
                  ulo = nothing, uup = nothing, vlo = nothing, vup = nothing,
                  columns = :all, maximised::Bool = false, check::Bool = true)
    N >= 1 || throw(ArgumentError("N = $N: at least one interval"))
    isfinite(tf) && tf > 0 || throw(ArgumentError("tf = $tf: must be finite and positive"))
    m, q = model.m, model.q
    ul, uu = _bounds(something(ulo, fill(-Inf, m)), something(uup, fill(Inf, m)), "u")
    length(ul) == m || throw(DimensionMismatch("bounds of u have length $(length(ul)), expected m = $m"))
    vl, vu = _bounds(something(vlo, fill(-Inf, q)), something(vup, fill(Inf, q)), "v")
    length(vl) == q || throw(DimensionMismatch("bounds of v have length $(length(vl)), expected q = $q"))
    cl, cu = _function_bounds(c, clo, cup, "c")
    hl, hu = _function_bounds(h, hlo, hup, "h")
    pts = PointCondition[pt for pt in points]
    for (i, pt) in enumerate(pts)
        0 < pt.tau <= tf || throw(ArgumentError("point constraint $i: tau = $(pt.tau) not in (0, tf] = (0, $tf]"))
    end
    cols = _columns(columns, dimension(model))
    prob = quProblem(model, Int(N), Float64(tf), g, pts, c, cl, cu, h, hl, hu, ul, uu, vl, vu, cols, maximised)
    check && check_problem(prob)
    return prob
end

# Bounds as Float64 vectors of the same length, no NaN, lo ≤ up.
function _bounds(lo, up, what)
    l = collect(Float64, lo)
    r = collect(Float64, up)
    length(l) == length(r) || throw(DimensionMismatch("$what: lower bound of length $(length(l)), upper of length $(length(r))"))
    (any(isnan, l) || any(isnan, r)) && throw(ArgumentError("$what: NaN in the bounds"))
    all(l .<= r) || throw(ArgumentError("$what: lower bound above the upper bound"))
    return l, r
end

function _function_bounds(f, lo, up, what)
    if f === nothing
        given = x -> x !== nothing && !isempty(x)
        (given(lo) || given(up)) && throw(ArgumentError("bounds of $what given without the function $what"))
        return Float64[], Float64[]
    end
    (lo === nothing || up === nothing) &&
        throw(ArgumentError("$what given without both bounds $(what)lo and $(what)up"))
    return _bounds(lo, up, what)
end

# The columns option, normalised: :all, a Vector{Int} or a Matrix{ComplexF64}.
function _columns(columns, n::Int)
    if columns isa Symbol
        columns === :all || throw(ArgumentError("columns = :$columns: expected :all, a vector of indices or a matrix"))
        return :all
    elseif columns isa AbstractVector{<:Integer}
        idx = collect(Int, columns)
        isempty(idx) && throw(ArgumentError("columns: empty vector of indices"))
        all(i -> 1 <= i <= n, idx) || throw(ArgumentError("columns: index out of range 1:$n"))
        allunique(idx) || throw(ArgumentError("columns: repeated index"))
        return idx
    elseif columns isa AbstractMatrix{<:Number}
        E = Matrix{ComplexF64}(columns)
        size(E, 1) == n || throw(DimensionMismatch("columns: matrix with $(size(E, 1)) rows, expected n = $n"))
        size(E, 2) >= 1 || throw(ArgumentError("columns: matrix with no column"))
        all(isfinite, E) || throw(ArgumentError("columns: non-finite entries"))
        opnorm(E' * E - I) <= 1e-12 || throw(ArgumentError("columns: E'E = I not satisfied to 1e-12"))
        return E
    end
    throw(ArgumentError("columns: expected :all, a vector of indices or a matrix, got $(typeof(columns))"))
end

"""Step `h = tf/N` of the grid."""
timestep(prob::quProblem) = prob.tf / prob.N

"""Number `ncol` of propagated columns."""
ncols(prob::quProblem) = prob.columns === :all ? dimension(prob.model) :
                         prob.columns isa Vector{Int} ? length(prob.columns) : size(prob.columns, 2)

"""
    initial_states(prob) -> Matrix{ComplexF64}
    initial_states(columns, n)

`E = q_0`, of size `n × ncol`, for the columns of the
problem or for a value of the option `columns`.
"""
initial_states(prob::quProblem) = initial_states(prob.columns, dimension(prob.model))

function initial_states(columns, n::Integer)
    cols = _columns(columns, Int(n))
    cols === :all && return Matrix{ComplexF64}(I, n, n)
    if cols isa Vector{Int}
        E = zeros(ComplexF64, n, length(cols))
        for (k, i) in enumerate(cols)
            E[i, k] = 1
        end
        return E
    end
    return copy(cols)
end

"""
    point_index(tau, N, tf)
    point_index(prob, i)
    point_indices(prob)

Grid index `j_i = min(N, max(1, round(tau/h)))`, `h = tf/N`, of a point
constraint. `round` is Julia's default rounding, ties to even. The instant is exact when `tau = tf`.
"""
function point_index(tau::Real, N::Integer, tf::Real)
    tau == tf && return Int(N)
    return min(Int(N), max(1, Int(round(tau / (tf / N)))))
end
point_index(prob::quProblem, i::Integer) = point_index(prob.points[i].tau, prob.N, prob.tf)
point_indices(prob::quProblem) = Int[point_index(prob, i) for i in eachindex(prob.points)]

"""
    control_scales(prob) -> Vector{Float64}

The scales `κ_{u,i}`: `max(|ulo_i|, |uup_i|)` when finite and nonzero,
else `1`.
"""
control_scales(prob::quProblem) = [(k = max(abs(l), abs(r)); isfinite(k) && k > 0 ? k : 1.0)
                                  for (l, r) in zip(prob.ulo, prob.uup)]

# u_0 and v_0 used by the checks: the midpoint of the bounds when both are finite,
# else the finite bound, else zero.
_reference_point(lo, up) = [isfinite(l) && isfinite(r) ? (l + r) / 2 : isfinite(l) ? l : isfinite(r) ? r : 0.0
                            for (l, r) in zip(lo, up)]
# a point drawn uniformly between finite bounds, 5 % of their width away from each (a free final time is never at the
# initial time, its lower bound at least), the reference point for a component with an infinite bound (the start of the
# variable for the probes of multistart after the first)
_drawn_variable(lo, up, rng) = [isfinite(l) && isfinite(r) ? l + (r - l) * (0.05 + 0.9 * rand(rng)) : p
                                for (l, r, p) in zip(lo, up, _reference_point(lo, up))]

"""
    check_problem(prob; v0, warn = true)

Evaluates the user functions once, at `u_0`, `v_0` (by default, midpoint of the bounds, or the
finite bound, or zero) and `Q = E`: `coef` returns `K` finite reals and its drift
coefficients do not change at three random controls inside the bounds (the check, at
`v_0`); `g` returns a finite real; `c`, `h` and each `d_i` return finite real
vectors of the length of their bounds.
"""
function check_problem(prob::quProblem; v0 = _reference_point(prob.vlo, prob.vup), warn::Bool = true)
    u0 = _reference_point(prob.ulo, prob.uup)
    E = initial_states(prob)
    # the drift check again, at v_0
    check_drift(prob.model, u0, v0, Xoshiro(0x52); prob.ulo, prob.uup)
    g0 = prob.g(v0, E)
    g0 isa Real || throw(ArgumentError("g must return a real, got $(typeof(g0))"))
    isfinite(g0) || throw(ArgumentError("g returns a non-finite value at v_0, Q = E"))
    prob.c === nothing || _check_vector(prob.c(u0, v0), length(prob.clo), "c")
    prob.h === nothing || _check_vector(prob.h(v0), length(prob.hlo), "h")
    for (i, pt) in enumerate(prob.points)
        _check_vector(point_values(pt.d, v0, E), length(pt.lo), "point constraint $i: d")
    end
    # a population over a complete set of columns is constant: Tr(Q'PQ)/n = Tr(P)/n for a
    # unitary Q
    if warn && size(E, 2) == size(E, 1)
        prob.g isa Population &&
            @warn "the cost is an expectation over a complete set of states: it is constant (Tr P / n) for every control; " *
                  "propagate fewer states, or use gate_infidelity or transfer_infidelity"
        for (i, pt) in enumerate(prob.points)
            pt.d isa Population &&
                @warn "the constraint $i on the state is an expectation over a complete set of states: it is constant (Tr P / n) for every control"
        end
    end
    return nothing
end

function _check_vector(y, len, what)
    y isa AbstractVector || throw(ArgumentError("$what must return a vector, got $(typeof(y))"))
    length(y) == len || throw(DimensionMismatch("$what returns $(length(y)) values, its bounds have length $len"))
    eltype(y) <: Real || throw(ArgumentError("$what must return real values, got eltype $(eltype(y))"))
    all(isfinite, y) || throw(ArgumentError("$what returns non-finite values"))
    return nothing
end
