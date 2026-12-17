# The state of a solve as a trajectory of OptimalControlModels (OCM) that is propagated when it is read. Nothing here is
# exported.

import OptimalControlModels.Trajectories as OCMTrajectories

# the value at the last instant of the grid reached, or nothing
mutable struct _LastValue
    j::Int
    Q::Union{Nothing,Matrix{ComplexF64}}
    lock::ReentrantLock
end
_LastValue() = _LastValue(0, nothing, ReentrantLock())

"""
    PropagatedTrajectory{size}

The solution of `x' = -i H(u(t), v) x` from a value at `t0`, under controls constant on each of the `N` intervals of a
uniform grid: a trajectory type of OptimalControlModels, which nothing stores in advance. `X(t)`, with `t ∈ [t0, tf]` the
time of the model, propagates from the last instant of the grid reached before `t`, or else from `t0`, with the layers and
the substeps of the solve, then over the part of the interval up to `t`: there is no interpolation.

One value is kept at most, that of the last instant of the grid reached. Increasing times thus cost one pass in all, and any
time one pass at most. The value at a time does not depend on the readings before it, since a pass does the same operations
wherever it is cut. The readings from several tasks are done one after the other.

- `start`: a function without argument that gives the value at `t0`, an array that the trajectory may change;
- `h`: the step of the converted problem, whose horizon is 1 for a free final time (`convert_problem`), while `times` is
  `(t0, tf)` in the time of the model. The conversion between the two is in `value_at` only;
- `domain`: `times`, or an interval inside it (`with_domain`).
"""
struct PropagatedTrajectory{S,F} <: OCMTrajectories.AbstractTrajectory{S}
    layout::GateLayout
    model::quHamiltonian
    u::Matrix{Float64}
    v::Vector{Float64}
    h::Float64
    times::Tuple{Float64,Float64}
    domain::Tuple{Float64,Float64}
    nblocks::Int
    start::F
    last::_LastValue
end

function PropagatedTrajectory{S}(layout::GateLayout, model::quHamiltonian, u, v, h, times, start::F; nblocks = 1) where {S,F}
    size(u, 2) >= 1 || throw(ArgumentError("a trajectory has at least one interval"))
    # copies: the caller may change its own arrays, and the propagation comes later
    return PropagatedTrajectory{S,F}(layout, model, copy(u), copy(v), h, times, times, nblocks, start, _LastValue())
end

# the instants of the grid that are in the domain
function OCMTrajectories.time_grid(X::PropagatedTrajectory)
    t = collect(range(X.times...; length = size(X.u, 2) + 1))
    return X.domain == X.times ? t : filter(s -> X.domain[1] <= s <= X.domain[2], t)
end

# the same trajectory, with the value kept in common, on an interval of [t0, tf]
function OCMTrajectories.with_domain(X::PropagatedTrajectory{S,F}, d::Tuple{Real,Real}) where {S,F}
    a, b = Float64.(d)
    # an end that rounding puts outside is the end of the trajectory, as for the evaluation
    t0, tf = X.times
    near(x, y) = abs(x - y) <= 8 * eps(max(abs(x), abs(y), 1.0))
    a < t0 && near(a, t0) && (a = t0)
    b > tf && near(b, tf) && (b = tf)
    (a, b) == X.domain && return X
    t0 <= a < b <= tf ||
        throw(OCM.IncorrectArgument("the domain [$a, $b] is not an interval of [$t0, $tf], where the " *
                                    "trajectory is defined"))
    return PropagatedTrajectory{S,F}(X.layout, X.model, X.u, X.v, X.h, X.times, (a, b), X.nblocks, X.start, X.last)
end

# t as (j, θ): the instant j of the grid and the fraction θ ∈ [0, 1) of the interval after it. A time that rounding
# separates from an instant of the grid is this instant
function _locate(X::PropagatedTrajectory, t::Float64)
    (t0, tf), N = X.times, size(X.u, 2)
    δ = (tf - t0) / N
    s = clamp((t - t0) / δ, 0.0, Float64(N))
    j = round(Int, s)
    abs(t - (t0 + j * δ)) <= min(8 * eps(max(abs(t0), abs(tf))), 1e-6 * δ) && return j, 0.0
    j = min(floor(Int, s), N - 1)
    return j, s - j
end

function OCMTrajectories.value_at(X::PropagatedTrajectory{S}, t) where {S}
    j, θ = _locate(X, Float64(t))
    Q = @lock X.last.lock _value_on_grid!(X, j)
    θ > 0 && run_intervals!(Q, X.layout, X.model, view(X.u, :, j+1:j+1), X.v, θ * X.h; X.nblocks)
    return reshape(Q, S)
end

# a copy of the value at the instant j of the grid, which becomes the value kept
function _value_on_grid!(X::PropagatedTrajectory, j::Int)
    L = X.last
    if j == 0
        return _start_matrix(X)
    elseif L.Q === nothing || L.j > j
        # the matrix kept, if any, is dropped before the new one is made
        L.Q, L.j = nothing, 0
        Q = _start_matrix(X)
        i = 0
    else
        Q, i = L.Q, L.j
    end
    if i < j
        # nothing is kept while the matrix changes: a pass that throws leaves no wrong value
        L.Q, L.j = nothing, 0
        run_intervals!(Q, X.layout, X.model, view(X.u, :, i+1:j), X.v, X.h; X.nblocks)
        L.Q, L.j = Q, j
    end
    return copy(Q)
end
_start_matrix(X::PropagatedTrajectory) = (x = X.start(); convert(Matrix{ComplexF64}, reshape(x, size(x, 1), :)))

"""
    solve_layout(prob, r) -> GateLayout

The layers, the composition and the substeps of the solve of `prob` whose result is `r`, for a pass that can be cut at any
instant of the grid (no sweep merged across two intervals).
"""
function solve_layout(prob::quProblem, r)
    an = r.analysis
    return GateLayout(prob.model, an.candidates[an.selected]; an.composition, s = r.substeps, merge = :interior)
end

"""
    state_trajectory(qu, prob, r) -> PropagatedTrajectory

The state of the model `qu` at the result `r` of `solve_problem(prob)`, `prob` being the conversion of `qu`. It is the state
of the solve, that of the split propagation. It holds no state until it is read.
"""
function state_trajectory(qu::OCMQuantum.quModel, prob::quProblem, r)
    t = shooting_grid(qu, r.v, prob.N)
    E() = OCMQuantum.initial_state(qu)                   # made by the model at each call
    k = size(reshape(E(), dimension(prob.model), :), 2)
    nblocks = r.options.threaded === true ? pass_blocks(:auto, dimension(prob.model), k) : 1
    return PropagatedTrajectory{size(E())}(solve_layout(prob, r), prob.model, r.u, r.v, timestep(prob), (t[1], t[end]), E; nblocks)
end
