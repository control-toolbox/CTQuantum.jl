# The state and the costate of a solve as trajectories of OptimalControlModels (OCM) that are propagated when they are read. Nothing here is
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

- `start`: a function without argument that gives the value at `t0`, an array that the trajectory may change; its method
  of `_jumps` gives those of the trajectory, at instants of the grid. The value at such an instant is that on the right;
- `h`: the step of the converted problem, whose horizon is 1 for a free final time (`convert_problem`), while `times` is
  `(t0, tf)` in the time of the model. The conversion between the two is in `value_at` only;
- `backend`: the KernelAbstractions backend of the passes, `nothing` for the CPU path. The value kept is on the host, and no
  memory of the device is held between two readings;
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
    backend::Any
    start::F
    last::_LastValue
end

function PropagatedTrajectory{S}(layout::GateLayout, model::quHamiltonian, u, v, h, times, start::F; nblocks = 1,
                                 backend = nothing) where {S,F}
    size(u, 2) >= 1 || throw(ArgumentError("a trajectory has at least one interval"))
    # copies: the caller may change its own arrays, and the propagation comes later
    return PropagatedTrajectory{S,F}(layout, model, copy(u), copy(v), h, times, times, nblocks, backend, start, _LastValue())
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
    return PropagatedTrajectory{S,F}(X.layout, X.model, X.u, X.v, X.h, X.times, (a, b), X.nblocks, X.backend, X.start, X.last)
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
    θ > 0 && run_intervals!(Q, X.layout, X.model, view(X.u, :, j+1:j+1), X.v, θ * X.h; X.nblocks, X.backend)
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
        for (k, J) in _jumps(X.start)
            i < k <= j || continue
            run_intervals!(Q, X.layout, X.model, view(X.u, :, i+1:k), X.v, X.h; X.nblocks, X.backend)
            Q .+= J
            i = k
        end
        i < j && run_intervals!(Q, X.layout, X.model, view(X.u, :, i+1:j), X.v, X.h; X.nblocks, X.backend)
        L.Q, L.j = Q, j
    end
    return copy(Q)
end
# the jumps, (instant, jump), in increasing order of the instants; known once `start` has been called
_jumps(start) = Pair{Int,Matrix{ComplexF64}}[]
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
    return PropagatedTrajectory{size(E())}(solve_layout(prob, r), prob.model, r.u, r.v, timestep(prob), (t[1], t[end]), E;
                                           nblocks = _solve_blocks(prob, r, E()), backend = _solve_backend(r))
end
# where the passes of the solve ran
_solve_backend(r) = r.options.device === :gpu ? gpu_backend() : nothing
_solve_blocks(prob, r, E) =
    r.options.threaded === true ? pass_blocks(:auto, dimension(prob.model), length(E) ÷ dimension(prob.model)) : 1

"""
    CostateStart

The value of the costate at `t0`, and its jumps, computed at the first call after `built` is set, and kept; the problem is
then released. Before, the call gives the initial state: the constructor `Solution` evaluates every trajectory at `t0`, to
check the shape of its value, and the costate costs two passes.

With `Λ_ℓ = ∂J_ℓ/∂conj(Q)` the seeds of the outputs of the problem (the cost `f` to minimise, `ℓ = 0`, and the constraints
on the state) and `y` the multipliers of the solver, the costate is

    p(tf) = -2 (Λ_0 + Σ_ℓ y_ℓ Λ_ℓ),    p' = -i H p,    p(τ⁺) - p(τ⁻) = 2 Σ_ℓ y_ℓ Λ_ℓ(τ),

with the sums over the constraints at `tf` and at the interior instant `τ`. The forward pass gives the states where the seeds
are evaluated; none of them is kept.
"""
mutable struct CostateStart{E}
    prob::Union{Nothing,quProblem}
    layout::GateLayout
    u::Matrix{Float64}
    v::Vector{Float64}
    y::Vector{Float64}                          # of the constraints on the state, in the order of prob.points
    functional_backend::Any
    nblocks::Int
    backend::Any
    initial::E                                  # the initial state, a function without argument
    built::Bool
    p0::Union{Nothing,Matrix{ComplexF64}}
    jumps::Vector{Pair{Int,Matrix{ComplexF64}}}
end

_jumps(S::CostateStart) = S.jumps
function (S::CostateStart)()
    S.built || return S.initial()
    S.p0 === nothing && _compute!(S)
    return copy(S.p0)
end

# the combined seed at the instant j of the grid, from the state Q there
function _combined_seed(S::CostateStart, j::Int, Q)
    prob = S.prob
    n, k = size(Q)
    q = length(S.v)
    Λ = zeros(ComplexF64, n, k)
    function add(f, y)
        seeds = [similar(Λ) for _ in y]
        D = FunctionalDiff(f, length(y), q, n, k; backend = S.functional_backend)
        functional_seeds!(seeds, zeros(length(y), q), D, S.v, Q)
        foreach((y, s) -> Λ .+= y .* s, y, seeds)
    end
    j == prob.N && add(prob.g, [1.0])
    i = 0
    for (pt, jp) in zip(prob.points, point_indices(prob))
        y = view(S.y, i+1:i+length(pt.lo))
        i += length(pt.lo)
        jp == j && add(pt.d, y)
    end
    return Λ
end

function _compute!(S::CostateStart)
    prob = S.prob
    N, h, model = prob.N, timestep(prob), prob.model
    x = S.initial()
    Q = convert(Matrix{ComplexF64}, reshape(x, size(x, 1), :))
    instants = sort!(unique([point_indices(prob); N]))
    seeds = Pair{Int,Matrix{ComplexF64}}[]
    i = 0
    for j in instants
        run_intervals!(Q, S.layout, model, view(S.u, :, i+1:j), S.v, h; S.nblocks, S.backend)
        push!(seeds, j => _combined_seed(S, j, Q))
        i = j
    end
    # back to t0: the compositions are symmetric, so the inverse of a pass is the pass with the step -h over the
    # intervals in reverse order
    Λ = copy(last(seeds).second)
    for l in length(seeds):-1:1
        j, i = seeds[l].first, l == 1 ? 0 : seeds[l-1].first
        run_intervals!(Λ, S.layout, model, view(S.u, :, j:-1:i+1), S.v, -h; S.nblocks, S.backend)
        l > 1 && (Λ .+= seeds[l-1].second)
    end
    S.jumps = [j => 2 .* s for (j, s) in seeds if j < N]
    S.p0 = -2 .* Λ
    S.prob = nothing
    return S
end

"""
    costate_trajectory(qu, prob, r; functional_backend) -> PropagatedTrajectory

The costate of the model `qu` at the result `r` of `solve_problem(prob)`, with the normalisation of OptimalControlModels, -1
for a criterion `:min` and +1 for `:max`, and the multipliers of the solution (`solution_multipliers`). Nothing is computed before its first reading
(`CostateStart`); `X.start.built` is to be set once the solution is built.
"""
function costate_trajectory(qu::OCMQuantum.quModel, prob::quProblem, r; functional_backend = DEFAULT_FUNCTIONAL_BACKEND)
    t = shooting_grid(qu, r.v, prob.N)
    lay = solve_layout(prob, r)
    E() = OCMQuantum.initial_state(qu)
    nblocks, backend = _solve_blocks(prob, r, E()), _solve_backend(r)
    nc, nd = length(prob.clo), sum(p -> length(p.lo), prob.points; init = 0)
    # as the solution gives them: a solve that stops early can leave a multiplier of the wrong sign, read as zero
    bounds(f) = reduce(vcat, (getfield(p, f) for p in prob.points); init = Float64[])
    lo, up = bounds(:lo), bounds(:up)
    y = _signed_multipliers(_row_multipliers(r.multipliers.y[nc*prob.N+1:nc*prob.N+nd], lo, up), lo, up)
    start = CostateStart(prob, lay, copy(r.u), copy(r.v), y, functional_backend, nblocks, backend, E, false, nothing, Pair{Int,Matrix{ComplexF64}}[])
    return PropagatedTrajectory{size(E())}(lay, prob.model, r.u, r.v, timestep(prob), (t[1], t[end]), start; nblocks, backend)
end
