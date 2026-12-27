# Helpers shared by the test files that use the package (the oracles, independent
# of src/, are in oracles.jl).

using LinearAlgebra, Random

"""Index of the best candidate with L >= 2 (lowest cost per interval, then fewer classes, the standard layout, list order)."""
function best_L2(an)
    ix = [i for i in eachindex(an.candidates) if an.candidates[i].L >= 2]
    return ix[argmin([(an.candidates[i].per_interval, an.candidates[i].L,
                       an.candidates[i].family.kind === :standard ? 0 : 1, i) for i in ix])]
end

"""Least-squares slope of -log(err) against log(s): the observed order of convergence."""
function fitted_order(s, err)
    x, y = log.(float.(s)), -log.(err)
    xm, ym = sum(x) / length(x), sum(y) / length(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

relerr(A, B) = norm(A - B) / norm(B)

"""Random controls uniform in [-1, 1], m × N."""
rand_controls(rng, m, N) = 2 .* rand(rng, m, N) .- 1

"""
    t3_errors(model; N, tf, layout, composition, s = (1, 2, 4, 8), seed) -> (s, errors)

T3: the relative error of q_N of the split pass against the exact propagator, for
each number of substeps, at random controls uniform in [-1, 1].
"""
function t3_errors(model; N, tf, layout, composition, s = (1, 2, 4, 8), seed = 3)
    prob = quProblem(model; N, tf, g = (v, Q) -> 0.0)
    U = rand_controls(Xoshiro(seed), model.m, N)
    v = zeros(model.q)
    ex = propagate_exact(prob, U, v).qN
    errs = [relerr(propagate(prob, U, v; substeps = si, composition, layout).qN, ex) for si in s]
    return collect(s), errs
end

"""
    check_selection(name, model; columns = :all, N = 10, tf = 5.0, substeps = 1)

T2, selection clauses: the propagator of a problem on `model` (step tf/N) selects,
among the deduplicated candidates within five percent of the minimum cost, the one of
lowest measured error. Records (@info) the selected layout with its measured error and
that of the standard layout, and the time of the selection. Returns the analysis.
"""
function check_selection(name, model; columns = :all, N = 10, tf = 5.0, substeps = 1)
    prob = quProblem(model; N, tf, g = (v, Q) -> 0.0, columns)
    k = size(initial_states(prob), 2)
    an0 = analyze_layers(model; ncol = k)
    t = @elapsed P = Propagator(prob; substeps)
    an = P.analysis
    @test an.near_minimum == an0.near_minimum
    if an0.provisional
        @test an.tiebreak === :measured && !an.provisional
        @test length(an.errors) == length(an.near_minimum)
        # lowest measured error; errors within 1e-6 (relative) are tied, the cheapest wins
        emin = minimum(an.errors)
        tied = [an.near_minimum[t] for t in eachindex(an.errors) if an.errors[t] <= emin * (1 + 1e-6)]
        @test an.selected in tied
        @test an.candidates[an.selected].per_interval == minimum(an.candidates[i].per_interval for i in tied)
        @test an.errors[findfirst(==(an.selected), an.near_minimum)] <= emin * (1 + 1e-6)
        # the same errors from the candidates directly
        @test measured_errors(prob, an.candidates[an.near_minimum]; substeps) == an.errors
    else
        @test an.tiebreak === :none && an.selected == an0.selected
    end
    st = findfirst(c -> c.family.kind === :standard, an.candidates)
    est = measured_errors(prob, [an.candidates[st]]; substeps)[1]
    esel = measured_errors(prob, [an.candidates[an.selected]]; substeps)[1]
    sel = an.candidates[an.selected]
    @info "T2 selection $name" selected = an.selected family = Layers_familyname(sel) L = sel.L per_interval = sel.per_interval error = esel standard_error = est near = length(an.near_minimum) tiebreak = an.tiebreak time = t
    return an
end
Layers_familyname(c) = CTQuantum.Layers.familyname(c.family)

# A chain of three spins 1/2 with drift XX + YY bonds and diagonal controls Z_a: its
# diagonal control class, put outermost with class_order, merges across intervals
# with the phases of two intervals.
function diag_control_chain()
    X, Y, Z = spin_ops(2)
    terms = Term[]
    for a in 1:2, P in (X, Y)
        push!(terms, Term([a, a + 1], kron(P, P), true))
    end
    for a in 1:3
        push!(terms, Term([a], Z, false))
    end
    return quHamiltonian([2, 2, 2], terms, (u, v) -> vcat(fill(1.0 + zero(eltype(u)), 4), u[1:3]), 3, 0)
end

"""Central differences of the outputs J_ℓ = 2 Re Tr(Λ_ℓ' q_{instant ℓ}) in (U, v), step `δ`."""
function fd_outputs(P, U, v, seeds, instants; δ = 1e-5)
    pts = P.points
    function J(U, v)
        r = CTQuantum.propagate!(P, U, v)
        q(j) = j == P.prob.N ? r.qN : j == 0 ? P.E : r.qj[findfirst(==(j), pts)]   # t_0: the initial states
        return [2 * real(dot(seeds[ℓ], q(instants[ℓ]))) for ℓ in eachindex(seeds)]
    end
    nout = length(seeds)
    gc = [zeros(size(U)) for _ in 1:nout]
    gd = [zeros(length(v)) for _ in 1:nout]
    for idx in eachindex(U)
        Up, Um = copy(U), copy(U)
        Up[idx] += δ
        Um[idx] -= δ
        d = (J(Up, v) - J(Um, v)) / 2δ
        for ℓ in 1:nout
            gc[ℓ][idx] = d[ℓ]
        end
    end
    for idx in eachindex(v)
        vp, vm = copy(v), copy(v)
        vp[idx] += δ
        vm[idx] -= δ
        d = (J(U, vp) - J(U, vm)) / 2δ
        for ℓ in 1:nout
            gd[ℓ][idx] = d[ℓ]
        end
    end
    return gc, gd
end

"""A point constraint at `t` with one zero component (for the tests of the passes)."""
pc(t) = PointCondition(t, (v, Q) -> [0.0], [0.0], [0.0])

# T5 helpers (moved from t05_gradient.jl so that the slow file does not rerun the fast one)
"""
    check_T5(name, model; v, N, tf, points, instants, layout, grouping, substeps, seed) -> errors

The derivatives from `gradients` (backward pass) of the outputs
`J_ℓ = 2 Re Tr(Λ_ℓ' q)` (random seeds, at the grid indices `instants`) against
central differences in `(u, v)`: relative error ≤ 1e-6, all of `(u, v)` together,
one per output. The controls are random, set to zero on the intervals `zero_intervals`.
"""
function check_T5(name, model; v = zeros(model.q), N = 4, tf = 2.0, points = CTQuantum.PointCondition[], instants = [N],
                  layout = :auto, grouping = :drift, substeps = 1, seed = 21, zero_intervals = Int[])
    prob = CTQuantum.quProblem(model; N, tf, g = (v, Q) -> 0.0, points)
    P = CTQuantum.Propagator(prob; substeps, layout, grouping, checks = true)
    rng = Xoshiro(seed)
    U = rand_controls(rng, model.m, N)
    U[:, zero_intervals] .= 0                 # u = 0 on these intervals (degenerate control blocks)
    n, k = size(P.E)
    seeds = [randn(rng, ComplexF64, n, k) for _ in instants]
    gu, gv, BW = CTQuantum.gradients(P, U, v, seeds, instants)
    @test BW.drift <= 1e-10
    fu, fv = fd_outputs(P, U, v, seeds, instants)
    errs = Float64[]
    for ℓ in eachindex(seeds)
        if instants[ℓ] == 0
            # an output at t_0 does not depend on (u, v) (q_0 = E): its derivative is exactly zero,
            # and the differences are rounding (a relative error would be 0/0)
            e = norm(vcat(vec(gu[ℓ]), gv[ℓ]))
            @test e == 0
            @test norm(vcat(vec(fu[ℓ]), fv[ℓ])) <= 1e-8
        else
            e = norm(vcat(vec(gu[ℓ] - fu[ℓ]), gv[ℓ] - fv[ℓ])) / norm(vcat(vec(fu[ℓ]), fv[ℓ]))
            @test e <= 1e-6
        end
        push!(errs, e)
    end
    @info "T5 $name" layout = P.layout.L == 1 ? "dense" : "L = $(P.layout.L)" errs
    return errs
end

# exp by scaling and squaring of a Taylor series, generic (dual numbers pass), for
# the oracle; `s` from the norm of the Float64 matrix at the expansion point
function exp_generic(A, s::Int)
    X = A / 2^s
    E = one(X)
    term = one(X)
    for i in 1:24
        term = term * X / i
        E = E + term
    end
    for _ in 1:s
        E = E * E
    end
    return E
end
