# T8: the NLPModels model. grad!, jac_coord!,
# jprod! and jtprod! against central differences of obj and cons! (≤ 1e-6); the
# Jacobian structure consistent with jac_coord!; the cache of the two most
# recent points (jtprod! at the previous point with no new pass); hprod! reserved;
# no allocation of their own in the callbacks after warm-up.

using Test, LinearAlgebra, Random
using NLPModels
using CTQuantum: quHamiltonian, quProblem, PointCondition, quNLPModel, GateFunctional, StateTransfer, analyze_layers, uv_jacobians!,
           v_jacobian!, control_scales
import Main.TestModels as B

const CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]

# B0 time-scaled (q = 1), bounded controls (κ_u = 2), a disk path constraint, two point
# constraints (a built-in, and a user function with two components), a constraint on v
function t8_problem(; user = true, N = 4)
    model = B.time_scaled(B.b0())
    c = (u, v) -> [u[1]^2 + u[2]^2]
    h = v -> [v[1]^2]
    dpt = user ? (v, Q) -> [real(Q[1, 1]) * v[1], sum(abs2, view(Q, 1, 1:1))] : StateTransfer(CNOT[:, 1:2])
    pts = [PointCondition(1.0, StateTransfer(CNOT[:, 1:2]), [0.0], [1.0]),
           PointCondition(2.0, dpt, user ? [-Inf, -Inf] : [0.0], user ? [Inf, Inf] : [1.0])]
    return quProblem(model; N, tf = 3.0, g = GateFunctional(CNOT[:, 1:2]), points = pts, columns = [1, 2],
                    c, clo = [-Inf], cup = [1.0], h, hlo = [0.0], hup = [4.0],
                    ulo = [-2.0, -2.0], uup = [2.0, 2.0], vlo = [0.1], vup = [3.0])
end

function dense_jac(nlp, x)
    rows, cols = jac_structure(nlp)
    J = zeros(nlp.meta.ncon, nlp.meta.nvar)
    for (r, c, v) in zip(rows, cols, jac_coord(nlp, x))
        J[r, c] += v
    end
    return J
end

function fd_jac(f, x; h = 1e-6)
    cols = [begin
                xp, xm = copy(x), copy(x)
                xp[i] += h; xm[i] -= h
                (f(xp) - f(xm)) / (xp[i] - xm[i])
            end for i in eachindex(x)]
    return reduce(hcat, cols)
end

@testset "T8, the NLP model ($label)" for (label, layout) in (("dense", :dense), ("best L ≥ 2", :L2))
    prob = t8_problem()
    model = prob.model
    lay = layout === :L2 ? best_L2(analyze_layers(model; ncol = 2)) : layout
    nlp = quNLPModel(prob; layout = lay, vscale = 1.5, threaded = false)
    m, N = model.m, prob.N
    # meta: variables, scaling, rows
    @test nlp.meta.nvar == m * N + 1 && nlp.meta.ncon == N + 1 + 2 + 1 && nlp.meta.nnzh == 0
    @test nlp.meta.lvar ≈ vcat(fill(-1.0, m * N), 0.1 / 1.5) && nlp.meta.uvar ≈ vcat(fill(1.0, m * N), 3.0 / 1.5)
    @test control_scales(prob) == [2.0, 2.0]
    # the boxes on u and v are variable bounds, never constraint rows: every
    # variable has finite bounds in lvar, uvar, and the rows are only c, d_i, h, all nonlinear
    @test sort(nlp.meta.irng) == 1:nlp.meta.nvar && isempty(nlp.meta.ifree)
    @test nlp.meta.nlin == 0 && nlp.meta.nnln == nlp.meta.ncon
    rng = Xoshiro(101)
    x = vcat(0.8 .* (2 .* rand(rng, m * N) .- 1), 0.8)
    # derivatives against central differences of obj and cons! (in the scaled variables)
    gx = grad(nlp, x)
    gfd = vec(fd_jac(y -> [obj(nlp, y)], x))
    @test norm(gx - gfd) / norm(gfd) <= 1e-6
    J = dense_jac(nlp, x)
    Jfd = fd_jac(y -> cons(nlp, y), x)
    for r in axes(J, 1)
        @test norm(J[r, :] - Jfd[r, :]) / max(norm(Jfd[r, :]), 1e-12) <= 1e-6
    end
    # the structure holds every nonzero of the Jacobian, and only the columns it should
    rows, cols = jac_structure(nlp)
    mask = falses(size(J))
    for (r, c) in zip(rows, cols)
        mask[r, c] = true
    end
    @test all(abs.(Jfd[.!mask]) .<= 1e-8)
    j1, j2 = nlp.P.points
    @test length(rows) == nlp.meta.nnzj == N * (m + 1) + (j1 * m + 1) + 2 * (j2 * m + 1) + 1
    # jprod! and jtprod! against the dense Jacobian
    w = randn(rng, nlp.meta.nvar)
    y = randn(rng, nlp.meta.ncon)
    @test jprod(nlp, x, w) ≈ J * w rtol = 1e-12
    @test jtprod(nlp, x, y) ≈ J' * y rtol = 1e-12
    @info "T8 $label" grad = norm(gx - gfd) / norm(gfd) jac = maximum(norm(J[r, :] - Jfd[r, :]) / max(norm(Jfd[r, :]), 1e-12) for r in axes(J, 1))
end

@testset "T8, the cache of the two most recent points (2 slots)" begin
    nlp = quNLPModel(t8_problem(); threaded = false, cache_size = 2)
    n = nlp.meta.nvar
    x1, x2, x3 = fill(0.1, n), fill(0.2, n), fill(0.3, n)
    obj(nlp, x1)
    @test nlp.passes[:forward] == 1 && nlp.passes[:backward] == 0
    cons(nlp, x1)
    g1 = grad(nlp, x1)
    jac_coord(nlp, x1)
    @test nlp.passes[:forward] == 1 && nlp.passes[:backward] == 1      # one backward pass serves both
    obj(nlp, x2); grad(nlp, x2)
    @test nlp.passes[:forward] == 2 && nlp.passes[:backward] == 2
    # the quasi-Newton update: J' y at the previous point, from its stored rows
    y = ones(nlp.meta.ncon)
    jt1 = jtprod(nlp, x1, y)
    @test nlp.passes[:forward] == 2 && nlp.passes[:backward] == 2
    @test grad(nlp, x1) == g1 && nlp.passes[:backward] == 2
    # a third point evicts the least recently used (x2: x1 was just used)
    obj(nlp, x3)
    @test nlp.passes[:forward] == 3
    jtprod(nlp, x1, y)
    @test nlp.passes[:backward] == 2                                    # x1 still cached
    grad(nlp, x2)
    @test nlp.passes[:forward] == 4 && nlp.passes[:backward] == 3       # x2 recomputed
    # copies, not aliases: changing the caller's vector does not change the cache key
    xa = fill(0.4, n)
    obj(nlp, xa)
    xa .= 0.5
    f = nlp.passes[:forward]
    obj(nlp, fill(0.4, n))
    @test nlp.passes[:forward] == f
    @test neval_obj(nlp) >= 5 && neval_grad(nlp) >= 4
end

# 3 slots (the default): the trial points of a line search (forward only) are evicted
# first, so the two iterates whose derivatives were asked stay
@testset "T8, the cache keeps the iterates over the trial points (3 slots)" begin
    nlp = quNLPModel(t8_problem(); threaded = false)
    n = nlp.meta.nvar
    xk, xk1 = fill(0.1, n), fill(0.2, n)                 # two accepted iterates
    obj(nlp, xk); grad(nlp, xk)
    obj(nlp, xk1); grad(nlp, xk1)
    for t in 1:5                                          # five trial points of a line search
        obj(nlp, fill(0.2 + 0.01t, n))
    end
    b = nlp.passes[:backward]
    y = ones(nlp.meta.ncon)
    jtprod(nlp, xk, y); jtprod(nlp, xk1, y)               # the quasi-Newton update at both iterates
    @test nlp.passes[:backward] == b
    @test nlp.passes[:forward] == 2 + 5
end

# a logged MadNLP run. Its quasi-Newton update asks J'y at the previous iterate;
# that must not refresh the previous iterate in the cache, or with two slots the current
# iterate is evicted by the next trial point and recomputed (two passes per iteration).
@testset "T8, the cache under a logged MadNLP run (2 and 3 slots)" begin
    o = CTQuantum.solve_options(; max_iter = 60, print_level = 0)
    counts = map((2, 3)) do k
        nlp = quNLPModel(t8_problem(; user = false); threaded = false, cache_size = k)
        st = CTQuantum._run_solver(nlp, o, nothing)
        (it = st.iter, fwd = nlp.passes[:forward], bwd = nlp.passes[:backward])
    end
    @info "T8 cache under MadNLP" two_slots = counts[1] three_slots = counts[2]
    for c in counts
        @test c.bwd <= c.it + 2                       # one backward pass per accepted iterate
    end
    @test counts[1] == counts[2]                      # two slots cost what three do
end

# a backward pass at a cached point after the tables moved to another point
@testset "T8, the backward pass at a cached point rebuilds the tables" begin
    nlp = quNLPModel(t8_problem(); threaded = false)
    n = nlp.meta.nvar
    x1, x2 = fill(0.1, n), fill(0.25, n)
    obj(nlp, x1); obj(nlp, x2)                        # the tables are now those of x2
    g = grad(nlp, x1)
    fresh = quNLPModel(t8_problem(); threaded = false)
    @test g ≈ grad(fresh, x1) rtol = 1e-14
    jt = jtprod(nlp, x2, ones(nlp.meta.ncon))          # and back at x2
    @test jt ≈ jtprod(quNLPModel(t8_problem(); threaded = false), x2, ones(nlp.meta.ncon)) rtol = 1e-14
end

@testset "T8, hprod! is reserved" begin
    nlp = quNLPModel(t8_problem(); threaded = false)
    x = nlp.meta.x0
    err = try
        hprod(nlp, x, ones(nlp.meta.ncon), ones(nlp.meta.nvar))
        nothing
    catch e
        e
    end
    @test err isa ErrorException && occursin("quasi-Newton", err.msg)
    @test_throws ErrorException hess_coord(nlp, x)
    @test_throws ErrorException hess_structure(nlp)
    # the counters of the _nln callbacks
    cons(nlp, x); jac_coord(nlp, x); jprod(nlp, x, ones(nlp.meta.nvar)); jtprod(nlp, x, ones(nlp.meta.ncon))
    @test neval_cons_nln(nlp) >= 1 && neval_jac_nln(nlp) >= 1 && neval_jprod_nln(nlp) >= 1 && neval_jtprod_nln(nlp) >= 1
    # the default start is the guess, not the reference point of the bounds
    g0 = CTQuantum.initial_guess(t8_problem())
    @test nlp.meta.x0 ≈ vcat(vec(g0[1]) ./ repeat(nlp.κu, size(g0[1], 2)), g0[2] ./ nlp.κv)
end

# allocations of a callback at a new point (each call moves x so that the cache misses)
alloc_obj(nlp, x) = @allocated obj(nlp, x)
alloc_grad(nlp, x, gx) = @allocated grad!(nlp, x, gx)
alloc_jac(J, U, v) = @allocated uv_jacobians!(J, U, v)
alloc_vjac(J, v) = @allocated v_jacobian!(J, v)
alloc_cached(nlp, x, y, Jty, cx, vals) = @allocated begin
    obj(nlp, x); cons!(nlp, x, cx); jtprod!(nlp, x, y, Jty); jac_coord!(nlp, x, vals)
end

# B0 time-scaled with user functions that do not allocate on Float64 (they return their
# own buffer; on dual numbers, under DI, they allocate): the callbacks must then
# allocate nothing at all in a forward pass, and in a backward pass only what DI
# evaluating the Jacobians allocates (measured on the same calls)
function t8_noalloc_problem(; N = 4)
    Pb = B.PARAMETERS.b0
    X, Y, Z = CTQuantum.spin_ops(2)
    terms = [CTQuantum.Term([2], Z, true), CTQuantum.Term([1, 2], kron(Z, Z), true), CTQuantum.Term([1, 2], kron(Z, X), true),
             CTQuantum.Term([1], X, false), CTQuantum.Term([1], Y, false)]
    abuf, cbuf, hbuf = zeros(5), zeros(1), zeros(1)
    function coef(u, v)
        T = promote_type(eltype(u), eltype(v), Float64)
        a = T === Float64 ? abuf : zeros(T, 5)
        a[1] = v[1] * Pb.omega_I; a[2] = v[1] * Pb.A_par; a[3] = v[1] * Pb.A_perp
        a[4] = v[1] * u[1]; a[5] = v[1] * u[2]
        return a
    end
    c(u, v) = (T = promote_type(eltype(u), eltype(v), Float64); y = T === Float64 ? cbuf : zeros(T, 1); y[1] = u[1]^2 + u[2]^2; y)
    h(v) = (y = eltype(v) === Float64 ? hbuf : zeros(eltype(v), 1); y[1] = v[1]^2; y)
    model = quHamiltonian([2, 2], terms, coef, 2, 1)
    pts = [PointCondition(1.0, StateTransfer(CNOT[:, 1:2]), [0.0], [1.0]),
           PointCondition(2.0, StateTransfer(CNOT[:, 1:2]), [0.0], [1.0])]
    return quProblem(model; N, tf = 3.0, g = GateFunctional(CNOT[:, 1:2]), points = pts, columns = [1, 2],
                    c, clo = [-Inf], cup = [1.0], h, hlo = [0.0], hup = [4.0],
                    ulo = [-2.0, -2.0], uup = [2.0, 2.0], vlo = [0.1], vup = [3.0])
end

@testset "T8, no allocation of their own in the callbacks" begin
    prob = t8_noalloc_problem()
    nlp = quNLPModel(prob; threaded = false)
    x = copy(nlp.meta.x0)
    gx = similar(x)
    for _ in 1:3                                   # warm-up
        x .+= 1e-3
        obj(nlp, x); grad!(nlp, x, gx)
    end
    # the derivatives are still right with these user functions
    @test norm(grad(nlp, x) - vec(fd_jac(y -> [obj(nlp, y)], x))) / norm(grad(nlp, x)) <= 1e-6
    U, v = copy(nlp.U), copy(nlp.v)
    di = alloc_jac(nlp.OD.CJ, U, v) + alloc_jac(nlp.PJ, U, v) + alloc_vjac(nlp.VJ, v)
    x .+= 1e-3
    a_obj = alloc_obj(nlp, x)
    x .+= 1e-3
    a_grad = alloc_grad(nlp, x, gx)
    @info "T8 allocations" obj = a_obj grad = a_grad di_jacobians = di
    @test a_obj == 0                               # a forward pass, the values, c and h
    @test a_grad <= di                             # a forward and a backward pass
    # at a cached point: nothing at all
    y, Jty, cx, vals = ones(nlp.meta.ncon), similar(x), zeros(nlp.meta.ncon), zeros(nlp.meta.nnzj)
    alloc_cached(nlp, x, y, Jty, cx, vals)
    @test alloc_cached(nlp, x, y, Jty, cx, vals) == 0
end

# a cache hit is exact equality of x, not approximate equality. A point
# 1e-12 (relative) away from a cached one is a new point: a new forward and backward pass,
# and the values and gradient of a fresh model at that point, bit for bit.
@testset "T8, the cache key is exact equality of x" begin
    nlp = quNLPModel(t8_problem(); threaded = false)
    n = nlp.meta.nvar
    x = collect(range(0.1, 0.4; length = n))
    xp = x .* (1 + 1e-12)
    @test xp != x && isapprox(xp, x)                                    # within ≈ of x, not equal
    obj(nlp, x); grad(nlp, x)
    f, b = nlp.passes[:forward], nlp.passes[:backward]
    fp, gp, cp = obj(nlp, xp), grad(nlp, xp), cons(nlp, xp)
    @test nlp.passes[:forward] == f + 1 && nlp.passes[:backward] == b + 1
    fresh = quNLPModel(t8_problem(); threaded = false)
    @test fp == obj(fresh, xp) && gp == grad(fresh, xp) && cp == cons(fresh, xp)
end
