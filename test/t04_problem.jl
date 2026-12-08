# Problem and the dense exact propagator: checks at construction,
# grid indices j_i, columns, and propagate_exact against the test oracle dense_flow.

using Test, LinearAlgebra, Random
using quOC: Term, quHamiltonian, PointConstraint, quProblem, propagate_exact
using quOC: initial_states, point_index, point_indices, timestep, ncols
import quOC.Benchmarks as B

# Mixed dimensions (3, 2, 2, 3, 2), n = 72: one- and two-site terms, adjacent and
# not, two-site terms given with decreasing sites, drift and control terms, a drift
# coefficient depending on v. Returns the model and the terms as given (for the oracle).
function mixed_model(rng)
    dims = [3, 2, 2, 3, 2]
    given = [([1], true), ([2], false), ([3, 1], true), ([2, 4], false), ([4, 5], true), ([5], false), ([1, 5], true)]
    terms = [Term(s, rand_hermitian(rng, prod(dims[s])), dr) for (s, dr) in given]
    coef = (u, v) -> [v[1], u[1], 0.7 + zero(eltype(u)), u[2] * v[2], 1.3 + zero(eltype(u)), sin(u[3]), 0.4 + zero(eltype(u))]
    return quHamiltonian(dims, terms, coef, 3, 2), given, terms
end

# Oracle Hamiltonians H(u_j, v), j = 0, ..., N - 1, from the terms as given.
function oracle_hamiltonians(model, terms, U, v)
    return [dense_hamiltonian(model.dims, [(t.sites, a, t.mat) for (t, a) in zip(terms, model.coef(U[:, j], v))])
            for j in axes(U, 2)]
end


@testset "problem and exact propagator" begin
    g0 = (v, Q) -> real(tr(Q' * Q))

    @testset "point constraints: checks" begin
        d = (v, Q) -> [1.0]
        @test PointConstraint(0.5, d, [0.0], [1.0]).tau == 0.5
        @test PointConstraint(0.5, d, [-Inf], [Inf]).lo == [-Inf]             # infinite bounds
        @test PointConstraint(0.5, d, [0.3], [0.3]).up == [0.3]               # equality
        @test_throws DimensionMismatch PointConstraint(0.5, d, [0.0, 0.0], [1.0])
        @test_throws ArgumentError PointConstraint(0.5, d, [1.0], [0.0])
        @test_throws ArgumentError PointConstraint(0.5, d, [NaN], [0.0])
        @test_throws ArgumentError PointConstraint(Inf, d, [0.0], [1.0])
        @test_throws ArgumentError PointConstraint(NaN, d, [0.0], [1.0])
    end

    @testset "problem: checks" begin
        model = B.b0()                       # m = 2, q = 0, n = 4
        P(; kw...) = quProblem(model; N = 4, tf = 1.0, g = g0, kw...)
        prob = P()
        @test prob.ulo == [-Inf, -Inf] && prob.uup == [Inf, Inf] && isempty(prob.vlo)
        @test isempty(prob.clo) && isempty(prob.hlo) && isempty(prob.points)
        @test timestep(prob) == 0.25 && ncols(prob) == 4
        # grid and horizon
        @test_throws ArgumentError quProblem(model; N = 0, tf = 1.0, g = g0)
        @test_throws ArgumentError quProblem(model; N = 4, tf = 0.0, g = g0)
        @test_throws ArgumentError quProblem(model; N = 4, tf = -1.0, g = g0)
        @test_throws ArgumentError quProblem(model; N = 4, tf = Inf, g = g0)
        # bounds of u and v
        @test P(ulo = [-1.0, -2.0], uup = [1.0, 2.0]).uup == [1.0, 2.0]
        @test P(ulo = [0.5, -Inf], uup = [0.5, Inf]).ulo == [0.5, -Inf]   # equality, infinite
        @test_throws DimensionMismatch P(ulo = [-1.0], uup = [1.0])
        @test_throws DimensionMismatch P(ulo = [-1.0, -1.0], uup = [1.0])
        @test_throws ArgumentError P(ulo = [1.0, 0.0], uup = [0.0, 1.0])
        @test_throws ArgumentError P(ulo = [NaN, 0.0], uup = [1.0, 1.0])
        @test_throws DimensionMismatch P(vlo = [0.0], vup = [1.0])          # q = 0
        # path constraints c and h
        c = (u, v) -> [u[1] + u[2], u[1] * u[2]]
        @test length(P(c = c, clo = [-1.0, -Inf], cup = [1.0, 0.0]).clo) == 2
        @test_throws ArgumentError P(c = c)                                  # no bounds
        @test_throws ArgumentError P(c = c, clo = [-1.0, -1.0])              # one bound
        @test_throws ArgumentError P(clo = [-1.0], cup = [1.0])              # bounds, no function
        @test_throws DimensionMismatch P(c = c, clo = [-1.0], cup = [1.0])   # c returns 2 values
        @test_throws ArgumentError P(c = (u, v) -> [NaN, 0.0], clo = [0.0, 0.0], cup = [1.0, 1.0])
        @test_throws ArgumentError P(c = (u, v) -> [im, 0.0], clo = [0.0, 0.0], cup = [1.0, 1.0])
        @test_throws ArgumentError P(c = (u, v) -> 1.0, clo = [0.0], cup = [1.0])
        @test_throws ArgumentError P(c = c, clo = [1.0, 0.0], cup = [0.0, 1.0])
        h = v -> [1.0]
        @test P(h = h, hlo = [0.0], hup = [2.0]).hup == [2.0]
        @test_throws ArgumentError P(h = h)
        @test_throws DimensionMismatch P(h = h, hlo = [0.0, 0.0], hup = [2.0, 2.0])
        # the cost g
        @test_throws ArgumentError P(g = (v, Q) -> [1.0])
        @test_throws ArgumentError P(g = (v, Q) -> 1.0im)
        @test_throws ArgumentError P(g = (v, Q) -> Inf)
        # point constraints: tau in (0, tf], d of the length of its bounds
        d = (v, Q) -> [abs2(Q[1, 1])]
        @test length(P(points = [PointConstraint(1.0, d, [0.0], [1.0])]).points) == 1
        @test_throws ArgumentError P(points = [PointConstraint(0.0, d, [0.0], [1.0])])
        @test_throws ArgumentError P(points = [PointConstraint(-0.1, d, [0.0], [1.0])])
        @test_throws ArgumentError P(points = [PointConstraint(1.0 + 1e-12, d, [0.0], [1.0])])
        @test_throws DimensionMismatch P(points = [PointConstraint(0.5, d, [0.0, 0.0], [1.0, 1.0])])
        @test_throws ArgumentError P(points = [PointConstraint(0.5, (v, Q) -> [Q[1, 1]], [0.0], [1.0])])
        # the checks evaluate the functions at the midpoint of the bounds, the finite bound or zero
        seen = Ref{Any}(nothing)
        P(ulo = [1.0, -Inf], uup = [3.0, 5.0], c = (u, v) -> (seen[] = copy(u); [0.0]), clo = [0.0], cup = [0.0])
        @test seen[] == [2.0, 5.0]
        # the drift check again at v_0: a drift coefficient that depends on u only at
        # v_1 = 2 passes the model check (random v) and is caught at v_0 = 2 (bounds [2, 2])
        cf = (u, v) -> [abs(v[1] - 2) < 1e-12 ? u[1] : 1.0 + zero(eltype(u)), u[1]]
        mq = quHamiltonian([2], [Term([1], B.Z2, true), Term([1], B.X2, false)], cf, 1, 1)
        @test quProblem(mq; N = 2, tf = 1.0, g = g0, vlo = [0.0], vup = [1.0]) isa quProblem   # v_0 = 0.5
        @test_throws ArgumentError quProblem(mq; N = 2, tf = 1.0, g = g0, vlo = [2.0], vup = [2.0])
        # coef non-finite at u_0, v_0, in a model built without its checks
        mnan = quHamiltonian([2], [Term([1], B.X2, false)], (u, v) -> [NaN * u[1]], 1, 0; check = false)
        @test_throws ArgumentError quProblem(mnan; N = 2, tf = 1.0, g = g0)
        # check = false skips the evaluation, not the other checks
        @test P(g = (v, Q) -> [1.0], check = false) isa quProblem
        @test_throws ArgumentError quProblem(model; N = 0, tf = 1.0, g = g0, check = false)
    end

    @testset "columns" begin
        model = B.b1()                       # n = 12
        n = 12
        P(cols) = quProblem(model; N = 2, tf = 1.0, g = g0, columns = cols)
        @test initial_states(P(:all)) == Matrix{ComplexF64}(I, n, n)
        E = initial_states(P([3, 1, 12]))
        @test size(E) == (n, 3) && E == Matrix{ComplexF64}(I, n, n)[:, [3, 1, 12]]
        @test ncols(P([3, 1, 12])) == 3
        rng = Xoshiro(41)
        E0 = rand_columns(rng, n, 5)
        @test initial_states(P(E0)) == E0 && ncols(P(E0)) == 5
        @test initial_states(P(real.(Matrix(I, n, 2)))) == Matrix{ComplexF64}(I, n, 2)   # real matrix accepted
        @test_throws ArgumentError P(:some)
        @test_throws ArgumentError P(Int[])
        @test_throws ArgumentError P([0, 2])
        @test_throws ArgumentError P([1, 13])
        @test_throws ArgumentError P([2, 2])
        @test_throws DimensionMismatch P(rand_columns(rng, 8, 2))
        @test_throws ArgumentError P(2 .* E0)                                     # not orthonormal
        @test_throws ArgumentError P(E0 .+ 1e-10)                                  # off by more than 1e-12
        @test P(E0 .* (1 + 1e-14)) isa quProblem                                    # within 1e-12
        @test_throws ArgumentError P("all")
    end

    @testset "grid indices j_i" begin
        # j_i = min(N, max(1, round(tau / h))); h = 0.25 is exact in binary
        @test point_index(1e-12, 4, 1.0) == 1           # tau → 0
        @test point_index(0.1, 4, 1.0) == 1             # tau / h = 0.4 rounds to 0, then max
        @test point_index(0.25, 4, 1.0) == 1
        @test point_index(1.0, 4, 1.0) == 4             # tau = tf exact
        @test point_index(0.999, 4, 1.0) == 4
        @test point_index(0.375, 4, 1.0) == 2           # 1.5, halfway: ties to even
        @test point_index(0.625, 4, 1.0) == 2           # 2.5, halfway: ties to even
        @test point_index(0.875, 4, 1.0) == 4           # 3.5, halfway: ties to even
        @test point_index(0.3, 3, 0.3) == 3             # tau = tf when tf / h is not exact
        @test point_index(0.7, 7, 0.7) == 7
        @test point_index(0.3, 10, 1.0) == 3            # 0.3 / 0.1 = 2.9999999999999996
        d = (v, Q) -> [0.0]
        prob = quProblem(B.b0(); N = 4, tf = 1.0, g = g0,
                        points = [PointConstraint(t, d, [0.0], [0.0]) for t in (1.0, 0.1, 0.625)])
        @test point_indices(prob) == [4, 1, 2]
    end

    @testset "propagate_exact against dense_flow" begin
        rng = Xoshiro(2026)
        model, given, terms = mixed_model(rng)
        n = 72
        N, tf = 6, 1.5                       # h = 0.25
        h = tf / N
        U = randn(rng, model.m, N)
        v = [0.8, -1.1]
        Hs = oracle_hamiltonians(model, terms, U, v)
        d = (v, Q) -> [real(Q[1, 1])]
        taus = (0.01, 0.75, 1.5, 0.75)      # j_i = 1, 3, 6, 3
        pts = [PointConstraint(t, d, [-Inf], [Inf]) for t in taus]
        for cols in (:all, [2, 5, 7, 70], rand_columns(rng, n, 4))
            prob = quProblem(model; N, tf, g = g0, points = pts, columns = cols)
            @test point_indices(prob) == [1, 3, 6, 3]
            E = initial_states(prob)
            r = propagate_exact(prob, U, v)
            @test relerr(r.qN, dense_flow(Hs, h, E)) <= 1e-12
            for (i, j) in enumerate(point_indices(prob))
                @test relerr(r.qj[i], dense_flow(Hs[1:j], h, E)) <= 1e-12
            end
            @test opnorm(r.qN' * r.qN - I) <= 1e-12
            # the controls as the vector (u_0, ..., u_{N-1})
            @test propagate_exact(prob, vec(U), v).qN == r.qN
        end
        prob = quProblem(model; N, tf, g = g0)
        @test_throws DimensionMismatch propagate_exact(prob, randn(rng, model.m, N + 1), v)
        @test_throws DimensionMismatch propagate_exact(prob, randn(rng, model.m * N - 1), v)
        @test_throws DimensionMismatch propagate_exact(prob, U, [1.0])
    end

    @testset "propagate_exact on B0 and B1" begin
        rng = Xoshiro(7)
        for (model, N, tf) in ((B.b0(), 5, 2.0), (B.b0(nuclear_drive = true), 3, 1.0), (B.b1(), 8, 3.0))
            U = randn(rng, model.m, N)
            v = Float64[]
            Hs = oracle_hamiltonians(model, model.terms, U, v)
            prob = quProblem(model; N, tf, g = g0, points = [PointConstraint(tf / 2, (v, Q) -> [0.0], [0.0], [0.0])])
            r = propagate_exact(prob, U, v)
            E = initial_states(prob)
            @test relerr(r.qN, dense_flow(Hs, tf / N, E)) <= 1e-12
            j = point_index(prob, 1)
            @test relerr(r.qj[1], dense_flow(Hs[1:j], tf / N, E)) <= 1e-12
        end
        # the keyword form
        mk = quHamiltonian([2, 2], B.b0().terms, B.b0().coef; m = 2, q = 0)
        @test mk.m == 2 && mk.q == 0 && length(mk.terms) == 5
        # one interval of a single drift term: the closed form exp(-i t a Z_2) on site 2 of B0
        model = quHamiltonian([2, 2], [Term([2], B.Z2, true)], (u, v) -> [0.3 + zero(eltype(u))], 0, 0)
        prob = quProblem(model; N = 1, tf = 2.0, g = g0)
        @test propagate_exact(prob, zeros(0, 1), Float64[]).qN ≈ kron(I(2), Diagonal(cis.(-0.6 .* [0.5, -0.5]))) rtol = 1e-14
    end
end
