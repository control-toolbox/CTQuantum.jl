# Model input: helpers, storage of the terms, checks at construction,
# generic coefficients.

using Test, LinearAlgebra, Random
import ForwardDiff
import DifferentiationInterface as DI
using CTQuantum: Term, quHamiltonian, spin_ops, ladder
import Main.TestModels as B

@testset "model" begin
    @testset "spin_ops" begin
        X, Y, Z = spin_ops(2)
        @test X ≈ [0 1; 1 0] / 2 && Y ≈ [0 -im; im 0] / 2 && Z ≈ [1 0; 0 -1] / 2
        X, Y, Z = spin_ops(3)
        @test X ≈ [0 1 0; 1 0 1; 0 1 0] / sqrt(2) && Y ≈ [0 -im 0; im 0 -im; 0 im 0] / sqrt(2) && Z ≈ Diagonal([1, 0, -1])
        for d in 2:5
            X, Y, Z = spin_ops(d)
            S = (d - 1) / 2
            @test X * Y - Y * X ≈ im * Z
            @test X^2 + Y^2 + Z^2 ≈ S * (S + 1) * I
            @test ishermitian(X) && ishermitian(Y) && ishermitian(Z)
        end
    end

    @testset "ladder" begin
        a = ladder(3)
        @test a ≈ [0 1 0; 0 0 sqrt(2); 0 0 0]
        @test a' * a ≈ Diagonal([0, 1, 2])
        @test ladder(4)' * ladder(4) ≈ Diagonal([0, 1, 2, 3])
    end

    @testset "terms stored with sorted sites" begin
        rng = Xoshiro(3)
        dims = [3, 2, 2]
        A = rand_hermitian(rng, 3); Bm = rand_hermitian(rng, 2); P = rand_hermitian(rng, 6)
        m = quHamiltonian(dims, [Term([2, 1], kron(Bm, A), true), Term([3, 1], P, true)], (u, v) -> [1.0, 2.0], 0, 0)
        @test m.terms[1].sites == [1, 2] && m.terms[2].sites == [1, 3]
        @test dense_embed(dims, (1, 2), m.terms[1].mat) ≈ dense_embed(dims, (2, 1), kron(Bm, A)) rtol = 1e-14
        @test dense_embed(dims, (1, 3), m.terms[2].mat) ≈ dense_embed(dims, (3, 1), P) rtol = 1e-14
        @test m.terms[1].mat ≈ kron(A, Bm) rtol = 1e-14
    end

    @testset "checks at construction" begin
        X, _, Z = spin_ops(2)
        ok = (u, v) -> [1.0]
        @test_throws ArgumentError quHamiltonian([2, 2], [Term([0], X, true)], ok, 0, 0)          # site out of range
        @test_throws ArgumentError quHamiltonian([2, 2], [Term([3], X, true)], ok, 0, 0)
        @test_throws ArgumentError quHamiltonian([2, 2], [Term([1, 1], kron(X, X), true)], ok, 0, 0)   # repeated site
        @test_throws ArgumentError quHamiltonian([2, 2, 2], [Term([1, 2, 3], kron(X, X, X), true)], ok, 0, 0)  # three sites
        @test_throws ArgumentError quHamiltonian([2, 2], [Term(Int[], zeros(1, 1), true)], ok, 0, 0)
        @test_throws DimensionMismatch quHamiltonian([2, 3], [Term([1, 2], kron(X, X), true)], ok, 0, 0)  # wrong size
        @test_throws ArgumentError quHamiltonian([2], [Term([1], [0 1; 0 0], true)], ok, 0, 0)          # not Hermitian
        @test_throws ArgumentError quHamiltonian([2], [Term([1], X, true)], (u, v) -> [NaN], 0, 0)       # non-finite
        @test_throws ArgumentError quHamiltonian([2], [Term([1], X, true)], (u, v) -> [1.0, 2.0], 0, 0)  # wrong length
        @test_throws ArgumentError quHamiltonian([2], [Term([1], X, true)], (u, v) -> [1.0 + 0im], 0, 0) # not real
        @test_throws ArgumentError quHamiltonian([2], [Term([1], X, true)], (u, v) -> [u[1]], 1, 0)      # drift flag violated
        @test quHamiltonian([2], [Term([1], X, false)], (u, v) -> [u[1]], 1, 0) isa quHamiltonian
        # drift coefficients may depend on v, not on u; the check draws three v
        @test quHamiltonian([2], [Term([1], X, true)], (u, v) -> [v[1]^2], 1, 1) isa quHamiltonian
        @test_throws ArgumentError quHamiltonian([2], [Term([1], X, true)], (u, v) -> [u[1] * v[1]], 1, 1)
        @test_throws ArgumentError quHamiltonian([2], [Term([1], X, true)], (u, v) -> [v[1] > 0 ? 1.0 : u[1]], 1, 1)
        @test_throws ArgumentError quHamiltonian([2], [Term([1], X, true)], (u, v) -> [v[1] < 0 ? 1.0 : u[1]], 1, 1)
        @test quHamiltonian([2], [Term([1], X, true)], (u, v) -> [NaN], 0, 0; check = false) isa quHamiltonian
    end

    @testset "benchmark models" begin
        for (m, dims, K, mm) in ((B.b0(), [2, 2], 5, 2), (B.b0(; nuclear_drive = true), [2, 2], 6, 3), (B.b0_paper(), [2, 2], 3, 1),
                                 (B.b1(), [3, 2, 2], 9, 2), (B.b4(6), [3; fill(2, 5)], 18, 2),
                                 (B.b4(6; nitrogen = true), [3; fill(2, 5); 3], 21, 2), (B.b5a(8), fill(2, 8), 37, 16))
            @test m.dims == dims && length(m.terms) == K && m.m == mm && m.q == 0
        end
    end

    @testset "coefficients are generic (dual numbers pass through)" begin
        m = B.b0_paper()
        u = [0.7]
        J = DI.jacobian(u -> m.coef(u, Float64[]), DI.AutoForwardDiff(), u)
        @test J ≈ reshape([0.0, -sin(0.7), -cos(0.7)], 3, 1) rtol = 1e-14
        m = B.b5a(4)
        @test eltype(m.coef(ForwardDiff.Dual.(randn(8), 1.0), Float64[])) <: ForwardDiff.Dual
    end
end

# a coefficient defined only inside the bounds of v (sqrt, log, 1/v) must not fail
# at construction; the problem checks at its v_0, inside the bounds
@testset "model checks inside the domain of coef" begin
    Zs = ComplexF64[1 0; 0 -1]; Xs = ComplexF64[0 1; 1 0]
    terms = [Term([1], Zs, true), Term([1], Xs, false)]
    model = quHamiltonian([2], terms, (u, v) -> [sqrt(v[1]), log(v[1]) * u[1]], 1, 1)
    @test model isa quHamiltonian
    prob = CTQuantum.quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0, vlo = [0.5], vup = [2.0])
    @test prob isa CTQuantum.quProblem
    # a drift term that depends on the controls is still refused
    @test_throws ArgumentError quHamiltonian([2], terms, (u, v) -> [sqrt(v[1]) + u[1], u[1]], 1, 1)
end

# the B2 models and their sizes
@testset "B2 models (transmons, cavity)" begin
    for (m, n, mm, K) in ((B.b2a(), 3, 2, 4), (B.b2b(2), 9, 4, 9), (B.b2b(3), 27, 6, 14), (B.b2c(), 48, 2, 6))
        @test prod(m.dims) == n && m.m == mm && length(m.terms) == K
        @test all(t -> norm(t.mat - t.mat') <= 1e-14, m.terms)
        @test count(t -> !t.drift, m.terms) == mm
    end
    @test B.b2c().coef(zeros(2), Float64[])[3] == 0          # the cavity detuning (Δ_c = 0)
end

# B5(b), the four-level chain with the B2-like assumption, and B4 with the
# 14N nucleus as an additional site (n × 3)
@testset "B5(b) and B4 with 14N" begin
    for (p, n, K) in ((2, 16, 9), (4, 256, 19), (5, 1024, 24))
        m = B.b5b(p)
        @test prod(m.dims) == n && m.m == 2p && length(m.terms) == K
        @test all(t -> norm(t.mat - t.mat') <= 1e-14, m.terms)
        @test maximum(t -> length(t.sites), m.terms) == 2
        @test count(t -> length(t.sites) == 2, m.terms) == p - 1
    end
    for p in (6, 9)
        @test prod(B.b4(p; nitrogen = true).dims) == 3 * prod(B.b4(p).dims)
    end
    @test prod(B.b4(9; nitrogen = true).dims) == 2304
end

@testset "reachable_target" begin
    m = B.b1()
    V, Ustar = B.reachable_target(m; N = 8, tf = 4.0, seed = 3)
    @test size(V) == (12, 12) && norm(V' * V - I) <= 1e-12
    @test maximum(abs, Ustar) <= 1 && size(Ustar) == (m.m, 8)
    Vn, Un = B.reachable_target(m; N = 8, tf = 4.0, seed = 3, form = :noise)
    @test maximum(abs, Un) <= 0.5 && norm(Vn' * Vn - I) <= 1e-12
    @test_throws ArgumentError B.reachable_target(m; N = 8, tf = 4.0, form = :other)
    # the target is attained by Ustar: the infidelity at Ustar, at s = 4, is ~ 0
    g = CTQuantum.GateFunctional(V)
    r = CTQuantum.propagate(CTQuantum.quProblem(m; N = 8, tf = 4.0, g), Ustar, Float64[]; substeps = 4)
    @test g(Float64[], r.qN) <= 1e-13   # rounding: 1.4e-14 seen with 16 threads (blocks of columns)
end

# b2b and b5b share _transmon_chain; the terms (order, sites, matrices, drift flags) and the
# coefficients equal those of a chain written term by term
function _plain_chain(p, d)
    P = B.PARAMETERS.b2
    a = B._lower(d); Dx, Dy = B._drives(d)
    terms = CTQuantum.Term[]
    for s in 1:p
        push!(terms, CTQuantum.Term([s], B._number(d), true), CTQuantum.Term([s], B._kerr(d), true))
    end
    for s in 1:p-1
        push!(terms, CTQuantum.Term([s, s + 1], kron(a', a) + kron(a, a'), true))
    end
    for s in 1:p
        push!(terms, CTQuantum.Term([s], Dx, false), CTQuantum.Term([s], Dy, false))
    end
    drift = vcat(repeat([P.Delta, P.eta], p), fill(P.J, p - 1))
    return (; dims = fill(d, p), terms, coef = (u, v) -> vcat(drift .+ zero(eltype(u)), u[1:2p]), m = 2p)
end
@testset "b2b and b5b: the terms of the shared builder" begin
    for (build, d) in ((B.b2b, 3), (B.b5b, 4)), p in 2:4
        new, ref = build(p), _plain_chain(p, d)
        @test new.dims == ref.dims && new.m == ref.m && length(new.terms) == length(ref.terms)
        @test all(t.sites == o.sites && t.mat == o.mat && t.drift == o.drift for (t, o) in zip(new.terms, ref.terms))
        u = randn(new.m)
        @test new.coef(u, Float64[]) == ref.coef(u, Float64[])
    end
end
