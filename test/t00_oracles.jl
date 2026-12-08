# Self-checks of the test oracles (oracles.jl) against hand-written kron products.

using Test, LinearAlgebra, Random

# Hand-written embedding by decomposition: P on (s1, s2) is the sum over (i, j) of
# E_ij (on s1) ⊗ P_ij (on s2), with P_ij the (i, j) block of P; each product is
# placed with kron over all sites, site 1 first.
function kron_embed_reference(dims, sites, P)
    p = length(dims)
    idm(a) = Matrix{ComplexF64}(I, dims[a], dims[a])
    if length(sites) == 1
        return reduce(kron, [a == sites[1] ? Matrix{ComplexF64}(P) : idm(a) for a in 1:p])
    end
    s1, s2 = sites
    d1, d2 = dims[s1], dims[s2]
    n = prod(dims)
    M = zeros(ComplexF64, n, n)
    for i in 1:d1, j in 1:d1
        E = zeros(ComplexF64, d1, d1); E[i, j] = 1
        B = P[(i-1)*d2+1:i*d2, (j-1)*d2+1:j*d2]
        M .+= reduce(kron, [a == s1 ? E : a == s2 ? Matrix{ComplexF64}(B) : idm(a) for a in 1:p])
    end
    return M
end

@testset "oracles" begin
    rng = Xoshiro(20261112)

    @testset "dense_embed, product operators in kron order" begin
        A = randn(rng, ComplexF64, 2, 2); B = randn(rng, ComplexF64, 3, 3); C = randn(rng, ComplexF64, 2, 2)
        I2 = Matrix{ComplexF64}(I, 2, 2); I3 = Matrix{ComplexF64}(I, 3, 3)
        dims = [2, 3, 2]
        @test dense_embed(dims, (1,), A) ≈ kron(A, I3, I2) rtol = 1e-14
        @test dense_embed(dims, (2,), B) ≈ kron(I2, B, I2) rtol = 1e-14
        @test dense_embed(dims, (3,), C) ≈ kron(I2, I3, C) rtol = 1e-14
        @test dense_embed(dims, (1, 2), kron(A, B)) ≈ kron(A, B, I2) rtol = 1e-14
        @test dense_embed(dims, (2, 3), kron(B, C)) ≈ kron(I2, B, C) rtol = 1e-14
        @test dense_embed(dims, (1, 3), kron(A, C)) ≈ kron(A, I3, C) rtol = 1e-14   # non-adjacent
        @test dense_embed(dims, (3, 1), kron(C, A)) ≈ kron(A, I3, C) rtol = 1e-14   # sites given in reverse order
        @test dense_embed(dims, (3, 2), kron(C, B)) ≈ kron(I2, B, C) rtol = 1e-14
    end

    @testset "dense_embed, generic operators, mixed dimensions (3, 2, 2, 3, 2)" begin
        dims = [3, 2, 2, 3, 2]
        for sites in ((1,), (4,), (1, 2), (2, 3), (1, 4), (2, 5), (4, 1), (5, 3))
            D = prod(dims[collect(sites)])
            P = randn(rng, ComplexF64, D, D)
            @test dense_embed(dims, sites, P) ≈ kron_embed_reference(dims, sites, P) rtol = 1e-14
        end
    end

    @testset "dense_embed, input checks" begin
        @test_throws ArgumentError dense_embed([2, 2], (1, 1), zeros(4, 4))
        @test_throws ArgumentError dense_embed([2, 2], (3,), zeros(2, 2))
        @test_throws ArgumentError dense_embed([2, 2, 2], (1, 2, 3), zeros(8, 8))
        @test_throws DimensionMismatch dense_embed([2, 3], (1, 2), zeros(4, 4))
    end

    @testset "dense_hamiltonian, dense_step, dense_flow" begin
        dims = [2, 3]
        X = ComplexF64[0 1; 1 0]
        P2 = rand_hermitian(rng, 6)
        terms = [((1,), 0.7, X), ((1, 2), -0.3, P2)]
        H = dense_hamiltonian(dims, terms)
        @test H ≈ 0.7 * kron(X, Matrix{ComplexF64}(I, 3, 3)) - 0.3 * P2 rtol = 1e-14
        @test ishermitian(round.(H; digits = 14))
        h = 0.37
        U = dense_step(H, h)
        @test U ≈ exp(-im * h * H) rtol = 1e-12
        @test norm(U' * U - I) <= 1e-12
        Hs = [rand_hermitian(rng, 6) for _ in 1:4]
        Q0 = rand_columns(rng, 6, 2)
        Q = dense_flow(Hs, h, Q0)
        @test Q ≈ exp(-im * h * Hs[4]) * exp(-im * h * Hs[3]) * exp(-im * h * Hs[2]) * exp(-im * h * Hs[1]) * Q0 rtol = 1e-12
        @test norm(Q' * Q - I) <= 1e-12
    end

    @testset "central_diff" begin
        f(x) = sin(x[1]) * x[2]^3
        x = [0.3, 1.7]
        @test abs(central_diff(f, x, 1) - cos(0.3) * 1.7^3) <= 1e-8
        @test abs(central_diff(f, x, 2) - 3 * sin(0.3) * 1.7^2) <= 1e-8
        g(x) = [x[1]^2, x[1] * x[2]]
        @test norm(central_diff(g, x, 1) - [0.6, 1.7]) <= 1e-8
    end

    @testset "random unitaries and columns" begin
        U = rand_unitary(rng, 7)
        @test norm(U' * U - I) <= 1e-12
        E = rand_columns(rng, 7, 3)
        @test size(E) == (7, 3)
        @test norm(E' * E - I) <= 1e-12
        @test ishermitian(rand_hermitian(rng, 5))
    end
end
