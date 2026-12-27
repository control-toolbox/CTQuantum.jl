# T7: the hand-written seeds of the built-in functionals
# against AutoForwardDiff() and AutoMooncake() (≤ 1e-12) and central
# differences (≤ 1e-6), for the gate infidelity (both phases), the state transfer
# and a population; the DI fallback on user functions (a cost and a point
# constraint with an explicit dependence on v), Mooncake against ForwardDiff and
# central differences; the B0-paper cost as a state transfer on the basis columns.

using Test, LinearAlgebra, Random
using CTQuantum: GateFunctional, StateTransfer, Population, value_and_seed!, seed!, FunctionalDiff, functional_seeds!,
           quProblem, PointCondition
using DifferentiationInterface: AutoForwardDiff, AutoMooncake
import Main.TestModels as B

# The Wirtinger seed and the v-gradient of a functional by central differences on
# w = (v, vec Re Q, vec Im Q); one row per output.
function fd_seeds(f, v, Q)
    q, (n, k) = length(v), size(Q)
    nk = n * k
    fw(w) = (y = f(w[1:q], reshape(complex.(w[q+1:q+nk], w[q+nk+1:end]), n, k)); y isa AbstractVector ? y : [y])
    w = vcat(v, vec(real(Q)), vec(imag(Q)))
    G = reduce(hcat, [central_diff(fw, w, i; h = 1e-6) for i in eachindex(w)])     # nout × len
    Λs = [reshape(complex.(G[ℓ, q+1:q+nk], G[ℓ, q+nk+1:end]) ./ 2, n, k) for ℓ in axes(G, 1)]
    return Λs, G[:, 1:q]
end

relerr_(A, B) = norm(A - B) / max(norm(B), eps())
alloc_seed(Λ, f, v, Q) = @allocated value_and_seed!(Λ, f, v, Q)

rng = Xoshiro(71)
n = 6
Vt = rand_unitary(rng, n)
P = rand_hermitian(rng, n)
d = Diagonal(randn(rng, n))
cases = [("GateInfidelity, free phase", GateFunctional(Vt), n),
         ("GateInfidelity, fixed phase", GateFunctional(Vt; phase = :fixed), n),
         ("GateInfidelity, two columns", GateFunctional(Vt[:, 1:2]), 2),
         ("StateTransfer", StateTransfer(Vt[:, 1:3]), 3),
         ("Population, dense P", Population(P), 3),
         ("Population, diagonal P", Population(d), 2)]

@testset "T7, built-in seeds ($name)" for (name, f, k) in cases
    Q = rand_unitary(rng, n)[:, 1:k]
    v = Float64[]
    Λ = similar(Q)
    val = value_and_seed!(Λ, f, v, Q)
    @test val ≈ f(v, Q) rtol = 1e-14
    @test seed!(similar(Q), f, v, Q) == Λ
    # as a plain function through DI: ForwardDiff and Mooncake
    plain = (v, Q) -> f(v, Q)
    for backend in (AutoForwardDiff(), AutoMooncake(; config = nothing))
        D = FunctionalDiff(plain, 1, 0, n, k; backend)
        Λs, gv = [similar(Q)], zeros(1, 0)
        functional_seeds!(Λs, gv, D, v, Q)
        @test relerr_(Λ, Λs[1]) <= 1e-12
    end
    Λfd, _ = fd_seeds(f, v, Q)
    @test relerr_(Λ, Λfd[1]) <= 1e-6
    # the built-in path of FunctionalDiff, and no allocation
    D = FunctionalDiff(f, 1, 0, n, k)
    Λs, gv = [similar(Q)], zeros(1, 0)
    functional_seeds!(Λs, gv, D, v, Q)
    @test Λs[1] == Λ
    alloc_seed(Λ, f, v, Q)
    @test alloc_seed(Λ, f, v, Q) == 0
end

@testset "T7, DI fallback on user functions" begin
    k = 3
    A = randn(rng, ComplexF64, n, k)
    g = (v, Q) -> v[1]^2 * abs2(dot(A, Q)) + sin(v[2]) * sum(abs2, view(Q, 1, :))
    dfun = (v, Q) -> [real(Q[1, 1]) * v[1], abs2(dot(view(Q, :, 1), view(Q, :, 2))) + v[2]^2, imag(Q[2, 3])]
    v = [0.7, -0.4]
    # a generic Q, not orthonormal: at orthonormal columns ⟨q_1, q_2⟩ = 0 and the seed of the
    # second component of d would be rounding noise
    Q = randn(rng, ComplexF64, n, k)
    for (name, f, nout) in (("cost g", g, 1), ("point constraint d", dfun, 3))
        res = Dict{String,Any}()
        for (bname, backend) in (("ForwardDiff", AutoForwardDiff()), ("Mooncake", AutoMooncake(; config = nothing)))
            D = FunctionalDiff(f, nout, 2, n, k; backend)
            Λs, gv = [similar(Q) for _ in 1:nout], zeros(nout, 2)
            functional_seeds!(Λs, gv, D, v, Q)
            res[bname] = (Λs, gv)
        end
        Λfd, gvfd = fd_seeds(f, v, Q)
        Λm, gvm = res["Mooncake"]
        Λf, gvf = res["ForwardDiff"]
        for ℓ in 1:nout
            @test relerr_(Λm[ℓ], Λf[ℓ]) <= 1e-12
            @test relerr_(Λm[ℓ], Λfd[ℓ]) <= 1e-6
        end
        @test relerr_(gvm, gvf) <= 1e-12
        @test relerr_(gvm, gvfd) <= 1e-6
        @info "T7 DI fallback, $name" mooncake_vs_forwarddiff = maximum(relerr_(Λm[ℓ], Λf[ℓ]) for ℓ in 1:nout) mooncake_vs_fd = maximum(relerr_(Λm[ℓ], Λfd[ℓ]) for ℓ in 1:nout)
    end
end

@testset "T7, B0-paper cost as a state transfer on the basis columns" begin
    # C(Q) = 1 - (1/4) Σ_{ij} |<ij| V' Q |ij>|^2, V = CNOT
    V = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
    C(Q) = 1 - sum(abs2((V' * Q)[i, i]) for i in 1:4) / 4
    for _ in 1:5
        Q = rand_unitary(rng, 4)
        @test abs(StateTransfer(V)(Float64[], Q) - C(Q)) <= 1e-14
    end
    @test abs(StateTransfer(V)(Float64[], V)) <= 1e-14
end

@testset "built-in functionals as g and as the d of a point constraint" begin
    model = B.b0()
    V = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
    prob = @test_logs (:warn, r"constant") quProblem(model; N = 4, tf = 2.0, g = GateFunctional(V), points = [PointCondition(1.0, Population(Diagonal([1.0, 0, 0, 0])), [0.0], [1.0])])
    @test prob.g isa GateFunctional
    @test_throws DimensionMismatch quProblem(model; N = 4, tf = 2.0, g = (v, Q) -> 0.0,
        points = [PointCondition(1.0, StateTransfer(V), [0.0, 0.0], [1.0, 1.0])])
    @test_throws ArgumentError GateFunctional(V; phase = :global)
    # a Population over all columns is constant (Tr P / n): a warning, as cost and as a constraint
    Pd = Population(Diagonal([1.0, 0, 0, 0]))
    @test_logs (:warn, r"constant") quProblem(model; N = 4, tf = 2.0, g = Pd)
    @test_logs (:warn, r"constant") quProblem(model; N = 4, tf = 2.0, g = (v, Q) -> 0.0,
                                             points = [PointCondition(1.0, Pd, [0.0], [1.0])])
    @test_logs quProblem(model; N = 4, tf = 2.0, g = Pd, columns = [1, 2])          # no warning
end

# the seed P Q / n_col is right only for a Hermitian P
@testset "Population refuses a non-Hermitian P" begin
    A = ComplexF64[1 2; 0 1]
    @test_throws ArgumentError Population(A)
    @test Population((A + A') / 2) isa Population
    @test Population(Diagonal([1.0, 0.0])) isa Population
end
