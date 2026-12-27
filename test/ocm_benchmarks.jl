# The benchmark problems written twice: with `@def` of OptimalControlModels, and as a quProblem on the models of
# TestModels. `benchmark_pairs()` lists them as (name, model of OCM, quProblem).
# To be included in a module: both packages export `GateInfidelity`.

import CTQuantum
import Main.TestModels as B
using OptimalControlModels, OptimalControlModels.Quantum, LinearAlgebra, Random

const PAR = B.PARAMETERS
const N, T, Ω, ε = 4, 4.0, 1.0, 1e-3
const CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]

"""A matrix of size n × k with orthonormal columns, pseudo-random."""
orthonormal(rng, n, k) = Matrix(qr(randn(rng, ComplexF64, n, k)).Q)[:, 1:k]

# B0: the gate, with a third control, in minimum time, and with the phase as the control
b0(V) = (P = PAR.b0; @def begin
    t ∈ [0, T], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * ($(P.omega_I)*Z₂ + $(P.A_par)*Z₁*Z₂ + $(P.A_perp)*Z₁*X₂ + u₁(t)*X₁ + u₂(t)*Y₁) * U(t)
    u₁(t)^2 + u₂(t)^2 ≤ Ω^2, disk
    gate_infidelity(U(T), V) → min
end)
b0_nuclear() = (P = PAR.b0; @def begin
    t ∈ [0, T], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R³, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * ($(P.omega_I)*Z₂ + $(P.A_par)*Z₁*Z₂ + $(P.A_perp)*Z₁*X₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂) * U(t)
    -ones(3) ≤ u(t) ≤ ones(3)
    gate_infidelity(U(T), CNOT; phase=:fixed) → min
end)
b0_time() = (P = PAR.b0; @def begin
    tf ∈ R, variable
    t ∈ [0, tf], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * ($(P.omega_I)*Z₂ + $(P.A_par)*Z₁*Z₂ + $(P.A_perp)*Z₁*X₂ + u₁(t)*X₁ + u₂(t)*Y₁) * U(t)
    gate_infidelity(U(tf), CNOT) ≤ ε, target
    u₁(t)^2 + u₂(t)^2 ≤ Ω^2, disk
    0.1 ≤ tf ≤ 20
    tf → min
end)
b0_paper() = (A = PAR.b0_paper.A_par; R = PAR.b0_paper.Omega_R; @def begin
    t ∈ [0, T], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (A*Z₁*Z₂ + R*cos(u(t))*X₁ - R*sin(u(t))*Y₁) * U(t)
    gate_infidelity(U(T), CNOT) → min
end)

# B1 and B4, with or without the nitrogen
function nv(P, p, α, β, V; nitrogen = false)
    S = p + 1
    d = [3; fill(2, p - 1); nitrogen ? [3] : Int[]]
    γ, ω = P.gamma, P.omega_I
    δN, ωN, αN = nitrogen ? (P.delta_N, P.omega_N, P.alpha_N) : (0.0, 0.0, 0.0)
    sites = nitrogen ? [S] : Int[]
    @def begin
        t ∈ [0, T], time
        U ∈ (C^d)^size(V, 2), state
        u ∈ R², control
        (X, Y, Z) = spin_matrices, operators
        nuclei = ∑(ω*Z[k] for k in 2:p) + ∑(α[k-1]*Z[1]*Z[k] for k in 2:p) + ∑(β[k-1]*Z[1]*X[k] for k in 2:p)
        other = ∑(δN*Z[k]^2 + ωN*Z[k] + αN*Z[1]*Z[k] for k in sites)
        U(0) == Matrix(I, size(V)...)
        U̇(t) == -im * (γ*Z₁^2 + nuclei + other + u₁(t)*X₁ + u₂(t)*Y₁) * U(t)
        u₁(t)^2 + u₂(t)^2 ≤ Ω^2, disk
        gate_infidelity(U(T), V) → min
    end
end

# B3: in (c) two variables, the second one in the cost only
const SIGNS = repeat([1, 0, -1]; inner = 4)
function b3(V; variant)
    P = PAR.b1
    γ, ω, α, β, κ, Δ = P.gamma, P.omega_I, P.alpha, P.beta, PAR.b3.kappa, PAR.b3.Delta
    qu = @def begin
        v = (δ, φ) ∈ R², variable
        t ∈ [0, T], time
        U ∈ L(C³ ⊗ C² ⊗ C²), state
        u ∈ R², control
        (X, Y, Z) = spin_matrices, operators
        U̇(t) == -im * (γ*Z₁^2 + ∑(ω*Z[k] + α[k-1]*Z[1]*Z[k] + β[k-1]*Z[1]*X[k] for k in 2:3) + u₁(t)*X₁ + u₂(t)*Y₁ + δ*Z₁) * U(t)
        u₁(t)^2 + u₂(t)^2 ≤ Ω^2, disk
        -0.5 ≤ δ ≤ 0.5
        -π ≤ φ ≤ π
        δ^2 + φ^2 ≤ 9, ball
        gate_infidelity(U(T), cis.(-φ*SIGNS) .* V) → min
    end
    variant === :c && return qu
    variant === :a && return @update qu U̇(t) == -im * (γ*Z₁^2 + ∑(ω*Z[k] + α[k-1]*Z[1]*Z[k] + β[k-1]*Z[1]*X[k] for k in 2:3) + u₁(t)*X₁ + u₂(t)*Y₁ + κ*(u₁(t)^2 + u₂(t)^2)*Z₁) * U(t), replace
    return @update qu U̇(t) == -im * (γ*Z₁^2 + ∑(ω*Z[k] + α[k-1]*Z[1]*Z[k] + β[k-1]*Z[1]*X[k] for k in 2:3) + u₁(t)*X₁ + u₂(t)*Y₁ + u₁(t)*u₂(t)/(2Δ)*X₁) * U(t), replace
end

# B2(a), B2(b), B5(b): preparation of a state, with constraints inside and at the end
function transmons(p, d, φ, P)
    D, η, J = PAR.b2.Delta, PAR.b2.eta, PAR.b2.J
    @def begin
        t ∈ [0, T], time
        ψ ∈ C^fill(d, p), state
        u ∈ R^(2p), control
        a = ladder_matrix, operator
        ψ(0) == basis_state(fill(d, p), zeros(Int, p))
        ψ̇(t) == -im * (∑(D*a[k]'*a[k] + η*a[k]'^2*a[k]^2 for k in 1:p) + ∑(J*(a[k]'*a[k+1] + a[k]*a[k+1]') for k in 1:p-1) +
            ∑(u[2k-1](t)*(a[k] + a[k]')/2 + u[2k](t)*im*(a[k]' - a[k])/2 for k in 1:p)) * ψ(t)
        -ones(2p) ≤ u(t) ≤ ones(2p)
        expectation(ψ(1), P) ≤ 0.1, leak
        abs2(ψ₁(T)) ≤ 0.5, ground
        ψ₂(T) == 0.5im, entry
        transfer_infidelity(ψ(T), φ) → min
    end
end

# B2(c)
b2c(V) = (P = PAR.b2; @def begin
    t ∈ [0, T], time
    U ∈ L(C⁴ ⊗ C^12), state
    u ∈ R², control
    a = ladder_matrix, operator
    n = (d -> ladder_matrix(d)'*ladder_matrix(d)), operator
    U̇(t) == -im * ($(P.Delta_t)*n₁ + $(P.eta_t)*a₁'^2*a₁^2 + $(P.Delta_c)*n₂ + $(P.chi)*n₁*n₂ + u₁(t)*(a₁ + a₁')/2 + u₂(t)*im*(a₁' - a₁)/2) * U(t)
    abs2(u₁(t)) + u₂(t)^2 ≤ Ω^2, disk
    gate_infidelity(U(T), V) → min
end)

# B5(a), one term per bond
heisenberg(p, V) = (J = PAR.b5a.J; @def begin
    t ∈ [0, T], time
    U ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (∑(J*(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1]) for a in 1:p-1) + ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * U(t)
    [u[2a-1](t)^2 + u[2a](t)^2 for a in 1:p] ≤ ones(p), disks
    gate_infidelity(U(T), V) → min
end)

function benchmark_pairs(; rng = Xoshiro(1))
    prob(M; kw...) = CTQuantum.quProblem(M; N, tf = T, kw...)
    gate(V; kw...) = CTQuantum.GateFunctional(V; kw...)
    disk = (; c = (u, v) -> [u[1]^2 + u[2]^2], clo = [-Inf], cup = [Ω^2])
    box(m) = (; ulo = fill(-1.0, m), uup = fill(1.0, m))
    out = Tuple{String,Any,Any}[]
    add(name, qu, p) = push!(out, (name, qu, p))

    add("B0", b0(CNOT), prob(B.b0(); g = gate(CNOT), disk...))
    add("B0, nuclear drive, fixed phase", b0_nuclear(), prob(B.b0(; nuclear_drive = true); g = gate(CNOT; phase = :fixed), box(3)...))
    add("B0, minimum time", b0_time(),
        CTQuantum.quProblem(B.time_scaled(B.b0()); N, tf = 1.0, g = (v, Q) -> v[1], vlo = [0.1], vup = [20.0], disk...,
                       points = [CTQuantum.PointCondition(1.0, gate(CNOT), [-Inf], [ε])]))
    add("B0-paper", b0_paper(), prob(B.b0_paper(); g = gate(CNOT)))
    V = orthonormal(rng, 12, 12)
    add("B1", nv(PAR.b1, 3, PAR.b1.alpha, PAR.b1.beta, V), prob(B.b1(); g = gate(V), disk...))
    for (p, nitrogen) in ((6, false), (5, true))
        P, M = PAR.b4, B.b4(p; nitrogen)
        α, β = [P.alpha_0 + P.alpha_step * (ν - 2) for ν in 2:p], [P.beta_0 + P.beta_step * (ν - 2) for ν in 2:p]
        W = orthonormal(rng, prod(M.dims), 4)
        add("B4, p = $p, nitrogen = $nitrogen", nv(P, p, α, β, W; nitrogen), prob(M; g = gate(W), columns = 1:4, disk...))
    end
    for variant in (:a, :b, :c)
        M = B.b3(variant)
        M = CTQuantum.quHamiltonian(M.dims, M.terms, M.coef, 2, 2)
        add("B3($variant)", b3(V; variant),
            prob(M; g = (v, Q) -> 1 - abs2(tr((cis.(-v[2] * SIGNS) .* V)' * Q)) / 144, h = v -> [v[1]^2 + v[2]^2],
                 hlo = [-Inf], hup = [9.0], vlo = [-0.5, -π], vup = [0.5, π], disk...))
    end
    for (name, p, d, M) in (("B2(a)", 1, 3, B.b2a()), ("B2(b), p = 3", 3, 3, B.b2b(3)), ("B5(b), p = 3", 3, 4, B.b5b(3)))
        n = d^p
        φ = normalize(randn(rng, ComplexF64, n))
        A = randn(rng, ComplexF64, n, n)
        P = Matrix(Hermitian(A * A' / norm(A * A')))
        add(name, transmons(p, d, φ, P),
            prob(M; g = CTQuantum.StateTransfer(reshape(φ, n, 1)), columns = [1], box(2p)...,
                 points = [CTQuantum.PointCondition(1.0, CTQuantum.Population(P), [-Inf], [0.1]),
                           CTQuantum.PointCondition(T, (v, Q) -> [abs2(Q[1])], [-Inf], [0.5]),
                           CTQuantum.PointCondition(T, (v, Q) -> [real(Q[2]), imag(Q[2])], [0, 0.5], [0, 0.5])]))
    end
    V48, V16 = orthonormal(rng, 48, 48), orthonormal(rng, 16, 16)
    add("B2(c)", b2c(V48), prob(B.b2c(); g = gate(V48), disk...))
    add("B5(a), p = 4", heisenberg(4, V16),
        prob(B.b5a(4); g = gate(V16), c = (u, v) -> [u[2a-1]^2 + u[2a]^2 for a in 1:4], clo = fill(-Inf, 4), cup = ones(4)))
    return out
end
