using CTQuantum, MadNLP, Mooncake, LinearAlgebra
include(joinpath(pkgdir(CTQuantum), "examples", "target_controls.jl"))

p = 8
chain(V) = @def begin
    t ∈ [0, 20], time
    q ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    q̇(t) == -im * (coupling + drive) * q(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    gate_infidelity(q(20), V) → min
end

V = only(propagate(chain(Matrix(I, 2^p, 2^p)), target_controls(2p, 200); trajectory = false).q)
V = V ./ norm.(eachcol(V))'
start = solve(chain(V); N = 200, g_target = 1e-8, seed = 3)

qu = @def begin
    tf ∈ R, variable
    t ∈ [0, tf], time
    q ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    q̇(t) == -im * (coupling + drive) * q(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    gate_infidelity(q(tf), V) ≤ 1e-3, target
    1 ≤ tf ≤ 25
    tf → min
end

options = (; N = 200, u0 = values(control(start)), v0 = 20.0, tol = 1e-6, max_iter = 100_000)
sol = solve(qu; options...)
