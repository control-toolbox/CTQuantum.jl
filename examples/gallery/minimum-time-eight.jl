using CTQuantum, MadNLP, Mooncake

p = 8
d = fill(2, p)
first_up, last_up = basis_state(d, [1; zeros(Int, p - 1)]), basis_state(d, [zeros(Int, p - 1); 1])

slow = @def begin
    t ∈ [0, 32], time
    ψ ∈ C^d, state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    ψ(0) == first_up
    ψ̇(t) == -im * (coupling + drive) * ψ(t)
    [u[2a-1](t)^2 + u[2a](t)^2 for a in 1:p] ≤ ones(p), disks
    transfer_infidelity(ψ(32), last_up) → min
end
start = solve(slow; N = 200, g_target = 1e-8, seed = 2)

qu = @def begin
    tf ∈ R, variable
    t ∈ [0, tf], time
    ψ ∈ C^d, state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    ψ(0) == first_up
    ψ̇(t) == -im * (coupling + drive) * ψ(t)
    [u[2a-1](t)^2 + u[2a](t)^2 for a in 1:p] ≤ ones(p), disks
    transfer_infidelity(ψ(tf), last_up) ≤ 1e-3, target
    1 ≤ tf ≤ 50
    tf → min
end

options = (; N = 200, u0 = values(control(start)), v0 = 32.0, tol = 1e-6, max_iter = 40_000)
sol = solve(qu; options...)
