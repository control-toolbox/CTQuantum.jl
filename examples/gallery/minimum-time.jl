# # A transfer in minimum time
#
# An excitation goes from one end of a chain of three spins to the other: how fast can it be? The final time is declared as
# a variable and is the cost, and the infidelity becomes a constraint at the final time. On each spin, the two controls are
# limited together by a disk. Without this limit, there would be no reason for a minimum time of this size.
#
# In minimum time, start from controls that reach the target. A first model, with a fixed and long time, gives them.

using CTQuantum, MadNLP, Mooncake, NLPModelsIpopt

p = 3
d = fill(2, p)
first_up, last_up = basis_state(d, [1, 0, 0]), basis_state(d, [0, 0, 1])

slow = @def begin
    t ∈ [0, 12], time
    ψ ∈ C^d, state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    ψ(0) == first_up
    ψ̇(t) == -im * (coupling + drive) * ψ(t)
    [u[2a-1](t)^2 + u[2a](t)^2 for a in 1:p] ≤ ones(p), disks
    transfer_infidelity(ψ(12), last_up) → min
end
start = solve(slow; N = 100, g_target = 1e-8)

# The second model differs by its time, its cost and one constraint. The grid follows the final time.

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
    1 ≤ tf ≤ 20
    tf → min
end

options = (; N = 100, u0 = values(control(start)), v0 = 12.0, solver = :ipopt)
sol = solve(qu; options...)

# The time found is `objective(sol)`, which is also `variable(sol)`, and `time_grid(sol)` is the grid in the time of the
# model. It may be a local minimum: try both solvers and several starts. Here, MadNLP and
# Ipopt find the same time.
