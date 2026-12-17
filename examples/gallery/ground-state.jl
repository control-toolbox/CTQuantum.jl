# # The lowest energy of a spin chain
#
# Here the cost is an energy, not an infidelity: no target is given. Six coupled spins start from the state
# $|010101\rangle$, and the controls bring them to the lowest energy of the coupling that can be reached in a short time.
#
# The energy is written with the operators of the model, inside `expectation`, as the Hamiltonian is. On each spin, the
# two controls are limited together by a disk: one line gives the six constraints, and they are
# what limits the energy here.

using quOC

p = 6
qu = @def begin
    t ∈ [0, 4], time
    ψ ∈ C^fill(2, p), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    ψ(0) == basis_state(fill(2, p), [0, 1, 0, 1, 0, 1])
    ψ̇(t) == -im * (coupling + drive) * ψ(t)
    [u[2a-1](t)^2 + u[2a](t)^2 for a in 1:p] ≤ ones(p), disks
    expectation(ψ(4), ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)) → min
end

options = (; N = 100)
sol = solve(qu; options...)

# The initial energy is $-1.25$, and the ground state has $-2.4936$: the lowest eigenvalue of
# `hamiltonian_matrix(qu, 0.0, zeros(2p), nothing)`, since without control the Hamiltonian is the coupling itself. In a time
# 4 the drives are too weak to reach it. With a time 20, the same model reaches it to ten digits.
