# # The lowest energy of a spin chain
#
# Here the cost is an energy, not an infidelity: no target is given. Six coupled spins start from the state
# $|010101\rangle$, and the controls bring them to the lowest energy of the coupling that can be reached in a short time.
#
# The energy is written with the operators of the model, inside `expectation`, as the Hamiltonian is. On each spin, the
# two controls are limited together by a disk: one line gives the six constraints, and they are
# what limits the energy here.

using CTQuantum, MadNLP

p, tf, N = 6, 4, 100                       # spins, final time, intervals
start = [iseven(a) ? 1 : 0 for a in 1:p]   # 0, 1, 0, 1, ...
qu = @def begin
    t ∈ [0, tf], time
    ψ ∈ C^fill(2, p), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    ψ(0) == basis_state(fill(2, p), start)
    ψ̇(t) == -im * (coupling + drive) * ψ(t)
    [u[2a-1](t)^2 + u[2a](t)^2 for a in 1:p] ≤ ones(p), disks
    expectation(ψ(tf), ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)) → min
end

options = (; N, seed = 2)
sol = solve(qu; options...)

# The initial energy is $-1.25$, and the ground state has $-2.4936$: the lowest eigenvalue of
# `hamiltonian_matrix(qu, 0.0, zeros(2p), nothing)`, since without control the Hamiltonian is the coupling itself. In a time
# 4 the drives are too weak to reach it. With a time 20, the same model reaches it to ten digits.
#
# The start matters: the solve always converges, but not to the same energy. Of the twelve starts tried on a CPU (`seed` from 1 to 12), four,
# among them `seed = 2`, reach the lowest energy found, $-2.35489$. The eight others end between $-2.256$ and $-2.306$, the default `seed = 1` at
# $-2.284$.
#
# With `p, tf, N = 10, 4, 100`, the same program controls ten spins, with twenty controls and a thousand disk constraints: the
# results are at the end of the page.
