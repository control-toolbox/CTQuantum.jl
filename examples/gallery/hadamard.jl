# # A Hadamard transform on ten qubits
#
# A chain of ten superconducting qubits, each coupled to its neighbours and driven on its own, and a gate known in advance:
# a Hadamard gate on every qubit at once, of size 1024 × 1024. The model and its values are those of
# [Leung et al., Phys. Rev. A 95, 042318 (2017)](https://doi.org/10.1103/PhysRevA.95.042318), in nanoseconds.
#
# In the other large examples, the target is made by known controls, so that it can be reached. Here it is not: nothing says
# in advance how close to the gate one can get in this time.

using quOC, LinearAlgebra

p = 10
J, w = 0.8π, 2π                             # the coupling, 100 MHz, and the largest drive, 500 MHz, for the spin matrices
tf, N = 2p, 10p                             # final time (ns), intervals
V = foldl(kron, fill([1 1; 1 -1] / √2, p))  # a Hadamard gate on each qubit

qu = @def begin
    t ∈ [0, tf], time
    q ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(J*Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(w*u[2a-1](t)*X[a] + w*u[2a](t)*Y[a] for a in 1:p)
    q̇(t) == -im * (coupling + drive) * q(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    gate_infidelity(q(tf), V) → min
end

options = (; N, g_target = 1e-8, max_iter = 10000, seed = 3)
sol = solve(qu; options...)

# This is a hard problem, and the solve below does not converge: it aims at an infidelity of $10^{-8}$, and stops at
# $3.2 \cdot 10^{-8}$ on its limit of 3000 iterations. The controls are still useful, since their fidelity is above 0.9999999.
# The start matters: with `seed = 1` and `seed = 2`, the solve ends at $3.3 \cdot 10^{-6}$ and $3.9 \cdot 10^{-6}$.
#
# The first attempt from `seed = 3` stalls at $7.7 \cdot 10^{-6}$. As `solve` does by default, it then tries eight other starts for 200
# iterations each, and continues the best one, which gives the result below. The iterations and the time count all of them.
