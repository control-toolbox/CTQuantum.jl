# # A CNOT on two spins
#
# An electron spin and a nuclear spin, both of dimension 2. Only the electron is driven: the nucleus is reached through
# the coupling. The amplitude of the drive is limited, which is a constraint on the two controls together, not a bound on
# each.

using CTQuantum, MadNLP

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
ω, A, B = 0.2, 1.0, 0.5                     # frequency of the nucleus, parallel and transverse couplings

qu = @def begin
    t ∈ [0, 60], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators    # Pauli matrices / 2
    H = ω*Z₂ + A*Z₁*Z₂ + B*Z₁*X₂ + u₁(t)*X₁ + u₂(t)*Y₁
    q̇(t) == -im * H * q(t)
    u₁(t)^2 + u₂(t)^2 ≤ 1, amplitude
    gate_infidelity(q(60), CNOT) → min
end

options = (; N = 300, g_target = 1e-8, seed = 2)
sol = solve(qu; options...)

# The start matters, even on this small problem. Of the twelve starts tried on a CPU (`seed` from 1 to 10, 12 and 22), nine reach the target in
# 50 to 90 iterations, and three, among them the default `seed = 1`, are still above it after 3000. From `seed = 1`,
# `barrier = :monotone` or `solver = :ipopt` reaches it too.
#
# The values of the constraint on the 300 intervals are in `infos(sol)[:constraints][:amplitude]`.
