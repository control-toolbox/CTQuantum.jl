# CNOT on two coupled qubits: bounded controls, one bounded variable (a detuning) and a limit
# on the amplitude of each drive. Run from the repository root, once the environment is installed
# (julia --project=examples -e 'using Pkg; Pkg.instantiate()'):
#
#     julia --startup-file=no --project=examples examples/cnot.jl

using CTQuantum, MadNLP

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
J, Ω = 1.0, 1.0                                      # coupling, bound on the drives

qu = @def begin
    δ ∈ R, variable                                  # the detuning of the second qubit
    t ∈ [0, 10], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators             # Pauli matrices / 2
    q̇(t) == -im * (J*Z₁*Z₂ + δ*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -Ω*ones(4) ≤ u(t) ≤ Ω*ones(4)
    -0.5 ≤ δ ≤ 0.5
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ Ω^2*ones(2), amplitudes
    gate_infidelity(q(10), CNOT) → min               # up to a global phase
end

sol = solve(qu; N = 50, display = false)
println((status(sol), objective(sol), variable(sol)))  # values(control(sol)) is the 4 × 50 matrix of controls
println(maximum(infos(sol)[:constraints][:amplitudes]))
