# CNOT on two coupled qubits: bounded controls, one bounded variable (a detuning) and a limit
# on the amplitude of each drive. Run from the repository root:
#
#     julia --startup-file=no --project examples/cnot.jl

using quOC, LinearAlgebra

X, Y, Z = spin_ops(2)                       # spin operators, i.e. Pauli matrices / 2

# Hamiltonian: H(u, v) = J Z₁Z₂ + v₁ Z₂ + u₁ X₁ + u₂ Y₁ + u₃ X₂ + u₄ Y₂
J = 1.0
terms = [Term([1, 2], kron(Z, Z), true),    # drift: coefficient independent of u
         Term([2], Z, true),                # drift too: depends on v only
         Term([1], X, false), Term([1], Y, false),
         Term([2], X, false), Term([2], Y, false)]
coef(u, v) = [J, v[1], u[1], u[2], u[3], u[4]]
model = quHamiltonian([2, 2], terms, coef; m = 4, q = 1)

# Cost: CNOT up to a global phase
CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]

Ω = 1.0
prob = quProblem(model; N = 50, tf = 10.0,
    g = GateInfidelity(CNOT),
    ulo = fill(-Ω, 4), uup = fill(Ω, 4),    # box on the controls
    vlo = [-0.5], vup = [0.5],              # box on the variable
    c = (u, v) -> [u[1]^2 + u[2]^2, u[3]^2 + u[4]^2],    # drive amplitudes, on every interval
    clo = [-Inf, -Inf], cup = [Ω^2, Ω^2])

r = solve(prob)
println((r.status, r.g, r.v))               # r.u is the 4 × 50 matrix of controls
