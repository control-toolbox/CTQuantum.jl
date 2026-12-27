# # An entangled state of two transmons
#
# Each transmon is kept to three levels: the third one is not used by the target, but the drives can populate it. The
# state is a vector, from the ground state to $(|00\rangle + |11\rangle)/\sqrt 2$, and only this vector is propagated. The
# population of the third levels is limited at half time, which is a constraint on the state inside the interval.

using CTQuantum, MadNLP, LinearAlgebra

Δ, η, J = 0.1, -3.0, 0.2                    # detuning, anharmonicity, exchange

level(i, j) = basis_state([3, 3], [i, j])
bell = (level(0, 0) + level(1, 1)) / √2
P = Diagonal([max(i, j) == 2 ? 1.0 : 0.0 for i in 0:2 for j in 0:2])      # on the third levels

qu = @def begin
    t ∈ [0, 20], time
    ψ ∈ C³ ⊗ C³, state
    u ∈ R⁴, control
    a = ladder_matrix, operator
    ψ(0) == level(0, 0)
    H₀ = ∑(Δ*a[k]'*a[k] + η*a[k]'^2*a[k]^2 for k in 1:2) + J*(a₁'*a₂ + a₁*a₂')
    drive = ∑(u[2k-1](t)*(a[k] + a[k]')/2 + u[2k](t)*im*(a[k]' - a[k])/2 for k in 1:2)
    ψ̇(t) == -im * (H₀ + drive) * ψ(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    expectation(ψ(10), P) ≤ 1e-3, leakage
    transfer_infidelity(ψ(20), bell) → min
end

options = (; N = 200)
sol = solve(qu; options...)

# The population of the third levels at half time is `infos(sol)[:constraints][:leakage]`.
