# The solutions drawn by the tests of `plot`, for Plots (t21_plotting.jl) and Makie (makie/): a few iterations are enough.
module PlottingModels

using CTQuantum, NLPModelsIpopt

# two sites of different dimensions; constraints on the control with and without a label, one bound of each kind
transfer() = @def begin
    t ∈ [1, 3], time
    ψ ∈ C² ⊗ C³, state
    u ∈ R³, control
    (X, Y, Z) = spin_matrices, operators
    ψ(1) == [1, 0, 0, 0, 0, 0]
    ψ̇(t) == -im * (0.3*Z₁ + 0.5*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₂ + u₃(t)*X₂) * ψ(t)
    -1 ≤ u₁(t) ≤ 1, box
    u₂(t) ≤ 0.7
    u₁(t)^2 + u₂(t)^2 ≤ 1.2, disk
    [u₁(t) + u₂(t), u₁(t)*u₂(t)] ≤ [1.5, 1.5]
    transfer_infidelity(ψ(3), [0, 0, 0, 1, 0, 0]) → min
end
# a gate, one control, a free final time
gate() = @def begin
    tf ∈ R, variable
    t ∈ [0, tf], time
    U ∈ L(C²), state
    w ∈ R, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (0.4*Z₁ + w(t)*X₁) * U(t)
    -2 ≤ w(t) ≤ 2
    2 ≤ tf ≤ 4
    gate_infidelity(U(tf), [0 1; 1 0]) → min
end
# more levels and columns than are drawn by default, the same bounds for all the controls
register() = @def begin
    t ∈ [0, 1], time
    q ∈ L(C^[2, 2, 2, 2]), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    q̇(t) == -im * (Z₁*Z₂ + Z₂*Z₃ + Z₃*Z₄ + u₁(t)*X₁ + u₂(t)*X₂) * q(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    gate_infidelity(q(1), [i == j for i in 1:16, j in 1:16]) → min
end
solution(qu; N = 6) = solve(qu; N, solver = :ipopt, max_iter = 3, display = false)

end
