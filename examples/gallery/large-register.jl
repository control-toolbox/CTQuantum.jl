# # A large register: dimension 768
#
# The electron of an NV centre and eight nuclear spins, with two controls on the electron: the gate is a matrix of size
# 768 × 768, propagated over 1000 intervals. The trajectory is not stored, and the matrix of the Hamiltonian is never
# formed. This is where a GPU is worth it: the same solve takes minutes instead of hours.
#
# The controls that define the target are those of the benchmarks of the repository, sums of a few sines.

using quOC, LinearAlgebra
include(joinpath(pkgdir(quOC), "bench", "target_controls.jl"))

p = 9                                       # sites: the electron and eight nuclei
d = [3; fill(2, p - 1)]
γ, ω = 1.0, 0.1
α, β = 0.4 .+ 0.05 .* (0:p-2), 0.2 .+ 0.03 .* (0:p-2)

register(V) = @def begin
    t ∈ [0, 50], time
    q ∈ L(C^d), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    H₀ = γ*Z₁^2 + ∑(ω*Z[k] + α[k-1]*Z[1]*Z[k] + β[k-1]*Z[1]*X[k] for k in 2:p)
    q̇(t) == -im * (H₀ + u₁(t)*X₁ + u₂(t)*Y₁) * q(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    gate_infidelity(q(50), V) → min
end

n = prod(d)
V = only(propagate(register(Matrix(I, n, n)), target_controls(2, 1000); trajectory = false).q)
V ./= norm.(eachcol(V))'                    # norm 1 up to rounding
qu = register(V)

options = (; N = 1000)
sol = solve(qu; options...)
