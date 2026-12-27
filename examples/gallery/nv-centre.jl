# # A gate on an NV centre
#
# The electron spin of a nitrogen-vacancy centre has dimension 3, and it is coupled to two nuclear spins 1/2. The controls
# act on the electron only. The sites have different dimensions: `spin_matrices` gives each one the matrices of its own.
#
# The target gate is the one given by known controls, so that it can be reached exactly. `propagate` computes it.

using CTQuantum, MadNLP, LinearAlgebra
include(joinpath(pkgdir(CTQuantum), "examples", "target_controls.jl"))

γ, ω, α, β = 1.0, 0.1, [0.4, 0.3], [0.2, 0.15]

nv(V) = @def begin
    t ∈ [0, 10], time
    q ∈ L(C³ ⊗ C² ⊗ C²), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    H₀ = γ*Z₁^2 + ∑(ω*Z[k] + α[k-1]*Z[1]*Z[k] + β[k-1]*Z[1]*X[k] for k in 2:3)
    q̇(t) == -im * (H₀ + u₁(t)*X₁ + u₂(t)*Y₁) * q(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    gate_infidelity(q(10), V) → min
end

V = only(propagate(nv(Matrix(I, 12, 12)), target_controls(2, 100); trajectory = false).q)
V = V ./ norm.(eachcol(V))'                  # the columns of a target have norm 1, up to rounding
qu = nv(V)

options = (; N = 100, g_target = 1e-8)
sol = solve(qu; options...)
