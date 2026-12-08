# # A gate with two parameters to optimise
#
# The NV centre again, with two unknowns that do not depend on the time: a detuning $\delta$ of the electron, in the
# Hamiltonian, and a phase $\varphi$, in the target only. They are declared as a variable. The cost is written with
# functions of the model and of Julia, and its derivatives are computed automatically.

using quOC, LinearAlgebra

γ, ω, α, β = 1.0, 0.1, [0.4, 0.3], [0.2, 0.15]
m = repeat([1, 0, -1]; inner = 4)           # the electron's quantum number in each basis state

nv(V) = @def begin
    v = (δ, φ) ∈ R², variable
    t ∈ [0, 50], time
    U ∈ L(C³ ⊗ C² ⊗ C²), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (γ*Z₁^2 + ∑(ω*Z[k] + α[k-1]*Z[1]*Z[k] + β[k-1]*Z[1]*X[k] for k in 2:3) +
                   u₁(t)*X₁ + u₂(t)*Y₁ + δ*Z₁) * U(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    -0.5 ≤ δ ≤ 0.5
    -π ≤ φ ≤ π
    gate_infidelity(U(50), cis.(-φ*m) .* V) → min
end

s = range(0, 1; length = 250)
known = [sinpi.(2s)'; cospi.(4s)'] ./ 3
V = only(propagate(nv(Matrix(I, 12, 12)), known, [0.2, 0.0]; trajectory = false).q)
V = V ./ norm.(eachcol(V))'                  # the columns of a target have norm 1, up to rounding
qu = nv(V)

options = (; N = 250)
r = solve(qu; options...)

# The detuning and the phase found are `r.v`.
