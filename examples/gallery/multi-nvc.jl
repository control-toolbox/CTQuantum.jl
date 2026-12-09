# # Two coupled NV centres
#
# Two electron spins of dimension 3 are each coupled to a nuclear spin of dimension 2. Both electrons receive the same
# pair of global controls. The target gate is the one given by a known control of maximal amplitude, `Ω`, whose phase
# is a smooth function of the time, so that it can be reached exactly. `propagate` computes it. The constraint on the
# amplitude is then active at the solution: on this problem Ipopt converges, where MadNLP stalls near an infidelity of 5e-8.

using quOC, LinearAlgebra

D, ωS, Qquad, ωI = 1.0, 0.5, 0.1, 0.05
Apar, Aperp, A1 = 1.0, 1.0, 1.0
Ω = 0.5
N, tf = 100, 5.0

multi_nvc(V) = @def begin
    t ∈ [0, tf], time
    U ∈ L(C³ ⊗ C² ⊗ C³ ⊗ C²), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    H₀ = D*Z₁^2 + ωS*Z₁ + Qquad*Z₂^2 + ωI*Z₂ +
         D*Z₃^2 + ωS*Z₃ + Qquad*Z₄^2 + ωI*Z₄ +
         Apar*Z₁*Z₂ + Aperp*(X₁*X₂ + Y₁*Y₂) +
         Apar*Z₃*Z₄ + Aperp*(X₃*X₄ + Y₃*Y₄) + A1*Z₁*Z₃
    H = H₀ + u₁(t)*(X₁ + X₃) + u₂(t)*(Y₁ + Y₃)
    U̇(t) == -im * H * U(t)
    -Ω*ones(2) ≤ u(t) ≤ Ω*ones(2)
    u₁(t)^2 + u₂(t)^2 ≤ Ω^2, amplitude
    gate_infidelity(U(tf), V) → min
end

# The known control is on the circle of radius Ω; its phase is a sum of three sines and three cosines, with
# coefficients drawn at random once.
a, b = [-0.42, 0.54, -0.25], [0.95, 0.08, -0.45]
φ = [π * sum(a[k] * sinpi(2k * s) + b[k] * cospi(2k * s) for k in 1:3) for s in ((1:N) .- 0.5) ./ N]
u_ref = Ω .* [cos.(φ)'; sin.(φ)']
V = only(propagate(multi_nvc(Matrix{ComplexF64}(I, 36, 36)), u_ref; trajectory = false).q)
V = V ./ norm.(eachcol(V))'
qu = multi_nvc(V)

options = (; N, max_iter = 3000, tol = 1e-8, composition = :bm4, solver = :ipopt)
r = solve(qu; options...)
