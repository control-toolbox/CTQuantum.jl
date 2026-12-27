using CTQuantum, MadNLP, Mooncake, LinearAlgebra
include(joinpath(pkgdir(CTQuantum), "examples", "target_controls.jl"))

p, tf, N = 8, 50, 1000                      # sites (the electron and seven nuclei), final time, intervals
γ, ω = 1.0, 0.1
α, β = [0.4 + 0.05(k - 2) for k in 2:p], [0.2 + 0.03(k - 2) for k in 2:p]
m = repeat([1, 0, -1]; inner = 2^(p - 1))   # the electron's quantum number in each basis state

nv(V) = @def begin
    v = (δ, φ) ∈ R², variable
    t ∈ [0, tf], time
    q ∈ L(C^[3; fill(2, p - 1)]), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    H₀ = γ*Z₁^2 + ∑(ω*Z[k] + α[k-1]*Z[1]*Z[k] + β[k-1]*Z[1]*X[k] for k in 2:p)
    q̇(t) == -im * (H₀ + δ*Z₁ + u₁(t)*X₁ + u₂(t)*Y₁) * q(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    -0.5 ≤ δ ≤ 0.5
    -π ≤ φ ≤ π
    gate_infidelity(q(tf), cis.(-φ*m) .* V) → min
end

n = 3 * 2^(p - 1)
V = only(propagate(nv(Matrix(I, n, n)), target_controls(2, N), [0.0, 0.0]; trajectory = false).q)
V = V ./ norm.(eachcol(V))'                  # the columns of a target have norm 1, up to rounding
qu = nv(V)

options = (; N, v0 = [0.3, 1.0], vscale = 0.03, seed = 12)
sol = solve(qu; options...)
