# # A Heisenberg chain
#
# Four spins 1/2 coupled to their neighbours by $X X + Y Y + Z Z$, with two controls on each. The sums over the sites are
# written as such, so the same lines describe a chain of any length `p`.
#
# An infidelity of $10^{-8}$ is enough here, and `g_target` says so: the solver stops as soon as it is reached, instead of
# going on to its own tolerance.

using CTQuantum, MadNLP, LinearAlgebra
include(joinpath(pkgdir(CTQuantum), "examples", "target_controls.jl"))

p, tf, N = 4, 50, 1000                      # spins, final time, intervals
chain(V) = @def begin
    t ∈ [0, tf], time
    q ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    q̇(t) == -im * (coupling + drive) * q(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    gate_infidelity(q(tf), V) → min
end

V = only(propagate(chain(Matrix(I, 2^p, 2^p)), target_controls(2p, N); trajectory = false).q)
V = V ./ norm.(eachcol(V))'                  # the columns of a target have norm 1, up to rounding
qu = chain(V)

options = (; N, g_target = 1e-8)
sol = solve(qu; options...)

# With `p, tf, N = 10, 20, 400`, the same program finds a gate on ten spins, of size 1024 × 1024, with twenty controls: the
# results are at the end of the page. In this shorter time, the solver finds again the controls that made the target, to less
# than one percent.
