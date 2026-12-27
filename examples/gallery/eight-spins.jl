# # A gate on eight spins
#
# A chain of eight spins 1/2 with an Ising coupling $Z Z$ between neighbours, and two controls on each spin: sixteen
# controls, and a gate of size 256 × 256. The couplings commute, so they form one layer, and the drives another: the
# matrix of the Hamiltonian is never formed, and each step is a product of small exponentials.
#
# As for the Heisenberg chain, the target is the gate made by known controls, sums of a few sines, so that it can be
# reached. With 256 columns, this is a size where the GPU is clearly faster than the CPU.

using CTQuantum, MadNLP, LinearAlgebra
include(joinpath(pkgdir(CTQuantum), "examples", "target_controls.jl"))

p = 8
chain(V) = @def begin
    t ∈ [0, 20], time
    q ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    coupling = ∑(Z[a]*Z[a+1] for a in 1:p-1)
    drive = ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)
    q̇(t) == -im * (coupling + drive) * q(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    gate_infidelity(q(20), V) → min
end

V = only(propagate(chain(Matrix(I, 2^p, 2^p)), target_controls(2p, 200); trajectory = false).q)
V = V ./ norm.(eachcol(V))'                  # the columns of a target have norm 1, up to rounding
qu = chain(V)

# The start is chosen by `seed`. With the default, `seed = 1`, the solver reaches the target too, but with controls that
# oscillate from one interval to the next: the derivative of the cost is almost the same on neighbouring intervals, so an
# oscillation of mean zero changes the gate very little, and nothing in the problem removes it. The start of `seed = 22`
# leads to smooth controls: those that made the target, found again to within a few percent.
options = (; N = 200, g_target = 1e-8, seed = 22)
sol = solve(qu; options...)
