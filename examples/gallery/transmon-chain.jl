# # A gate on five transmons: dimension 1024
#
# A chain of five transmons, each kept to four levels, with an exchange of excitations between neighbours. Each one has its
# own drive, hence ten controls, and the target is a gate on the whole space, of size 1024 × 1024. It is the largest system
# of the gallery. The transmons are oscillators, not spins: their Hamiltonian is written with the ladder operator `a`.
#
# As for the other large examples, the target is the gate made by known controls, sums of a few sines, so that it can be
# reached.

using quOC, LinearAlgebra
include(joinpath(pkgdir(quOC), "bench", "target_controls.jl"))

p = 5
Δ, η, J = 0.1, -3.0, 0.2                    # detuning, anharmonicity, exchange

chain(V) = @def begin
    t ∈ [0, 50], time
    q ∈ L(C^fill(4, p)), state
    u ∈ R^(2p), control
    a = ladder_matrix, operator
    H₀ = ∑(Δ*a[k]'*a[k] + η*a[k]'^2*a[k]^2 for k in 1:p) + ∑(J*(a[k]'*a[k+1] + a[k]*a[k+1]') for k in 1:p-1)
    drive = ∑(u[2k-1](t)*(a[k] + a[k]')/2 + u[2k](t)*im*(a[k]' - a[k])/2 for k in 1:p)
    q̇(t) == -im * (H₀ + drive) * q(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    gate_infidelity(q(50), V) → min
end

V = only(propagate(chain(Matrix(I, 4^p, 4^p)), target_controls(2p, 1000); trajectory = false).q)
V = V ./ norm.(eachcol(V))'                  # the columns of a target have norm 1, up to rounding
qu = chain(V)

options = (; N = 1000)
sol = solve(qu; options...)

# The start is far from the controls that made the target, and the solver finds these controls again, to about one part in a
# thousand. The result below is that of the same problem in the benchmarks of the repository, `bench/run.jl B5b_p5 gate gpu`:
# its target was computed by the exact flow, and not by `propagate` as here, so its entries differ by about 1e-8, and the
# number of iterations can differ too.
