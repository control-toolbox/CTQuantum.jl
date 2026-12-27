# # A transmon and a cavity
#
# A transmon with four levels is coupled to the mode of a cavity, kept to twelve levels: the target is a gate of size
# 48 × 48. Only the transmon is driven, and its two controls are limited by a disk.
#
# The operators are not spins: `a` is the ladder operator, and `n` an operator of our own, the number of excitations,
# given by a function of the dimension of the site. The same names then serve on both sites, with their own dimensions.

using CTQuantum, MadNLP, LinearAlgebra
include(joinpath(pkgdir(CTQuantum), "examples", "target_controls.jl"))

Δ, η, χ = 0.1, -3.0, -0.5                   # detuning and anharmonicity of the transmon, coupling to the cavity
number(d) = ladder_matrix(d)' * ladder_matrix(d)

device(V) = @def begin
    t ∈ [0, 50], time
    q ∈ L(C⁴ ⊗ C^12), state
    u ∈ R², control
    a = ladder_matrix, operator
    n = number, operator
    H₀ = Δ*n₁ + η*a₁'^2*a₁^2 + χ*n₁*n₂
    H = H₀ + u₁(t)*(a₁ + a₁')/2 + u₂(t)*im*(a₁' - a₁)/2
    q̇(t) == -im * H * q(t)
    u₁(t)^2 + u₂(t)^2 ≤ 1, disk
    gate_infidelity(q(50), V) → min
end

V = only(propagate(device(Matrix(I, 48, 48)), target_controls(2, 1000); trajectory = false).q)
V = V ./ norm.(eachcol(V))'                  # the columns of a target have norm 1, up to rounding
qu = device(V)

options = (; N = 1000)
sol = solve(qu; options...)
