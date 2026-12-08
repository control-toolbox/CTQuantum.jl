# Dense exact propagator (validation only): on each interval the
# exact flow exp(-i h H(u_j, v)), H assembled densely in the basis order of
# kron(A_1, ..., A_p) (site 1 the slowest index), by eigen(Hermitian(H)).

using LinearAlgebra

"""
    add_term!(H, dims, sites, α, P)

`H += α P_k`, with `P_k` the local matrix `P` on the sorted `sites` (one or two)
tensored with identities on the other sites, in the basis order of
`kron(A_1, ..., A_p)`. Only the `n D` entries of `P_k` that can be nonzero are
touched.
"""
function add_term!(H::AbstractMatrix, dims::Vector{Int}, sites::Vector{Int}, α::Number, P::AbstractMatrix)
    bases, offs = site_offsets(dims, sites)
    D = length(offs)
    for I in bases, lj in 1:D, li in 1:D
        H[I+offs[li]+1, I+offs[lj]+1] += α * P[li, lj]
    end
    return H
end

"""
    hamiltonian!(H, model, a)

`H = Σ_k a[k] P_k`, dense `n × n`, for the coefficients `a` of the terms.
"""
function hamiltonian!(H::AbstractMatrix, model::quHamiltonian, a::AbstractVector)
    fill!(H, 0)
    for (k, t) in enumerate(model.terms)
        a[k] == 0 || add_term!(H, model.dims, t.sites, a[k], t.mat)
    end
    return H
end

# The controls as an m × N matrix: given as such, or as the vector (u_0, ..., u_{N-1})
# of length m N (their order in the decision vector x).
function _control_matrix(u, m::Int, N::Int)
    if u isa AbstractMatrix
        size(u) == (m, N) || throw(DimensionMismatch("u is $(size(u)), expected (m, N) = ($m, $N)"))
        return u
    elseif u isa AbstractVector
        length(u) == m * N || throw(DimensionMismatch("u has length $(length(u)), expected m N = $(m * N)"))
        return reshape(u, m, N)
    end
    throw(ArgumentError("u must be an m × N matrix or a vector of length m N"))
end

"""
    propagate_exact(prob, u, v) -> (qN = ..., qj = ...)

Dense exact propagator: `q_0 = E`, `q_{j+1} = exp(-i h H(u_j, v)) q_j`
with `H(u_j, v) = Σ_k a_k(u_j, v) P_k` assembled densely and exponentiated by
`eigen(Hermitian(H))`. `u` is an `m × N` matrix (column `j + 1` is `u_j`) or the
vector `(u_0, ..., u_{N-1})` of length `m N`; `v` has length `q`. Returns `q_N`
and the vector `qj` of the states `q_{j_i}`, one per point constraint, in the
order of `prob.points`. Validation only: about `20 n^3` flops per interval.
"""
function propagate_exact(prob::quProblem, u, v)
    model = prob.model
    U = _control_matrix(u, model.m, prob.N)
    length(v) == model.q || throw(DimensionMismatch("v has length $(length(v)), expected q = $(model.q)"))
    return exact_flow(model, U, v, timestep(prob), initial_states(prob), point_indices(prob))
end

"""
    exact_flow(model, U, v, h, E, js = Int[]) -> (qN = ..., qj = ...)

The dense exact flow over the `size(U, 2)` intervals of step `h` from
`q_0 = E`, with the states at the grid indices `js` (in their order).
"""
function exact_flow(model::quHamiltonian, U::AbstractMatrix, v, h::Real, E::AbstractMatrix, js::AbstractVector{<:Integer} = Int[])
    n = dimension(model)
    qj = Vector{Matrix{ComplexF64}}(undef, length(js))
    Q = Matrix{ComplexF64}(E)
    H = zeros(ComplexF64, n, n)
    for j in 0:size(U, 2)-1
        a = model.coef(view(U, :, j + 1), v)
        hamiltonian!(H, model, a)
        F = eigen!(Hermitian(H))
        Q = F.vectors * (cis.(-h .* F.values) .* (F.vectors' * Q))
        for (i, ji) in enumerate(js)
            ji == j + 1 && (qj[i] = copy(Q))
        end
    end
    return (qN = Q, qj = qj)
end
