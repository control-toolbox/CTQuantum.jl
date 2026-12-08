# Test oracles shared by the test files.
#
# Written from the conventions of the package only (basis order of
# kron(A_1, ..., A_p), site 1 the slowest index), independently of src/, so that
# they can serve as references for the package code.

using LinearAlgebra, Random

"""
    dense_embed(dims, sites, P)

Dense `n × n` matrix of the local operator `P` acting on `sites` (one or two site
indices, in any order) of a system with local dimensions `dims`, `n = prod(dims)`.
The local basis of `P` is that of `kron` over `sites` in the order given (the first
site given is the slowest local index). The global basis is that of
`kron(A_1, ..., A_p)`: site 1 is the slowest index.
"""
function dense_embed(dims, sites, P::AbstractMatrix)
    p = length(dims)
    s = collect(sites)
    1 <= length(s) <= 2 || throw(ArgumentError("one or two sites"))
    allunique(s) && all(a -> 1 <= a <= p, s) || throw(ArgumentError("bad sites $sites"))
    dloc = [dims[a] for a in s]
    D = prod(dloc)
    size(P) == (D, D) || throw(DimensionMismatch("P is $(size(P)), expected ($D, $D)"))
    n = prod(dims)
    # stride of site a in the global linear index (site 1 slowest)
    stride = [prod(dims[a+1:p]; init = 1) for a in 1:p]
    M = zeros(promote_type(eltype(P), ComplexF64), n, n)
    idx = zeros(Int, p)
    jdx = zeros(Int, p)
    for I in 0:n-1
        # global multi-index (0-based) of row I (buffers reused: no allocation in the loop)
        for a in 1:p
            idx[a] = div(I, stride[a]) % dims[a]
        end
        # local row index (0-based), first given site slowest
        li = 0
        for (t, a) in enumerate(s)
            li = li * dloc[t] + idx[a]
        end
        # loop over local column indices; the other sites are unchanged
        for lj in 0:D-1
            copyto!(jdx, idx)
            r = lj
            for t in length(s):-1:1
                jdx[s[t]] = r % dloc[t]
                r = div(r, dloc[t])
            end
            J = 0
            for a in 1:p
                J += jdx[a] * stride[a]
            end
            M[I+1, J+1] += P[li+1, lj+1]
        end
    end
    return M
end

"""
    dense_hamiltonian(dims, terms)

Sum of `a * dense_embed(dims, sites, P)` over `terms`, a collection of
`(sites, a, P)` with `a` a number.
"""
function dense_hamiltonian(dims, terms)
    n = prod(dims)
    H = zeros(ComplexF64, n, n)
    for (sites, a, P) in terms
        H .+= a .* dense_embed(dims, sites, P)
    end
    return H
end

"""
    dense_step(H, h)

`exp(-i h H)` for a Hermitian `H`, by `eigen(Hermitian(H))`.
"""
function dense_step(H::AbstractMatrix, h::Real)
    # Hermitian() reads one triangle only: check first, so that a wrongly assembled H is not
    # silently symmetrised into another reference
    ishermitian_tol(H) || throw(ArgumentError("dense_step: H is not Hermitian (‖H - H'‖ = $(opnorm(H - H', 1)))"))
    F = eigen(Hermitian(Matrix(H)))
    return F.vectors * Diagonal(exp.(-im * h .* F.values)) * F.vectors'
end

"""
    dense_flow(Hs, h, Q0)

`exp(-i h H_N) ⋯ exp(-i h H_1) Q0` for the sequence `Hs = (H_1, ..., H_N)` of the
piecewise-constant Hamiltonians on a uniform grid of step `h`.
"""
function dense_flow(Hs, h::Real, Q0::AbstractMatrix)
    Q = Matrix{ComplexF64}(Q0)
    for H in Hs
        Q = dense_step(H, h) * Q
    end
    return Q
end

"""
    central_diff(f, x, i; h = 1e-6 * max(1, abs(x[i])))

Central difference `(f(x + h e_i) - f(x - h e_i))` over the step actually taken of a scalar- or
array-valued `f` at a real vector `x`, with a step scaled to the variable.
"""
function central_diff(f, x::AbstractVector{<:Real}, i::Integer; h::Real = 1e-6 * max(1, abs(x[i])))
    xp = float.(copy(x)); xm = float.(copy(x))
    xp[i] += h; xm[i] -= h
    # the step actually taken, not the nominal 2h (they differ by rounding when x[i] is large)
    return (f(xp) .- f(xm)) ./ (xp[i] - xm[i])
end

"""`H` is Hermitian to `1e-12` relative (entrywise, 1-norm)."""
ishermitian_tol(H::AbstractMatrix) = opnorm(H - H', 1) <= 1e-12 * max(1, opnorm(H, 1))

"""Random Hermitian `n × n` matrix with complex Gaussian entries."""
rand_hermitian(rng::AbstractRNG, n::Integer) = (A = randn(rng, ComplexF64, n, n); Matrix(Hermitian((A + A') / 2)))

"""Random unitary `n × n` matrix (QR of a complex Gaussian matrix, phases fixed so that it is Haar distributed)."""
function rand_unitary(rng::AbstractRNG, n::Integer)
    F = qr(randn(rng, ComplexF64, n, n))
    Q = Matrix(F.Q)
    d = diag(F.R)
    return Q * Diagonal(d ./ abs.(d))
end

"""Random `n × k` matrix with orthonormal columns, `E' E = I`."""
rand_columns(rng::AbstractRNG, n::Integer, k::Integer) = rand_unitary(rng, n)[:, 1:k]
