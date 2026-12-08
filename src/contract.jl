# The contraction on the host: the accumulators of the backward
# pass (`BackwardWork`) turned into the derivatives of every output with
# respect to the coefficient grid, through the eigendecompositions of the gate
# tables, in a form stable for equal or close eigenvalues.

using LinearAlgebra

# sin(x)/x, 1 at 0 (Base.sinc is sin(πx)/(πx)); the series below |x| = 1e-4 is exact to rounding.
_sinc(x::Float64) = abs(x) < 1e-4 ? 1 - x^2 / 6 + x^4 / 120 : sin(x) / x

"""
    ContractWork(P::Propagator)

Buffers of the contraction: `W = V' T̄ V`, the matrix `F`, the products
`V' P̂_k V` of the current eigendecomposition slot for every term of its block,
and a `D × D` work matrix.
"""
struct ContractWork
    W::Matrix{ComplexF64}
    F::Matrix{ComplexF64}
    C::Array{ComplexF64,3}
    tmp::Matrix{ComplexF64}
end

function ContractWork(P::Propagator)
    T = P.tables
    nt = maximum((length(b.terms) for b in T.layout.blocks); init = 1)
    D = T.Dmax
    return ContractWork(zeros(ComplexF64, D, D), zeros(ComplexF64, D, D), zeros(ComplexF64, D, D, nt),
                        zeros(ComplexF64, D, D))
end

"""
    contraction_F!(F, λ, ω)

The matrix `F` of the contraction, `F_αβ = exp(-i ω (λ_α + λ_β)/2) sinc(ω (λ_α - λ_β)/2)`, with
`sinc(x) = sin(x)/x`, `sinc(0) = 1`: the divided differences of `exp(-i ω ·)` at
the eigenvalues, without a division by a small difference.
"""
function contraction_F!(F::AbstractMatrix{ComplexF64}, λ::AbstractVector{Float64}, ω::Float64)
    D = length(λ)
    @inbounds for β in 1:D, α in 1:D
        F[α, β] = cis(-ω * (λ[α] + λ[β]) / 2) * _sinc(ω * (λ[α] - λ[β]) / 2)
    end
    return F
end

"""
    gate_sensitivity(F, C, W, ω) -> Float64

`2 Re Tr((F ∘ C^{(k)}) W)` with `C^{(k)} = -i ω C`, for `C = V' P̂_k V` and
`W = V' T̄ V`: the derivative of `2 Re Tr(G T̄)` with respect to the coefficient of
`P̂_k`, at `G = exp(-i ω b)`, `b = V diag(λ) V'`.
"""
function gate_sensitivity(F::AbstractMatrix, C::AbstractMatrix, W::AbstractMatrix, ω::Float64)
    D = size(F, 1)
    s = zero(ComplexF64)
    @inbounds for β in 1:D, α in 1:D
        s = muladd(F[α, β] * C[α, β], W[β, α], s)
    end
    return 2 * real(-im * ω * s)
end

"""
    contract!(Abar, CW, P, BW) -> Abar

The derivatives of every output of the backward pass `BW` with respect to the
coefficient grid, `Abar`, `K × N × nout`:

- for a control term `k`, `Abar[k, j, ℓ] = ∂J_ℓ/∂a_{jk}`;
- for a drift term `k`, `Abar[k, 1, ℓ] = ∂J_ℓ/∂a_k`, and zero in the other columns
  (the drift coefficients are those of `j = 0`). A drift term in a block
  exponentiated per interval (the dense block; a mixed block of `grouping =
  :support`) gets one contribution per interval, summed here.

For each gate of the tables and its accumulator `T̄`: `W = V' T̄ V`, then
`2 Re Tr((F ∘ C^{(k)}) W)` for every term of its block; the diagonal accumulators
are already derivatives. The products `V' P̂_k V` are formed once per
eigendecomposition.
"""
function contract!(Abar::AbstractArray{Float64,3}, CW::ContractWork, P::Propagator, BW::BackwardWork)
    T = P.tables
    lay = T.layout
    terms = P.prob.model.terms
    K, N, nout = size(Abar)
    (K == length(terms) && N == T.N && nout == size(BW.Λ, 3)) ||
        throw(DimensionMismatch("Abar is $(size(Abar)), expected ($(length(terms)), $(T.N), $(size(BW.Λ, 3)))"))
    fill!(Abar, 0)
    σ = substep(lay, T.h)
    elast = 0
    for g in 1:ngates(T)
        i, D, w, j = T.index[1, g], T.index[2, g], T.index[4, g], T.index[5, g]
        b = lay.blocks[i]
        e = T.eig[i, max(j, 1)]
        V = view(T.V, 1:D, 1:D, e)
        if e != elast
            for t in eachindex(b.terms)
                mul!(view(CW.tmp, 1:D, 1:D), b.mats[t], V)
                mul!(view(CW.C, 1:D, 1:D, t), V', view(CW.tmp, 1:D, 1:D))
            end
            elast = e
        end
        ω = lay.weights[b.class][w] * σ
        F = contraction_F!(view(CW.F, 1:D, 1:D), view(T.lam, 1:D, e), ω)
        Wm = view(CW.W, 1:D, 1:D)
        for ℓ in 1:nout
            # an output at an internal point has T̄ = 0 for the gates after its instant
            all(iszero, view(BW.gate, 1:D, 1:D, g, ℓ)) && continue
            mul!(view(CW.tmp, 1:D, 1:D), view(BW.gate, 1:D, 1:D, g, ℓ), V)
            mul!(Wm, V', view(CW.tmp, 1:D, 1:D))
            for (t, k) in enumerate(b.terms)
                Abar[k, terms[k].drift ? 1 : j, ℓ] += gate_sensitivity(F, view(CW.C, 1:D, 1:D, t), Wm, ω)
            end
        end
    end
    for (i, k) in enumerate(lay.dterms), ℓ in 1:nout
        if lay.ddrift[i]
            Abar[k, 1, ℓ] += BW.diag[1, i, ℓ]
        else
            for j in 1:N
                Abar[k, j, ℓ] += BW.diag[j, i, ℓ]
            end
        end
    end
    return Abar
end
