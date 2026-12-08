# Gate tables of one NLP iterate: the application form
# of the classes of a layout, the weights of the composition, one
# eigendecomposition per non-diagonal block (once per iterate for the drift blocks,
# per interval for the control blocks), the gates at every weight, packed, and the
# diagonal data of the phases.

using LinearAlgebra
using FastLapackInterface: HermitianEigenWs
using .Layers: Block, Candidate, embed_local

"""
    COMPOSITIONS

The compositions: `:bm4` (Blanes-Moan, order 4, 6 cycles; the default), `:bm6`
(Blanes-Moan, order 6, 10 cycles), `:yoshida` (the triple jump, order 4, 3 cycles),
`:strang` (order 2).
"""
const COMPOSITIONS = (:bm6, :bm4, :yoshida, :strang)
const DEFAULT_COMPOSITION = :bm4

"""
    composition_coefficients(composition) -> Vector{Float64}

The coefficients `c_1, ..., c_r` of a composition of Strang substeps, `Σ c_i = 1`:
`:yoshida`, `c_1 = c_3 = 1/(2 - 2^(1/3))`, `c_2 = 1 - 2 c_1` (order 4);
`:strang`, `c_1 = 1` (order 2). The Blanes-Moan schemes are not compositions of Strang
substeps (their forward and backward weights differ): see `composition_pairs`.
"""
function composition_coefficients(composition::Symbol)
    if composition === :yoshida
        c1 = 1 / (2 - cbrt(2.0))
        return [c1, 1 - 2c1, c1]
    elseif composition === :strang
        return [1.0]
    end
    throw(ArgumentError("composition_coefficients: :$composition is not a composition of Strang substeps (:yoshida or :strang)"))
end

# Blanes and Moan (2002), J. Comput. Appl. Math. 142, 313, as printed by Ostmeyer (2023,
# arXiv:2211.02691, Sections 3.2.11 and 3.2.13, coefficients copied from its source): the
# two-operator form e^{a_1 A} e^{b_1 B} e^{a_2 A} ..., symmetric, given up to the middle.
const _BM4 = (a = [0.07920369643119569, 0.353172906049774, -0.0420650803577195],
              b = [0.209515106613362, -0.143851773179818])
const _BM6 = (a = [0.0502627644003922, 0.413514300428344, 0.0450798897943977, -0.188054853819569, 0.54196067845078],
              b = [0.148816447901042, -0.132385865767784, 0.067307604692185, 0.432666402578175])

# the full symmetric lists a_1..a_{q+1}, b_1..b_q from the first half (Σ a = Σ b = 1)
function _full_ab(c)
    a, b = c.a, c.b
    length(a) == length(b) + 1 || throw(ArgumentError("coefficient lists"))
    bm = 0.5 - sum(b)
    am = 1 - 2sum(a)
    return vcat(a, am, reverse(a)), vcat(b, bm, bm, reverse(b))
end

"""
    composition_pairs(composition) -> (α, β)

The weights of the composition as pairs of sweeps: pair `i` is a
forward sweep `C_1, ..., C_L` with weight `α_i σ` followed by a backward sweep
`C_L, ..., C_1` with weight `β_i σ`; `Σ (α_i + β_i) = 1`. A composition of Strang
substeps `c_i` has `α_i = β_i = c_i/2`. For the two-operator form `a_1 b_1 a_2 ...`,
`α_1 = a_1`, `β_i = b_i - α_i`, `α_{i+1} = a_{i+1} - β_i`; with `L = 2` the pairs give
the scheme itself. The number of pairs is the `r` of the cost model.
"""
function composition_pairs(composition::Symbol)
    composition in COMPOSITIONS ||
        throw(ArgumentError("composition must be one of $(join(COMPOSITIONS, ", ")), got :$composition"))
    if composition in (:yoshida, :strang)
        c = composition_coefficients(composition)
        return c ./ 2, c ./ 2
    end
    a, b = _full_ab(composition === :bm6 ? _BM6 : _BM4)
    q = length(b)
    α, β = zeros(q), zeros(q)
    α[1] = a[1]
    for i in 1:q
        β[i] = b[i] - α[i]
        i < q && (α[i+1] = a[i+1] - β[i])
    end
    return α, β
end

"""
    composition_order(composition) -> Int

The order of the composition: 6 for `:bm6`, 4 for `:bm4` and `:yoshida`, 2 for `:strang`.
"""
composition_order(composition::Symbol) = composition === :bm6 ? 6 : composition === :strang ? 2 : 4

"""
    class_weights(L, α, β, s, merge_eligible; merge = :all) -> Vector{Vector{Float64}}
    class_weights(L, c, s, merge_eligible; merge = :all)

The weights of each class of a layout of `L` classes, in units of
`σ = h/s` (of `h` when `L = 1`), for the pairs `(α_i, β_i)` of the composition
(`composition_pairs`; the second form takes Strang coefficients `c`, `α = β = c/2`),
repeated `s` times:

- `L = 1`: `[1]` (one exact sweep per interval);
- innermost class `C_L`: `α_i + β_i` (the forward and backward sweeps of a pair meet);
- middle classes: `α_i` and `β_i`;
- outermost class `C_1`: `α_1` and `β_R` (first and last sweeps of a pass), the
  merged sums `β_i + α_{i+1}` between the pairs of a step, and `β_R + α_1` across
  steps when `C_1` is eligible for merging across intervals.

Each list is in order of first appearance, without repetition (exact equality: for
Yoshida, `c_1 = c_3` gives three weights for `C_1`). `merge` (in the operation
sequence): `:all` (default), `:interior` (no merge across intervals) or `:none` (no
merge of `C_1` at all).
"""
function class_weights(L::Integer, α::Vector{Float64}, β::Vector{Float64}, s::Integer, merge_eligible::Bool;
                       merge::Symbol = :all)
    L >= 1 || throw(ArgumentError("a layout has at least one class"))
    s >= 1 || throw(ArgumentError("s must be positive"))
    merge in (:all, :interior, :none) || throw(ArgumentError("merge must be :all, :interior or :none, got :$merge"))
    length(α) == length(β) >= 1 || throw(ArgumentError("α and β must have the same positive length"))
    L == 1 && return [[1.0]]
    as, bs = repeat(α, s), repeat(β, s)
    R = length(as)
    if merge === :none
        outer = vcat(as, bs)
    else
        outer = [as[1], bs[R]]
        append!(outer, [bs[t] + as[t+1] for t in 1:R-1])
        merge === :all && merge_eligible && push!(outer, bs[R] + as[1])
    end
    middle = vcat(as, bs)
    inner = as .+ bs
    return Vector{Float64}[unique(outer), (unique(middle) for _ in 2:L-1)..., unique(inner)]
end
class_weights(L::Integer, c::Vector{Float64}, s::Integer, merge_eligible::Bool; merge::Symbol = :all) =
    class_weights(L, c ./ 2, c ./ 2, s, merge_eligible; merge)

"""
    GateBlock

A non-diagonal block of a layout, in application form: its class, sorted
`sites`, local dimension `D`, drift flag, term indices, the local matrices of its
terms written on its support (`D × D`), and the index arithmetic of its support
(`site_offsets`).
"""
struct GateBlock
    class::Int
    sites::Vector{Int}
    D::Int
    drift::Bool
    terms::Vector{Int}
    mats::Vector{Matrix{ComplexF64}}
    bases::Vector{Int}
    offs::Vector{Int}
end

"""
    GateLayout(model, cand::Candidate; composition = :bm4, s = 1)
    GateLayout(model, classes, merge_eligible; composition = :bm4, s = 1)

The application form of the ordered classes of a layout, for the
composition and `s` substeps per interval:

- `blocks`: the non-diagonal blocks (`GateBlock`), in class order, and
  `class_blocks[l]` the indices of those of class `l`;
- `dterms`: the `K_diag` terms of the diagonal blocks, `ddrift` their drift flags,
  `class_diag[l]` the indices into `dterms` of those of class `l`, and
  `dg`, `K_diag × n`, the diagonals `diag(P_k)` (once per problem);
- `weights[l]`: the weights of class `l` in units of `σ` (`class_weights`), and
  `s`, set to 1 when `L = 1` (then `σ = h`);
- `merge_eligible` (`C_1` may merge across intervals) and `merge`, the
  merging of the operation sequence (`class_weights`).
"""
struct GateLayout
    dims::Vector{Int}
    n::Int
    L::Int
    composition::Symbol
    s::Int
    blocks::Vector{GateBlock}
    class_blocks::Vector{Vector{Int}}
    dterms::Vector{Int}
    ddrift::Vector{Bool}
    class_diag::Vector{Vector{Int}}
    dg::Matrix{Float64}
    weights::Vector{Vector{Float64}}
    merge_eligible::Bool
    merge::Symbol
end

GateLayout(model::quHamiltonian, cand::Candidate; composition::Symbol = DEFAULT_COMPOSITION, s::Integer = 1, merge::Symbol = :all) =
    GateLayout(model, cand.classes, cand.merge_eligible; composition, s, merge)

function GateLayout(model::quHamiltonian, classes::AbstractVector{<:AbstractVector{Block}}, merge_eligible::Bool;
                    composition::Symbol = DEFAULT_COMPOSITION, s::Integer = 1, merge::Symbol = :all)
    dims = model.dims
    n = dimension(model)
    L = length(classes)
    blocks = GateBlock[]
    class_blocks = [Int[] for _ in 1:L]
    dterms = Int[]
    class_diag = [Int[] for _ in 1:L]
    for (l, C) in enumerate(classes), b in C
        if b.diagonal
            for k in b.terms
                push!(dterms, k)
                push!(class_diag[l], length(dterms))
            end
        else
            mats = [embed_local(model.terms[k].mat, model.terms[k].sites, b.sites, dims) for k in b.terms]
            bases, offs = site_offsets(dims, b.sites)
            push!(blocks, GateBlock(l, copy(b.sites), b.D, b.drift, copy(b.terms), mats, bases, offs))
            push!(class_blocks[l], length(blocks))
        end
    end
    allunique(vcat(dterms, (b.terms for b in blocks)...)) || throw(ArgumentError("a term appears in two blocks"))
    dg = zeros(length(dterms), n)
    for (i, k) in enumerate(dterms)
        t = model.terms[k]
        bases, offs = site_offsets(dims, t.sites)
        d = real(diag(t.mat))
        for x0 in bases, l in eachindex(offs)
            dg[i, x0+offs[l]+1] = d[l]
        end
    end
    ddrift = Bool[model.terms[k].drift for k in dterms]
    α, β = composition_pairs(composition)
    weights = class_weights(L, α, β, s, merge_eligible; merge)
    return GateLayout(dims, n, L, composition, L == 1 ? 1 : Int(s), blocks, class_blocks, dterms, ddrift, class_diag,
                      dg, weights, merge_eligible, merge)
end

"""Substep length `σ = h/s` of a layout (`h` when `L = 1`)."""
substep(layout::GateLayout, h::Real) = h / layout.s

"""
    GateTables(layout, N, h)

The gate tables of one NLP iterate, preallocated for `N` intervals of
step `h`; filled by `update_tables!`.

Layout of the packed tables:

- `V`, `Dmax × Dmax × neig`, and `lam`, `Dmax × neig`: the eigendecompositions
  `b = V diag(λ) V'` of the block matrices, padded to the largest `D` (`Dmax`);
  slot `eig[i, j]` holds block `i` on interval `j` (the same slot for every `j`
  when the block is a drift block). Drift blocks first, then the control blocks,
  interval by interval.
- `G`, `Dmax × Dmax × ngates`: every gate `V diag(exp(-i ω λ)) V'` of the
  iterate, padded with zeros to `Dmax` (only `G[1:D, 1:D, g]` is used); `gate[w,
  i, j]` is the gate of block `i` at the weight `w` of its class on interval `j`.
  The drift gates come first (block order, then weight), then the control gates
  in step order (interval, then block, then weight).
- `index`, `5 × ngates`, the index table, one column per gate: block (its
  support is `layout.blocks[block].sites`), `D`, offset of the gate in `G` (linear,
  0-based, `(g - 1) Dmax^2`), weight index, interval (`0` for a drift gate).
- `dcoef`, `N × K_diag`: the coefficient grid of the diagonal terms, the
  drift ones taken from `j = 0` like the drift gates.
"""
struct GateTables
    layout::GateLayout
    N::Int
    h::Float64
    Dmax::Int
    eig::Matrix{Int}
    V::Array{ComplexF64,3}
    lam::Matrix{Float64}
    gate::Array{Int,3}
    G::Array{ComplexF64,3}
    index::Matrix{Int}
    dcoef::Matrix{Float64}
    work::Dict{Int,Any}
    done::BitVector
    a0::Vector{Float64}
end

# The buffers of `update_tables!` for blocks of size D: the LAPACK workspace of the
# Hermitian eigensolver (heevr, the routine of `eigen(Hermitian(b))`, preallocated by
# FastLapackInterface: no allocation per call), the block
# matrix, the matrix overwritten by the solver, and three D × D products.
struct _EigenWork
    ws::HermitianEigenWs{ComplexF64,Matrix{ComplexF64},Float64}
    bm::Matrix{ComplexF64}
    B::Matrix{ComplexF64}
    A1::Matrix{ComplexF64}
    A2::Matrix{ComplexF64}
    A3::Matrix{ComplexF64}
end
function _EigenWork(D::Int)
    z() = zeros(ComplexF64, D, D)
    return _EigenWork(HermitianEigenWs(Matrix{ComplexF64}(I, D, D); vecs = true), z(), z(), z(), z(), z())
end

function GateTables(layout::GateLayout, N::Integer, h::Real)
    N >= 1 || throw(ArgumentError("N must be positive"))
    nb = length(layout.blocks)
    Dmax = maximum((b.D for b in layout.blocks); init = 1)
    nw = maximum(length, layout.weights)
    eig = zeros(Int, nb, N)
    gate = zeros(Int, nw, nb, N)
    cols = NTuple{5,Int}[]
    neig = 0
    for (i, b) in enumerate(layout.blocks)
        b.drift || continue
        neig += 1
        eig[i, :] .= neig
        for w in eachindex(layout.weights[b.class])
            push!(cols, (i, b.D, length(cols) * Dmax^2, w, 0))
            gate[w, i, :] .= length(cols)
        end
    end
    for j in 1:N, (i, b) in enumerate(layout.blocks)
        b.drift && continue
        neig += 1
        eig[i, j] = neig
        for w in eachindex(layout.weights[b.class])
            push!(cols, (i, b.D, length(cols) * Dmax^2, w, j))
            gate[w, i, j] = length(cols)
        end
    end
    index = [cols[g][r] for r in 1:5, g in eachindex(cols)]
    # the eigensolver workspaces are created by the first `update_tables!` (a workspace query
    # calls LAPACK; tables built for other uses, such as the check of the derivatives by AD, never need one)
    work = Dict{Int,Any}()
    K = maximum(vcat(layout.dterms, (b.terms for b in layout.blocks)...); init = 0)
    return GateTables(layout, Int(N), Float64(h), Dmax, eig, zeros(ComplexF64, Dmax, Dmax, neig), zeros(Dmax, neig),
                      gate, zeros(ComplexF64, Dmax, Dmax, length(cols)), index, zeros(N, length(layout.dterms)),
                      work, falses(neig), zeros(K))
end

"""Number of gates of the tables."""
ngates(T::GateTables) = size(T.G, 3)

"""
    update_tables!(T, model, u, v)

Fills the gate tables for the iterate `(u, v)`: evaluates `coef(u_j, v)` for
`j = 0, ..., N - 1` (`u` an `m × N` matrix or the vector `(u_0, ..., u_{N-1})`),
the drift coefficients taken from `j = 0`; for each non-diagonal drift block one
eigendecomposition `eigen(Hermitian(b))`, for each non-diagonal control block one
per interval; the gates at every weight of the class of the block, `σ = h/s`,
each polished by one Newton-Schulz step `G ← G + G (I - G'G)/2`; and the
coefficient grid of the diagonal terms. No allocation of its own: the only
allocations are those of `coef`.
"""
function update_tables!(T::GateTables, model::quHamiltonian, u, v)
    lay = T.layout
    U = _control_matrix(u, model.m, T.N)
    σ = substep(lay, T.h)
    # the drift coefficients of j = 0, copied: a user `coef` may return the same buffer at
    # every call, and it is called again for every interval below
    c0 = model.coef(view(U, :, 1), v)
    length(T.a0) == length(c0) || resize!(T.a0, length(c0))   # once: coef returns all K coefficients
    a0 = copyto!(T.a0, c0)
    done = T.done
    fill!(done, false)
    for j in 1:T.N
        a = j == 1 ? a0 : model.coef(view(U, :, j), v)
        for (i, k) in enumerate(lay.dterms)
            T.dcoef[j, i] = lay.ddrift[i] ? a0[k] : a[k]
        end
        for (i, b) in enumerate(lay.blocks)
            e = T.eig[i, j]
            done[e] && continue
            done[e] = true
            D = b.D
            W = get!(() -> _EigenWork(D), T.work, D)::_EigenWork
            fill!(W.bm, 0)
            for (t, k) in enumerate(b.terms)
                W.bm .+= (b.drift ? a0[k] : a[k]) .* b.mats[t]
            end
            copyto!(W.B, W.bm)
            # eigen(Hermitian(bm)) without allocation: heevr with the preallocated workspace
            λ, V = LAPACK.syevr!(W.ws, 'V', 'A', 'U', W.B, 0.0, 0.0, 0, 0, -1.0)
            T.V[1:D, 1:D, e] .= V
            T.lam[1:D, e] .= λ
            for (w, wt) in enumerate(lay.weights[b.class])
                ω = wt * σ
                @inbounds for β in 1:D, α in 1:D
                    W.A1[α, β] = V[α, β] * cis(-ω * λ[β])
                end
                G = W.A2
                mul!(G, W.A1, V')                     # V diag(exp(-i ω λ)) V'
                # one Newton-Schulz step towards the nearest unitary: the defect ‖G'G - I‖ (a few
                # ulps) is squared; a drift gate is applied thousands of times per pass, and its defect
                # adds up coherently (seen at N = 1000).
                # I - G'G by a loop: mul!(A3, G', G) goes to BLAS herk!, whose wrapper allocates its
                # scalar arguments on Julia 1.10 (D is small, the loop costs nothing)
                @inbounds for β in 1:D, α in 1:D
                    acc = zero(ComplexF64)
                    for l in 1:D
                        acc = muladd(conj(G[l, α]), G[l, β], acc)
                    end
                    W.A3[α, β] = (α == β) - acc
                end
                mul!(W.A1, G, W.A3)
                G .+= W.A1 ./ 2
                T.G[1:D, 1:D, T.gate[w, i, j]] .= G
            end
        end
    end
    return T
end
