# Blocks, the grouping of the terms, absorption, and the local
# embedding of a term on a larger support.

"""
    Block

A group of terms on a support of one or two sites (or all sites for the dense
candidate): `sites` sorted, `terms` the term indices (in model order), `drift`
when all its terms are drift terms, `diagonal` when all its local matrices are
diagonal, `D` the local dimension.
"""
struct Block
    sites::Vector{Int}
    terms::Vector{Int}
    drift::Bool
    diagonal::Bool
    D::Int
end

Base.:(==)(a::Block, b::Block) = a.sites == b.sites && a.terms == b.terms
Base.hash(b::Block, h::UInt) = hash((b.sites, b.terms), h)

"""A matrix is diagonal when its off-diagonal entries are below `1e-14` times its norm."""
function isdiagonal_matrix(M::AbstractMatrix)
    nM = norm(M)
    nM == 0 && return true
    off = norm(M - Diagonal(diag(M)))
    return off <= 1e-14 * nM
end

function make_block(model::quHamiltonian, sites, terms)
    s = sort(unique(collect(Int, sites)))
    ts = sort(collect(Int, terms))
    drift = all(k -> model.terms[k].drift, ts)
    diagonal = all(k -> isdiagonal_matrix(model.terms[k].mat), ts)
    return Block(s, ts, drift, diagonal, prod(model.dims[s]))
end

"""
    embed_local(mat, s, u, dims)

The local matrix `mat` on the sorted sites `s` written on the sorted sites `u ⊇ s`
(identities on `u \\ s`), in the `kron` order of `u` (first site slowest).
"""
function embed_local(mat::AbstractMatrix, s::Vector{Int}, u::Vector{Int}, dims::Vector{Int})
    s == u && return Matrix{ComplexF64}(mat)
    du = [dims[a] for a in u]
    ds = [dims[a] for a in s]
    pos = [findfirst(==(a), u) for a in s]
    all(!isnothing, pos) || throw(ArgumentError("sites $s not contained in $u"))
    Du = prod(du)
    M = zeros(ComplexF64, Du, Du)
    stride_u = [prod(du[t+1:end]; init = 1) for t in eachindex(du)]
    for I in 0:Du-1
        idx = [div(I, stride_u[t]) % du[t] for t in eachindex(du)]
        li = 0
        for (t, p) in enumerate(pos)
            li = li * ds[t] + idx[p]
        end
        for lj in 0:prod(ds)-1
            jdx = copy(idx)
            r = lj
            for t in length(pos):-1:1
                jdx[pos[t]] = r % ds[t]
                r = div(r, ds[t])
            end
            J = sum(jdx[t] * stride_u[t] for t in eachindex(du))
            M[I+1, J+1] += mat[li+1, lj+1]
        end
    end
    return M
end

"""
    group_terms(model; by_drift)

Blocks of the conflict families: the terms grouped by support and drift flag
(`by_drift = true`) or by support only, in the order of first appearance.
"""
function group_terms(model::quHamiltonian; by_drift::Bool)
    keys = Tuple{Vector{Int},Bool}[]
    groups = Vector{Vector{Int}}()
    for (k, t) in enumerate(model.terms)
        key = (t.sites, by_drift ? t.drift : true)
        i = findfirst(==(key), keys)
        if i === nothing
            push!(keys, key); push!(groups, [k])
        else
            push!(groups[i], k)
        end
    end
    return [make_block(model, keys[i][1], groups[i]) for i in eachindex(groups)]
end

"""
    absorb(model, blocks)

Absorption: every one-site drift block on site `a` is merged into the
two-site drift block containing `a` with the lexicographically smallest support,
when one exists; likewise every one-site control block into a two-site control
block.
"""
function absorb(model::quHamiltonian, blocks::Vector{Block})
    bl = copy(blocks)
    for kind in (true, false)                 # drift blocks, then control blocks
        ones = [b for b in bl if length(b.sites) == 1 && b.drift == kind]
        for o in ones
            a = o.sites[1]
            targets = [i for (i, b) in enumerate(bl) if length(b.sites) == 2 && b.drift == kind && a in b.sites]
            isempty(targets) && continue
            i = targets[argmin([bl[i].sites for i in targets])]
            merged = make_block(model, bl[i].sites, vcat(bl[i].terms, o.terms))
            bl[i] = merged
            deleteat!(bl, findfirst(==(o), bl))
        end
    end
    return bl
end
