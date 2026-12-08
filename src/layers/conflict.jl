# Conflict graph: two blocks conflict when a pair of their terms does not
# commute, the commutator computed on the union of the supports.

"""
    terms_commute(model, k, l)

Terms `k` and `l` commute: disjoint supports, or the commutator of their local
matrices on the union of the supports below `1e-12 ‖P̂_k‖ ‖P̂_l‖` (Frobenius norms).
"""
function terms_commute(model::quHamiltonian, k::Int, l::Int)
    tk, tl = model.terms[k], model.terms[l]
    isempty(intersect(tk.sites, tl.sites)) && return true
    u = sort(union(tk.sites, tl.sites))
    A = embed_local(tk.mat, tk.sites, u, model.dims)
    B = embed_local(tl.mat, tl.sites, u, model.dims)
    return norm(A * B - B * A) <= 1e-12 * norm(tk.mat) * norm(tl.mat)
end

"""Two blocks commute for all `(u, v)` when every pair of their terms commutes."""
function blocks_commute(model::quHamiltonian, a::Block, b::Block, cache::Dict{Tuple{Int,Int},Bool})
    isempty(intersect(a.sites, b.sites)) && return true
    for k in a.terms, l in b.terms
        key = k < l ? (k, l) : (l, k)
        c = get!(() -> terms_commute(model, key...), cache, key)
        c || return false
    end
    return true
end

"""
    conflict_matrix(model, blocks; separate = false)

Adjacency matrix of the conflict graph of `blocks`. With `separate = true`, every
drift block also conflicts with every control block, so that a colouring colours
the drift and the control blocks separately.
"""
function conflict_matrix(model::quHamiltonian, blocks::Vector{Block}, cache; separate::Bool = false)
    nb = length(blocks)
    adj = falses(nb, nb)
    for i in 1:nb, j in i+1:nb
        c = !blocks_commute(model, blocks[i], blocks[j], cache) ||
            (separate && blocks[i].drift != blocks[j].drift)
        adj[i, j] = adj[j, i] = c
    end
    return adj
end

"""Line graph of the supports (standard layout): two two-site blocks conflict when they share a site."""
function support_conflict_matrix(blocks::Vector{Block})
    nb = length(blocks)
    adj = falses(nb, nb)
    for i in 1:nb, j in i+1:nb
        adj[i, j] = adj[j, i] = !isempty(intersect(blocks[i].sites, blocks[j].sites))
    end
    return adj
end

"""
    InteractionGraph

The sites, an edge per two-site support, and the connected components.
"""
struct InteractionGraph
    nsites::Int
    edges::Vector{Tuple{Int,Int}}
    components::Vector{Vector{Int}}
end

function interaction_graph(model::quHamiltonian)
    p = length(model.dims)
    edges = unique([(t.sites[1], t.sites[2]) for t in model.terms if length(t.sites) == 2])
    parent = collect(1:p)
    find(x) = parent[x] == x ? x : (parent[x] = find(parent[x]))
    for (a, b) in edges
        ra, rb = find(a), find(b)
        ra != rb && (parent[max(ra, rb)] = min(ra, rb))
    end
    comps = Dict{Int,Vector{Int}}()
    for a in 1:p
        push!(get!(comps, find(a), Int[]), a)
    end
    return InteractionGraph(p, edges, sort(collect(values(comps)); by = first))
end
