# All minimum vertex colourings of a small graph, by plain backtracking.
#
# Colourings are counted as partitions: vertex i receives a colour at most one
# more than the largest colour used by vertices 1, ..., i - 1, so every partition
# into classes is produced exactly once.

"""
    min_colourings(adj; cap = 10.0, maxcount = 2000) -> (colourings, capped)

All minimum colourings of the graph with adjacency matrix `adj`, each a vector of
colours `1:k` per vertex, `k` the chromatic number. The search stops after `cap`
seconds or `maxcount` colourings of the chromatic number (a 3 by 3
lattice has 11.8 million, each of which became a candidate); it then keeps the
colourings found and adds the DSATUR colouring (`capped = true`).
"""
function min_colourings(adj::AbstractMatrix{Bool}; cap::Real = 10.0, maxcount::Integer = 2000)
    nv = size(adj, 1)
    nv == 0 && return ([Int[]], false)
    t0 = time()
    for k in 1:nv
        sols = Vector{Vector{Int}}()
        col = zeros(Int, nv)
        capped = Ref(false)
        function bt(v, used)
            capped[] && return
            if time() - t0 > cap
                capped[] = true
                return
            end
            if v > nv
                push!(sols, copy(col))
                length(sols) >= maxcount && (capped[] = true)
                return
            end
            for c in 1:min(used + 1, k)
                ok = true
                for w in 1:v-1
                    if adj[v, w] && col[w] == c
                        ok = false
                        break
                    end
                end
                ok || continue
                col[v] = c
                bt(v + 1, max(used, c))
                col[v] = 0
            end
        end
        bt(1, 0)
        if capped[]
            d = canonical(dsatur(adj))
            d in sols || push!(sols, d)
            return (sols, true)
        end
        isempty(sols) || return (sols, false)
    end
    error("unreachable: a graph with $nv vertices has a colouring with $nv colours")
end

"""Relabel the colours in order of first appearance (the partition form)."""
function canonical(col::Vector{Int})
    map = Dict{Int,Int}()
    return [get!(map, c, length(map) + 1) for c in col]
end

"""DSATUR greedy colouring (the fallback above the cap)."""
function dsatur(adj::AbstractMatrix{Bool})
    nv = size(adj, 1)
    col = zeros(Int, nv)
    deg = vec(sum(adj; dims = 2))
    for _ in 1:nv
        best, bsat, bdeg = 0, -1, -1
        for v in 1:nv
            col[v] == 0 || continue
            sat = length(unique(col[w] for w in 1:nv if adj[v, w] && col[w] > 0))
            if sat > bsat || (sat == bsat && deg[v] > bdeg)
                best, bsat, bdeg = v, sat, deg[v]
            end
        end
        used = Set(col[w] for w in 1:nv if adj[best, w])
        c = 1
        while c in used
            c += 1
        end
        col[best] = c
    end
    return col
end
