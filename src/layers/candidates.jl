# Candidate layouts: the standard layout (one candidate per minimum edge
# colouring), the conflict families (one candidate per minimum colouring of their
# conflict graph), and the dense candidate when n <= dense_max. By default
# (`grouping = :support`) the terms are grouped by support only: the ten families,
# whose blocks may mix drift and control terms. With `grouping = :drift` no block mixes
# them, except the dense one: the four families grouped by support only are left out and
# the standard layout groups by support and drift flag.

"""
    Family

One of the ten families. `kind` is `:standard`, `:conflict` or `:dense`;
for the conflict families, `by_drift` (grouping by support and drift flag, or by
support only), `absorption` and `separate` (colouring of the drift and the
control blocks separately, or jointly).
"""
struct Family
    kind::Symbol
    by_drift::Bool
    absorption::Bool
    separate::Bool
end

function familyname(f::Family)
    f.kind === :standard && return "standard"
    f.kind === :dense && return "dense"
    return string("conflict(", f.by_drift ? "support+drift" : "support", ", ",
                  f.absorption ? "absorbed" : "not absorbed", ", ",
                  f.separate ? "separate" : "joint", ")")
end

"""The eight conflict families, in the order of the list of candidates."""
const CONFLICT_FAMILIES = [Family(:conflict, bd, ab, sep) for bd in (true, false) for ab in (false, true) for sep in (false, true)]

"""The conflict families used with a grouping: `:drift` (the four grouped by support and drift flag) or `:support` (all eight, the default)."""
function conflict_families(grouping::Symbol)
    grouping === :drift && return filter(f -> f.by_drift, CONFLICT_FAMILIES)
    grouping === :support && return CONFLICT_FAMILIES
    throw(ArgumentError("grouping must be :drift or :support, got :$grouping"))
end

"""
    ConflictGraph

The graph coloured for one family: its blocks (vertices), its edges, all minimum
colourings found, whether the time cap was reached, and the time spent.
For the standard layout, the graph is the line graph of the supports of the
non-diagonal two-site blocks.
"""
struct ConflictGraph
    family::Family
    blocks::Vector{Block}
    edges::Vector{Tuple{Int,Int}}
    colourings::Vector{Vector{Int}}
    capped::Bool
    time::Float64
end

"""
    Candidate

A candidate layout: its family, the conflict graph and colouring it comes from
(`0` for the dense candidate), its classes in the order of `order_classes`, the cost of each
class, `L`, the cost `c` per substep, the weight `w1`, whether `C_1` is eligible
for merging across intervals, and the cost per interval with the composition
(`r c`, or the dense cost).
"""
struct Candidate
    family::Family
    graph::Int
    colouring::Int
    classes::Vector{Class}
    class_costs::Vector{Int}
    L::Int
    c::Int
    w1::Int
    merge_eligible::Bool
    per_interval::Float64
end

function make_candidate(family, graph, colouring, classes, r, n, ncol; ordered = order_classes(classes),
                        device::Symbol = :cpu, nblocks::Integer = 1)
    if family.kind === :dense
        c = classcost(ordered[1])
        K = sum(b -> length(b.terms), ordered[1])
        return Candidate(family, graph, colouring, ordered, [c], 1, c, 1, false,
                         dense_interval_cost(n, ncol; K, device, nblocks))
    end
    c, w1 = substep_cost(ordered)
    L = length(ordered)
    # L >= 2: r substeps per interval; L = 1 (one commuting class): exact, one sweep per interval
    per = L >= 2 ? r * c : float(c)
    return Candidate(family, graph, colouring, ordered, classcost.(ordered), L, c, w1, iseligible(ordered[1]), per)
end

"""Classes of a colouring: class `j` holds the vertices of colour `j` (colours in order of first appearance)."""
classes_of(blocks::Vector{Block}, col::Vector{Int}) = [Block[blocks[i] for i in eachindex(col) if col[i] == j] for j in 1:maximum(col; init = 0)]

edges_of(adj) = [(i, j) for i in axes(adj, 1) for j in axes(adj, 2) if i < j && adj[i, j]]

"""
    standard_graph(model, cap; by_drift, maxcount)

The standard layout: one diagonal class with all diagonal terms (grouped by
support), one single-site class with the non-diagonal one-site terms grouped by
site (two when, with `by_drift`, a site carries both a drift and a control block,
which need not commute), and edge classes from the minimum edge colourings of the supports of the
non-diagonal two-site terms (grouped by support). With `by_drift`, terms are
grouped by support and drift flag. Returns the graph and the fixed classes
(diagonal, single-site).
"""
function standard_graph(model::quHamiltonian, cap; by_drift::Bool, maxcount::Integer = 2000)
    K = nterms(model)
    isdiag_term = [isdiagonal_matrix(model.terms[k].mat) for k in 1:K]
    bysupport(ks) = begin
        key(k) = by_drift ? (model.terms[k].sites, model.terms[k].drift) : (model.terms[k].sites, false)
        keys = unique(key.(ks))
        [make_block(model, kk[1], [k for k in ks if key(k) == kk]) for kk in keys]
    end
    dg = [k for k in 1:K if isdiag_term[k]]
    sg = [k for k in 1:K if !isdiag_term[k] && length(model.terms[k].sites) == 1]
    bd = [k for k in 1:K if !isdiag_term[k] && length(model.terms[k].sites) == 2]
    fixed = Class[]
    isempty(dg) || push!(fixed, bysupport(dg))
    # one-site blocks on the same site do not commute in general (with `by_drift`, a drift
    # and a control block on one site): first fit into classes with one block per site,
    # drift blocks first; one class when no site has two blocks (the standard layout)
    if !isempty(sg)
        sclasses = Class[]
        for b in sort(bysupport(sg); by = b -> !b.drift)
            i = findfirst(C -> all(c -> isempty(intersect(c.sites, b.sites)), C), sclasses)
            i === nothing ? push!(sclasses, [b]) : push!(sclasses[i], b)
        end
        append!(fixed, sclasses)
    end
    edges = bysupport(bd)
    adj = support_conflict_matrix(edges)
    t = @elapsed (cols, capped) = min_colourings(adj; cap, maxcount)
    return ConflictGraph(Family(:standard, by_drift, false, false), edges, edges_of(adj), cols, capped, t), fixed
end

function conflict_graph(model::quHamiltonian, f::Family, cap, cache; maxcount::Integer = 2000)
    blocks = group_terms(model; by_drift = f.by_drift)
    f.absorption && (blocks = absorb(model, blocks))
    adj = conflict_matrix(model, blocks, cache; separate = f.separate)
    t = @elapsed (cols, capped) = min_colourings(adj; cap, maxcount)
    return ConflictGraph(f, blocks, edges_of(adj), cols, capped, t)
end

"""
    build_candidates(model; ncol, composition, dense_max, cap, grouping, colour_max, device = :cpu, nblocks = 1)

All candidates, in the order of the list: the standard candidates first, then the
conflict families of `grouping` in the order of `CONFLICT_FAMILIES`, the dense
candidate last. Returns the candidates and the graphs.
"""
function build_candidates(model::quHamiltonian; ncol::Int, composition::Symbol, dense_max::Int, cap::Real,
                          grouping::Symbol = :support, colour_max::Integer = 2000, device::Symbol = :cpu,
                          nblocks::Integer = 1)
    families = conflict_families(grouping)
    r = nsubsteps(composition)
    n = dimension(model)
    graphs = ConflictGraph[]
    cands = Candidate[]
    g, fixed = standard_graph(model, cap; by_drift = grouping === :drift, maxcount = colour_max)
    push!(graphs, g)
    for (ic, col) in enumerate(g.colourings)
        push!(cands, make_candidate(g.family, 1, ic, vcat(fixed, classes_of(g.blocks, col)), r, n, ncol))
    end
    cache = Dict{Tuple{Int,Int},Bool}()
    for f in families
        g = conflict_graph(model, f, cap, cache; maxcount = colour_max)
        push!(graphs, g)
        for (ic, col) in enumerate(g.colourings)
            push!(cands, make_candidate(f, length(graphs), ic, classes_of(g.blocks, col), r, n, ncol))
        end
    end
    if n <= dense_max
        b = make_block(model, 1:length(model.dims), 1:nterms(model))
        dense = Block(b.sites, b.terms, b.drift, false, n)   # the whole H(u_j, v) as one gate, D = n
        push!(cands, make_candidate(Family(:dense, false, false, false), 0, 0, [Block[dense]], r, n, ncol; device, nblocks))
    end
    return cands, graphs
end

"""Key of a layout up to the order of its classes: the set of its classes, each the set of its blocks."""
layout_key(c::Candidate) = Set(Set(C) for C in c.classes)
