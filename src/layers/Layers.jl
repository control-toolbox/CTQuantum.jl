"""
    CTQuantum.Layers

The layer analysis: blocks, the candidate layouts,
the conflict graphs and all their minimum colourings, the order of the classes,
the cost model and the selection. A simple implementation: plain backtracking,
no graph library, commutators by dense products on the union of the supports.

The measured-error tie-break needs the passes and is applied by the propagator
(`with_tiebreak`); here the candidates within five percent of the minimum are reported
with their nested-commutator proxy, and the selection is flagged provisional when they
hold more than one distinct layout.
"""
module Layers

using LinearAlgebra, Random
using ..CTQuantum: quHamiltonian, Term, nterms, dimension

export analyze_layers, LayerAnalysis

include("blocks.jl")
include("conflict.jl")
include("colouring.jl")
include("cost.jl")
include("candidates.jl")

"""
    LayerAnalysis

Result of `analyze_layers`:

- `n`, `ncol`, `composition`, `r` (substeps per interval), `dense_max`;
- `grouping`: `:drift` (no block mixes drift and control terms, except the dense
  one) or `:support` (the ten families);
- `candidates`: every candidate layout, in the order of the list (standard,
  the conflict families, dense);
- `selected`: index of the selected candidate; `forced` when chosen by `layout`;
- `provisional`: more than one distinct layout lies within five percent of the
  minimum cost per interval, so the measured-error tie-break may
  change the selection;
- `near_minimum`: the candidates within five percent, one per distinct layout
  (the first in list order), and `proxy`, the nested-commutator proxy of each;
- `tiebreak`: how the selection among the candidates within five percent was
  made: `:none` (forced, or one distinct layout in the set), `:pending`
  (provisional: `analyze_layers` alone has no passes), `:measured` (lowest measured
  splitting error) or `:proxy` (lowest commutator proxy, above
  `dense_max_verify`); `errors`, the measured errors of `near_minimum` (empty
  unless measured);
- `graphs`: the coloured graphs (standard line graph first, then the conflict
  families), with all their minimum colourings and the cap status;
- `interaction`: the interaction graph and its components;
- `time`: seconds spent in the analysis.
"""
struct LayerAnalysis
    n::Int
    ncol::Int
    composition::Symbol
    r::Int
    dense_max::Int
    grouping::Symbol
    candidates::Vector{Candidate}
    selected::Int
    forced::Bool
    provisional::Bool
    near_minimum::Vector{Int}
    proxy::Vector{Float64}
    tiebreak::Symbol
    errors::Vector{Float64}
    graphs::Vector{ConflictGraph}
    interaction::InteractionGraph
    time::Float64
end

"""
    analyze_layers(model; ncol = n, composition = :bm4, dense_max = 64,
                   grouping = :support, layout = :auto, class_order = nothing, colour_cap = 10.0,
                   colour_max = 2000, near_max = 64, device = :cpu, nblocks = nothing)

The layer analysis for `model`.

- `ncol`: number of columns (the dense cost depends on it).
- `device`, `nblocks`: where the passes run (`:cpu` with `nblocks` blocks of columns, one task each, or `:gpu`): the
  cost of the dense candidate depends on them (its host work is serial). The
  default `nblocks` is that of `threaded = :auto` with the Julia threads of the session (`pass_blocks`), as
  `Propagator` and `solve` use.
- `composition`: `:bm4` (the default, 6 pairs of sweeps per interval), `:bm6` (10), `:yoshida`
  (3) or `:strang` (1); a pair costs one Strang substep.
- `dense_max`: the dense candidate is built only when `n <= dense_max`.
- `grouping`: `:support` (the default: in the comparison of the two,
  never worse, 2 to 4 times smaller splitting error on B4 and B5(b) at equal or
  lower cost): the ten families,
  including those grouped by support only; `:drift`: blocks are grouped by support
  and drift flag in every family, so no block other than the dense one mixes drift
  and control terms.
- `layout`: `:auto` (lowest cost per interval, ties by fewer classes, then the
  standard layout, then list order; the dense candidate only when strictly
  cheaper), `:standard` (the cheapest standard candidate), `:dense`, or an index
  into `candidates`.
- `class_order`: a permutation of the classes of the selected candidate, applied to it only.
- `colour_cap`: time cap in seconds per graph; `colour_max`: the most
  minimum colourings kept per graph; either cap is reported as
  `capped` in the graphs and in the report.
- `near_max` (64; B5(a) p = 10 has 33): the most candidates within five percent kept for the tie-break (the
  cheapest, then fewer classes, then list order), since each is measured.
"""
function analyze_layers(model::quHamiltonian; ncol::Integer = dimension(model), composition::Symbol = :bm4,
                        dense_max::Integer = 64, grouping::Symbol = :support, layout = :auto, class_order = nothing, colour_cap::Real = 10.0,
                        colour_max::Integer = 2000, near_max::Integer = 64, device::Symbol = :cpu,
                        nblocks::Union{Nothing,Integer} = nothing)
    n = dimension(model)
    device in (:cpu, :gpu) || throw(ArgumentError("device must be :cpu or :gpu, got :$device"))
    nblocks = nblocks === nothing ? _auto_blocks(n, Int(ncol)) : Int(nblocks)
    1 <= ncol <= n || throw(ArgumentError("ncol must be in 1:$n"))
    t = @elapsed begin
        cands, graphs = build_candidates(model; ncol = Int(ncol), composition, dense_max = Int(dense_max), cap = colour_cap,
                                         grouping, colour_max, device, nblocks)
        sel, forced = select_candidate(cands, layout)
        if class_order !== nothing
            c = cands[sel]
            perm = collect(Int, class_order)
            sort(perm) == 1:c.L || throw(ArgumentError("class_order must be a permutation of 1:$(c.L)"))
            cands[sel] = make_candidate(c.family, c.graph, c.colouring, c.classes, nsubsteps(composition), n, Int(ncol);
                                        ordered = c.classes[perm], device, nblocks)
        end
        near = near_minimum(cands; nmax = near_max, keep = sel)
        prox = [commutator_proxy(model, cands[i]) for i in near]
        provisional = !forced && length(near) > 1
    end
    return LayerAnalysis(n, Int(ncol), composition, nsubsteps(composition), Int(dense_max), grouping, cands, sel, forced,
                         provisional, near, prox, provisional ? :pending : :none, Float64[], graphs,
                         interaction_graph(model), t)
end

"""
    with_tiebreak(an, scores, how; rtol = 1e-6, atol = 1e-12) -> LayerAnalysis

The analysis with the tie-break applied: `scores` are the measured errors
(`how = :measured`) or the proxies (`how = :proxy`) of `an.near_minimum`. The
candidates whose score is within `rtol` (relative) plus `atol` (absolute) of the
lowest are tied: layouts that differ only by commuting blocks have the same error
up to rounding, and errors at rounding level (all coefficients vanishing at the point of measure)
tie every candidate. Among them the selection is the lowest cost per interval, then fewer
classes, then list order. The selection is then no longer provisional. An analysis that is not
provisional is returned unchanged.
"""
function with_tiebreak(an::LayerAnalysis, scores::Vector{Float64}, how::Symbol; rtol::Real = 1e-6, atol::Real = 1e-12)
    an.provisional || return an
    length(scores) == length(an.near_minimum) || throw(DimensionMismatch("one score per candidate of near_minimum"))
    how in (:measured, :proxy) || throw(ArgumentError("how must be :measured or :proxy"))
    smin = minimum(scores)
    tied = [t for t in eachindex(scores) if scores[t] <= smin + rtol * abs(smin) + atol]
    key(t) = (an.candidates[an.near_minimum[t]].per_interval, an.candidates[an.near_minimum[t]].L, an.near_minimum[t])
    sel = an.near_minimum[tied[argmin(map(key, tied))]]
    return LayerAnalysis(an.n, an.ncol, an.composition, an.r, an.dense_max, an.grouping, an.candidates, sel, false,
                         false, an.near_minimum, an.proxy, how, how === :measured ? copy(scores) : Float64[],
                         an.graphs, an.interaction, an.time)
end

function select_candidate(cands::Vector{Candidate}, layout)
    if layout === :auto
        nondense = [i for i in eachindex(cands) if cands[i].family.kind !== :dense]
        key(i) = (cands[i].per_interval, cands[i].L, cands[i].family.kind === :standard ? 0 : 1, i)
        best = nondense[argmin(map(key, nondense))]
        d = findfirst(c -> c.family.kind === :dense, cands)
        if d !== nothing && cands[d].per_interval < cands[best].per_interval
            best = d
        end
        return best, false
    elseif layout === :standard
        st = [i for i in eachindex(cands) if cands[i].family.kind === :standard]
        return st[argmin([(cands[i].per_interval, i) for i in st])], true
    elseif layout === :dense
        d = findfirst(c -> c.family.kind === :dense, cands)
        d === nothing && throw(ArgumentError("no dense candidate (n > dense_max)"))
        return d, true
    elseif layout isa Integer
        1 <= layout <= length(cands) || throw(ArgumentError("layout index must be in 1:$(length(cands))"))
        return Int(layout), true
    end
    throw(ArgumentError("layout must be :auto, :standard, :dense or a candidate index"))
end

"""Candidates within five percent of the minimum cost per interval, one per distinct layout
(the first in list order); at most `nmax`, the cheapest (then fewer classes, then list
order), always with `keep`, the selected candidate. The dense candidate only when it is `keep`:
it is selected only when strictly cheaper, and it would win every tie-break by the
measured error, being exact."""
function near_minimum(cands::Vector{Candidate}; nmax::Integer = typemax(Int), keep::Integer = 0)
    cmin = minimum(c.per_interval for c in cands)
    seen = Set{Any}()
    out = Int[]
    for (i, c) in enumerate(cands)
        c.per_interval <= 1.05 * cmin || continue
        c.family.kind === :dense && i != keep && continue
        k = layout_key(c)
        k in seen && continue
        push!(seen, k); push!(out, i)
    end
    length(out) <= nmax && return out
    order = sort(out; by = i -> (cands[i].per_interval, cands[i].L, i))
    kept = order[1:nmax]
    keep in out && !(keep in kept) && (kept[end] = keep)
    return sort(kept)
end

"""
    commutator_proxy(model, cand)

The nested-commutator proxy, `Σ_{l < l'} ‖[C_l, C_{l'}]‖`, bounded by the sum
over pairs of blocks of `‖[b, b']‖` computed on the union of their supports. The
blocks are `Σ |a_k| P̂_k` with the coefficients at a fixed pseudo-random `(u, v)`.
Zero for `L = 1`.
"""
function commutator_proxy(model::quHamiltonian, cand::Candidate)
    cand.L == 1 && return 0.0
    rng = Xoshiro(0x51)
    a = abs.(model.coef(randn(rng, model.m), randn(rng, model.q)))
    blockmat(b, u) = sum(a[k] * embed_local(model.terms[k].mat, model.terms[k].sites, u, model.dims) for k in b.terms)
    s = 0.0
    for l in 1:cand.L, l2 in l+1:cand.L, b in cand.classes[l], b2 in cand.classes[l2]
        isempty(intersect(b.sites, b2.sites)) && continue
        u = sort(union(b.sites, b2.sites))
        A, B = blockmat(b, u), blockmat(b2, u)
        s += norm(A * B - B * A)
    end
    return s
end

"""Distinct candidates of the analysis, one per layout (the first in list order)."""
distinct_layouts(an::LayerAnalysis) = unique(i -> layout_key(an.candidates[i]), eachindex(an.candidates))

include("report.jl")

end # module
