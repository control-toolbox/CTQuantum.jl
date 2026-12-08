# The report: the selection, the cost of every candidate, the classes.

function classlabel(C::Class)
    parts = String[]
    for b in C
        tag = b.diagonal ? "diag" : "D=$(b.D)"
        push!(parts, string("{", join(b.sites, ","), "}:", tag, "[", join(b.terms, ","), "]"))
    end
    kind = isdriftclass(C) ? "drift" : "control"
    return string(kind, " cost ", classcost(C), ": ", join(parts, " "))
end

function Base.show(io::IO, c::Candidate)
    print(io, familyname(c.family), ", L = ", c.L, ", class costs ", c.class_costs, ", c = ", c.c,
          ", per interval ", c.per_interval)
end

function Base.show(io::IO, ::MIME"text/plain", an::LayerAnalysis)
    sel = an.candidates[an.selected]
    println(io, "Layer analysis: n = ", an.n, ", ncol = ", an.ncol, ", composition = :", an.composition,
            " (", an.r, " substep", an.r == 1 ? "" : "s", " per interval), dense_max = ", an.dense_max,
            ", grouping = :", an.grouping)
    println(io, "  ", length(an.candidates), " candidates, ", length(distinct_layouts(an)), " distinct layouts; time ",
            round(an.time; digits = 3), " s")
    capped = [familyname(g.family) for g in an.graphs if g.capped]
    println(io, "  colouring cap reached: ", isempty(capped) ? "no" : join(capped, "; "))
    comps = an.interaction.components
    println(io, "  interaction graph: ", an.interaction.nsites, " sites, ", length(an.interaction.edges), " edges, ",
            length(comps), " component", length(comps) == 1 ? "" : "s")
    println(io, "Selected: #", an.selected, " ", sel, an.forced ? " (forced)" : "",
            an.provisional ? " (provisional: several layouts within 5 %, measured error not used yet)" : "")
    for (l, C) in enumerate(sel.classes)
        println(io, "    C", l, ": ", classlabel(C))
    end
    an.tiebreak in (:measured, :proxy) && println(io, "  selected by the ", an.tiebreak === :measured ?
                                                  "measured splitting error" : "commutator proxy")
    println(io, "Within 5 % of the minimum (one per distinct layout), with the commutator proxy",
            isempty(an.errors) ? "" : " and the measured error", ":")
    for (t, (i, p)) in enumerate(zip(an.near_minimum, an.proxy))
        println(io, "  #", i, " ", an.candidates[i], ", proxy ", round(p; sigdigits = 4),
                isempty(an.errors) ? "" : string(", error ", round(an.errors[t]; sigdigits = 4)))
    end
    println(io, "Graphs (vertices, edges, minimum colourings, time):")
    for g in an.graphs
        println(io, "  ", rpad(familyname(g.family), 50), length(g.blocks), ", ", length(g.edges), ", ",
                length(g.colourings), g.capped ? " (capped)" : "", ", ", round(g.time; digits = 3), " s")
    end
    nc = length(an.candidates)
    if nc <= 40
        println(io, "Candidates (index, family, L, class costs, c per substep, cost per interval):")
        for (i, c) in enumerate(an.candidates)
            println(io, "  ", i == an.selected ? "*" : " ", lpad(i, 4), " ", c)
        end
    else
        println(io, "Candidates: ", nc, ", too many to list; number per cost per interval (lowest 10):")
        costs = [c.per_interval for c in an.candidates]
        for v in sort(unique(costs))[1:min(end, 10)]
            println(io, "  ", lpad(v, 8), ": ", count(==(v), costs))
        end
    end
end
