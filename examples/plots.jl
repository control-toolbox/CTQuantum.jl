# The plotting function of the examples.
using Printf

# A dependency-free SVG line plot: `series` are (label, x, y, stairs::Bool); `limit` is drawn as a dashed line.
function svg_plot(file, series; title = "", xlabel = "", ylabel = "", ylims = nothing, logy = false, marks = false, limit = nothing)
    W, Hh, l, r, t, b = 640, 360, 70, 150, 36, 48
    tf(y) = logy ? log10(max(y, 1e-16)) : y
    series = [(s[1], s[2], tf.(s[3]), s[4]) for s in series]
    xs = reduce(vcat, [s[2] for s in series]); ys = reduce(vcat, [s[3] for s in series])
    x0, x1 = extrema(xs)
    x0 == x1 && (x0 -= 1; x1 += 1)
    y0, y1 = ylims === nothing ? extrema(ys) : tf.(ylims)
    y0 == y1 && (y0 -= 1; y1 += 1)
    pad = 0.05 * (y1 - y0); ylims === nothing && (y0 -= pad; y1 += pad)
    X(x) = l + (x - x0) / (x1 - x0) * (W - l - r)
    Y(y) = Hh - b - (y - y0) / (y1 - y0) * (Hh - t - b)
    colours = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")
    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$Hh" font-family="sans-serif" font-size="12">""")
    println(io, """<rect width="$W" height="$Hh" fill="white"/><text x="$(W ÷ 2 - r ÷ 2)" y="20" text-anchor="middle" font-size="14">$title</text>""")
    println(io, """<rect x="$l" y="$t" width="$(W - l - r)" height="$(Hh - t - b)" fill="none" stroke="black"/>""")
    for k in 0:4
        xv = x0 + k * (x1 - x0) / 4; yv = y0 + k * (y1 - y0) / 4
        println(io, """<text x="$(X(xv))" y="$(Hh - b + 16)" text-anchor="middle">$(@sprintf("%.3g", xv))</text>""")
        println(io, """<text x="$(l - 6)" y="$(Y(yv) + 4)" text-anchor="end">$(logy ? @sprintf("1e%.3g", yv) : @sprintf("%.4g", yv))</text>""")
        println(io, """<line x1="$l" x2="$(W - r)" y1="$(Y(yv))" y2="$(Y(yv))" stroke="#ddd"/>""")
    end
    println(io, """<text x="$((W - r + l) ÷ 2)" y="$(Hh - 10)" text-anchor="middle">$xlabel</text>""")
    println(io, """<text x="16" y="$((Hh - b + t) ÷ 2)" text-anchor="middle" transform="rotate(-90 16 $((Hh - b + t) ÷ 2))">$ylabel</text>""")
    for (i, (lab, x, y, stairs)) in enumerate(series)
        c = colours[mod1(i, length(colours))]
        pts = String[]
        for j in eachindex(y)
            if stairs                                  # y[j] on [x[j], x[j+1]]
                push!(pts, "$(X(x[j])),$(Y(y[j]))", "$(X(x[j+1])),$(Y(y[j]))")
            else
                push!(pts, "$(X(x[j])),$(Y(y[j]))")
            end
        end
        println(io, """<polyline fill="none" stroke="$c" stroke-width="1.5" points="$(join(pts, " "))"/>""")
        marks && for j in eachindex(y)
            println(io, """<circle cx="$(X(x[j]))" cy="$(Y(y[j]))" r="3" fill="$c"/>""")
        end
        println(io, """<line x1="$(W - r + 10)" x2="$(W - r + 30)" y1="$(t + 14i)" y2="$(t + 14i)" stroke="$c" stroke-width="2"/>""")
        println(io, """<text x="$(W - r + 34)" y="$(t + 14i + 4)">$lab</text>""")
    end
    if limit !== nothing
        println(io, """<line x1="$l" x2="$(W - r)" y1="$(Y(tf(limit)))" y2="$(Y(tf(limit)))" stroke="black" stroke-dasharray="6 4"/>""")
        k = t + 14 * (length(series) + 1)
        println(io, """<line x1="$(W - r + 10)" x2="$(W - r + 30)" y1="$k" y2="$k" stroke="black" stroke-dasharray="6 4"/>""")
        println(io, """<text x="$(W - r + 34)" y="$(k + 4)">limit</text>""")
    end
    println(io, "</svg>")
    write(file, take!(io))
end
