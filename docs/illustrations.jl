# The illustrations of the gallery, one per example: they show the problem (the system, what is driven, what is asked),
# not its solution. `illustration(name)` is an SVG of 640 × 400, on its own dark background for both themes of the site.
module Illustrations

export illustration

const W, H = 640, 400
const ELECTRON, NUCLEUS, SPIN, DRIVE, MODE, WARN, INK, FAINT = "#ff9d3c", "#4cc3ff", "#8f8bff", "#ffe066", "#5ee6b0", "#ff6b7d", "#eef2ff", "#9fb0d8"

# texts: `_{..}` is a subscript and `^{..}` a superscript
function label(x, y, s; size = 16, fill = INK, anchor = "middle", italic = false, weight = "normal")
    s = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
    small = round(0.72size; digits = 1)
    for (mark, dy) in ("_" => 0.28size, "^" => -0.38size)
        s = replace(s, Regex("\\" * mark * "\\{([^}]*)\\}") => SubstitutionString("<tspan dy=\"$dy\" font-size=\"$small\">\\1</tspan><tspan dy=\"$(-dy)\">​</tspan>"))
    end
    style = italic ? " font-style=\"italic\" font-family=\"Georgia, 'Times New Roman', serif\"" : ""
    return "<text x=\"$x\" y=\"$y\" font-size=\"$size\" fill=\"$fill\" text-anchor=\"$anchor\" font-weight=\"$weight\"$style>$s</text>\n"
end
line(x1, y1, x2, y2; stroke = FAINT, width = 2, dash = "", marker = "", opacity = 1) =
    "<line x1=\"$x1\" y1=\"$y1\" x2=\"$x2\" y2=\"$y2\" stroke=\"$stroke\" stroke-width=\"$width\" stroke-linecap=\"round\" opacity=\"$opacity\"" *
    (isempty(dash) ? "" : " stroke-dasharray=\"$dash\"") * (isempty(marker) ? "" : " marker-end=\"url(#$marker)\"") * "/>\n"
path(d; stroke = FAINT, width = 2, fill = "none", dash = "", marker = "", opacity = 1) =
    "<path d=\"$d\" stroke=\"$stroke\" stroke-width=\"$width\" fill=\"$fill\" stroke-linecap=\"round\" stroke-linejoin=\"round\" opacity=\"$opacity\"" *
    (isempty(dash) ? "" : " stroke-dasharray=\"$dash\"") * (isempty(marker) ? "" : " marker-end=\"url(#$marker)\"") * "/>\n"
glow(x, y, r, color; opacity = 0.35) = "<circle cx=\"$x\" cy=\"$y\" r=\"$r\" fill=\"$color\" opacity=\"$opacity\" filter=\"url(#blur)\"/>\n"
poly(points) = "M" * join(("$(round(x; digits = 1)) $(round(y; digits = 1))" for (x, y) in points), " L")

# a ball of a given colour
const BALLS = Dict(ELECTRON => "electron", NUCLEUS => "nucleus", SPIN => "spin", MODE => "mode", FAINT => "atom", DRIVE => "drive", WARN => "warn")
ball(x, y, r, color; halo = true) = (halo ? glow(x, y, 1.35r, color) : "") * "<circle cx=\"$x\" cy=\"$y\" r=\"$r\" fill=\"url(#$(BALLS[color]))\"/>\n"
# a spin: a ball with its axis, at `angle` degrees from the vertical
function spin(x, y, r, color; angle = 20)
    s, c = sind(angle), cosd(angle)
    w = max(2.5, r / 8)
    tip = (x + 1.75r * s, y - 1.75r * c)
    side(k) = (tip[1] - 0.5r * s + k * 0.24r * c, tip[2] + 0.5r * c + k * 0.24r * s)
    return line(x - 1.45r * s, y + 1.45r * c, x, y; stroke = INK, width = w) * ball(x, y, r, color) *
           line(x + 0.35r * s, y - 0.35r * c, tip[1] - 0.4r * s, tip[2] + 0.4r * c; stroke = INK, width = w) *
           path(poly([tip, side(1), side(-1)]) * " Z"; fill = INK, stroke = INK, width = 1)
end
# a coupling: a wavy line
function coupling(x1, y1, x2, y2; color = MODE, width = 2.5, amplitude = 5, period = 16)
    L = hypot(x2 - x1, y2 - y1)
    ex, ey = (x2 - x1) / L, (y2 - y1) / L
    n = max(1, round(Int, L / period))
    pts = [(x1 + s * L * ex - amplitude * sinpi(2n * s) * ey, y1 + s * L * ey + amplitude * sinpi(2n * s) * ex) for s in 0:1/(16n):1]
    return path(poly(pts); stroke = color, width = 3width, opacity = 0.2) * path(poly(pts); stroke = color, width)
end
# a drive: a wave packet that ends in an arrow
function drive(x1, y1, x2, y2; amplitude = 13, cycles = 6, width = 2.5, color = DRIVE)
    L = hypot(x2 - x1, y2 - y1)
    ex, ey = (x2 - x1) / L, (y2 - y1) / L
    w(s) = amplitude * sinpi(2cycles * s) * sinpi(s)^2
    pts = [(x1 + 0.86s * L * ex - w(s) * ey, y1 + 0.86s * L * ey + w(s) * ex) for s in 0:1/(24cycles):1]
    return path(poly(pts); stroke = color, width = 3width, opacity = 0.18) * path(poly(pts); stroke = color, width) *
           line(x1 + 0.86L * ex, y1 + 0.86L * ey, x2 - 4ex, y2 - 4ey; stroke = color, width, marker = "drivehead")
end
caption(s; y = 374) = label(W / 2, y, s; size = 19, italic = true)

# the diagram of a CNOT, of width 80
cnot(x, y) = line(x, y, x + 80, y; stroke = INK) * line(x, y + 40, x + 80, y + 40; stroke = INK) * line(x + 40, y, x + 40, y + 52; stroke = INK) *
             "<circle cx=\"$(x + 40)\" cy=\"$y\" r=\"6\" fill=\"$INK\"/><circle cx=\"$(x + 40)\" cy=\"$(y + 40)\" r=\"12\" fill=\"none\" stroke=\"$INK\" stroke-width=\"2\"/>\n"
# a gate to reach: a box
gate(x, y, s; w = 62, h = 50) = "<rect x=\"$(x - w / 2)\" y=\"$(y - h / 2)\" width=\"$w\" height=\"$h\" rx=\"8\" fill=\"#1d2b57\" stroke=\"$INK\" stroke-width=\"2\"/>\n" * label(x, y + 8, s; size = 24, italic = true)

two_spins() = coupling(230, 205, 420, 205) * label(325, 180, "coupling A, B"; size = 16, fill = MODE) *
    drive(60, 70, 163, 172) * label(128, 62, "drive u_{1}, u_{2}"; fill = DRIVE, anchor = "start") *
    spin(195, 205, 36, ELECTRON; angle = 25) * spin(440, 205, 22, NUCLEUS; angle = -20) *
    label(195, 296, "electron"; fill = ELECTRON) * label(440, 296, "nucleus, not driven"; fill = NUCLEUS) *
    cnot(530, 62) * label(570, 142, "target: CNOT"; size = 14, fill = FAINT) * caption("|u(t)| ≤ 1")

function minimum_time()
    xs = (130, 320, 510)
    io = join(coupling(xs[k] + 30, 235, xs[k+1] - 30, 235) for k in 1:2)
    io *= path("M130 160 C 200 55, 440 55, 506 152"; stroke = WARN, width = 3, dash = "2 9", marker = "warnhead")
    io *= join(drive(x - 62, 318, x - 20, 262; amplitude = 8, cycles = 4, width = 2) for x in xs)
    io *= glow(130, 235, 62, WARN; opacity = 0.5) * spin(130, 235, 26, WARN; angle = 180) * spin(320, 235, 26, SPIN; angle = 0) * spin(510, 235, 26, SPIN; angle = 0)
    io *= label(130, 318, "|1⟩"; italic = true, size = 20) * label(320, 318, "|0⟩"; italic = true, size = 20) * label(510, 318, "|0⟩"; italic = true, size = 20)
    # the stopwatch
    io *= "<circle cx=\"320\" cy=\"80\" r=\"40\" fill=\"#14204a\" stroke=\"$INK\" stroke-width=\"4\"/><rect x=\"313\" y=\"24\" width=\"14\" height=\"13\" rx=\"3\" fill=\"$INK\"/>\n"
    io *= join(line(320 + 31sind(a), 80 - 31cosd(a), 320 + 35sind(a), 80 - 35cosd(a); stroke = INK) for a in 0:30:330)
    io *= path("M320 80 L320 50 A30 30 0 0 1 346 95 Z"; fill = DRIVE, stroke = "none", opacity = 0.35) * line(320, 80, 343, 93; stroke = DRIVE, width = 3)
    return io * caption("|100⟩ → |001⟩ in the shortest time t_{f}")
end

# the levels of an anharmonic oscillator in its well
function well(x, y, color; n = 3, w = 78, depth = 170, third = WARN)
    pts = [(x + w * s, y - depth * (1 - cospi(s)) / 2) for s in -0.95:0.05:0.95]
    io = path(poly(pts) ; stroke = FAINT, width = 3) * path(poly(pts) * " Z"; stroke = "none", fill = color, opacity = 0.08)
    for (k, h) in zip(0:n-1, (24, 72, 113, 147))
        c = k == 2 && third !== nothing ? third : color
        half = w * acos(1 - 2h / depth) / π - 4
        io *= line(x - half, y - h, x + half, y - h; stroke = c, width = 3.5)
    end
    return io
end
function transmons()
    io = well(190, 290, NUCLEUS) * well(450, 290, NUCLEUS) * coupling(276, 245, 372, 245) * label(324, 274, "exchange J"; fill = MODE)
    for x in (190, 450)
        io *= ball(x, 266, 9, NUCLEUS)
        io *= label(x + 56, 182, "|2⟩"; italic = true, size = 16, fill = WARN, anchor = "start")
        io *= label(x + 46, 223, "|1⟩"; italic = true, size = 16, anchor = "start") * label(x + 30, 271, "|0⟩"; italic = true, size = 16, anchor = "start")
        io *= drive(x, 52, x, 158; amplitude = 11, cycles = 5)
    end
    io *= label(212, 70, "u_{1}, u_{2}"; fill = DRIVE, anchor = "start") * label(472, 70, "u_{3}, u_{4}"; fill = DRIVE, anchor = "start")
    io *= label(320, 108, "leakage ≤ 10^{−3}"; fill = WARN) * label(190, 322, "transmon 1"; fill = NUCLEUS) * label(450, 322, "transmon 2"; fill = NUCLEUS)
    return io * caption("|00⟩ → ( |00⟩ + |11⟩ ) / √2")
end

# a piece of diamond, with the nitrogen and the vacancy
function lattice(x, y, s; nitrogen = true)
    P = Dict(k => (x + s * v[1], y + s * v[2]) for (k, v) in
             ("v" => (0, 0), "a" => (-1.0, 0.55), "b" => (1.0, 0.55), "c" => (0, -1.05), "d" => (-1.0, 1.6), "e" => (1.0, 1.6), "f" => (0, 2.1), "g" => (-1.95, 0.05),
              "h" => (1.95, 0.05), "i" => (-0.95, -1.6), "j" => (0.95, -1.6), "k" => (-1.95, -1.05), "l" => (1.95, -1.05)))
    io = ""
    for (p, q) in ("v" => "a", "v" => "b", "v" => "c", "a" => "d", "b" => "e", "d" => "f", "e" => "f", "a" => "g", "b" => "h", "c" => "i", "c" => "j", "g" => "k", "h" => "l", "k" => "i", "l" => "j")
        io *= line(P[p]..., P[q]...; stroke = "#6c7cab", width = 3, dash = p == "v" ? "3 7" : "")
    end
    for k in "abcdefghijkl"
        io *= k == 'c' && nitrogen ? ball(P["c"]..., 0.22s, SPIN; halo = false) : ball(P[string(k)]..., 0.15s, FAINT; halo = false)
    end
    return io, P
end
function nv_centre()
    io, P = lattice(330, 182, 66)
    io = "<g opacity=\"0.75\">$io</g>" * coupling(330, 182, P["g"]...) * coupling(330, 182, P["e"]...) * drive(545, 58, 368, 162)
    io *= label(P["c"][1], P["c"][2] + 6, "N"; weight = "bold") * spin(330, 182, 30, ELECTRON; angle = 15)
    io *= spin(P["g"]..., 18, NUCLEUS; angle = -25) * spin(P["e"]..., 18, NUCLEUS; angle = 35)
    io *= label(545, 46, "drive u_{1}, u_{2}"; fill = DRIVE) * label(476, 192, "electron, spin 1"; fill = ELECTRON, anchor = "start")
    io *= label(150, 234, "nucleus, spin ½"; fill = NUCLEUS) * label(430, 294, "nucleus, spin ½"; fill = NUCLEUS, anchor = "start")
    return io * gate(72, 80, "V") * label(72, 128, "target gate"; size = 14, fill = FAINT) * caption("3 × 2 × 2 = 12 dimensions")
end

# a knob, with its range and its mark
function knob(x, y, r, name, low, high, color)
    at(a, ρ) = (x + ρ * sind(a), y - ρ * cosd(a))
    io = path("M$(join(at(-130, r + 12), ' ')) A$(r + 12) $(r + 12) 0 1 1 $(join(at(130, r + 12), ' '))"; stroke = color, width = 5, opacity = 0.8)
    io *= join(line(at(a, r + 18)..., at(a, r + 24)...; stroke = FAINT) for a in -130:26:130)
    io *= "<circle cx=\"$x\" cy=\"$y\" r=\"$r\" fill=\"#22315f\" stroke=\"$INK\" stroke-width=\"2\"/>\n" * line(at(40, 0.55r)..., at(40, 0.9r)...; stroke = color, width = 5)
    return io * label(x - 3, y + 9, name; size = 28, italic = true, fill = color) * label(x - r - 4, y + r + 20, low; size = 14, anchor = "end") * label(x + r + 4, y + r + 20, high; size = 14, anchor = "start")
end
function detuning()
    io = coupling(175, 205, 85, 265) * coupling(175, 205, 275, 265) * drive(60, 62, 150, 172) * label(116, 60, "drive u_{1}, u_{2}"; fill = DRIVE, anchor = "start")
    io *= spin(175, 205, 32, ELECTRON; angle = 15) * spin(85, 265, 18, NUCLEUS; angle = -25) * spin(275, 265, 18, NUCLEUS; angle = 30)
    io *= label(228, 195, "electron"; fill = ELECTRON, anchor = "start") * label(180, 322, "two nuclei"; fill = NUCLEUS)
    io *= knob(440, 120, 40, "δ", "−0.5", "0.5", MODE) * knob(440, 268, 40, "φ", "−π", "π", WARN)
    io *= label(514, 116, "detuning"; anchor = "start", fill = MODE) * label(514, 136, "of the electron"; anchor = "start", size = 14, fill = FAINT)
    io *= label(514, 264, "phase"; anchor = "start", fill = WARN) * label(514, 284, "of the target"; anchor = "start", size = 14, fill = FAINT)
    return io * caption("controls, and two numbers to choose"; y = 380)
end

function heisenberg()
    xs = 95:150:545
    io = join(coupling(xs[k] + 28, 220, xs[k+1] - 28, 220) * label((xs[k] + xs[k+1]) / 2, 198, "XX+YY+ZZ"; size = 13, fill = MODE) for k in 1:3)
    for (k, x) in enumerate(xs)
        io *= drive(x - 45, 72, x - 14, 178; amplitude = 10, cycles = 5) * spin(x, 220, 28, SPIN; angle = (20, -25, 35, -10)[k]) * label(x - 40, 56, "u_{$(2k - 1)}, u_{$(2k)}"; size = 15, fill = DRIVE)
        io *= label(x, 298, "spin $k"; size = 15, fill = FAINT)
    end
    return io * caption("a gate V on the whole chain, dimension 2^{4} = 16"; y = 360)
end

function multi_nvc()
    io = path("M60 40 C 200 20, 440 20, 580 40 L 490 150 L 150 150 Z"; fill = DRIVE, stroke = "none", opacity = 0.10)
    io *= drive(190, 48, 190, 178) * drive(450, 48, 450, 178) * label(320, 72, "one global drive u_{1}, u_{2}"; fill = DRIVE) * label(320, 98, "|u(t)| ≤ Ω"; size = 18, italic = true, fill = DRIVE)
    io *= coupling(220, 220, 420, 220; width = 3.5, color = WARN) * label(320, 200, "A_{1} Z_{1}Z_{3}"; fill = WARN, size = 17, italic = true)
    for (x, dx, k) in ((190, -105, 1), (450, 105, 2))
        io *= coupling(x, 220, x + dx, 280) * spin(x, 220, 32, ELECTRON; angle = 18) * spin(x + dx, 280, 19, NUCLEUS; angle = -20)
        io *= label(x, 300, "electron $k"; fill = ELECTRON) * label(x + dx, 334, "nucleus $k"; fill = NUCLEUS)
    end
    return io * caption("a gate V on 3 × 2 × 3 × 2 = 36 dimensions"; y = 374)
end

function cavity()
    io = ""
    mode(s, k) = (150 + 340s, 215 + k * 44 * sinpi(3s))
    for k in (1.0, 0.5, -0.5, -1.0)
        io *= path(poly([mode(s, k) for s in 0:0.01:1]); stroke = MODE, width = abs(k) == 1 ? 3 : 1.5, opacity = abs(k) == 1 ? 0.9 : 0.45)
    end
    io *= path(poly([mode(s, 1) for s in 0:0.01:1]) * " L" * join(("$(round(x; digits = 1)) $(round(y; digits = 1))" for (x, y) in (mode(s, -1) for s in 1:-0.01:0)), " L") * " Z"; fill = MODE, stroke = "none", opacity = 0.12)
    io *= path("M150 125 Q 118 215 150 305 L 126 305 Q 92 215 126 125 Z"; fill = "url(#mirror)", stroke = INK, width = 1.5)
    io *= path("M490 125 Q 522 215 490 305 L 514 305 Q 548 215 514 125 Z"; fill = "url(#mirror)", stroke = INK, width = 1.5)
    io *= drive(320, 40, 320, 158) * glow(320, 215, 70, ELECTRON; opacity = 0.3)
    io *= "<rect x=\"278\" y=\"164\" width=\"84\" height=\"102\" rx=\"10\" fill=\"#14204a\" stroke=\"$ELECTRON\" stroke-width=\"2.5\"/>\n"
    io *= join(line(292, y, 348, y; stroke = ELECTRON, width = 3.5) for y in (252, 222, 197, 177)) * ball(320, 252, 7, ELECTRON)
    io *= label(346, 66, "drive u_{1}, u_{2}"; fill = DRIVE, anchor = "start") * label(320, 296, "transmon, 4 levels"; fill = ELECTRON) * label(214, 156, "cavity, 12 levels"; size = 14, fill = MODE)
    return io * gate(590, 84, "V") * label(590, 132, "target gate"; size = 14, fill = FAINT) * caption("4 × 12 = 48 dimensions"; y = 360)
end

function ground_state()
    f(x) = 222 - 62 * cospi((x - 60) / 130) * (1 - (x - 60) / 900) + 0.16 * (x - 60) - (x > 450 ? 0.0075 * (x - 450)^2 : 0)
    xs = 60:4:580
    pts = [(x, f(x)) for x in xs]
    low = argmax(last, pts)
    io = path(poly(pts) * " L580 345 L60 345 Z"; fill = SPIN, stroke = "none", opacity = 0.14) * path(poly(pts); stroke = SPIN, width = 3.5)
    io *= join(coupling(124 + 78(k - 1) + 17, 70, 124 + 78k - 17, 70; amplitude = 4, period = 11, width = 2) * "" for k in 1:5)
    io *= join(spin(124 + 78(k - 1), 70, 15, isodd(k) ? SPIN : NUCLEUS; angle = isodd(k) ? 0 : 180) * label(124 + 78(k - 1), 120, isodd(k) ? "|0⟩" : "|1⟩"; italic = true, size = 15) for k in 1:6)
    io *= ball(92, f(92) - 13, 12, DRIVE) * label(112, f(92) - 22, "start"; fill = DRIVE, anchor = "start")
    io *= "<circle cx=\"$(low[1])\" cy=\"$(round(low[2] - 15; digits = 1))\" r=\"12\" fill=\"none\" stroke=\"$MODE\" stroke-width=\"2.5\" stroke-dasharray=\"4 4\"/>\n" * label(low[1], low[2] + 24, "ground state?"; fill = MODE)
    io *= line(34, 345, 34, 150; stroke = FAINT, marker = "faint") * label(34, 138, "energy"; size = 14, fill = FAINT)
    return io * caption("⟨ψ(4), H_{c} ψ(4)⟩ → min"; y = 380)
end

function eight_spins()
    P = [(320 + 225 * sind(a), 330 - 190 * cosd(a)) for a in range(-78, 78; length = 8)]
    io = join(coupling(P[k]..., P[k+1]...; amplitude = 4, period = 12) for k in 1:7)
    for (k, (x, y)) in enumerate(P)
        s, c = sind(range(-78, 78; length = 8)[k]), cosd(range(-78, 78; length = 8)[k])
        x0, y0 = x + 34s, y - 34c
        io *= drive(x + 92s, y - 92c, x0, y0; amplitude = 7, cycles = 4, width = 2) * spin(x, y, 18, SPIN; angle = (15, -20, 30, -10, 20, -30, 10, -15)[k])
    end
    # the gate, as a grid
    io *= join("<rect x=\"$(272 + 12i)\" y=\"$(222 + 12j)\" width=\"10.5\" height=\"10.5\" rx=\"1.5\" fill=\"$(SPIN)\" opacity=\"$(round(0.18 + 0.75 * abs(sin(3.1i + 1.7j * (i + 1))); digits = 2))\"/>\n" for i in 0:7 for j in 0:7)
    return io * label(320, 340, "V : 256 × 256"; size = 18, italic = true) * label(320, 208, "coupling ZZ"; size = 15, fill = MODE) * label(320, 42, "16 controls"; size = 16, fill = DRIVE) * caption("a gate on eight spins"; y = 380)
end

function large_register()
    io = ""
    P = [(320 + ρ * 1.45 * sind(a), 195 - ρ * cosd(a)) for (a, ρ) in zip((38, 78, 112, 150, 205, 246, 284, 322) , (118, 128, 136, 122, 124, 138, 130, 120))]
    io *= join("<ellipse cx=\"320\" cy=\"195\" rx=\"$(1.45r)\" ry=\"$r\" fill=\"none\" stroke=\"$FAINT\" opacity=\"0.18\" stroke-width=\"1.5\"/>\n" for r in (60, 95, 130))
    io *= join(coupling(320, 195, p...; amplitude = 4, period = 13, width = 2) for p in P)
    io *= drive(320, 28, 320, 138; cycles = 5) * label(342, 40, "drive u_{1}, u_{2}"; fill = DRIVE, anchor = "start")
    io *= join(spin(p..., 14, NUCLEUS; angle = (20, -30, 40, -15, 25, -40, 10, -20)[k]) for (k, p) in enumerate(P))
    io *= spin(320, 195, 34, ELECTRON; angle = 20)
    io *= label(24, 40, "electron, spin 1"; fill = ELECTRON, anchor = "start", size = 15) * label(24, 62, "eight nuclei, spin ½"; fill = NUCLEUS, anchor = "start", size = 15)
    return io * caption("a gate V on 3 × 2^{8} = 768 dimensions"; y = 380)
end

function transmon_chain()
    xs = 80:120:560
    io = join(coupling(xs[k] + 46, 250, xs[k+1] - 46, 250; amplitude = 4, period = 12) for k in 1:4)
    for (k, x) in enumerate(xs)
        io *= well(x, 290, NUCLEUS; n = 4, w = 50, third = nothing) * ball(x, 266, 8, NUCLEUS) * drive(x, 50, x, 138; amplitude = 9, cycles = 4, width = 2)
        io *= label(x, 40, "u_{$(2k - 1)}, u_{$(2k)}"; size = 15, fill = DRIVE) * label(x, 318, "transmon $k"; size = 14, fill = NUCLEUS)
    end
    return io * label(140, 282, "J"; italic = true, fill = MODE) * caption("a gate V on 4^{5} = 1024 dimensions")
end

function hadamard()
    xs = 50:60:590
    io = join(coupling(xs[k] + 16, 190, xs[k+1] - 16, 190; amplitude = 4, period = 12) for k in 1:9)
    for (k, x) in enumerate(xs)
        io *= drive(x, 66, x, 156; amplitude = 7, cycles = 4, width = 2) * spin(x, 190, 14, SPIN; angle = (15, -20, 30, -10, 20, -30, 10, -15, 25, -25)[k])
        io *= line(x, 216, x, 254) * "<rect x=\"$(x - 18)\" y=\"254\" width=\"36\" height=\"36\" rx=\"5\" fill=\"none\" stroke=\"$INK\" stroke-width=\"2\"/>\n" * label(x, 278, "H") * line(x, 290, x, 316)
    end
    return io * label(320, 42, "20 controls"; size = 16, fill = DRIVE) * label(320, 236, "coupling ZZ"; size = 14, fill = MODE) * caption("a Hadamard gate on each of ten qubits")
end

const DRAWINGS = Dict("two-spins" => two_spins, "minimum-time" => minimum_time, "transmons" => transmons, "nv-centre" => nv_centre, "detuning" => detuning,
                      "heisenberg" => heisenberg, "multi-nvc" => multi_nvc, "cavity" => cavity, "ground-state" => ground_state, "eight-spins" => eight_spins,
                      "large-register" => large_register, "transmon-chain" => transmon_chain, "hadamard" => hadamard)

gradient(id, color) = "<radialGradient id=\"$id\" cx=\"0.35\" cy=\"0.3\" r=\"0.75\"><stop offset=\"0\" stop-color=\"#ffffff\"/><stop offset=\"0.3\" stop-color=\"$color\"/><stop offset=\"1\" stop-color=\"$color\" stop-opacity=\"0.75\"/></radialGradient>\n"
arrowhead(id, color) = "<marker id=\"$id\" viewBox=\"0 0 10 10\" refX=\"7\" refY=\"5\" markerWidth=\"5\" markerHeight=\"5\" orient=\"auto\"><path d=\"M0 0 L10 5 L0 10 Z\" fill=\"$color\"/></marker>\n"

function illustration(name)
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $W $H" width="$W" height="$H" font-family="Helvetica, Arial, 'DejaVu Sans', sans-serif">
    <defs>
    <radialGradient id="sky" cx="0.5" cy="0.45" r="0.8"><stop offset="0" stop-color="#223067"/><stop offset="1" stop-color="#0b1130"/></radialGradient>
    <linearGradient id="mirror" x1="0" x2="1"><stop offset="0" stop-color="#6f86c4"/><stop offset="1" stop-color="#c9d6ff"/></linearGradient>
    <filter id="blur" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="12"/></filter>
    $(join(gradient(id, c) for (c, id) in BALLS))$(arrowhead("drivehead", DRIVE))$(arrowhead("warnhead", WARN))$(arrowhead("faint", FAINT))</defs>
    <rect width="$W" height="$H" fill="url(#sky)"/>
    $(DRAWINGS[name]())</svg>
    """
end

end
