# The figures of a result: the controls, at most four on each, and for the examples whose pairs of controls are limited by a
# disk, the amplitude of each pair, the square root of u₁² + u₂², with its limit.
include(joinpath(@__DIR__, "..", "plots.jl"))
const LIMITS = Dict("two-spins" => 1.0, "cavity" => 1.0, "multi-nvc" => 0.5, "minimum-time" => 1.0, "ground-state" => 1.0, "ground-state-ten" => 1.0, "minimum-time-eight" => 1.0)
amplitudes(u) = [hypot(u[2a-1, j], u[2a, j]) for a in 1:size(u, 1)÷2, j in axes(u, 2)]

# `file` is the path without its end, NAME-DEVICE; `t` has the N + 1 times of the grid, `u` is m × N
function figures(file, name, t, u)
    for (k, I) in enumerate(Iterators.partition(axes(u, 1), 4))
        svg_plot("$file-$k.svg", [("u$i", t, u[i, :], true) for i in I]; title = "Controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))
    end
    haskey(LIMITS, name) || return
    r, limit = amplitudes(u), LIMITS[name]
    svg_plot("$file-amplitude.svg", [(size(r, 1) == 1 ? "|u|" : "spin $a", t, r[a, :], true) for a in axes(r, 1)];
             title = "Amplitude of the controls", xlabel = "t", ylabel = "|u|", ylims = (0, 1.2limit), limit)
end

# the table [amplitude] of the result: its limit, its extreme values, and the share of the values within 1 % of the limit
function amplitude_table(name, u)
    haskey(LIMITS, name) || return ""
    r, limit = amplitudes(u), LIMITS[name]
    return @sprintf("\n[amplitude]\nlimit = %.4f\nmin = %.4f\nmax = %.4f\nactive = %.4f\n", limit, extrema(r)..., count(>=(0.99limit), r) / length(r))
end
