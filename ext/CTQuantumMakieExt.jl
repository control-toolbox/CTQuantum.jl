"""Makie extension of CTQuantum: `plot(sol)` and `plot!(sol)` for a solution of `solve`, with the arguments of the methods for
Plots. The figure is made by `src/plotting.jl`, and drawn by CTBase."""
module CTQuantumMakieExt

using CTBase: Plotting
using CTQuantum: CTQuantum, QuantumSolution
using Makie: Makie

"""
    plot(sol, description...; ...) -> Makie.Figure
    plot!([figure,] sol, description...; ...)

The figure of a solution of a quantum problem, with the arguments and the keywords of the same function for Plots.
"""
function Makie.plot(sol::QuantumSolution, description::Symbol...; kwargs...)
    figure, backend = CTQuantum._split_keywords(kwargs)
    fig = CTQuantum.build_figure(sol, description...; figure...)
    return fig === nothing ? Makie.Figure() : Plotting.render(Plotting.MakieBackend(), fig; backend...)
end

function Makie.plot!(f::Makie.Figure, sol::QuantumSolution, description::Symbol...; kwargs...)
    figure, backend = CTQuantum._split_keywords(kwargs)
    fig = CTQuantum.build_figure(sol, description...; figure...)
    fig === nothing && return f
    n = count(x -> x isa Makie.Axis, f.content)
    n == 0 || CTQuantum._check_cells(fig, n)
    return Plotting.render!(Plotting.MakieBackend(), f, fig; backend...)
end
function Makie.plot!(sol::QuantumSolution, description::Symbol...; kwargs...)
    return Makie.plot!(@something(Makie.current_figure(), Makie.Figure()), sol, description...; kwargs...)
end

end
