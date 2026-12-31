"""Plots extension of CTQuantum: `plot(sol)` and `plot!(sol)` for a solution of `solve`. The figure is made by
`src/plotting.jl`, and drawn by CTBase."""
module CTQuantumPlotsExt

using CTBase: Plotting
using CTQuantum: CTQuantum, QuantumSolution
using Plots: Plots

"""
    plot(sol, description...; layout = :split, control = :components, time = :default, levels = :auto, columns = :auto, ...)
    plot!([p,] sol, description...; ...)

The figure of a solution of a quantum problem, with Plots or Makie. `plot!` adds the curves to the figure `p`, or to the
current one, for instance to compare two solutions of the same problem.

`description` is what to draw, the controls by default:

- `:control`: the controls, constant on each interval, with their bounds;
- `:state`: the populations, the squared moduli of the entries of the state: one cell per initial state, with a curve per
  level. The state is not stored: this propagates it;
- `:costate`: the squared moduli of the entries of the costate, in the same way;
- `:path`: the constraints on the control, with their bounds;
- `:dual`: the multipliers of these constraints, and those of the bounds on the control.

The keywords:

- `layout`: `:split`, one cell per control, or `:group`, one cell for all, without `:path` and `:dual`. The bounds are then
  drawn when they are the same for all the controls;
- `control`: `:components`, `:norm`, the Euclidean norm of all the controls, or `:all`, both;
- `time`: `:default`, or `:normalize` for a time in [0, 1];
- `levels`, `columns`: the indices of the populations to draw, rows and columns of the state: a number, a vector or a range,
  or `:` for all of them. They are needed above $(CTQuantum._MAX_LEVELS) levels or $(CTQuantum._MAX_COLUMNS) columns;
- `state_style`, `costate_style`, `control_style`, `path_style`, `dual_style`, and for the lines `control_bounds_style`,
  `path_bounds_style`, `time_style`: attributes, as `(color = :red, linewidth = 1)`, or `:none` to draw nothing;
- `size`, `color`, and the other attributes of the backend, for all the curves.
"""
function Plots.plot(sol::QuantumSolution, description::Symbol...; kwargs...)
    figure, backend = CTQuantum._split_keywords(kwargs)
    fig = CTQuantum.build_figure(sol, description...; figure...)
    return fig === nothing ? Plots.plot() : Plotting.render(Plotting.PlotsBackend(), fig; backend...)
end

function Plots.plot!(p::Plots.Plot, sol::QuantumSolution, description::Symbol...; kwargs...)
    figure, backend = CTQuantum._split_keywords(kwargs)
    fig = CTQuantum.build_figure(sol, description...; figure...)
    fig === nothing && return p
    isempty(p.series_list) || return Plotting.render!(Plotting.PlotsBackend(), p, fig; backend...)
    # an empty plot has no cell to draw in: it takes the content of a new one
    new = Plotting.render(Plotting.PlotsBackend(), fig; backend...)
    foreach(k -> setfield!(p, k, getfield(new, k)), fieldnames(typeof(p)))
    return p
end
Plots.plot!(sol::QuantumSolution, description::Symbol...; kwargs...) = Plots.plot!(Plots.current(), sol, description...; kwargs...)

end
