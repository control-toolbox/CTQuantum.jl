# The figure of a solution, with the plotting API of OptimalControl.jl, on `CTBase.Plotting`: what to draw, without a
# backend. The extensions for Plots and Makie only render it. Nothing here is exported.

using CTBase: Plotting, Exceptions

"""
    QuantumSolution

A solution given by `solve`: that of a quantum model, whose state is a `PropagatedTrajectory`. The methods of `plot` are for
this type. The state is what makes it a type of CTQuantum: the model and `Solution` are of OptimalControlModels.
"""
const QuantumSolution = OCM.Solution{<:quModel,<:PropagatedTrajectory}

# above these numbers, the populations to draw are to be chosen
const _MAX_LEVELS, _MAX_COLUMNS = 8, 4

# the keywords of `plot` for `build_figure`; the others are for the backend
const _FIGURE_KEYWORDS = (:layout, :control, :time, :levels, :columns, :state_style, :costate_style, :control_style, :path_style,
                          :dual_style, :time_style, :control_bounds_style, :path_bounds_style, :size)

const _PLOT_GROUPS = Dict(:state => :state, :states => :state, :costate => :costate, :costates => :costate,
                          :control => :control, :controls => :control, :path => :path, :constraint => :path,
                          :constraints => :path, :cons => :path, :dual => :dual, :duals => :dual)

const _CURVE = (; linewidth = 2)
const _STEPS = (; linewidth = 2, seriestype = :steppost)
const _BOUND = (; color = Plotting.COLORS.bound, linewidth = 1, z_order = :back, label = "")
const _TIME = (; color = Plotting.COLORS.time, linestyle = :dash, linewidth = 1, z_order = :back, label = "")

const _Style = Union{NamedTuple,Symbol}

function _check_choice(name, x, choices)
    x in choices && return
    throw(Exceptions.IncorrectArgument("invalid value of the keyword $name of plot"; got = "$name = $(repr(x))",
                                       expected = join(repr.(choices), ", "), context = "plot of a quantum solution"))
end
function _check_style(name, s)
    s isa NamedTuple || _check_choice(name, s, (:none,))
end

"""
    build_figure(sol, description...; layout = :split, control = :components, time = :default, levels = :auto, columns = :auto,
                 size = nothing, styles...) -> CTBase.Plotting.Figure or nothing

The figure of `plot(sol, description...; ...)`, for any backend; `nothing` when there is nothing to draw. Without a
description, the controls only: the state and the costate are propagated when they are read, and only `:state` and `:costate`
read them, one instant at a time. All the arguments are checked before.
"""
function build_figure(sol::QuantumSolution, description::Symbol...; layout::Symbol = :split, control::Symbol = :components,
                      time::Symbol = :default, levels = :auto, columns = :auto, size = nothing,
                      state_style::_Style = (;), costate_style::_Style = (;), control_style::_Style = (;),
                      path_style::_Style = (;), dual_style::_Style = (;), time_style::_Style = (;),
                      control_bounds_style::_Style = (;), path_bounds_style::_Style = (;))
    qu = OCM.model(sol)
    _check_choice(:layout, layout, (:split, :group))
    _check_choice(:control, control, (:components, :norm, :all))
    _check_choice(:time, time, (:default, :normalize, :normalise))
    for (k, s) in pairs((; state_style, costate_style, control_style, path_style, dual_style, time_style, control_bounds_style,
                         path_bounds_style))
        _check_style(k, s)
    end
    for d in description
        haskey(_PLOT_GROUPS, d) ||
            throw(Exceptions.IncorrectArgument("unknown group of curves"; got = repr(d),
                                               expected = ":control, :state, :costate, :path or :dual",
                                               context = "plot of a quantum solution"))
    end
    asked = isempty(description) ? [:control] : [_PLOT_GROUPS[d] for d in description]
    drawn(group, style) = group in asked && style !== :none
    shown = [(group, style) for (group, style) in ((:state, state_style), (:costate, costate_style)) if drawn(group, style)]
    lev, col = isempty(shown) ? (Int[], Int[]) : _chosen_populations(qu, levels, columns)

    T = OCM.time_grid(sol)
    t0, tf = time === :default ? (T[1], T[end]) : (0.0, 1.0)
    vlines = time_style === :none ? Plotting.VLine[] : [Plotting.VLine(t; style = merge(_TIME, time_style)) for t in (t0, tf)]
    axis = OCM.time_name(qu) * (time === :default ? "" : time === :normalize ? " (normalized)" : " (normalised)")
    cell(p; layout = layout, name = axis, hlines = Vector{Plotting.HLine}[]) =
        Plotting.lower(p; layout, time, time_name = name, vlines, hlines)

    # one cell per initial state, with a curve per level
    populations = map(shown) do (group, style)
        P = _populations(group === :state ? OCM.state(sol) : OCM.costate(sol), T, lev, col)
        origins = _column_names(qu, col)
        cells = [cell(Plotting.Panel(T, P[:, :, j]; title = string(group, origins[j]), labels = _kets(qu, lev), style,
                                     defaults = _CURVE); layout = :group, name = j == length(col) ? axis : "")
                 for j in eachindex(col)]
        _stack(cells)
    end
    blocks = Plotting.AbstractLayoutNode[]
    m = OCM.control_dimension(qu)
    controls = drawn(:control, control_style) && m > 0 ? _control_panels(sol, T, control, control_style, layout) : Plotting.Panel[]
    boxes = control === :norm || control_bounds_style === :none ? Vector{Plotting.HLine}[] : _control_bounds(qu, control_bounds_style)
    if layout === :group
        # bounds that differ would not say which curve they are for
        same = !isempty(boxes) && !isempty(boxes[1]) && allequal([[l.value for l in b] for b in boxes])
        append!(blocks, populations)
        for (k, p) in enumerate(controls)
            push!(blocks, cell(p; hlines = k == 1 && same ? boxes[1:1] : Vector{Plotting.HLine}[]))
        end
        isempty(blocks) && return nothing
        root = length(blocks) == 1 ? blocks[1] : Plotting.Paired(blocks)
    else
        isempty(populations) || push!(blocks, _side_by_side(populations))
        append!(blocks, [cell(p; hlines = boxes) for p in controls])
        append!(blocks, _constraint_blocks(sol, T, drawn(:path, path_style), drawn(:dual, dual_style), axis, cell;
                                           path_style, dual_style, path_bounds_style, control_bounds_style))
        isempty(blocks) && return nothing
        root = _stack(blocks)
    end
    return Plotting.Figure(root; size)
end

_nodes(x) = collect(Plotting.AbstractLayoutNode, x)
_stack(x) = length(x) == 1 ? x[1] : Plotting.Stacked(_nodes(x))
_side_by_side(x) = length(x) == 1 ? x[1] : Plotting.Paired(_nodes(x))

# the keywords of `plot`, separated: those of the figure, those of the backend
function _split_keywords(kwargs)
    figure = (; (k => v for (k, v) in pairs(kwargs) if k in _FIGURE_KEYWORDS)...)
    return figure, (; (k => v for (k, v) in pairs(kwargs) if !(k in _FIGURE_KEYWORDS))...)
end

# `plot!` adds the curves cell by cell: the figure must have `n` cells, those of `fig`. Checked before anything is drawn
function _check_cells(fig, n)
    k = length(Plotting.leaves(fig.root))
    n == k && return
    throw(Exceptions.IncorrectArgument("the figure does not have the cells of the solution to add"; got = "a figure with $n cell(s)",
                                       expected = "$k cell(s)", suggestion = "give plot! the description and the layout with which the figure was made",
                                       context = "plot! of a quantum solution"))
end

# ---------------------------------------------------------------------------------
# Populations

# the rows and the columns of the state to draw
function _chosen_populations(qu, levels, columns)
    n, k = prod(OCMQuantum.site_dimensions(qu)), OCMQuantum.state_count(qu)
    return _chosen(:levels, levels, n, _MAX_LEVELS), _chosen(:columns, columns, k, _MAX_COLUMNS)
end
function _chosen(name, x, n, most)
    if x === :auto
        n <= most && return collect(1:n)
        throw(Exceptions.IncorrectArgument("the state has $n $name, too many to draw them all by default"; got = "$name = :auto",
                                           expected = "the $name to draw, between 1 and $n",
                                           suggestion = "add the keyword $name, for example $name = 1:$most",
                                           context = "plot of a quantum solution"))
    end
    i = x === Colon() ? collect(1:n) : x isa Integer ? [Int(x)] : x isa AbstractVector{<:Integer} ? collect(Int, x) : Int[]
    !isempty(i) && all(in(1:n), i) && allunique(i) && return i
    throw(Exceptions.IncorrectArgument("invalid $name"; got = "$name = $(repr(x))",
                                       expected = "distinct indices between 1 and $n, or `:` for all of them",
                                       context = "plot of a quantum solution"))
end

# |x_ij(t)|², instants × levels × columns: only the entries drawn are kept, from one value of the trajectory at a time
function _populations(X, T, levels, columns)
    P = Array{Float64}(undef, length(T), length(levels), length(columns))
    for (l, t) in enumerate(T)
        Q = X(t)
        for (j, c) in enumerate(columns), (i, r) in enumerate(levels)
            P[l, i, j] = abs2(Q[r, c])
        end
    end
    return P
end

# the states of the basis, |01⟩ or |0,11⟩, site 1 being the slowest index
function _kets(qu, levels)
    d = OCMQuantum.site_dimensions(qu)
    digits(i) = reverse(Tuple(CartesianIndices(Tuple(reverse(d)))[i]) .- 1)
    return ["|" * join(digits(i), maximum(d) > 10 ? "," : "") * "⟩" for i in levels]
end
# the initial state of each column, by its name when it is one of the basis; nothing to say of a single state
function _column_names(qu, columns)
    OCMQuantum.state_shape(qu) === :state && return fill("", length(columns))
    E = OCMQuantum.initial_state(qu)
    return map(columns) do c
        i = findfirst(x -> abs(abs(x) - 1) <= 1e-12, view(E, :, c))
        i === nothing ? ", column $c" : ", from $(only(_kets(qu, [i])))"
    end
end

# ---------------------------------------------------------------------------------
# Controls, constraints on them, multipliers

# the values of a trajectory on the grid, instants × rows, for one row too
_on_grid(X, T) = (A = X(T); A isa AbstractVector ? reshape(A, :, 1) : permutedims(A))

function _control_panels(sol, T, control, style, layout)
    qu = OCM.model(sol)
    U = _on_grid(OCM.control(sol), T)
    norms, name = [norm(u) for u in eachrow(U)], "‖" * OCM.control_name(qu) * "‖"
    panel(A, labels, title) = Plotting.Panel(T, A; title, labels, style, defaults = _STEPS)
    components() = panel(U, OCM.control_components(qu), "control")
    control === :components && return [components()]
    control === :norm && return [panel(reshape(norms, :, 1), [name], layout === :group ? "control norm" : "control")]
    layout === :group && return [components(), panel(reshape(norms, :, 1), [name], "control norm")]
    return [panel([U norms], [OCM.control_components(qu); name], "control")]
end

# the lines of the finite bounds of a row
_bound_lines(lo, up, style) = [Plotting.HLine(b; style = merge(_BOUND, style)) for b in unique((lo, up)) if isfinite(b)]
# those of each control
function _control_bounds(qu, style)
    lines = [Plotting.HLine[] for _ in 1:OCM.control_dimension(qu)]
    b = OCM.control_constraints_box(qu)
    b === nothing && return lines
    for (i, lo, up) in zip(OCM.component_indices(b), OCM.lower_bounds(b), OCM.upper_bounds(b))
        lines[i] = _bound_lines(lo, up, style)
    end
    return lines
end

# One block per constraint at all times, its values beside its multipliers: those on the control, then its bounds. The values
# of a control are drawn with the controls, so its bounds are here only for their multipliers.
function _constraint_blocks(sol, T, path::Bool, dual::Bool, axis, cell; path_style, dual_style, path_bounds_style,
                            control_bounds_style)
    qu = OCM.model(sol)
    rows = [(kind, l) for kind in (:input, :control) for l in _constraint_labels(qu, kind) if kind === :input || dual]
    path || dual || return Plotting.AbstractLayoutNode[]
    return map(enumerate(rows)) do (k, (kind, l))
        top, name = k == 1, k == length(rows) ? axis : ""
        i = OCM.rows(OCM.constraint_block(qu, kind), l)
        unnamed = OCM.has_default_label(qu, l)
        labels = if kind === :input
            [unnamed ? "path $j" : string(l) for j in i]
        else
            names = OCM.control_components(qu)[OCM.component_indices(OCM.control_constraints_box(qu))[i]]
            [unnamed ? "box $x" : "$x ($l)" for x in names]
        end
        cells = Plotting.AbstractLayoutNode[]
        if path
            C = permutedims(OCM.infos(sol)[:constraints][l])
            lo, up = OCM.constraint_bounds(qu, l)
            style = kind === :input ? path_bounds_style : control_bounds_style
            hlines = style === :none ? Vector{Plotting.HLine}[] : [_bound_lines(lo[j], up[j], style) for j in eachindex(lo)]
            # one value per interval: the last one holds up to the final time
            push!(cells, cell(Plotting.Panel(T, [C; C[end:end, :]]; title = top ? "constraints" : "", labels, style = path_style,
                                             defaults = _STEPS); name, hlines))
        end
        if dual
            push!(cells, cell(Plotting.Panel(T, _on_grid(OCM.multiplier(sol, l), T); title = top ? "dual" : "",
                                             labels = path ? fill("", length(i)) : "dual " .* labels, style = dual_style,
                                             defaults = _STEPS); name))
        end
        _side_by_side(cells)
    end
end
