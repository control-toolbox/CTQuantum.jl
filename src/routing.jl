# The call of `solve` and `autotune`, in the form of OptimalControl.jl: the method given by symbols, the options of the
# solver among the others, the aliases of the names, and `route_to`. `_route` turns such a call into the options of
# `option_table()`, before anything is computed: the rest of the package sees `solver`, `device`, `madnlp_options`,
# `ipopt_options`, `u0` and `v0` only.

const _SOLVERS = (:madnlp, :ipopt)
const _DEVICES = (:cpu, :gpu)
const _SHOOTING_ONLY = "quOC has one discretisation, direct shooting, and one modeller, NLPModels: there is nothing to choose; " *
                       "the discretisation is set by the options N, substeps and composition of solve"
_solver_name(s::Symbol) = s === :madnlp ? "MadNLP" : "Ipopt"
_solver_key(s::Symbol) = s === :madnlp ? :madnlp_options : :ipopt_options

# an option given by its name or by an alias, taken out of `kw`: (given, value)
function _take!(kw::AbstractDict, names::Symbol...)
    given = filter(k -> haskey(kw, k), names)
    length(given) > 1 && throw(ArgumentError("$(join(given, " and ")) are the same option: give one of them"))
    return isempty(given) ? (false, nothing) : (true, pop!(kw, only(given)))
end

# the solver or the device, by a symbol of the description or by its keyword
function _token!(kw::AbstractDict, description, choices, name::Symbol)
    given = unique(filter(in(choices), description))
    isempty(given) && return nothing
    length(given) == 1 || throw(ArgumentError("give one $name, not $(join(repr.(given), " and "))"))
    haskey(kw, name) && kw[name] !== only(given) &&
        throw(ArgumentError("the $name is given twice: $(repr(only(given))), and $name = $(repr(kw[name]))"))
    kw[name] = only(given)
    return nothing
end

function _check_description(description)
    for s in description
        s in _SOLVERS || s in _DEVICES || throw(ArgumentError(
            s in (:collocation, :adnlp, :exa) ? "$(repr(s)): $_SHOOTING_ONLY" :
            "$(repr(s)) is not known; the symbols are $(join(repr.((_SOLVERS..., _DEVICES...)), ", "))"))
    end
    return nothing
end

# the start `init`: a NamedTuple (; u, v), or a solution, whose controls are put on the grid of N intervals
function _init(init, N::Integer)
    (init === nothing || init === ()) && return (;)
    if init isa OCM.Solution
        _, U, v = _solved_controls(init)
        return isempty(v) ? (; u0 = _regrid(U, N)) : (; u0 = _regrid(U, N), v0 = v)
    end
    init isa NamedTuple || throw(ArgumentError("init must be (u = ..., v = ...), or a solution, got $(typeof(init))"))
    start = Pair{Symbol,Any}[]
    kw = Dict{Symbol,Any}(pairs(init))
    for (names, option) in (((:u, :control), :u0), ((:v, :variable), :v0))
        given, x = _take!(kw, names...)
        given && push!(start, option => x)
    end
    isempty(kw) || throw(ArgumentError("init: $(join(sort!(collect(keys(kw))), ", ")) not known; the start is made of u, the controls, " *
                                       "and v, the variable: the state follows from them"))
    return (; start...)
end
# controls constant on M intervals, as controls constant on N intervals of the same duration: the mean on each of them,
# which stays inside the bounds
function _regrid(U::AbstractMatrix, N::Integer)
    M = size(U, 2)
    (M == N || M == 0 || N < 1) && return U
    W = zeros(size(U, 1), N)
    for j in 1:N, i in fld((j - 1) * M, N) + 1:cld(j * M, N)
        w = min(i * N, j * M) - max((i - 1) * N, (j - 1) * M)     # the overlap, in units of 1 / (M N)
        @views W[:, j] .+= (w / M) .* U[:, i]
    end
    return W
end

# a value of route_to(solver = value): it must name the solver of the call. `bypass` is accepted and changes nothing: the
# names and the values are checked with the solver itself, so that there is no undeclared option to let through
_unwrap(x) = x isa BypassValue ? x.value : x
function _routed(k::Symbol, x::RoutedOption, solver::Symbol)
    keys(x) == (solver,) || throw(ArgumentError("$k = route_to(...): the target must be the solver of this call, $(repr(solver)), " *
                                                "got $(join(repr.(keys(x)), ", "))"))
    return _unwrap(x[solver])
end

# the options of the solver given among the others, added to those of madnlp_options or ipopt_options, and checked
function _solver_options(solver::Symbol, flat, nested)
    key = _solver_key(solver)
    nested === nothing || nested isa Union{NamedTuple,AbstractDict} || return nested           # an error of solve_options
    given = nested === nothing ? Dict{Symbol,Any}() : Dict{Symbol,Any}(Symbol(k) => x for (k, x) in pairs(nested))
    for (k, _) in flat
        haskey(given, k) && throw(ArgumentError("$k is given twice: as an option of solve, and in $key"))
    end
    all = merge((; given...), (; flat...))
    near(k) = (n = [string(o) for o in (:N, fieldnames(SolveOptions)...) if _near_key(string(k), string(o))];
               isempty(n) ? "." : "; did you mean $(join(n, ", "))?")
    try
        d = _passthrough(all, key, solver_reserved_options(solver))
        if !_solver_loaded(Val(solver))
            k, package = first(first(flat)), _SOLVER_PACKAGE[solver]
            throw(ArgumentError("unknown option `$k` of solve$(near(k)) If it is an option of $(_solver_name(solver)), it needs the package " *
                                "$package, which is not loaded: add `using $package`"))
        end
        _check_solver_keys(Val(solver), solver === :ipopt ? _check_ipopt_values(d) : d)
    catch e
        e isa ArgumentError || rethrow()
        # the option at fault, when it is one of those given to solve: the message is about solve, and a name that the
        # solver does not know is compared with the options of quOC as well
        bad = startswith(e.msg, "$key: ") ? findfirst(p -> occursin("`$(first(p))`", e.msg), flat) : nothing
        bad === nothing && rethrow()
        k, text = first(flat[bad]), chopprefix(e.msg, "$key: ")
        occursin(r"is not an option of MadNLP|not a valid option", text) || throw(ArgumentError(text))
        throw(ArgumentError("unknown option `$k` of solve$(near(k)) Not an option of $(_solver_name(solver)) either: $text"))
    end
    return all
end

# The explicit mode: the solver and its options in one object, `solver = quOC.Ipopt(...)`, as in OptimalControl.jl. The object
# holds the options given and no default: those of quOC apply. Not exported, since the packages of the solvers have the names
abstract type _Solver end
struct MadNLP <: _Solver
    options::NamedTuple
    MadNLP(; options...) = new(_object_options(:madnlp, options))
end
struct Ipopt <: _Solver
    options::NamedTuple
    Ipopt(; options...) = new(_object_options(:ipopt, options))
end
_symbol(::MadNLP) = :madnlp
_symbol(::Ipopt) = :ipopt
Base.show(io::IO, s::_Solver) = print(io, "quOC.", nameof(typeof(s)), "(", join(("$k = $(repr(x))" for (k, x) in pairs(s.options)), ", "), ")")

"""
    quOC.MadNLP(; options...)
    quOC.Ipopt(; options...)

A solver with its options, given as `solve(qu; solver = quOC.Ipopt(mu_strategy = "adaptive", max_iter = 500))`, and used in as
many solves as needed. The options are those of the group "NLP solver" of `option_table()`, `print_level`, and those of the
solver itself; they are checked here when the package of the solver is loaded, and otherwise by `solve`. An option that is not given has the
default of quOC. The same option in the object and in `solve` is an error. The two names are not exported.
"""
MadNLP, Ipopt

const _OBJECT_OPTIONS = Tuple(s.name for s in OPTION_SPECS if s.group == "NLP solver" &&
                              !(s.name in (:solver, :madnlp_options, :ipopt_options)))
function _object_options(solver::Symbol, options)
    for k in keys(options)
        k in _OBJECT_OPTIONS || k in (:print_level, :callback) || !(k in fieldnames(SolveOptions) || k in (:N, :grid_size, :init, :initial_guess, :show_trace)) ||
            throw(ArgumentError("$k is not an option of the solver: give it to solve"))
    end
    # the names and the values, by the route of the call of `solve`
    if _solver_loaded(Val(solver))
        _, o = _route((solver,), pairs(_for_solver(solver, NamedTuple(options))))
        solve_options(; o...)
    end
    return NamedTuple(options)
end
# `callback`, in an object, is that of the solver: in madnlp_options, so that the one of quOC can be given to solve as well
function _for_solver(solver::Symbol, o::NamedTuple)
    haskey(o, :callback) || return o
    x = o.callback isa RoutedOption ? _routed(:callback, o.callback, solver) : _unwrap(o.callback)
    return merge(Base.structdiff(o, NamedTuple{(:callback,)}), NamedTuple{(_solver_key(solver),)}(((; callback = x),)))
end

# a solver given as an object: its symbol, and its options among those of the call
function _open_solver!(kw::AbstractDict, order)
    s = get(kw, :solver, :madnlp)
    s isa Union{Symbol,AbstractString} && return order
    s isa _Solver || throw(ArgumentError("solver must be :madnlp, :ipopt, quOC.MadNLP(...) or quOC.Ipopt(...), got a value of type $(typeof(s))" *
                                         " (the solvers of OptimalControl.jl have its defaults, not those of quOC)"))
    kw[:solver] = _symbol(s)
    options = _for_solver(_symbol(s), s.options)
    key = _solver_key(_symbol(s))
    for (k, x) in pairs(options)
        if k === key && get(kw, key, nothing) isa Union{NamedTuple,AbstractDict}     # the callback of the object, and the options given
            given = Dict{Symbol,Any}(Symbol(n) => y for (n, y) in pairs(kw[key]))
            haskey(given, :callback) && throw(ArgumentError("callback is given twice: in $key, and in solver = $s"))
            kw[key] = merge((; given...), x)
            continue
        end
        haskey(kw, k) && throw(ArgumentError("$k is given twice: as an option of solve, and in solver = $s"))
        kw[k] = x
    end
    return union(order, keys(options))
end

"""
The call `solve(qu, description...; options...)` as `(N, options)`, with the options of `option_table()` only.

A name of `option_table()` is an option of quOC; any other name is an option of the solver. Two names are both:
`callback` is that of quOC (MadNLP's own is given in `madnlp_options`, or by `route_to`), and `linear_solver` is that of
Ipopt when Ipopt is the solver and the value is a string.
"""
function _route(description::Tuple{Vararg{Symbol}}, options)
    _check_description(description)
    kw = Dict{Symbol,Any}(pairs(options))
    order = collect(keys(options))
    for k in order
        startswith(string(k), "_") && throw(ArgumentError("unknown option $k: option_table() lists the options"))
        k in (:discretizer, :modeler) && throw(ArgumentError("$k: $_SHOOTING_ONLY"))
    end
    order = _open_solver!(kw, order)
    _token!(kw, description, _SOLVERS, :solver)
    _token!(kw, description, _DEVICES, :device)
    given, N = _take!(kw, :N, :grid_size)
    given || (N = DEFAULT_N)
    N isa Integer && !(N isa Bool) || throw(ArgumentError("N must be an integer, got $(repr(N))"))
    shown, display = _take!(kw, :display, :show_trace)
    shown && (kw[:display] = display)
    _, init = _take!(kw, :initial_guess, :init)
    start = _init(init, N)
    for k in keys(start)
        haskey(kw, k) && throw(ArgumentError("the start is given twice: by init, and by $k"))
    end
    solver = get(kw, :solver, :madnlp)
    own, flat = Pair{Symbol,Any}[], Pair{Symbol,Any}[]
    for k in union(order, (:solver, :device, :display))                # in the order given
        haskey(kw, k) || continue
        x = kw[k]
        mine = k in fieldnames(SolveOptions)
        if x isa Union{RoutedOption,BypassValue}
            solver in _SOLVERS || throw(ArgumentError("solver must be :madnlp or :ipopt, got $(repr(solver))"))
            # an option that quOC sets in the solver is that of quOC, any other one goes to the solver
            mine &= x isa BypassValue || haskey(solver_reserved_options(solver), k)
            x = x isa RoutedOption ? _routed(k, x, solver) : _unwrap(x)
        end
        solver === :ipopt && k === :linear_solver && x isa AbstractString && (mine = false)
        k === :print_level && x isa Enum && (x = Int(string(x) in ("TRACE", "DEBUG", "INFO")))    # a level of MadNLP
        push!(mine ? own : flat, k => x)
    end
    append!(own, pairs(start))
    if !isempty(flat)
        solver in _SOLVERS || throw(ArgumentError("solver must be :madnlp or :ipopt, got $(repr(solver))"))
        key = _solver_key(solver)
        nested = findfirst(p -> first(p) === key, own)
        x = _solver_options(solver, flat, nested === nothing ? nothing : last(own[nested]))
        nested === nothing ? push!(own, key => x) : (own[nested] = key => x)
    end
    return N, (; own...)
end
