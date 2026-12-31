# The option `display`: the configuration of a solve, printed before it, then a line before each run of the solver, and one
# for each start tried. Only the outermost `solve` displays: `solve_problem`, which the tests and the benchmarks call, prints
# nothing unless it is given `_log`. What is printed is known before the solve, so that the display costs no computation.

# what `solve` gives to display its runs: the sign of the cost (-1 when it is maximised); the clock of a solve carries it to its
# inner solves, when the runs are displayed (print_level > 0)
_shown_log(clock) = clock isa NamedTuple ? get(clock, :log, nothing) : nothing
_quiet(clock) = clock isa NamedTuple ? merge(clock, (; log = nothing)) : clock
# whether the solver prints its own log
_solver_prints(o::SolveOptions, clock) = _shown_log(clock) !== nothing && o.print_level > 0
# a line before a run
_say(clock, text) = (_shown_log(clock) === nothing || (println("\n▫ ", text); flush(stdout)); nothing)
_say_cost(clock, g) = string(round(_shown_log(clock).sign * g; sigdigits = 4))

# the line of a start tried by multistart, or by the retry
function _say_probe(clock, r, k, n, seed)
    _shown_log(clock) === nothing && return nothing
    println("   start ", k, " of ", n, " (seed ", seed, "): cost ", _say_cost(clock, r.g), ", ", r.status, ", ", r.total_iterations, " iterations")
    flush(stdout)
end

# the configuration, in the form of OptimalControl.jl: the method, then the options given and the main choices of `:auto`
const _DISPLAY_SHOOTING = (:composition, :substeps)
function _display_configuration(prob::quProblem, o::SolveOptions, explicit, log)
    solver, device = _solver_name(o.solver), o.device
    println("▫ This is quOC ", pkgversion(CTQuantum), ", solving with: direct shooting → NLPModels → ", solver, " (", device, ")\n")
    # the target in the sign of the model
    value(k) = k === :g_target && o.g_target !== nothing ? log.sign * o.g_target : getfield(o, k)
    given(groups) = [string(s.name, " = ", _shown(value(s.name))) for s in OPTION_SPECS
                     if s.group in groups && s.name in explicit && !(s.name in (:solver, :device, :madnlp_options, :ipopt_options)) &&
                        getfield(o, s.name) !== :auto]
    shooting = ["N = $(prob.N)"; given(("discretisation", "device/kernels", "start", "robustness"))]
    any(startswith("substeps"), shooting) || push!(shooting, "substeps = :auto")
    auto = String[]
    if o.solver === :madnlp
        first_barrier = o.multistart > 1 ? _second_barrier(o) : _barrier(prob, o)
        o.barrier === :auto && push!(auto, "barrier = $(repr(first_barrier)) [auto]")
        o.linear_solver === :auto && push!(auto, "linear_solver = $(repr(_linear_solver(o))) [auto]")
    end
    nested = o.solver === :madnlp ? o.madnlp_options : o.ipopt_options
    options = [given(("NLP solver",)); nested === nothing ? String[] : [string(k, " = ", _shown(x)) for (k, x) in pairs(nested)]; auto]
    println("  📦 Configuration:")
    println("   ├─ Discretizer: direct shooting (", join(shooting, ", "), ")")
    println("   ├─ Modeler: NLPModels (dimension ", dimension(prob.model), ", ", prob.model.m, " control(s), ", prob.model.q, " variable(s))")
    println("   └─ Solver: ", solver, isempty(options) ? "" : " (" * join(options, ", ") * ")")
    log.sign < 0 && println("\n  The cost is maximised: the log of the solver shows its opposite.")
    println()
    flush(stdout)
    return nothing
end
_shown(x) = x isa Union{Number,Symbol,AbstractString,Nothing} || x isa AbstractVector && length(x) <= 4 ? repr(x) :
            x isa AbstractArray ? join(size(x), "×") * " array" : x isa Function ? "a function" : first(repr(x), 40)
