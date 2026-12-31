# The options for a user agent: option_table complete and consistent with SolveOptions
# and its docstring, the checks of the new options, the passthrough options and their collisions, the resolved
# options of SolveResult and autotune (the same choices), max_time, the user callback, and the record.
using CTQuantum, Test, Random, LinearAlgebra
using CTQuantum: solve_options, SolveOptions, quProblem, GateFunctional, StateTransfer, PointCondition, propagate_exact, solve_problem
import Main.TestModels as B

function _opt_problem(; N = 20, tf = 2.0, seed = 121)
    model = B.b0()
    Us = 0.4 .* (2 .* rand(Xoshiro(seed), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Us, Float64[]).qN
    return quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
end

@testset "every exported name has a docstring that displays" begin
    # a comment or a blank line between a docstring and its function detaches it, silently
    # (Base.Docs.hasdoc needs Julia 1.11); an exported name may be documented in a submodule (analyze_layers)
    documented(s) = any(m -> haskey(Base.Docs.meta(m), Base.Docs.Binding(m, s)), (CTQuantum, CTQuantum.Layers))
    # the names of the modeller are documented there, route_to and bypass in CTBase, and quOC is the module itself
    own = setdiff(names(CTQuantum), names(CTQuantum.OCM), names(CTQuantum.OCMQuantum))
    @test filter(s -> !documented(s), setdiff(own, [:quOC, :route_to, :bypass])) == Symbol[]
end

@testset "option_table: every option, one source with SolveOptions" begin
    t = option_table()
    @test [s.name for s in t] == collect(fieldnames(SolveOptions))           # complete, in the order of the struct
    d = SolveOptions()
    for s in t
        @test isequal(s.default, getfield(d, s.name))                          # the same defaults
        @test s.group in CTQuantum.OPTION_GROUPS
        @test s.allowed isa Tuple && !isempty(s.allowed) && !isempty(s.doc)
    end
    doc = string(@doc SolveOptions)
    @test all(s -> occursin("`$(s.name)`", doc), t)                             # the docstring lists them all
    # every symbol, Bool and number of `allowed` passes the checks
    for s in t, a in s.allowed
        a isa Union{Symbol,Bool,Number} || continue
        extra = s.name === :verify ? (; substeps = 1) : (;)        # substeps = :auto needs verify
        @test solve_options(; extra..., s.name => a) isa SolveOptions
    end
    @test length(t) == 52
end

@testset "checks of the new options" begin
    for (k, bad) in ((:gpu_threads_forward, 48), (:gpu_threads_backward, 2048), (:k2a_skip_max_D, -1), (:max_time, 0.0),
                     (:max_time, -1.0), (:madnlp_options, 3), (:callback, 1))
        @test_throws ArgumentError solve_options(; k => bad)
    end
    @test solve_options(; gpu_threads_backward = 128, k2a_skip_max_D = typemax(Int), max_time = 10.0, callback = info -> false) isa SolveOptions
    # the internal settings of the GPU kernels, the dense baseline and the fallback are not options
    for k in (:forward_kernel, :forward_rows_min_D, :backward_shared_min_D, :backward_owner_min_D, :k2a_workgroup,
              :k2a_cols_per_item, :k2a_warp_kernel, :k2a_warp_threads, :k2a_warp_cols, :propagator, :fallback)
        @test_throws r"unknown option" solve_options(; k => 1)
    end
end

@testset "a value of a wrong type says what is allowed" begin
    for (k, x) in ((:solver, "ipopt"), (:device, "gpu"), (:seed, 1.5), (:max_iter, "many"), (:verify, :yes))
        e = try solve_options(; k => x) catch err; err end
        @test e isa ArgumentError && startswith(e.msg, "$k = ") && occursin("allowed", e.msg)
    end
end

@testset "a wrong value is an ArgumentError, the same in autotune and in solve" begin
    for (k, x) in ((:seed, -1), (:class_order, :nonsense), (:class_order, -1), (:class_order, NaN), (:class_order, [1.5]),
                   (:class_order, [1, 1]), (:class_order, [0, 1]), (:functional_backend, "x"), (:functional_backend, :nonsense),
                   (:max_iter, true), (:multistart, true), (:substeps, true), (:layout, true), (:dense_max, false),
                   (:refine_tol, true), (:g_target, true), (:vscale, :nonsense), (:vscale, -1.0), (:vscale, NaN), (:vscale, [1.0, 0.0]),
                   (:u0, fill(NaN, 2, 3)), (:u0, "x"), (:v0, "x"), (:v0, :nonsense), (:v0, [NaN]), (:device, -1))
        @test_throws ArgumentError solve_options(; k => x)
    end
    # the values allowed, booleans where they are allowed
    @test solve_options(; class_order = (2, 1)) isa SolveOptions                 # a tuple, as the layers take it
    @test solve_options(; seed = 0, class_order = [2, 1], verify = true, checks = true, threaded = false, record = false,
                        functional_backend = CTQuantum.AutoForwardDiff(), vscale = [1.0, 2.0], v0 = 1.0, u0 = zeros(2, 3)) isa SolveOptions
    # against the problem: the start inside the bounds of the controls ([-1, 1] here), a target that an infidelity can reach
    prob = _opt_problem()
    for kw in ((; u0 = fill(5.0, 2, 20)), (; u0 = fill(NaN, 2, 20)), (; g_target = -1.0), (; device = "x"), (; seed = -1),
               (; solver = :ipopt, ipopt_options = (; nonsense = 1)), (; max_iter = true))
        @test_throws ArgumentError autotune(prob; kw...)
        @test_throws ArgumentError solve_problem(prob; substeps = 1, verify = false, retry = :none, max_iter = 2, kw...)
    end
    e = try autotune(prob; u0 = [fill(0.5, 1, 20); fill(-2.0, 1, 20)]) catch err; err end
    @test e isa ArgumentError && occursin("u0[2, 1] = -2.0", e.msg) && occursin("[-1.0, 1.0]", e.msg)
    @test_throws DimensionMismatch autotune(prob; u0 = zeros(2, 7))         # a wrong size stays a DimensionMismatch
    @test autotune(prob; u0 = fill(1 + 1e-9, 2, 20)) isa CTQuantum.ResolvedOptions    # on a bound, as the solvers relax it
    @test autotune(prob; g_target = 0.0) isa CTQuantum.ResolvedOptions
    # with large bounds, a result fed back as a start, outside by 1e-8 of the scale as the solvers allow
    wide = quProblem(B.b0(); N = 20, tf = 2.0, g = prob.g, ulo = [0.0, -1.0], uup = [1000.0, 1.0])
    @test autotune(wide; u0 = [fill(-5e-6, 1, 20); zeros(1, 20)]) isa CTQuantum.ResolvedOptions
    # a negative target for a cost that is not an infidelity
    own = quProblem(B.b0(); N = 20, tf = 2.0, g = (v, Q) -> -abs2(Q[1, 1]), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    @test autotune(own; g_target = -1.0) isa CTQuantum.ResolvedOptions
end

@testset "solver options passed through, and the collisions" begin
    # a key that CTQuantum sets is an error naming the CTQuantum option
    e = try solve_options(; madnlp_options = (; tol = 1e-9)) catch err; err end
    @test e isa ArgumentError && occursin("tol", e.msg) && occursin("solve(qu; tol", e.msg)
    e = try solve_options(; madnlp_options = Dict("quasi_newton_options" => nothing)) catch err; err end
    @test e isa ArgumentError && occursin("lbfgs_history", e.msg)
    e = try solve_options(; solver = :ipopt, ipopt_options = (; limited_memory_max_history = 5)) catch err; err end
    @test e isa ArgumentError && occursin("lbfgs_history", e.msg)
    e = try solve_options(; madnlp_options = (; hessian_approximation = 1)) catch err; err end
    @test e isa ArgumentError && occursin("cannot be passed", e.msg)
    # options that CTQuantum's rules assume at MadNLP's defaults, and the warm start: refused
    for k in (:nlp_scaling_max_gradient, :barrier_tol_factor, :dual_initialized, :preset)
        e = try solve_options(; madnlp_options = NamedTuple{(k,)}((1,))) catch err; err end
        @test e isa ArgumentError && occursin("cannot be passed", e.msg)
    end
    @test_throws ArgumentError solve_options(; callback = () -> false)       # one argument, the NamedTuple
    for k in keys(CTQuantum.MADNLP_SET_BY_QUOC)
        @test_throws ArgumentError solve_options(; madnlp_options = NamedTuple{(k,)}((1,)))
    end
    for k in keys(CTQuantum.IPOPT_SET_BY_QUOC)
        @test_throws ArgumentError solve_options(; solver = :ipopt, ipopt_options = NamedTuple{(k,)}((1,)))
    end
    # each for its own solver
    @test_throws ArgumentError solve_options(; solver = :ipopt, madnlp_options = (; s_max = 100.0))
    @test_throws ArgumentError solve_options(; ipopt_options = (; mu_strategy = "adaptive"))
    # an unknown MadNLP key is an error naming the close options (MadNLP drops it silently at print_level 0); the
    # keys of the linear solvers and of the iterative refinement are known; a MUMPS key with LDL (linear_solver = :ldl) is an
    # error at the solve; an Ipopt value Ipopt would drop (a Symbol) is an error; an unknown Ipopt key is Ipopt's error
    e = try solve_options(; madnlp_options = (; bund_push = 1e-3)) catch err; err end
    @test e isa ArgumentError && occursin("not an option of MadNLP", e.msg) && occursin("bound_push", e.msg)
    @test solve_options(; madnlp_options = (; mumps_pivtol = 1e-6, richardson_max_iter = 20)) isa SolveOptions
    @test solve_options(; madnlp_options = (; bound_push = 1e-3)) isa SolveOptions
    e = try solve_problem(_opt_problem(); substeps = 1, verify = false, retry = :none, linear_solver = :ldl,
                          madnlp_options = (; mumps_pivtol = 1e-6))
        catch err; err end
    @test e isa ArgumentError && occursin("other linear solver", e.msg) && occursin("LDLSolver", e.msg)
    e = try solve_options(; solver = :ipopt, ipopt_options = (; mu_strategy = :adaptive)) catch err; err end
    @test e isa ArgumentError && occursin("must be an integer, a real or a string", e.msg)
    @test CTQuantum._check_ipopt_values(Dict{Symbol,Any}(:a => 1f-3, :b => split("x y")[1], :c => 3)) ==
          Dict{Symbol,Any}(:a => Float64(1f-3), :b => "x", :c => 3)
    e = try solve_options(; solver = :ipopt, madnlp_options = (; mu_strategy = "adaptive")) catch err; err end
    @test e isa ArgumentError && occursin("use ipopt_options", e.msg)               # the solver check first
    # a key or a value that Ipopt refuses: an ArgumentError with Ipopt's message, before the solve (and in autotune)
    e = try solve_options(; solver = :ipopt, ipopt_options = (; mu_strateg = "adaptive")) catch err; err end
    @test e isa ArgumentError && occursin("mu_strateg", e.msg) && occursin("not a valid option", e.msg)
    e = try solve_options(; solver = :ipopt, ipopt_options = (; mu_strategy = "sometimes")) catch err; err end
    @test e isa ArgumentError && occursin("mu_strategy", e.msg) && occursin("not a valid setting", e.msg)
    @test_throws ArgumentError solve_options(; solver = :ipopt, ipopt_options = (; max_iter_typo = 1.0))
    @test_throws ArgumentError autotune(_opt_problem(); solver = :ipopt, ipopt_options = (; mu_strateg = "adaptive"))
    @test solve_options(; solver = :ipopt, ipopt_options = (; sb = "no", mu_oracle = "probing", bound_push = 1e-3)) isa SolveOptions
    # no banner of Ipopt: sb = "yes" unless given
    @test CTQuantum._ipopt_passthrough(solve_options(; solver = :ipopt))[:sb] == "yes"
    @test CTQuantum._ipopt_passthrough(solve_options(; solver = :ipopt, ipopt_options = (; sb = "no", bound_push = 1e-3))) ==
          Dict{Symbol,Any}(:sb => "no", :bound_push => 1e-3)
    # the options reach the solver: MadNLP stops at once on a tiny divergence threshold, Ipopt runs its adaptive mu
    prob = _opt_problem()
    r = solve_problem(prob; substeps = 1, verify = false, retry = :none, madnlp_options = (; diverging_iterates_tol = 1e-30))
    @test r.status === :diverging_iterates
    # the feasibility fallback of MadNLP 0.12, which max_iter does not bound, is off unless it is asked for
    if hasfield(MadNLP.MadNLPOptions, :feasibility_fallback)
        @test MadNLPExt._NO_FALLBACK == (; feasibility_fallback = false)
        @test solve_options(; madnlp_options = (; feasibility_fallback = true)) isa SolveOptions
        @test solve_problem(prob; substeps = 1, verify = false, retry = :none, max_iter = 2,
                            madnlp_options = (; feasibility_fallback = true)).status === :max_iter
    else
        @test MadNLPExt._NO_FALLBACK == (;)
    end
    r = solve_problem(prob; substeps = 1, solver = :ipopt, ipopt_options = Dict("mu_strategy" => "adaptive"))
    @test r.converged && r.options.barrier === :adaptive
end

# the options that depend on the solve itself: equal between autotune and a one-stage solve
@testset "autotune gives the choices of solve ($solver, $label)" for solver in (:madnlp, :ipopt),
        (label, kw) in (("s = 2", (; substeps = 2)), ("threaded = false, s = 1", (; substeps = 1, threaded = false)),
                        ("Strang, standard layout", (; substeps = 1, composition = :strang, layout = :standard)))
    prob = _opt_problem()
    a = autotune(prob; solver, kw...)
    r = solve_problem(prob; solver, kw...)
    @test r.converged
    @test keys(a) == keys(r.options)
    for k in keys(a)
        a[k] == r.options[k] || @info "autotune and solve differ" k a[k] r.options[k]
    end
    @test a == r.options
    @test a.forward_kernel === :cpu && a.backward_kernel === :cpu && a.gpu_threads_forward === nothing && a.gpu_internal === nothing
    @test a.linear_solver === (solver === :madnlp ? :ldl : :mumps)
    @test (a.lbfgs_init_value isa Float64) == (solver === :madnlp)
    @test a.layout.candidate == r.analysis.selected && a.substeps == kw.substeps
end

@testset "resolved options: :auto loop, retry, constraints, rules" begin
    prob = _opt_problem()
    r = solve_problem(prob)                                            # substeps = :auto
    a = autotune(prob)
    @test r.options.substeps == r.substeps && a.substeps == 1
    for k in keys(a)
        k in (:substeps, :barrier, :mu_init, :lbfgs_init_value, :rules) && continue
        @test a[k] == r.options[k]
    end
    @test a.retry === :multistart && a.stall_window == 500       # the retry's first solve stops on a stall
    @test r.options.retry === :multistart
    @test occursin("multistart", a.rules.retry) && occursin("LDLSolver", a.rules.linear_solver) && occursin("doubled", a.rules.substeps)
    # the display: one line per choice, with its rule; what the CPU does not use is left out
    s = sprint(show, MIME"text/plain"(), autotune(prob; max_iter = 700))
    @test occursin(r"\n  linear_solver +:ldl +LDLSolver *\n", s) && occursin(r"\n  max_iter +700 +given", s)
    @test !occursin("k2a", s) && !occursin("functional_backend", s)
    s = sprint(show, MIME"text/plain"(), autotune(prob; functional_backend = CTQuantum.AutoForwardDiff()))
    @test occursin(r"\n  functional_backend +.*AutoForwardDiff.* given", s)
    @test a isa ResolvedOptions && NamedTuple(a).barrier === a.barrier === a[:barrier] && haskey(a, :n)
    @test merge(a, (; n = 0)).n == 0 && (; a...) == NamedTuple(a) && collect(a) == collect(NamedTuple(a))
    # the rule says "given" when the caller asks for the retry, and why when it does not apply
    @test autotune(prob; retry = :multistart).rules.retry == "given"
    @test solve_problem(prob; retry = :multistart).options.rules.retry == "given"
    @test occursin("not a built-in infidelity", autotune(quProblem(prob.model; N = prob.N, tf = prob.tf, g = (v, Q) -> abs2(Q[1])); retry = :multistart).rules.retry)
    @test autotune(prob; max_iter = 100).retry === :none
    @test occursin("max_iter < retry_after", autotune(prob; max_iter = 100).rules.retry)
    @test autotune(prob; tol = 1e-7).rules.solver == "default"
    @test autotune(prob; solver = :madnlp).rules.solver == "given"
    # constraints: LDL as without them, no retry
    m = B.b1()
    N, tf = 20, 10.0
    Us = 0.5 .* (2 .* rand(Xoshiro(3), m.m, N) .- 1)
    V = propagate_exact(quProblem(m; N, tf, g = (v, Q) -> 0.0), Us, Float64[]).qN
    pc = quProblem(m; N, tf, g = StateTransfer(V[:, [1]]), columns = [1], ulo = [-1.0, -1.0], uup = [1.0, 1.0],
                  c = (u, v) -> [u[1]^2 + u[2]^2], clo = [-Inf], cup = [1.0])
    ac = autotune(pc; substeps = 1)
    @test ac.linear_solver === :ldl && ac.retry === :none && occursin("not a built-in infidelity", ac.rules.retry)
    # the barrier: monotone for a gate without constraints and for a constraint at the final time, the quality function
    # for the rest, the given one
    @test a.barrier === :monotone && occursin("n = $(CTQuantum.MONOTONE_MAX_N)", a.rules.barrier)
    @test ac.barrier === :quality_function                                     # a transfer
    gc = quProblem(m; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0],
                   c = (u, v) -> [u[1]^2 + u[2]^2], clo = [-Inf], cup = [1.0])
    @test CTQuantum._auto_barrier(gc) === :quality_function                          # a gate with constraints
    # a state written with GateFunctional is a state (the rule looks at the problem, not at the type of the cost)
    sg = quProblem(m; N, tf, g = GateFunctional(V[:, [1]]), columns = [1], ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    @test CTQuantum._auto_barrier(sg) === :quality_function
    # a cost of one's own on every column is no gate
    @test CTQuantum._auto_barrier(quProblem(m; N, tf, g = (v, Q) -> abs2(Q[1, 1]), ulo = [-1.0, -1.0], uup = [1.0, 1.0])) === :quality_function
    # with constraints, options of MUMPS in madnlp_options take MUMPS under :auto
    am = autotune(pc; substeps = 1, madnlp_options = (; mumps_pivtol = 1e-6))
    @test am.linear_solver === :mumps && occursin("options of MUMPS", am.rules.linear_solver)
    # a constraint at the final time: monotone, with or without a gate
    fin = [PointCondition(tf, (v, Q) -> [abs2(Q[1, 1])], [-Inf], [1.0])]
    pf = quProblem(m; N, tf, g = StateTransfer(V[:, [1]]), columns = [1], ulo = [-1.0, -1.0], uup = [1.0, 1.0], points = fin)
    @test CTQuantum._auto_barrier(pf) === :monotone && occursin("final time", autotune(pf; substeps = 1).rules.barrier)
    m8 = B.b4(8)
    @test CTQuantum.dimension(m8) > CTQuantum.MONOTONE_MAX_N
    g8 = quProblem(m8; N, tf, g = GateFunctional(Matrix{ComplexF64}(I, CTQuantum.dimension(m8), CTQuantum.dimension(m8))),
                   ulo = fill(-1.0, m8.m), uup = fill(1.0, m8.m))
    @test CTQuantum._auto_barrier(g8) === :quality_function                          # a large gate
    @test autotune(prob; barrier = :loqo).barrier === :loqo && autotune(prob; barrier = :loqo).rules.barrier == "given"
    rc = solve_problem(pc; substeps = 1)
    @test rc.options == ac
    @test ac.ncol == 1 && ac.n == CTQuantum.dimension(m)
    # multistart: the options name the probes, the barrier of the continuation
    rm = solve_problem(prob; multistart = 2, multistart_iter = 5, substeps = 1)
    @test rm.options.multistart == 2 && rm.options.barrier === :monotone && occursin("probes", rm.options.rules.multistart)
    am = autotune(prob; multistart = 2, multistart_iter = 5, substeps = 1)
    @test am.multistart == 2 && am.barrier === :monotone && am.mu_init == 1e-6
    # an explicit :loqo is kept in the continuation, as in the other warm starts
    al = autotune(prob; multistart = 2, multistart_iter = 5, substeps = 1, barrier = :loqo)
    @test al.barrier === :loqo && al.mu_init == 1e-6 && occursin(":loqo when given", al.rules.multistart)
    rl = solve_problem(prob; multistart = 2, multistart_iter = 5, substeps = 1, barrier = :loqo)
    @test rl.options.barrier === :loqo
end

@testset "max_time: the whole solve, status :max_time" begin
    prob = _opt_problem(; N = 200, tf = 20.0, seed = 7)
    for solver in (:madnlp, :ipopt)
        t = @elapsed r = solve_problem(prob; solver, max_time = 0.05, substeps = 1, verify = false)
        @test r.status === :max_time && !r.converged
        @test t < 30
    end
    # multistart: no probe after the time is spent, and no continuation
    r = solve_problem(prob; multistart = 4, multistart_iter = 50, max_time = 0.05, substeps = 1)
    @test r.status === :max_time && count(h -> haskey(h, :probe), r.history) == 1
    # the :auto loop: no refinement stage once the time is spent (the first stage alone)
    r0 = solve_problem(_opt_problem(); max_time = 1e9)
    @test r0.converged
    @test solve_options(; max_time = Inf).max_time == Inf
end

@testset "callback: once per iteration, true stops (status :user_stop)" begin
    prob = _opt_problem()
    for solver in (:madnlp, :ipopt)
        seen = NamedTuple[]
        r = solve_problem(prob; solver, callback = info -> (push!(seen, info); info.iteration >= 3))
        @test r.status === :user_stop && !r.converged && r.iterations == 3
        @test keys(seen[end]) == (:iteration, :objective, :inf_pr, :inf_du, :mu, :time)
        @test [s.iteration for s in seen] == 0:3
        @test all(s -> s.time >= 0 && isfinite(s.objective), seen)
        @test length(r.history) == 1                           # no refinement, no retry after a user stop
        # a callback that returns anything but true does not stop
        r2 = solve_problem(prob; solver, substeps = 1, callback = info -> nothing)
        @test r2.converged
    end
    # with the stall stop (MadNLP): both callbacks run
    n = Ref(0)
    r = solve_problem(prob; substeps = 1, stall_window = 1000, callback = info -> (n[] += 1; false))
    @test r.converged && n[] == r.iterations + 1
    # multistart: the first probe stopped, nothing more
    r = solve_problem(prob; multistart = 3, multistart_iter = 20, substeps = 1, callback = info -> info.iteration >= 2)
    @test r.status === :user_stop && count(h -> haskey(h, :probe), r.history) == 1
end

@testset "the record holds the resolved options" begin
    prob = _opt_problem()
    d = mktempdir()
    r = solve_problem(prob; substeps = 1, verify = false, max_iter = 2, record = d)
    s = read(joinpath(d, only(filter(endswith(".json"), readdir(d)))), String)
    @test occursin("\"resolved\":{\"solver\":\"madnlp\"", s) && occursin("\"rules\":{", s)
    @test occursin("\"forward_kernel\":\"cpu\"", s) && occursin("\"linear_solver\":\"ldl\"", s)
end
