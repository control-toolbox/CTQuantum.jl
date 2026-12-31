# The forms of the call of `solve` and `autotune` (routing.jl): symbols, options of the solver among the others,
# aliases, route_to. Each form gives the options of the call with keywords only, hence the same solve.
using CTQuantum, Test, MadNLP, NLPModelsIpopt

module RoutingTests
using CTQuantum, Test, CommonSolve, CTBase
using CTQuantum: _route, _regrid
import MadNLP, NLPModelsIpopt

route(description...; kw...) = _route(description, kw)
message_of(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : rethrow(); end

model() = @def begin
    t ∈ [0, 4], time
    ψ ∈ C², state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    ψ(0) == [1, 0]
    ψ̇(t) == -im * (Z₁ + u₁(t)*X₁ + u₂(t)*Y₁) * ψ(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    transfer_infidelity(ψ(4), [0, 1]) → min
end

@testset "routing of the options" begin
    @test CTQuantum.solve === CommonSolve.solve && CTQuantum.route_to === CTBase.Strategies.route_to
    @test route() == (CTQuantum.DEFAULT_N, (;))
    # a call with keywords only is passed on as it is
    kw = (; tol = 1e-7, solver = :ipopt, seed = 3, ipopt_options = Dict("mu_strategy" => "adaptive"))
    @test route(; N = 8, kw...) == (8, kw)
    # symbols, in any order; repeated by the keyword, but not contradicted
    @test route(:gpu, :ipopt)[2] == (; solver = :ipopt, device = :gpu)
    @test route(:ipopt; solver = :ipopt)[2] == (; solver = :ipopt)
    @test occursin("given twice", message_of(() -> route(:ipopt; solver = :madnlp)))
    @test occursin("given twice", message_of(() -> route(:cpu; device = :gpu)))
    @test occursin("one solver", message_of(() -> route(:ipopt, :madnlp)))
    @test occursin("one device", message_of(() -> route(:gpu, :cpu)))
    @test occursin("is not known", message_of(() -> route(:knitro)))
    for s in (:collocation, :adnlp, :exa)
        @test occursin("direct shooting", message_of(() -> route(s, :ipopt)))
    end
    for k in (:discretizer, :modeler)
        @test occursin("direct shooting", message_of(() -> route(; k => 1)))
    end
    # the options of the solver, alone and added to those of madnlp_options
    @test route(; bound_push = 1e-3, tol = 1e-7)[2] == (; tol = 1e-7, madnlp_options = (; bound_push = 1e-3))
    @test route(; bound_push = 1e-3, madnlp_options = Dict("bound_fac" => 1e-3))[2].madnlp_options == (; bound_fac = 1e-3, bound_push = 1e-3)
    @test route(:ipopt; mu_strategy = "adaptive")[2] == (; solver = :ipopt, ipopt_options = (; mu_strategy = "adaptive"))
    @test occursin("given twice", message_of(() -> route(; bound_push = 1e-3, madnlp_options = (; bound_push = 1e-2))))
    @test_throws ArgumentError route(; bound_push = 1e-3, madnlp_options = 3)[2] |> o -> CTQuantum.solve_options(; o...)
    # an option of the iterator, known through `iterator` only when both are checked together
    @test route(; richardson_max_iter = 5)[2].madnlp_options == (; richardson_max_iter = 5)
    # the two shared names
    f = s -> false
    @test route(; callback = f)[2] == (; callback = f)
    @test route(; callback = route_to(madnlp = MadNLP.SparseCallback))[2] == (; madnlp_options = (; callback = MadNLP.SparseCallback))
    @test route(:ipopt; linear_solver = "mumps")[2] == (; solver = :ipopt, ipopt_options = (; linear_solver = "mumps"))
    @test route(; solver = :ipopt, linear_solver = :ldl)[2] == (; solver = :ipopt, linear_solver = :ldl)
    @test route(; linear_solver = :mumps)[2] == (; linear_solver = :mumps)
    # route_to: an option that quOC sets in the solver is that of quOC
    @test route(; max_iter = route_to(madnlp = 9), linear_solver = route_to(:madnlp, :ldl))[2] == (; max_iter = 9, linear_solver = :ldl)
    @test route(:ipopt; mumps_print_level = route_to(:ipopt, bypass(1)))[2].ipopt_options == (; mumps_print_level = 1)
    @test occursin("must be the solver", message_of(() -> route(; max_iter = route_to(ipopt = 9))))
    @test occursin("must be the solver", message_of(() -> route(; max_iter = route_to(ipopt = 9, madnlp = 8))))
    @test occursin("unknown option `seed`", message_of(() -> route(; seed = route_to(madnlp = 2))))
    # the misspelt names, compared with the options of quOC and of the solver; what quOC sets itself
    @test occursin("did you mean multistart?", message_of(() -> route(; multistrat = 3)))
    @test occursin("did you mean multistart?", message_of(() -> route(:ipopt; multistrat = 3)))
    @test occursin("did you mean bound_push?", message_of(() -> route(; bund_push = 1e-3)))
    @test occursin("max_time = ...", message_of(() -> route(; max_wall_time = 3.0)))
    @test occursin("set by quOC", message_of(() -> route(; hessian_approximation = 1)))
    # a wrong value of an option that exists is not an unknown option
    for (s, kw, text) in ((:ipopt, (; mu_strategy = :adaptive), "write \"adaptive\""), (:ipopt, (; mu_strategy = "sometimes"), "mu_strategy"),
                          (:madnlp, (; bound_push = "small"), "not a value of this option"))
        m = message_of(() -> route(s; kw...))
        @test occursin(text, m) && !occursin("unknown", m) && !occursin("_options", m)
    end
    @test_throws ArgumentError CTQuantum.solve_options(; madnlp_options = (; max_soc = 1.5))
    E = Base.get_extension(CTQuantum, :CTQuantumMadNLPExt)
    @test E._check_madnlp_keys(Dict{Symbol,Any}(:s_max => 100, :max_soc => 2)) == Dict(:s_max => 100.0, :max_soc => 2)
    @test E._check_madnlp_keys(Dict{Symbol,Any}(:s_max => 100))[:s_max] isa Float64
    m = message_of(() -> route(; madnlp_options = (; bund_push = 1), bound_push = 1e-3))
    @test startswith(m, "madnlp_options: `bund_push`")          # the fault is in madnlp_options, and said so
    @test occursin("solver must be", message_of(() -> route(; solver = :knitro, bound_push = 1)))
end

@testset "routing of the grid and of the start" begin
    @test route(; grid_size = 12) == (12, (;))
    @test occursin("same option", message_of(() -> route(; grid_size = 12, N = 12)))
    @test_throws ArgumentError route(; N = 1.5)
    u = zeros(2, 4)
    @test route(; N = 4, init = (; u, v = 2.0))[2] == (; u0 = u, v0 = 2.0)
    @test route(; N = 4, initial_guess = (; control = u))[2] == (; u0 = u)
    @test route(; init = nothing)[2] == route(; init = ())[2] == (;)
    @test occursin("the state follows", message_of(() -> route(; init = (; u, state = 1))))
    @test occursin("same option", message_of(() -> route(; init = (; u, control = u))))
    @test occursin("same option", message_of(() -> route(; init = (; u), initial_guess = (; u))))
    @test occursin("given twice", message_of(() -> route(; init = (; u), u0 = u)))
    @test_throws ArgumentError route(; init = u)
    # the mean of the controls on each new interval
    U = [1.0 2.0 3.0 6.0]
    @test _regrid(U, 4) === U
    @test _regrid(U, 8) ≈ [1 1 2 2 3 3 6 6]
    @test _regrid(U, 2) ≈ [1.5 4.5]
    @test _regrid(U, 3) ≈ [1.25 2.5 5.25]
    @test sum(_regrid(U, 7)) / 7 ≈ sum(U) / 4
end

@testset "the same solve in each form" begin
    qu = model()
    same(a, b) = iterations(a) == iterations(b) && objective(a) == objective(b) && values(control(a)) == values(control(b))
    a = solve(qu; N = 8, madnlp_options = (; bound_push = 1e-3, s_max = 100), display = false)      # an integer for a real
    @test same(a, solve(qu, :madnlp, :cpu; grid_size = 8, bound_push = 1e-3, s_max = 100.0, display = false))
    b = solve(qu; N = 8, solver = :ipopt, ipopt_options = (; mu_strategy = "adaptive", linear_solver = "mumps"), display = false)
    @test same(b, solve(qu, :ipopt; N = 8, mu_strategy = "adaptive", linear_solver = "mumps", display = false))
    @test successful(a) && successful(b)
    t = autotune(qu, :ipopt; N = 8, mu_strategy = "adaptive")
    @test t.solver === :ipopt && t.ipopt_options == (; mu_strategy = "adaptive")
    # from a solution: as from its controls, and on another grid
    @test same(solve(qu; N = 8, init = a, display = false), solve(qu; N = 8, u0 = values(control(a)), display = false))
    @test successful(solve(qu; N = 16, init = a, display = false))
end

end
