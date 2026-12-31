# The explicit mode: `solver = quOC.MadNLP(...)` and `quOC.Ipopt(...)` (routing.jl) give the options of a call with keywords.
module ExplicitTests
using CTQuantum, Test
using CTQuantum: _route
import MadNLP, NLPModelsIpopt

route(description...; kw...) = _route(description, kw)
message_of(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : rethrow(); end
struct OtherSolver end

@testset "solver objects" begin
    s = quOC.Ipopt(mu_strategy = "adaptive", max_iter = 50, linear_solver = "mumps")
    @test repr(s) == "quOC.Ipopt(mu_strategy = \"adaptive\", max_iter = 50, linear_solver = \"mumps\")"
    @test route(; solver = s, N = 8) == route(; solver = :ipopt, N = 8, mu_strategy = "adaptive", max_iter = 50, linear_solver = "mumps")
    @test route(; solver = quOC.MadNLP())[2] == (; solver = :madnlp)          # no default of its own
    m = quOC.MadNLP(barrier = :monotone, bound_push = 1e-3, print_level = MadNLP.ERROR, callback = MadNLP.SparseCallback)
    @test route(; solver = m)[2] == (; solver = :madnlp, barrier = :monotone, print_level = 0,
                                     madnlp_options = (; callback = MadNLP.SparseCallback, bound_push = 1e-3))
    f = i -> false                                                            # the callback of quOC is given to solve
    @test route(; solver = quOC.MadNLP(tol = 1e-7), callback = f)[2] == (; solver = :madnlp, callback = f, tol = 1e-7)
    # both callbacks, that of MadNLP in the object
    c = quOC.MadNLP(callback = MadNLP.SparseCallback)
    @test route(; solver = c, callback = f)[2] == (; solver = :madnlp, callback = f, madnlp_options = (; callback = MadNLP.SparseCallback))
    @test route(; solver = quOC.MadNLP(callback = route_to(madnlp = MadNLP.SparseCallback))) == route(; solver = c)
    @test route(; solver = c, madnlp_options = Dict("s_max" => 90.0))[2].madnlp_options == (; s_max = 90.0, callback = MadNLP.SparseCallback)
    @test occursin("given twice", message_of(() -> route(; solver = c, madnlp_options = (; callback = MadNLP.DenseCallback))))
    @test occursin("set by quOC", message_of(() -> quOC.Ipopt(callback = f)))
    @test route(:gpu; solver = s)[2].device === :gpu && route(:ipopt; solver = s) == route(; solver = s)
    @test occursin("given twice", message_of(() -> route(:madnlp; solver = s)))
    @test occursin("given twice", message_of(() -> route(; solver = s, max_iter = 5)))
    @test occursin("given twice", message_of(() -> route(; solver = m, madnlp_options = (; bound_push = 1e-2))))
    # checked when the object is made
    @test occursin("give it to solve", message_of(() -> quOC.MadNLP(seed = 2)))
    @test occursin("give it to solve", message_of(() -> quOC.Ipopt(grid_size = 2)))
    @test occursin("did you mean bound_push", message_of(() -> quOC.MadNLP(bund_push = 1e-3)))
    @test occursin("set by quOC", message_of(() -> quOC.Ipopt(hessian_approximation = "exact")))
    @test occursin("tol", message_of(() -> quOC.MadNLP(tol = 1.0)))
    for other in (OtherSolver(), MadNLP)
        @test occursin("quOC.Ipopt(...)", message_of(() -> route(; solver = other)))
    end
    @test !(:MadNLP in names(CTQuantum)) && !(:Ipopt in names(CTQuantum))
end

@testset "a solve with a solver object" begin
    qu = @def begin
        t ∈ [0, 4], time
        ψ ∈ C², state
        u ∈ R², control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * (Z₁ + u₁(t)*X₁ + u₂(t)*Y₁) * ψ(t)
        -ones(2) ≤ u(t) ≤ ones(2)
        transfer_infidelity(ψ(4), [0, 1]) → min
    end
    s = quOC.Ipopt(mu_strategy = "adaptive")
    a, b = solve(qu; N = 8, solver = s, display = false), solve(qu, :ipopt; N = 8, mu_strategy = "adaptive", display = false)
    @test successful(a) && iterations(a) == iterations(b) && values(control(a)) == values(control(b))
    @test autotune(qu; N = 8, solver = s).ipopt_options == (; mu_strategy = "adaptive")
end

end
