# What `solve` prints (display.jl): the configuration, the log of the solver, a line for each start tried; nothing with
# `display = false`; the display changes nothing in the solve.
module DisplayTests
using CTQuantum, Test
import MadNLP, NLPModelsIpopt

# the standard output of f(), that of C included, and its value
function printed(f)
    mktemp() do path, io
        x = redirect_stdout(f, io)
        Libc.flush_cstdio()
        close(io)
        return read(path, String), x
    end
end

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

@testset "display of a solve" begin
    qu = model()
    out, a = printed(() -> solve(qu; N = 8, bound_push = 1e-2, lbfgs_history = 50))
    @test occursin("This is quOC", out) && occursin("direct shooting → NLPModels → MadNLP (cpu)", out)
    @test occursin("N = 8", out) && occursin("lbfgs_history = 50", out) && occursin("bound_push = 0.01", out)
    @test occursin("barrier = :quality_function [auto]", out) && occursin("linear_solver = :ldl [auto]", out)
    @test autotune(qu; N = 8).barrier === :quality_function          # as displayed
    @test occursin("inf_du", out) && occursin("EXIT", out)           # the log of MadNLP
    silent, b = printed(() -> solve(qu; N = 8, bound_push = 1e-2, lbfgs_history = 50, display = false))
    @test isempty(silent)
    @test iterations(a) == iterations(b) && values(control(a)) == values(control(b))
    @test isempty(first(printed(() -> solve(qu; N = 8, show_trace = false))))
    @test_throws "same option" solve(qu; N = 8, show_trace = false, display = false)
    @test_throws ArgumentError solve(qu; N = 8, display = "yes")
    for level in (0, MadNLP.ERROR)
        box, _ = printed(() -> solve(qu; N = 8, print_level = level))
        @test occursin("Configuration", box) && !occursin("inf_du", box)
    end
    @test isempty(first(printed(() -> autotune(qu; N = 8))))
end

@testset "display of a cost to maximise" begin
    largest = @update model() begin
        expectation(ψ(4), [1 0; 0 -1]) → max, replace
    end
    out, _ = printed(() -> solve(largest; N = 8, g_target = 0.3, max_iter = 3, print_level = 0))
    @test occursin("g_target = 0.3", out) && occursin("The cost is maximised", out)
end

@testset "display with Ipopt" begin
    out, _ = printed(() -> solve(model(), :ipopt; N = 8, mu_strategy = "adaptive"))
    @test occursin("NLPModels → Ipopt (cpu)", out) && occursin("mu_strategy = \"adaptive\"", out) && occursin("inf_du", out)
    @test findfirst("Configuration", out).start < findfirst("inf_du", out).start
    @test isempty(first(printed(() -> solve(model(), :ipopt; N = 8, display = false))))
end

@testset "display of the starts" begin
    out, r = printed(() -> solve(model(); N = 8, multistart = 3, multistart_iter = 2))
    n = count(h -> haskey(h, :probe), infos(r)[:history])
    @test count(r"   start \d of 3 \(seed \d+\): cost ", out) == n
    @test occursin("From the best start", out)
    @test count("Configuration", out) == 1
    @test isempty(first(printed(() -> solve(model(); N = 8, multistart = 3, multistart_iter = 2, display = false))))
end

end
