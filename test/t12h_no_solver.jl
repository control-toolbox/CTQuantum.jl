# The solvers are weak dependencies: `using CTQuantum` loads neither; without one, `autotune` and `propagate` run, and `solve`
# stops before any work, with the package to load. The same for Mooncake, which only the functions of the state written by
# the user need. In a process of its own, since the other tests load them.
using CTQuantum, Test

@testset "without a solver" begin
    code = """
    using CTQuantum
    loaded() = [n for n in ("MadNLP", "NLPModelsIpopt", "Ipopt", "Mooncake") if any(k -> k.name == n, keys(Base.loaded_modules))]
    qs = @def begin
        t ∈ [0, 4], time
        ψ ∈ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * (Z₁ + u(t)*X₁) * ψ(t)
        -1 ≤ u(t) ≤ 1
        transfer_infidelity(ψ(4), [0, 1]) → min
    end
    message(f) = try; f(); "none"; catch e; e isa ArgumentError ? e.msg : rethrow(); end
    println("loaded: ", loaded())
    println("autotune: ", autotune(qs; N = 8).solver)
    println("propagate: ", propagate(qs, zeros(1, 8)) !== nothing)
    println("madnlp: ", message(() -> solve(qs; display = false, N = 8)))
    println("ipopt: ", message(() -> solve(qs; display = false, N = 8, solver = :ipopt)))
    @eval import NLPModelsIpopt
    println("builtin: ", message(() -> solve(qs; display = false, N = 8, solver = :ipopt, max_iter = 2)))
    own = @update qs begin
        abs2(ψ₁(4)) → min, replace
    end
    println("own: ", message(() -> solve(own; display = false, N = 8, solver = :ipopt)))
    largest = @update qs begin
        transfer_infidelity(ψ(4), [0, 1]) → max, replace
    end
    println("largest: ", message(() -> solve(largest; display = false, N = 8, solver = :ipopt)))
    println("forward: ", message(() -> solve(own; display = false, N = 8, solver = :ipopt, max_iter = 2, functional_backend = CTQuantum.AutoForwardDiff())))
    println("still: ", loaded())
    println("options: ", message(() -> autotune(qs; N = 8, madnlp_options = (; bound_push = 1e-3))))
    println("object: ", quOC.MadNLP(tol = 1e-7, bound_push = 1e-3))
    println("misspelt: ", message(() -> autotune(qs; N = 8, multistrat = 3)))
    """
    out = readchomp(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`)
    @test occursin("loaded: String[]", out)
    @test occursin("autotune: madnlp", out)
    @test occursin("propagate: true", out)
    @test occursin("madnlp: solver = :madnlp needs the package MadNLP, which is not loaded: add `using MadNLP`", out)
    @test occursin("ipopt: solver = :ipopt needs the package NLPModelsIpopt, which is not loaded: add `using NLPModelsIpopt`", out)
    @test occursin("builtin: none", out) && occursin("forward: none", out)
    @test occursin(r"own: .*needs the package Mooncake for its derivatives, which is not loaded: add `using Mooncake`", out)
    @test occursin(r"largest: .*an infidelity to maximise.*add `using Mooncake`", out)
    @test !occursin(r"still:.*Mooncake", out)
    @test occursin("options: madnlp_options needs the package MadNLP", out)
    @test occursin("object: quOC.MadNLP(tol = 1.0e-7, bound_push = 0.001)", out)
    @test occursin(r"misspelt: unknown option `multistrat` of solve; did you mean multistart\?.*add `using MadNLP`", out)
end
