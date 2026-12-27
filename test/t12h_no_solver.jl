# The solvers are weak dependencies: `using quOC` loads neither; without one, `autotune` and `propagate` run, and `solve`
# stops before any work, with the package to load. In a process of its own, since the other tests load both.
using quOC, Test

@testset "without a solver" begin
    code = """
    using quOC
    loaded() = [n for n in ("MadNLP", "NLPModelsIpopt", "Ipopt") if any(k -> k.name == n, keys(Base.loaded_modules))]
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
    println("madnlp: ", message(() -> solve(qs; N = 8)))
    println("ipopt: ", message(() -> solve(qs; N = 8, solver = :ipopt)))
    println("options: ", message(() -> autotune(qs; N = 8, madnlp_options = (; bound_push = 1e-3))))
    """
    out = readchomp(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`)
    @test occursin("loaded: String[]", out)
    @test occursin("autotune: madnlp", out)
    @test occursin("propagate: true", out)
    @test occursin("madnlp: solver = :madnlp needs the package MadNLP, which is not loaded: add `using MadNLP`", out)
    @test occursin("ipopt: solver = :ipopt needs the package NLPModelsIpopt, which is not loaded: add `using NLPModelsIpopt`", out)
    @test occursin("options: madnlp_options needs the package MadNLP", out)
end
