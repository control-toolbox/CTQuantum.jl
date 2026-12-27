# T11 (c): with the reductions accumulated by Float64 atomics on
# the device, two gradients of the same iterate agree to 1e-12 relative (the order of the
# atomic additions changes from run to run). Fresh models, so that nothing comes from a cache.
using Test, LinearAlgebra, Random, CUDA, CTQuantum
import Main.TestModels as B

@testset "T11 (c): atomics, two gradients of one iterate ($name)" for (name, m, lay) in
        (("B4 p=6", B.b4(6), :auto), ("B5(a) p=8", B.b5a(8), :standard), ("B1", B.b1(), :standard))
    n = CTQuantum.dimension(m)
    prob = CTQuantum.quProblem(m; N = 10, tf = 5.0, g = CTQuantum.GateFunctional(Matrix{ComplexF64}(I, n, n)))
    x = nothing
    gs = map(1:2) do _
        nlp = CTQuantum.quNLPModel(prob; layout = lay, device = :gpu)
        x === nothing && (x = 0.3 .* (2 .* rand(Xoshiro(96), nlp.meta.nvar) .- 1))
        CTQuantum.NLPModels.grad(nlp, x)
    end
    d = norm(gs[1] - gs[2]) / norm(gs[1])
    @info "T11 (c) $name" relative_difference = d
    @test d <= 1e-12
end
