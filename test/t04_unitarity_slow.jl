# T4, unitarity part: ‖q_N' q_N - I‖ after a pass at
# N = 1000, with the checks on; the selected layout and the standard layout
# (BM4, the default). The bound is max(1e-12, napp ε), napp the gate applications of the
# pass: a fixed 1e-12 is exceeded by rounding alone under BM6 on B4 (1.7e-12 over
# 100 000 gate applications).

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, propagate, analyze_layers
import Main.TestModels as B

@testset "T4 unitarity at N = 1000 ($name, $layout)" for (name, model) in
        (("B1", B.b1()), ("B4 p=6", B.b4(6)), ("B5(a) p=4", B.b5a(4))), layout in (:auto, :standard)
    N = 1000
    prob = quProblem(model; N, tf = 100.0, g = (v, Q) -> 0.0)
    U = rand_controls(Xoshiro(9), model.m, N)
    P = CTQuantum.Propagator(prob; substeps = 1, layout, checks = true)
    r = CTQuantum.propagate!(P, U, Float64[])
    δ = opnorm(r.qN' * r.qN - I)
    napp = CTQuantum.gate_applications(P)
    @info "T4 $name, $layout" δ napp bound = CTQuantum.unitarity_bound(napp)
    @test δ <= CTQuantum.unitarity_bound(napp)
    @test δ <= 0.5 * napp * eps()                    # measured at most 0.27 napp ε: a margin of 2
end
