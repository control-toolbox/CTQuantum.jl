# T4, drift part: ‖Q_0 - E‖ ≤ 1e-10 after a backward
# pass at N = 1000, with two adjoints (the objective and an internal point); the
# selected layout (Yoshida) and the standard layout.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, Propagator, propagate!, BackwardWork, backward!
import Main.TestModels as B

@testset "T4 drift at N = 1000 ($name, $layout)" for (name, model) in
        (("B1", B.b1()), ("B4 p=6", B.b4(6)), ("B5(a) p=4", B.b5a(4))), layout in (:auto, :standard)
    N = 1000
    pts = [PointCondition(50.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 100.0, g = (v, Q) -> 0.0, points = pts)
    P = Propagator(prob; substeps = 1, layout, checks = true)
    U = rand_controls(Xoshiro(9), model.m, N)
    r = propagate!(P, U, Float64[])
    n, k = size(P.E)
    rng = Xoshiro(14)
    instants = [N, P.points[1]]
    W = BackwardWork(P, 2)
    backward!(W, P, r.qN, r.qj, [randn(rng, ComplexF64, n, k) for _ in instants], instants)
    @info "T4 drift $name, $layout" drift = W.drift drift_points = W.drift_points
    @test W.drift <= 1e-10
    @test W.drift_points <= 1e-10
end
