# The dense layout on the device (one block, D = n) above the (2b) sizes: the forward by matrix
# products, against the array path at ≤ 1e-13 relative, and the gradient through it against the
# host at ≤ 1e-12 (B5(a) p = 6, n = 64, where the layer analysis selects the dense candidate).
# Included by runtests_gpu.jl.

using Test, CUDA, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, Propagator, propagate!, gradients
import Main.TestModels as B

@testset "dense forward on CUDA by matrix products (B5(a) p = 6, n = 64)" begin
    m = B.b5a(6)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(m; N = 6, tf = 3.0, g = (v, Q) -> 0.0, points = pts)
    Pc = Propagator(prob; substeps = 1, layout = :dense, threaded = false)
    Pk = Propagator(prob; substeps = 1, layout = :dense, device = :gpu)
    @test Pk.layout.L == 1 && Pk.layout.blocks[1].D == 64
    U = 2 .* rand(Xoshiro(31), m.m, 6) .- 1
    rc, rk = propagate!(Pc, U, Float64[]), propagate!(Pk, U, Float64[])
    @test norm(Array(rk.qN) - rc.qN) / norm(rc.qN) <= 1e-13
    @test norm(Array(rk.qj[1]) - rc.qj[1]) / norm(rc.qj[1]) <= 1e-13
    seeds = [randn(Xoshiro(32), ComplexF64, 64, 64)]
    gc, _, _ = gradients(Pc, U, Float64[], seeds, [6])
    gk, _, _ = gradients(Pk, U, Float64[], seeds, [6])
    @test norm(gk[1] - gc[1]) / norm(gc[1]) <= 1e-12
end
