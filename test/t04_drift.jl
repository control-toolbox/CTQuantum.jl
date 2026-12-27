# T4, drift part, fast: ‖Q_0 - E‖ ≤ 1e-10 after a
# backward pass on B0 and B1 at small N (N = 1000 in t04_drift_slow.jl); the
# recomputed q_{j_i} against the stored ones; no allocation in a backward pass.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, Propagator, propagate!, analyze_layers, BackwardWork, backward!
import Main.TestModels as B

allocs_backward(W, P, qN, qj, seeds, instants) = @allocated backward!(W, P, qN, qj, seeds, instants)

@testset "T4, drift after a backward pass ($name, $layout)" for (name, model) in (("B0", B.b0()), ("B1", B.b1())),
        layout in (:auto, :L2)
    N = 100
    pts = [PointCondition(t, (v, Q) -> [0.0], [0.0], [0.0]) for t in (3.0, 12.5)]
    prob = quProblem(model; N, tf = 20.0, g = (v, Q) -> 0.0, points = pts)
    lay = layout === :L2 ? best_L2(analyze_layers(model)) : :auto
    P = Propagator(prob; substeps = 1, layout = lay, checks = true, threaded = false)
    U = rand_controls(Xoshiro(12), model.m, N)
    r = propagate!(P, U, Float64[])
    n, k = size(P.E)
    rng = Xoshiro(13)
    instants = [N, P.points[1], P.points[2]]
    seeds = [randn(rng, ComplexF64, n, k) for _ in instants]
    W = BackwardWork(P, length(seeds))
    backward!(W, P, r.qN, r.qj, seeds, instants)
    @info "T4 drift $name, $layout" drift = W.drift drift_points = W.drift_points
    @test W.drift <= 1e-10
    @test W.drift_points <= 1e-10
    @test allocs_backward(W, P, r.qN, r.qj, seeds, instants) == 0
end

# Passes split into blocks of columns against the serial pass:
# the forward states are the same (each column is computed the same way), the backward
# accumulators, gradients and drifts agree to rounding (the sums over columns are grouped
# by block). nblocks forces the number of blocks, so this runs on one thread too.
@testset "passes over blocks of columns agree with the serial pass ($name, nblocks = $nb)" for
        (name, model, cols) in (("B5(a) p=4", B.b5a(4), :all), ("B1", B.b1(), :all), ("B1, one column", B.b1(), [1])),
        nb in (2, 3, 5)
    N = 8
    pts = [PointCondition(t, (v, Q) -> [0.0], [0.0], [0.0]) for t in (1.0, 2.5)]
    prob = quProblem(model; N, tf = 4.0, g = (v, Q) -> 0.0, points = pts, columns = cols)
    lay = best_L2(analyze_layers(model; ncol = size(CTQuantum.initial_states(prob), 2)))
    Ps = Propagator(prob; substeps = 1, layout = lay, threaded = false)
    Pb = Propagator(prob; substeps = 1, layout = lay, nblocks = nb)
    k = size(Ps.E, 2)
    @test length(Pb.blocks) == min(nb, k) && sum(length, Pb.blocks) == k && length(Ps.blocks) == 1
    U = rand_controls(Xoshiro(15), model.m, N)
    rs, rb = propagate!(Ps, U, Float64[]), propagate!(Pb, U, Float64[])
    @test rb.qN == rs.qN && all(rb.qj .== rs.qj)
    n = CTQuantum.dimension(model)
    rng = Xoshiro(16)
    instants = [N, Ps.points[1], Ps.points[2]]
    seeds = [randn(rng, ComplexF64, n, k) for _ in instants]
    Ws, Wb = BackwardWork(Ps, 3), BackwardWork(Pb, 3)
    backward!(Ws, Ps, rs.qN, rs.qj, seeds, instants)
    backward!(Wb, Pb, rb.qN, rb.qj, seeds, instants)
    @test isapprox(Wb.gate, Ws.gate; rtol = 1e-13)
    @test isapprox(Wb.diag, Ws.diag; rtol = 1e-13, atol = 1e-15)
    @test abs(Wb.drift - Ws.drift) <= 1e-14 && abs(Wb.drift_points - Ws.drift_points) <= 1e-14
    # the gradients through the contraction and the chain rule
    gs = CTQuantum.gradients(Ps, U, Float64[], seeds, instants)
    gb = CTQuantum.gradients(Pb, U, Float64[], seeds, instants)
    @test all(isapprox(gb[1][l], gs[1][l]; rtol = 1e-13) for l in eachindex(seeds))
end

@testset "threaded = :auto and the block count" begin
    @test CTQuantum.column_blocks(10, 3) == [1:4, 5:7, 8:10] && CTQuantum.column_blocks(2, 5) == [1:1, 2:2] && CTQuantum.column_blocks(7, 1) == [1:7]
    @test CTQuantum.pass_blocks(false, 1024, 1024) == 1
    nt = Threads.nthreads()
    @test CTQuantum.pass_blocks(true, 1024, 1024) == min(nt, 1024)
    @test CTQuantum.pass_blocks(:auto, 4, 4) == 1                                     # too small to pay
    @test CTQuantum.pass_blocks(:auto, 1024, 1024) == (nt > 1 ? min(nt, 512) : 1)
    @test CTQuantum.pass_blocks(:auto, 12, 12) == (nt > 1 ? min(nt, 6) : 1)            # B1: 144 >= 128
    @test CTQuantum.pass_blocks(:auto, 1024, 2) == 1                                  # fewer than 4 columns
    @test_throws ArgumentError CTQuantum.pass_blocks(:yes, 4, 4)
end
