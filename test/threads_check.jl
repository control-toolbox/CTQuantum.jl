# The race-sensitive check of t04_threads.jl: run in process when Julia has several threads, else in a
# subprocess with `-t 4` (`julia threads_check.jl`). B1 with all 12 columns (n ncol = 144 >=
# AUTO_THREADED_MIN), passes split into blocks of columns, one task each, each with its own work
# buffer: with `threaded = :auto` (min(nthreads, 6) blocks) and with one column per block (`nblocks =
# 12`, more tasks than threads: still detected when the node gives the process a single core, measured
# 21 to 30 failures in 30 passes with a shared buffer at -t 4 on one core). The forward pass (q_N and
# a stored internal state) and the gradients against the same passes with `threaded = false`, to
# 1e-13, over repeated passes so that a race has time to show.

using CTQuantum, Test, LinearAlgebra, Random
include("internals.jl")
import Main.TestModels as B

function threads_check(; reps = 10, N = 500)
    model = B.b1()
    prob = quProblem(model; N, tf = N / 2, g = (v, Q) -> 0.0, points = [PointCondition(N / 5, (v, Q) -> [0.0], [0.0], [0.0])])
    jp = CTQuantum.point_indices(prob)[1]
    Ps = CTQuantum.Propagator(prob; substeps = 1, layout = 2, threaded = false)    # a split layout (L >= 2)
    @test length(Ps.blocks) == 1 && Ps.analysis.candidates[Ps.analysis.selected].L >= 2
    rng = Xoshiro(161)
    n, k = size(Ps.E)
    for kw in ((; threaded = :auto), (; threaded = true, nblocks = k))
        Pt = CTQuantum.Propagator(prob; substeps = 1, layout = 2, kw...)
        @test length(Pt.blocks) > 1
        for _ in 1:3
            U = 2 .* rand(rng, model.m, N) .- 1
            rs = CTQuantum.propagate!(Ps, U, Float64[])
            qN, qj = copy(rs.qN), copy(rs.qj[1])
            # the threaded passes back to back: the worker threads stay awake (on a single core,
            # the tasks of a pass that follows an idle spell run one after the other)
            e = 0.0
            for _ in 1:reps
                rt = CTQuantum.propagate!(Pt, U, Float64[])
                e = max(e, norm(rt.qN - qN) / norm(qN), norm(rt.qj[1] - qj) / norm(qj))
            end
            @test e <= 1e-13
            seeds = [randn(rng, ComplexF64, n, k) for _ in 1:2]
            gs = CTQuantum.gradients(Ps, U, Float64[], seeds, [N, jp])[1]
            for _ in 1:2
                gt = CTQuantum.gradients(Pt, U, Float64[], seeds, [N, jp])[1]
                @test all(norm(gt[ℓ] - gs[ℓ]) <= 1e-13 * norm(gs[ℓ]) for ℓ in 1:2)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    @testset "threads check ($(Threads.nthreads()) threads)" begin
        threads_check()
    end
end
