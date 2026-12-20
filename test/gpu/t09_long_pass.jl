# A pass with more phases than CUDA allows blocks in y (65535), against the CPU, and the error when the tables of the pass
# do not fit in the memory of the GPU. Included by runtests_gpu.jl.

using Test, CUDA, LinearAlgebra
using quOC: Propagator, quProblem, quNLPModel, GateFunctional, propagate!
import Main.TestModels as B

_long_problem(N; tf = 0.05N) = (m = B.b2c(); n = quOC.dimension(m);
    quProblem(m; N, tf, g = GateFunctional(Matrix{ComplexF64}(I, n, n)), ulo = fill(-1.0, m.m), uup = fill(1.0, m.m)))

@testset "a pass of more than 65535 phases" begin
    N = 12000
    prob = _long_problem(N)
    m = prob.model.m
    x = vec(0.5 .* cos.(reshape(1.0:m*N, m, N)))
    ng = quNLPModel(prob; substeps = 1, device = :gpu, x0 = x)
    nc = quNLPModel(prob; substeps = 1, threaded = false, layout = ng.P.analysis.selected, x0 = x)
    f0, b0 = X2B.K2B_PASSES[], X2BB.K2B_BWD_PASSES[]
    vals = map((ng, nc)) do nlp
        g = zeros(m * N)
        f = quOC.NLPModels.obj(nlp, x); quOC.NLPModels.grad!(nlp, x, g)
        (f, g)
    end
    @test X2B.K2B_PASSES[] > f0 && X2BB.K2B_BWD_PASSES[] > b0          # (2b) both ways
    @test ng.P.dtables.cache[:k2b][3].nph > 65535
    (fg, gg), (fc, gc) = vals
    @info "a pass of more than 65535 phases" phases = ng.P.dtables.cache[:k2b][3].nph Δf = abs(fg - fc) Δg = norm(gg - gc) / norm(gc)
    @test abs(fg - fc) <= 1e-10 && norm(gg - gc) <= 1e-9 * norm(gc)
end

@testset "the tables of the pass do not fit on the GPU" begin
    prob = _long_problem(200; tf = 10.0)
    n = quOC.dimension(prob.model)
    P = Propagator(prob; substeps = 1, device = :gpu)
    need(P, nout) = (b = quOC.device_bytes(P.tables, P.ops, n, n; nout, phases = true); b.tables + b.states)
    # the count of the phases is that of the kernels, and what it counts is what is allocated
    propagate!(P, zeros(prob.model.m, 200), Float64[])
    PH = only(v for (k, v) in P.dtables.cache if k isa Tuple && first(k) === :k2b_PH)
    b = quOC.device_bytes(P.tables, P.ops, n, n; phases = true)
    data = P.dtables.cache[:k2b][3]
    @test b.nph == data.nph == size(PH, 2)
    @test b.tables == sizeof(P.tables.G) + sizeof(P.tables.dcoef) + 16 * length(PH) + 36 * data.nseq
    two = need(quOC.with_substeps(P, 2), 0)        # what the propagator of s = 2 asks for, before any gradient
    one = need(P, 1)
    @test one < two
    try
        quOC.DEVICE_MEMORY_LIMIT[] = need(P, 0) ÷ 2
        e = try Propagator(prob; substeps = 1, device = :gpu); nothing catch e; e end
        @test e isa quOC.DeviceMemoryError && occursin("N = 200 intervals with s = 1 substeps", e.msg)
        @test_throws quOC.DeviceMemoryError quOC.solve_problem(prob; device = :gpu, substeps = 1, max_iter = 3)
        # room for s = 2 and not for s = 4: the stage s = 1 is verified and refined, the stage s = 2 cannot be verified; it is
        # returned and the note says why
        quOC.DEVICE_MEMORY_LIMIT[] = (two + need(quOC.with_substeps(P, 4), 0)) ÷ 2
        r = @test_logs (:warn, r"the verification does not fit on the GPU.*s = 4 substeps need .* GB on the GPU.*Reduce N or substeps") match_mode = :any begin
            quOC.solve_problem(prob; device = :gpu, refine_tol = 1e-300, retry = :none, g_target = 0.9999)
        end
        @test r.substeps == 2 && r.verification === nothing && !r.converged && length(r.history) == 2
        # the same room, and a verification, by a pass with s = 2: the result is kept, unverified,
        # by a solve with s fixed or :auto, and by a multistart stopped after its first probe
        quOC.DEVICE_MEMORY_LIMIT[] = typemax(Int)
        Pv = Propagator(prob; substeps = 1, device = :gpu)
        quOC.DEVICE_MEMORY_LIMIT[] = (need(Pv, 1) + need(quOC.with_substeps(Pv, 2), 0)) ÷ 2
        for kw in ((; substeps = 1, max_iter = 3), (; g_target = 0.9999), (; substeps = 1, multistart = 2, max_time = 1e-3))
            r = @test_logs (:warn, r"the verification does not fit on the GPU.*returned unverified") match_mode = :any begin
                quOC.solve_problem(prob; device = :gpu, retry = :none, kw...)
            end
            @test r.verification === nothing && r.refined === nothing && r.substeps == 1 && isfinite(r.g)
            # at the target by the model only: no success
            haskey(kw, :g_target) && @test r.status === :target && !r.converged
        end
    finally
        quOC.DEVICE_MEMORY_LIMIT[] = typemax(Int)
    end
    # a memory limit changes nothing once it is gone
    @test Propagator(prob; substeps = 1, device = :gpu) isa Propagator
end
