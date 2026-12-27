# A pass with more phases than CUDA allows blocks in y (65535), against the CPU, and the error when the tables of the pass
# do not fit in the memory of the GPU. Included by runtests_gpu.jl.

using Test, CUDA, LinearAlgebra
using CTQuantum: Propagator, quProblem, quNLPModel, GateFunctional, propagate!
import Main.TestModels as B

_long_problem(N; tf = 0.05N) = (m = B.b2c(); n = CTQuantum.dimension(m);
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
        f = CTQuantum.NLPModels.obj(nlp, x); CTQuantum.NLPModels.grad!(nlp, x, g)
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
    n = CTQuantum.dimension(prob.model)
    P = Propagator(prob; substeps = 1, device = :gpu)
    need(P, nout) = (b = CTQuantum.device_bytes(P.tables, P.ops, n, n; nout, phases = true); b.tables + b.states)
    # the count of the phases is that of the kernels, and what it counts is what is allocated
    propagate!(P, zeros(prob.model.m, 200), Float64[])
    PH = only(v for (k, v) in P.dtables.cache if k isa Tuple && first(k) === :k2b_PH)
    b = CTQuantum.device_bytes(P.tables, P.ops, n, n; phases = true)
    data = P.dtables.cache[:k2b][3]
    @test b.nph == data.nph == size(PH, 2)
    @test b.tables == sizeof(P.tables.G) + sizeof(P.tables.dcoef) + 16 * length(PH) + 36 * data.nseq
    two = need(CTQuantum.with_substeps(P, 2), 0)        # what the propagator of s = 2 asks for, before any gradient
    one = need(P, 1)
    @test one < two
    try
        CTQuantum.DEVICE_MEMORY_LIMIT[] = need(P, 0) ÷ 2
        e = try Propagator(prob; substeps = 1, device = :gpu); nothing catch e; e end
        @test e isa CTQuantum.DeviceMemoryError && occursin("N = 200 intervals with s = 1 substeps", e.msg)
        @test_throws CTQuantum.DeviceMemoryError CTQuantum.solve_problem(prob; device = :gpu, substeps = 1, max_iter = 3)
        # room for s = 1 and not for s = 2: the check runs on the CPU; then the refinement stage fails, the stage s = 1 is
        # returned and the notes say why
        CTQuantum.DEVICE_MEMORY_LIMIT[] = (one + two) ÷ 2
        r = @test_logs (:warn, r"the check of the substeps does not fit on the GPU and was run on the CPU") (:warn,
                        r"the refinement stage s = 2 failed .*need .* GB on the GPU.*Reduce N or substeps") match_mode = :any begin
            CTQuantum.solve_problem(prob; device = :gpu, refine_tol = 1e-300, retry = :none, g_target = 0.9999)
        end
        @test r.substeps == 1 && r.verification !== nothing && r.refined === false
        # the same room: the result is verified all the same, by a solve with s fixed or :auto, and by a multistart stopped
        # after its first probe
        for kw in ((; substeps = 1, max_iter = 3), (; g_target = 0.9999, refine_tol = 1.0), (; substeps = 1, multistart = 2, max_time = 1e-3))
            r = @test_logs (:warn, r"was run on the CPU") match_mode = :any begin
                CTQuantum.solve_problem(prob; device = :gpu, retry = :none, kw...)
            end
            @test r.verification.reference_substeps == 2 && r.refined !== nothing && r.substeps == 1
            haskey(kw, :g_target) && @test r.status === :target && r.converged
        end
        # the check on the CPU gives what the check on the GPU gives
        U = fill(0.3, prob.model.m, 200)
        host = CTQuantum.verification(P, U, Float64[])
        CTQuantum.DEVICE_MEMORY_LIMIT[] = typemax(Int)
        dev = CTQuantum.verification(P, U, Float64[])
        @test isapprox(host.g_exact, dev.g_exact; atol = 1e-12) && isapprox(host.Δ, dev.Δ; atol = 1e-12)
    finally
        CTQuantum.DEVICE_MEMORY_LIMIT[] = typemax(Int)
    end
    # a memory limit changes nothing once it is gone
    @test Propagator(prob; substeps = 1, device = :gpu) isa Propagator
end
