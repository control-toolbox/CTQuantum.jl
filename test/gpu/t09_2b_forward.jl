# T9 for the (2b) forward kernel: the column-resident
# kernel of the CUDA extension against the array path (relative error ≤ 1e-13 on q_N and q_{j_i}),
# with a check that (2b) did run, and the compile-time checks of T9 on the kernel actually
# launched: complex arithmetic fused (fma.rn.f64), no local memory (PTX and CUDA.memory), registers
# within the limit of the block size. Cases: B4 (p = 6, 9) and B5(a) (p = 8, 10), plus
# the mixed dimensions of T1, B0 and B1, BM4 and Strang, s = 1 and 2, the selected, best L ≥ 2 and
# standard layouts. Included by runtests_gpu.jl after t09_ka2a_forward.jl (t9_check, best_L2_of).

using Test, CUDA, LinearAlgebra, Random
using CTQuantum: Propagator, quProblem, PointCondition, propagate!
import Main.TestModels as B

const X2B = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)

"""States of (2b) against the array path, and whether (2b) ran (the pass counter moved)."""
function t9_2b_check(name, model; layout, composition = :bm4, substeps = 1)
    before = X2B.K2B_PASSES[]
    eN, ej, L = t9_check(name, model; layout, composition, substeps)
    return eN, ej, L, X2B.K2B_PASSES[] > before
end

@testset "T9 forward, (2b) on CUDA ($name, $comp)" for (name, model) in
        (("T1 mixed dimensions", t9_mixed_model()), ("B0", B.b0()), ("B1", B.b1()), ("B4 p=6", B.b4(6)),
         ("B4 p=9", B.b4(9)), ("B5(a) p=8", B.b5a(8)), ("B5(a) p=10", B.b5a(10)), ("B2(b) p=4", B.b2b(4)),
         ("B5(b) p=4", B.b5b(4))), comp in (:bm4, :strang)
    big = CTQuantum.dimension(model) >= 512
    for (label, layout) in (("best L ≥ 2", :L2), ("standard", :standard), ("selected", :auto))
        lay = layout === :L2 ? best_L2_of(model) : layout
        for s in (big ? (1,) : (1, 2))
            eN, ej, L, ran = t9_2b_check(name, model; layout = lay, composition = comp, substeps = s)
            # (2b) applies whenever the column fits and the blocks have D ≤ 16 (the dense layout of B1 at n = 12
            # included); the dense layout of a larger case runs (2a)
            P = Propagator(quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0); layout = lay, substeps = 1, device = :gpu)
            expect = all(b -> b.D <= X2B.K2B_DMAX, P.layout.blocks)
            @test ran == expect
            s == 1 && @info "T9 (2b) forward $name, $comp, $label" L ran errors = (eN, ej)
        end
    end
end

@testset "T9 (2b): merged phases across intervals (diagonal outer class), and the θ fallback" begin
    model = diag_control_chain()
    an = CTQuantum.analyze_layers(model)
    ib = best_L2(an)
    cls = an.candidates[ib].classes
    d = findfirst(C -> all(b -> b.diagonal, C), cls)
    for comp in (:bm4, :strang)
        _, _, _, ran = t9_2b_check("diagonal C_1", model; layout = ib, composition = comp)
        @test ran
    end
    # exp(-iθ) of the kernel against cis(-θ) on the host, over the range it accepts
    θs = vcat(range(-50, 50; length = 4001), 10.0 .^ range(-8, log10(X2B.K2B_THETA_MAX) - 1e-9; length = 400),
              -(10.0 .^ range(-8, 6; length = 400)))
    dθ = CuArray(θs)
    out = similar(dθ, ComplexF64)
    out .= X2B._k2b_cis_neg.(dθ)
    @test maximum(abs.(Array(out) .- cis.(-θs))) <= 2e-15
end

@testset "T9 (2b): the row variant of the forward" begin
    # the rule: D ≥ 9 with fewer groups than threads (B2(b): D = 9, 9 groups at 128 threads; B5(b) p = 4: D = 16,
    # 16 groups at 64; B5(b) p = 5: 64 groups at 64, one thread per group; D ≤ 6 never)
    for (name, model, rows) in (("B2(b) p=4", B.b2b(4), (9,)), ("B5(b) p=4", B.b5b(4), (16,)), ("B5(b) p=5", B.b5b(5), ()),
                                ("B4 p=9", B.b4(9), ()), ("T1 mixed", t9_mixed_model(), (9,)))
        P = Propagator(quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0); substeps = 1, device = :gpu)
        T = X2B.k2b_threads(P.layout.n, X2B.k2b_maxD(P.dtables))
        @test X2B.k2b_fwd_rows(P.layout, T) == rows
    end
    # every size by rows, whatever the number of groups (D = 3, 4, 9 in one kernel), and none: states as above
    try
        X2B.K2B_FWD_DROW_REF[] = 2; X2B.K2B_FWD_NGRULE[] = false
        for comp in (:bm4, :strang)
            eN, ej, _, ran = t9_2b_check("T1 mixed, all rows", t9_mixed_model(); layout = :auto, composition = comp)
            @test ran
        end
        X2B.K2B_FWD_DROW_REF[] = typemax(Int)
        _, _, _, ran = t9_2b_check("T1 mixed, no rows", t9_mixed_model(); layout = :auto)
        @test ran
    finally
        X2B.K2B_FWD_DROW_REF[] = X2B.K2B_FWD_DROW; X2B.K2B_FWD_NGRULE[] = true
    end
end

@testset "T9 (2b): compile-time checks ($name)" for (name, model) in
        (("B1", B.b1()), ("B4 p=6", B.b4(6)), ("B4 p=8", B.b4(8)), ("B5(a) p=8", B.b5a(8)), ("B5(a) p=10", B.b5a(10)), ("T1 mixed", t9_mixed_model()),
         ("B2(b) p=4", B.b2b(4)), ("B5(b) p=4", B.b5b(4)), ("B5(b) p=5", B.b5b(5)))
    prob = quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0, points = [PointCondition(0.5, (v, Q) -> [0.0], [0.0], [0.0])])
    P = Propagator(prob; substeps = 1, device = :gpu)
    lay = P.layout
    if !all(b -> b.D <= X2B.K2B_DMAX, lay.blocks)
        @info "T9 (2b) compile-time: $name runs (2a) (a block with D > $(X2B.K2B_DMAX))"
        continue
    end
    propagate!(P, zeros(model.m, 2), Float64[])
    DT = P.dtables
    data = DT.cache[:k2b][3]
    n = lay.n
    Q = CUDA.zeros(ComplexF64, n, 2)
    S = CUDA.zeros(ComplexF64, n, 2, 1)
    maxD = X2B.k2b_maxD(DT)
    threads = X2B.k2b_threads(n, maxD)
    rows = X2B.k2b_fwd_rows(lay, threads)   # the kernel of the launch (forward_2b!)
    args = (Q, S, DT.G, X2B.k2b_phase_table!(DT, data), data.seq, data.bases, data.offs, data.blk, data.Dk, Int32(n),
            data.nseq, Val(data.DS), Val(rows))
    kern = @cuda launch = false always_inline = true X2B.k2b_forward_kernel!(args...)
    tt = Tuple{map(a -> typeof(cudaconvert(a)), args)...}
    ptx = sprint(io -> CUDA.code_ptx(io, X2B.k2b_forward_kernel!, tt; kernel = true, always_inline = true))
    cnt(r) = count(_ -> true, eachmatch(r, ptx))
    nfma, nmul, nadd = cnt(r"fma\.rn\.f64"), cnt(r"\bmul(\.rn)?\.f64"), cnt(r"\b(add|sub)(\.rn)?\.f64")
    nlocal = cnt(r"(ld|st)\.local") + cnt(r"__local_depot") + cnt(r"cvta\.local")   # direct and generic local accesses
    regs = CUDA.registers(kern)
    @info "T9 (2b) compile-time $name" DS = data.DS rows fma = nfma mul = nmul add_sub = nadd local_accesses = nlocal local_bytes = CUDA.memory(kern).local registers = regs threads maxthreads = CUDA.maxthreads(kern)
    @test nlocal == 0
    # the D = 9 path one thread per group spilled (255 registers, 664 B); by rows it does not
    @test CUDA.memory(kern).local == 0
    # the gate products fused, one code path per D: a D × D product per thread, or one row by rows
    @test nfma >= sum(D -> D in rows ? 4D - 4 : 4 * D^2 - 4D, data.DS)
    @test nmul + nadd <= nfma ÷ 2                                     # the rest is index and phase arithmetic
    @test regs <= 255 && regs * threads <= 65536 && threads <= CUDA.maxthreads(kern)
    # the thread rule: by n and the largest block D
    @test threads == (6 <= maxD <= 8 && 512 <= n < 2048 ? 32 : 6 <= maxD <= 8 && 256 <= n < 512 ? 64 :
                      maxD >= 16 && n < 512 ? 64 : n < 512 ? 128 : 64)
    @test X2B.k2b_threads(768, 6) == 32 && X2B.k2b_threads(2304, 6) == 64 && X2B.k2b_threads(96, 6) == 128
    @test X2B.k2b_threads(384, 6) == 64 && X2B.k2b_threads(192, 6) == 128 && X2B.k2b_threads(256, 8) == 64 && X2B.k2b_threads(384, 4) == 128
    @test X2B.k2b_threads(256, 16) == 64 && X2B.k2b_threads(1024, 16) == 64 && X2B.k2b_threads(256, 4) == 128 && X2B.k2b_threads(1024, 4) == 64
    @test !occursin(r"(div|rem)\.(s|u)64", ptx)
    # the phase table of the pass: no local memory, and PH[:, p] = exp(-iθ_p) of the
    # host formula for every phase entry of the sequence (the kernel then applies it by a load)
    if data.nph > 0
        pk = @cuda launch = false X2B.k2b_phase_table_kernel!(X2B.k2b_phase_table!(DT, data), DT.dcoef, DT.dg, data.seq,
                                                              data.wts, data.cdk, data.cdterms, data.phe, Int32(n))
        @test CUDA.memory(pk).local == 0
        PH = Array(X2B.k2b_phase_table!(DT, data)); seq = Array(data.seq); wts = Array(data.wts)
        dc = Array(DT.dcoef); dg = Array(DT.dg); cdk = Array(data.cdk); cdt = Array(data.cdterms)
        err = 0.0
        for (p, e) in enumerate(Array(data.phe))
            l, j1, j2 = seq[2, e], seq[3, e], seq[4, e]
            θ = [sum(k -> (wts[1, e] * dc[j1, k] + (j2 > 0 ? wts[2, e] * dc[j2, k] : 0.0)) * dg[k, x],
                     cdt[cdk[1, l]:cdk[2, l]]; init = 0.0) for x in 1:n]
            err = max(err, maximum(abs, PH[:, p] .- cis.(-θ)))
        end
        @test err <= 1e-13
    end
end
