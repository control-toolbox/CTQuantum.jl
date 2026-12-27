# T9 for the (2b) backward kernel: the column-resident backward of
# the CUDA extension (one launch per adjoint) against the array path: gradients, accumulators (gates
# and diagonal terms) and the drifts, relative error ≤ 1e-12 (atomics); three adjoints, one at an
# internal point. Cases with every block D ≤ 4: B0, B5(a) p = 4, 8, 10, a diagonal outer class merged across
# intervals; BM4 and Strang; s = 1 and 2. The shared-accumulator path (D = 5, 6): B4 p = 6, 7 and B4 p = 4 +
# 14N, with 32, 64 and 128 threads (B4 p = 4, n = 24, selects the dense layout). The rule of `backward_kernel
# = :auto` (D ≤ 6 or D ≥ 7 on the owner variant up to 16; n_col ≥ the crossover, k2b_bwd_select); the owner
# variant (B2(b) p = 3, D = 9; B5(b) p = 3, D = 16; B4 p = 6 with it forced from D = 5) and the refusal of
# `:k2b` without it; the compile-time checks, with the production argument types and the shared path. Included
# by runtests_gpu.jl after t09_ka2a_backward.jl (t9_mixed_model, t9b_best_L2, diag_control_chain).

using Test, CUDA, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, Propagator, gradients, SKIP_DRIFT_SUMS
import Main.TestModels as B

const X2BB = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)

function t9b2_check(model; layout, composition = :bm4, substeps = 1, class_order = nothing, columns = :all, N = 6,
                    backward_kernel = :k2b, sums = false)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 0.5 * N, g = (v, Q) -> 0.0, points = pts, columns)
    kw = (; substeps, composition, layout, class_order)
    # the same layout on both sides, that of the device: the selection of :auto depends on the device
    Pk = Propagator(prob; kw..., device = :gpu, backward_kernel)
    Pc = Propagator(prob; kw..., layout = layout === :auto ? Pk.analysis.selected : layout, threaded = false)
    rng = Xoshiro(93)
    U = 2 .* rand(rng, model.m, N) .- 1
    n, k = size(Pc.E)
    jp = CTQuantum.point_indices(prob)[1]
    seeds = [randn(rng, ComplexF64, n, k) for _ in 1:3]
    inst = [N, jp, N]                                   # two adjoints at t_N, one at the internal point
    # sums = true: the sums of every block, drift-only ones included (SKIP_DRIFT_SUMS[] = false on both sides),
    # so that the summing code of the large blocks is compared, which the backward skips without variables
    oldskip = SKIP_DRIFT_SUMS[]
    SKIP_DRIFT_SUMS[] = !sums
    gc, vc, Wc, gk, vk, Wk, ran = try
        gc, vc, Wc = gradients(Pc, U, Float64[], seeds, inst)
        before = X2BB.K2B_BWD_PASSES[]
        gk, vk, Wk = gradients(Pk, U, Float64[], seeds, inst)
        gc, vc, Wc, gk, vk, Wk, X2BB.K2B_BWD_PASSES[] > before
    finally
        SKIP_DRIFT_SUMS[] = oldskip
    end
    sums && @test norm(Wc.gate) > 0
    eg = maximum(norm(gk[l] - gc[l]) / norm(gc[l]) for l in eachindex(seeds))
    ea = norm(Wc.gate) == 0 ? norm(Wk.gate) : norm(Wk.gate - Wc.gate) / norm(Wc.gate)   # all sums may be skipped
    ed = norm(Wc.diag) == 0 ? norm(Wk.diag) : norm(Wk.diag - Wc.diag) / norm(Wc.diag)
    @test eg <= 1e-12
    @test ea <= 1e-12
    @test ed <= 1e-12
    @test Wk.drift <= 1e-10 && Wk.drift_points <= 1e-10
    @test abs(Wk.drift - Wc.drift) <= 1e-13 && abs(Wk.drift_points - Wc.drift_points) <= 1e-13
    return (; eg, ea, ed, L = Pc.layout.L, ran)
end

@testset "T9 backward, (2b) on CUDA ($name, $comp)" for (name, model) in
        (("B0", B.b0()), ("B5(a) p=4", B.b5a(4)), ("B5(a) p=8", B.b5a(8)), ("B5(a) p=10", B.b5a(10))),
        comp in (:bm4, :strang)
    big = CTQuantum.dimension(model) >= 512
    for (label, layout) in (("best L ≥ 2", :L2), ("standard", :standard), ("selected", :auto))
        lay = layout === :L2 ? t9b_best_L2(model) : layout
        P0 = Propagator(quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0); layout = lay, substeps = 1)
        all(b -> b.D <= 4, P0.layout.blocks) || continue          # the register path (D ≤ 4); D = 5, 6 below
        for s in (big ? (1,) : (1, 2))
            r = t9b2_check(model; layout = lay, composition = comp, substeps = s)
            @test r.ran
            s == 1 && @info "T9 (2b) backward $name, $comp, $label" r.L errors = (r.eg, r.ea, r.ed)
        end
    end
end

@testset "T9 (2b) backward: merged phases across intervals (diagonal outer class)" begin
    model = diag_control_chain()
    an = CTQuantum.analyze_layers(model)
    ib = best_L2(an)
    cls = an.candidates[ib].classes
    d = findfirst(C -> all(b -> b.diagonal, C), cls)
    P0 = Propagator(quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0); layout = ib, substeps = 1)
    if all(b -> b.D <= 4, P0.layout.blocks)
        for comp in (:bm4, :strang)
            r = t9b2_check(model; layout = ib, class_order = vcat(d, setdiff(1:length(cls), d)), composition = comp)
            @test r.ran
        end
    else
        @info "diag_control_chain: a block with D > 4, skipped"
    end
end

@testset "T9 (2b) backward, shared accumulators for D = 5, 6 ($name, $comp, $T threads)" for (name, model) in
        (("B4 p=6", B.b4(6)), ("B4 p=7", B.b4(7)), ("B4 p=4+14N", B.b4(4; nitrogen = true))),
        comp in (:bm4, :strang), T in (32, 64, 128)
    P0 = Propagator(quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0); layout = :auto, substeps = 1)
    DS = X2BB._layout_DS(P0.layout)
    @test any(>=(X2BB.K2B_BWD_DSHARED[]), DS) && maximum(DS) <= X2BB.K2B_BWD_DMAX
    X2BB.K2B_BWD_THREADS[] = T
    try
        cfg = X2BB.k2b_bwd_config(P0.layout.n, DS)
        @test cfg.NW == T ÷ 32 && cfg.VS == 2 * maximum(DS)^2 && cfg.DMIN == X2BB.K2B_BWD_DSHARED[]
        for s in (T == 64 ? (1, 2) : (1,))
            r = t9b2_check(model; layout = :auto, composition = comp, substeps = s)
            @test r.ran
            s == 1 && T == 64 && @info "T9 (2b) backward shared $name, $comp" DS r.L errors = (r.eg, r.ea, r.ed)
            rs = t9b2_check(model; layout = :auto, composition = comp, substeps = s, sums = true)   # the slab sums
            @test rs.ran
            s == 1 && T == 64 && @info "T9 (2b) backward shared $name, $comp, all sums" errors = (rs.eg, rs.ea, rs.ed)
        end
    finally
        X2BB.K2B_BWD_THREADS[] = 0
    end
end

@testset "T9 (2b) backward: the rule of backward_kernel = :auto, and :k2b refused for D > 6" begin
    # B5(a) p = 8 (n = 256, D ≤ 4): all columns ≥ the crossover → (2b); 8 columns → (2a); :k2a → (2a)
    m = B.b5a(8)
    r = t9b2_check(m; layout = :auto, backward_kernel = :auto)
    @test r.ran == (CTQuantum.dimension(m) >= X2BB.K2B_BWD_NCOL_MIN[])
    r = t9b2_check(m; layout = :auto, backward_kernel = :auto, columns = collect(1:8))
    @test r.ran                                              # no column threshold since the crossover from 1 column
    r = t9b2_check(m; layout = :auto, backward_kernel = :k2a)
    @test !r.ran
    # B4 p = 6 (D = 3, 6): :auto runs (2b) with the shared accumulators (k2b_bwd_select), and (2a) with
    # K2B_BWD_SHARED_ON[] = false (the shared path off), where :k2b is an error
    m4 = B.b4(6)
    n4 = CTQuantum.dimension(m4)
    r = t9b2_check(m4; layout = :auto, backward_kernel = :auto)
    @test r.ran == X2BB.k2b_bwd_select(n4, n4, X2BB.k2b_bwd_config(n4, (3, 6)))
    X2BB.K2B_BWD_SHARED_ON[] = false
    try
        r = t9b2_check(m4; layout = :auto, backward_kernel = :auto)
        @test !r.ran
        @test_throws ArgumentError t9b2_check(m4; layout = :auto, backward_kernel = :k2b)
    finally
        X2BB.K2B_BWD_SHARED_ON[] = true
    end
    # B5(b) p = 3 (bonds D = 16): :auto runs the owner variant of (2b); with the owner variant off
    # (K2B_BWD_DOWNER[] = typemax) :auto runs (2a) and :k2b is an error
    m5 = B.b5b(3)
    r = t9b2_check(m5; layout = :auto, backward_kernel = :auto)
    @test r.ran
    X2BB.K2B_BWD_DOWNER[] = typemax(Int)
    try
        r = t9b2_check(m5; layout = :auto, backward_kernel = :auto)
        @test !r.ran
        @test_throws ArgumentError t9b2_check(m5; layout = :auto, backward_kernel = :k2b)
    finally
        X2BB.K2B_BWD_DOWNER[] = 7
    end
end

@testset "T9 (2b) backward, owner variant for large blocks ($name, $comp, $T threads)" for (name, model) in
        (("B2(b) p=3", B.b2b(3)), ("B5(b) p=3", B.b5b(3)), ("B4 p=6, owner from D = 5", B.b4(6))),
        comp in (:bm4, :strang), T in (32, 64, 128)
    # blocks with D ≥ K2B_BWD_DOWNER[] (7: B2(b) D = 9, B5(b) D = 16) split the D × D sums over the threads; on
    # B4 the owner variant is forced for D = 6 (K2B_BWD_DOWNER[] = 5) to test it against the array path on
    # another block size
    down = startswith(name, "B4") ? 5 : 7
    X2BB.K2B_BWD_DOWNER[] = down
    X2BB.K2B_BWD_THREADS[] = T
    try
        # the layout of the device (the CPU selection of :auto can differ: B2(b) p=3 is dense there)
        P0 = Propagator(quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0); layout = :auto, substeps = 1,
                        device = :gpu, backward_kernel = :k2b)
        DS = X2BB._layout_DS(P0.layout)
        @test any(>=(down), DS) && maximum(DS) <= X2BB.K2B_BWD_DMAX_OWNER
        cfg = X2BB.k2b_bwd_config(P0.layout.n, DS)
        @test cfg.DOWN == down && cfg.VS == 0
        for s in (T == 64 ? (1, 2) : (1,))
            r = t9b2_check(model; layout = :auto, composition = comp, substeps = s)
            @test r.ran
            s == 1 && T == 64 && @info "T9 (2b) backward owner $name, $comp" DS r.L errors = (r.eg, r.ea, r.ed)
            rs = t9b2_check(model; layout = :auto, composition = comp, substeps = s, sums = true)   # the owner sums
            @test rs.ran
            s == 1 && T == 64 && @info "T9 (2b) backward owner $name, $comp, all sums" errors = (rs.eg, rs.ea, rs.ed)
        end
    finally
        X2BB.K2B_BWD_THREADS[] = 0
        X2BB.K2B_BWD_DOWNER[] = 7
    end
end

@testset "T9 (2b) backward: the thread rule of the shared path (one block per SM → 128)" begin
    dev = CUDA.device()
    shsm = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
    for n in (96, 768, 2304)                                 # B4 p = 6, 9 and p = 9 + 14N (D = 3, 6)
        cfg = X2BB.k2b_bwd_config(n, (3, 6))
        s64 = X2BB._k2b_bwd_shmem(n, cfg.VMAX, 2, cfg.VS)
        @test cfg.NW == (shsm ÷ (s64 + 1024) < 2 ? 4 : 2)
    end
    @test X2BB.k2b_bwd_config(96, (3, 6)).NW == 2           # small n: 64 threads on any GPU
    nwo = CUDA.capability(CUDA.device()) >= v"9" ? 4 : 2    # owner variant below n = 256: 128 threads on the H100, 64 before it
    @test X2BB.k2b_bwd_config(243, (3, 9)).NW == nwo
    @test X2BB.k2b_bwd_config(64, (4, 16)).NW == nwo
    @test X2BB.k2b_bwd_threads_owner(243; dev = CUDA.device()) == 32 * nwo
    @test X2BB.k2b_bwd_config(256, (4, 16)).NW == 2         # from n = 256: 64
    @test X2BB.k2b_bwd_config(64, (2, 4)).NW == 1           # register path only: 32 below n = 256, unchanged
    X2BB.K2B_BWD_THREADS[] = 32                              # the bench override still wins
    try
        @test X2BB.k2b_bwd_config(2304, (3, 6)).NW == 1
    finally
        X2BB.K2B_BWD_THREADS[] = 0
    end
end

# The compile-time checks of T9: the kernel is compiled with the arguments of its launch, built by the helper
# `k2b_bwd_args` that `backward_2b!` uses (ComplexF64 phase table of `k2b_phase_table!`, the launch shape of
# `k2b_bwd_config`), so the specialisation checked is the one production runs. The register path (every block D
# ≤ 4) and the shared-accumulator path (D = 5, 6: B4, every NV case).
#
# Exemptions (accepted): the shared-accumulator path uses local memory, 96 B per thread on the A100 (80 B with an
# earlier compiler stack: B4 p = 6 and p = 9, 255 registers, no local access in the PTX: a spill by ptxas of the
# register allocation, not data placed in local memory by the code), and the owner variant (D = 7 to 16) carries the
# frames recorded below (744 B at D = 9 on the A100). States, accumulators and gradients pass T9 above with them, and
# (2b) is the faster backward on these rows. T9 asks for no local memory: these two paths are the exceptions, bounded
# by K2B_BWD_SHARED_LOCAL_MAX_BY_CAP and K2B_BWD_OWNER_LOCAL_MAX_BY_CAP; any increase fails (as the register path,
# which must stay at 0 B). The (2b) forward has the analogous, reported exemption of a block of size 9
# (t09_2b_forward.jl, T1 mixed).
#
# Registers: the backward kernels sit at 254 to 255 registers (A100), the hardware maximum per thread, so a bound
# on the count cannot catch a regression; more register pressure shows as local memory (a spill), which is what
# the bounds on local memory catch. The count is recorded (@info) and the launch shape checked against it (the
# threads of the launch fit the compiled kernel).
#
# Bytes per thread, the exemption of the shared-accumulator path,
# per compute capability as measured with the compiler stack of test/gpu/Manifest.toml: A100 (sm_80) 96 B, H100
# (sm_90) 112 B (KernelAbstractions 0.10.9, GPUCompiler 2.26.0, LLVM.jl 10.8.3, CUDA.jl 6.6.0). With an earlier
# stack (KernelAbstractions 0.10.7, GPUCompiler 2.22.2) they were 80 B and 96 B. An unmeasured capability gets the
# largest, with a warning.
const K2B_BWD_SHARED_LOCAL_MAX_BY_CAP = Dict(v"8.0" => 96, v"9.0" => 112)
# The owner variant (D = 7 to 16) does not meet T9 either: its frame, a spill by ptxas at 255 registers (no local
# access in the PTX), is recorded here as a bound per capability and per largest block size, measured with the same
# stack: D = 9 (B2(b)) 744 B on the A100 and 720 B on the H100, D = 16 (B5(b)) 32 B and 24 B. The frames do not depend
# on n or on the thread count (64 or 128). Any increase fails.
const K2B_BWD_OWNER_LOCAL_MAX_BY_CAP = Dict(v"8.0" => Dict(9 => 744, 16 => 32), v"9.0" => Dict(9 => 720, 16 => 24))
function _t9_cap()
    c = CUDA.capability(CUDA.device())
    return VersionNumber(c.major, c.minor)
end
function k2b_bwd_shared_local_max()
    cap = _t9_cap()
    haskey(K2B_BWD_SHARED_LOCAL_MAX_BY_CAP, cap) && return K2B_BWD_SHARED_LOCAL_MAX_BY_CAP[cap]
    b = maximum(values(K2B_BWD_SHARED_LOCAL_MAX_BY_CAP))
    @warn "T9 (2b) backward: no local-memory exemption measured for capability $cap; using the largest measured, $b B" maxlog = 1
    return b
end
function k2b_bwd_owner_local_max(Dmax)
    cap = _t9_cap()
    t = get(K2B_BWD_OWNER_LOCAL_MAX_BY_CAP, cap, nothing)
    t !== nothing && haskey(t, Dmax) && return t[Dmax]
    b = maximum(maximum(values(d)) for d in values(K2B_BWD_OWNER_LOCAL_MAX_BY_CAP))   # no frame for this D: the largest recorded
    @warn "T9 (2b) backward, owner variant: no frame measured for capability $cap and D = $Dmax; using the largest measured, $b B" maxlog = 1
    return b
end

@testset "T9 (2b) backward: compile-time checks ($name)" for (name, model) in
        (("B0", B.b0()), ("B5(a) p=8", B.b5a(8)), ("B5(a) p=10", B.b5a(10)), ("B4 p=6", B.b4(6)), ("B4 p=9", B.b4(9)),
         ("B2(b) p=3", B.b2b(3)), ("B5(b) p=3", B.b5b(3)), ("B5(b) p=4", B.b5b(4)))     # the owner variant
    prob = quProblem(model; N = 2, tf = 1.0, g = (v, Q) -> 0.0, points = [PointCondition(0.5, (v, Q) -> [0.0], [0.0], [0.0])])
    P = Propagator(prob; substeps = 1, device = :gpu)
    CTQuantum.propagate!(P, zeros(model.m, 2), Float64[])
    DT = P.dtables
    data = DT.cache[:k2b][3]
    n, k = size(P.E)
    @test X2BB.k2b_bwd_reason(P) === nothing                              # the (2b) backward applies
    cfg = X2BB.k2b_bwd_config(n, data.DS)
    shared = cfg.VS > 0                                                    # the launch shape says which path runs
    owner = maximum(data.DS) >= cfg.DOWN                                   # D = 7 to 16: the owner variant (also beside a slab)
    if shared                                                              # D = 5, 6: the shared accumulators
        @test cfg.VS == 2 * maximum(data.DS)^2 && cfg.DMIN == X2BB.K2B_BWD_DSHARED[] && maximum(data.DS) <= X2BB.K2B_BWD_DMAX
    end
    if owner
        @test cfg.DOWN == X2BB.K2B_BWD_DOWNER[] && maximum(data.DS) <= X2BB.K2B_BWD_DMAX_OWNER
        shared || @test cfg.NW == X2BB.k2b_bwd_threads_owner(n; dev = CUDA.device()) ÷ 32
    end
    if !shared && !owner                                                   # D ≤ 4: the register path only
        @test X2BB.k2b_bwd_threads(n) == (n < 256 ? 32 : 64)              # the size rule
        @test cfg.VS == 0 && cfg.NW == X2BB.k2b_bwd_threads(n) ÷ 32
    end
    dw = CTQuantum.DeviceBackwardWork(P, 1)
    PH = X2BB.k2b_phase_table!(DT, data)
    @test eltype(PH) == ComplexF64
    S = CUDA.zeros(ComplexF64, n, data.M == 0 ? 1 : k, max(data.M, 1))   # as backward_2b! allocates it
    args = X2BB.k2b_bwd_args(reshape(dw.Q, n, k), reshape(dw.tmp, n, k), S, dw, DT, PH, data, n, cfg, Int32(1),
                             data.nseq + 1, Int32(1), true)
    kern = @cuda launch = false always_inline = true X2BB.k2b_backward_kernel!(args...)
    tt = Tuple{map(a -> typeof(cudaconvert(a)), args)...}
    ptx = sprint(io -> CUDA.code_ptx(io, X2BB.k2b_backward_kernel!, tt; kernel = true, always_inline = true))
    cnt(r) = count(_ -> true, eachmatch(r, ptx))
    nfma = cnt(r"fma\.rn\.f64")
    nlocal = cnt(r"(ld|st)\.local") + cnt(r"__local_depot") + cnt(r"cvta\.local") + cnt(r"throw_|report_exception")
    regs = CUDA.registers(kern)
    lbytes = CUDA.memory(kern).local
    threads = 32cfg.NW
    @info "T9 (2b) backward compile-time $name" path = shared ? "shared accumulators" : owner ? "owner" : "registers" DS = data.DS fma = nfma local_accesses = nlocal local_bytes = lbytes registers = regs threads shmem = cfg.shmem maxthreads = CUDA.maxthreads(kern)
    @test nlocal == 0                                                      # no local access written in the PTX
    if shared || owner
        # with both a slab and owner blocks the frame is bounded by the larger of the two exemptions
        lmax = max(shared ? k2b_bwd_shared_local_max() : 0, owner ? k2b_bwd_owner_local_max(maximum(data.DS)) : 0)
        # the stated exemptions, no more (these paths use a little local memory); on a
        # failure the message gives the value and the device, for a bound per capability
        lbytes <= lmax ||
            @error "T9 (2b) backward $name ($(shared ? "shared" : "")$(owner ? " owner" : "")): local memory $lbytes B above the recorded $lmax B" device = CUDA.name(CUDA.device()) capability = CUDA.capability(CUDA.device()) registers = regs
        @test lbytes <= lmax
        lbytes < lmax && @info "T9 (2b) backward $name: local memory $lbytes B, below the recorded $lmax B: tighten it"
    else
        @test lbytes == 0                                                  # T9: no local memory, no spill
    end
    # state, adjoint and outer product fused, per D; the owner variant splits the sums of its blocks over the threads,
    # so only its smaller blocks are counted
    @test nfma >= sum(D -> 3 * (4 * D^2 - 4D), owner ? filter(<(cfg.DOWN), data.DS) : data.DS; init = 0)
    @test regs <= 255 && threads <= CUDA.maxthreads(kern)     # the launch shape fits the compiled kernel
    @test !occursin(r"(div|rem)\.(s|u)64", ptx)
end
