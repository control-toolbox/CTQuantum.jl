# T9 for the skipped sums: the device backward skips the sums of a drift-only block and of a drift diagonal
# term without variables, on every path: the (2b) register path (B5(a) p = 8: drift-only D = 4 blocks), the slab
# (B4 p = 6: D = 6), the owner variant (B5(b) p = 3: D = 16; B2(b) p = 3: D = 9), the (2a) backward with the
# warp kernel and with the KernelAbstractions kernel. Gradients and accumulators against the host backward
# with the sums (SKIP_DRIFT_SUMS[] = false), relative error ≤ 1e-12; the skipped accumulators are zero.
# Diagonal terms: B4 p = 6 (drift only), B3(a) (a drift and a control term in one class).
# Included by runtests_gpu.jl after t09_2a_bwd_warp.jl.

using Test, CUDA, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, Propagator, gradients, gate_sums_needed, diag_sums_needed, SKIP_DRIFT_SUMS
import Main.TestModels as B

const XSK = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)

function t9skip_check(model; backward_kernel, N = 4, warp = true, skip = true)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 0.5 * N, g = (v, Q) -> 0.0, points = pts)
    Pk = Propagator(prob; substeps = 1, layout = :standard, device = :gpu, backward_kernel)
    Pc = Propagator(prob; substeps = 1, layout = :standard, threaded = false)
    rng = Xoshiro(29)
    U = 2 .* rand(rng, model.m, N) .- 1
    n, k = size(Pc.E)
    seeds = [randn(rng, ComplexF64, n, k) for _ in 1:2]
    inst = [N, CTQuantum.point_indices(prob)[1]]
    SKIP_DRIFT_SUMS[] = false
    gc, _, Wc = try
        gradients(Pc, U, Float64[], seeds, inst)
    finally
        SKIP_DRIFT_SUMS[] = true
    end
    need, need_diag = gate_sums_needed(Pk), diag_sums_needed(Pk)
    CTQuantum.BWD_GATE_GPU_ON[] = warp
    SKIP_DRIFT_SUMS[] = skip
    p2b = XSK.K2B_BWD_PASSES[]
    gk, _, Wk = try
        gradients(Pk, U, Float64[], seeds, inst)
    finally
        CTQuantum.BWD_GATE_GPU_ON[] = true
        SKIP_DRIFT_SUMS[] = true
    end
    ran2b = XSK.K2B_BWD_PASSES[] > p2b
    eg = maximum(norm(gk[l] - gc[l]) / norm(gc[l]) for l in eachindex(seeds))
    T = Pc.tables
    kept = [g for g in 1:CTQuantum.ngates(T) if need[T.index[1, g]]]
    skipped = [g for g in 1:CTQuantum.ngates(T) if !need[T.index[1, g]]]
    ea = norm(Wk.gate[:, :, kept, :] - Wc.gate[:, :, kept, :]) / norm(Wc.gate[:, :, kept, :])
    zs = all(iszero, Wk.gate[:, :, skipped, :]) && all(iszero, Wk.diag[:, .!need_diag, :])
    rel(a, b) = norm(b) == 0 ? norm(a) : norm(a - b) / norm(b)
    ed = rel(Wk.diag[:, need_diag, :], Wc.diag[:, need_diag, :])
    # with the sums on the device too (skip = false): every accumulator against the host, the summing code of the
    # large blocks (owner, slab, warp kernel) still checked
    eall = max(norm(Wk.gate - Wc.gate) / norm(Wc.gate), rel(Wk.diag, Wc.diag))
    return (; eg, ea, ed, zs, eall, nskip = length(skipped), need_diag, lay = T.layout, ran2b)
end

@testset "T9: no sums for drift-only blocks ($name, $bk$(warp ? "" : ", KA"))" for (name, model) in
        (("B5(a) p=8", B.b5a(8)), ("B4 p=6", B.b4(6)), ("B3(a)", B.b3(:a)), ("B5(b) p=3", B.b5b(3)), ("B2(b) p=3", B.b2b(3))),
        (bk, warp) in ((:k2b, true), (:k2a, true), (:k2a, false))
    r = t9skip_check(model; backward_kernel = bk, warp)
    @test r.nskip > 0
    @test r.eg <= 1e-12
    @test r.ea <= 1e-12
    @test r.ed <= 1e-12
    @test r.need_diag == .!r.lay.ddrift
    @test r.zs
    name == "B3(a)" && @test any(c -> length(unique(r.lay.ddrift[c])) == 2, r.lay.class_diag)
    startswith(name, "B4") && @test any(r.lay.ddrift) && !any(r.need_diag)
    bk === :k2b && @test r.ran2b
    @info "T9 skipped sums, $name, $bk" r.eg r.ea r.nskip
    # the same with the sums on the device (SKIP_DRIFT_SUMS[] = false): the summing paths of the drift-only blocks;
    # not for the KernelAbstractions (2a) kernel with D = 16 (B5(b)), which forms sums only up to D = 12
    if !(bk === :k2a && !warp && startswith(name, "B5(b)"))
        rs = t9skip_check(model; backward_kernel = bk, warp, skip = false)
        @test rs.eg <= 1e-12
        @test rs.eall <= 1e-12
        bk === :k2b && @test rs.ran2b
        @info "T9 skipped sums, $name, $bk, sums on" rs.eg rs.eall
    end
end
