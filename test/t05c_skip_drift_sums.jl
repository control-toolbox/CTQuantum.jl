# The backward skips the sums of a drift-only block, and those of a drift diagonal term, when the model has
# no variables (q = 0). The gradients with the skip equal those without it (SKIP_DRIFT_SUMS[] = false), the
# skipped blocks and terms leave their accumulators zero, and a model with variables keeps every sum (the
# drift coefficients may depend on v): B4 (D = 3, 6, the D = 6 block drift-only), B5(b) (D = 4, 16) and B2(b)
# (D = 3, 9), whose large blocks are drift-only, and B4 with a variable scaling its drift terms. For the
# diagonal terms: B4 (a class with drift terms only), and two models where a class has drift and control
# diagonal terms together. Each case runs on the array path and on the (2a) kernels with the
# KernelAbstractions CPU backend.

using Test, LinearAlgebra, Random
using KernelAbstractions: KernelAbstractions
using CTQuantum: Term, quHamiltonian, quProblem, PointCondition, Propagator, gradients, gate_sums_needed, diag_sums_needed,
            SKIP_DRIFT_SUMS
import Main.TestModels as B

# a chain of three spins 1/2: the couplings Z Z (drift) and the detunings Z (controls) are diagonal and commute
function mixed_diagonal_chain()
    X, Z = ComplexF64[0 1; 1 0], ComplexF64[1 0; 0 -1]
    terms = [Term([1, 2], kron(Z, Z), true), Term([2, 3], kron(Z, Z), true), (Term([a], Z, false) for a in 1:3)...,
             (Term([a], X, false) for a in 1:3)...]
    return quHamiltonian([2, 2, 2], terms, (u, v) -> vcat([0.7, -0.4], u[1:6]), 6, 0)
end

function skip_check(model; N = 4, v = Float64[], kernels = false)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 0.5 * N, g = (v, Q) -> 0.0, points = pts)
    device = kernels ? (; device = :gpu, backend = KernelAbstractions.CPU()) : (; threaded = false)
    P = Propagator(prob; substeps = 1, layout = :standard, device...)   # small p selects the dense layout
    rng = Xoshiro(17)
    U = 2 .* rand(rng, model.m, N) .- 1
    n, k = size(P.E)
    seeds = [randn(rng, ComplexF64, n, k) for _ in 1:2]
    inst = [N, CTQuantum.point_indices(prob)[1]]
    need, need_diag = gate_sums_needed(P), diag_sums_needed(P)
    gs, vs, Ws = gradients(P, U, v, seeds, inst)
    SKIP_DRIFT_SUMS[] = false
    gf, vf, Wf = try
        gradients(P, U, v, seeds, inst)
    finally
        SKIP_DRIFT_SUMS[] = true
    end
    eu = maximum(norm(gs[l] - gf[l]) / norm(gf[l]) for l in eachindex(seeds))
    ev = isempty(v) ? 0.0 : maximum(norm(vs[l] - vf[l]) / max(norm(vf[l]), eps()) for l in eachindex(seeds))
    # the accumulators of the skipped blocks are zero, the others unchanged
    T = P.tables
    zero_skipped = all(g -> need[T.index[1, g]] || all(iszero, view(Ws.gate, :, :, g, :)), 1:CTQuantum.ngates(T))
    same_kept = all(g -> !need[T.index[1, g]] || view(Ws.gate, :, :, g, :) == view(Wf.gate, :, :, g, :), 1:CTQuantum.ngates(T))
    zero_skipped &= all(iszero, Ws.diag[:, .!need_diag, :])
    same_kept &= Ws.diag[:, need_diag, :] == Wf.diag[:, need_diag, :]
    # without the skip, every diagonal term has its sums
    full_diag = all(i -> norm(view(Wf.diag, :, i, :)) > 0, eachindex(need_diag))
    return (; need, need_diag, eu, ev, zero_skipped, same_kept, full_diag, vf, lay = T.layout)
end

@testset "no sums for drift-only blocks without variables$(kernels ? ", (2a) kernels" : "")" for kernels in (false, true)
    for (name, model, dskip) in (("B4 p=3", B.b4(3), 6), ("B5(b) p=2", B.b5b(2), 16), ("B2(b) p=2", B.b2b(2), 9))
        kernels && dskip > 12 && continue      # the KernelAbstractions kernel forms the sums (skip off) up to D = 12
        r = skip_check(model; kernels)
        lay = r.lay
        @info "skipped sums, $name: blocks (D, drift)" [(b.D, b.drift) for b in lay.blocks]
        @test any(.!r.need)                                       # some block is skipped
        @test all(i -> r.need[i] == !lay.blocks[i].drift, eachindex(lay.blocks))
        @test any(b -> b.drift && b.D == dskip, lay.blocks)
        @test r.eu <= 1e-14
        @test r.zero_skipped
        @test r.same_kept
        @test r.need_diag == .!lay.ddrift
    end
    # diagonal terms: classes with drift terms only (B4), and drift and control terms in one class
    for (name, model, mixed) in (("B4 p=3", B.b4(3), false), ("B3(a)", B.b3(:a), true), ("mixed chain", mixed_diagonal_chain(), true))
        r = skip_check(model; kernels)
        lay = r.lay
        @info "skipped diagonal sums, $name: drift flags per class" [lay.ddrift[c] for c in lay.class_diag]
        @test any(lay.ddrift) && r.need_diag == .!lay.ddrift
        @test any(c -> length(unique(lay.ddrift[c])) == 2, lay.class_diag) == mixed
        @test r.full_diag
        @test r.zero_skipped && r.same_kept
        @test r.eu <= 1e-14
    end
    # a variable on the drift terms: every sum is kept, the v-gradient is that of the full sums
    m0 = B.b4(3)
    coef = (u, v) -> begin
        a = m0.coef(u, eltype(v)[])
        [m0.terms[k].drift ? a[k] * (1 + v[1]) : a[k] * one(v[1]) for k in eachindex(a)]
    end
    mv = quHamiltonian(m0.dims, m0.terms, coef, m0.m, 1)
    r = skip_check(mv; v = [0.3], kernels)
    @test all(r.need) && all(r.need_diag) && any(r.lay.ddrift)
    @test r.full_diag && r.same_kept
    @test r.eu <= 1e-14 && r.ev <= 1e-14
    @test all(norm(x) > 0 for x in r.vf)
end
