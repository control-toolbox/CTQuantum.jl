# The backward skips the sums of a drift-only block when the model has no variables (q = 0). The
# gradients with the skip equal those without it (SKIP_DRIFT_SUMS[] = false), the skipped blocks leave
# their accumulators zero, and a model with variables keeps every sum (the drift coefficients may depend
# on v): B4 (D = 3, 6, the D = 6 block drift-only), B5(b) (D = 4, 16) and B2(b) (D = 3, 9), whose large
# blocks are drift-only, and B4 with a variable scaling its drift terms.

using Test, LinearAlgebra, Random
using quOC: quHamiltonian, quProblem, PointConstraint, Propagator, gradients, gate_sums_needed, SKIP_DRIFT_SUMS
import quOC.Benchmarks as B

function skip_check(model; N = 4, v = Float64[])
    pts = [PointConstraint(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 0.5 * N, g = (v, Q) -> 0.0, points = pts)
    P = Propagator(prob; substeps = 1, threaded = false, layout = :standard)   # small p selects the dense layout
    rng = Xoshiro(17)
    U = 2 .* rand(rng, model.m, N) .- 1
    n, k = size(P.E)
    seeds = [randn(rng, ComplexF64, n, k) for _ in 1:2]
    inst = [N, quOC.point_indices(prob)[1]]
    need = gate_sums_needed(P)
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
    zero_skipped = all(g -> need[T.index[1, g]] || all(iszero, view(Ws.gate, :, :, g, :)), 1:quOC.ngates(T))
    same_kept = all(g -> !need[T.index[1, g]] || view(Ws.gate, :, :, g, :) == view(Wf.gate, :, :, g, :), 1:quOC.ngates(T))
    return (; need, eu, ev, zero_skipped, same_kept, vf, lay = T.layout)
end

@testset "no sums for drift-only blocks without variables" begin
    for (name, model, dskip) in (("B4 p=3", B.b4(3), 6), ("B5(b) p=2", B.b5b(2), 16), ("B2(b) p=2", B.b2b(2), 9))
        r = skip_check(model)
        lay = r.lay
        @info "skipped sums, $name: blocks (D, drift)" [(b.D, b.drift) for b in lay.blocks]
        @test any(.!r.need)                                       # some block is skipped
        @test all(i -> r.need[i] == !lay.blocks[i].drift, eachindex(lay.blocks))
        @test any(b -> b.drift && b.D == dskip, lay.blocks)
        @test r.eu <= 1e-14
        @test r.zero_skipped
        @test r.same_kept
    end
    # a variable on the drift terms: every sum is kept, the v-gradient is that of the full sums
    m0 = B.b4(3)
    coef = (u, v) -> begin
        a = m0.coef(u, eltype(v)[])
        [m0.terms[k].drift ? a[k] * (1 + v[1]) : a[k] * one(v[1]) for k in eachindex(a)]
    end
    mv = quHamiltonian(m0.dims, m0.terms, coef, m0.m, 1)
    r = skip_check(mv; v = [0.3])
    @test all(r.need)
    @test r.eu <= 1e-14 && r.ev <= 1e-14
    @test all(norm(x) > 0 for x in r.vf)
end
