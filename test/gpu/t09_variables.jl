# T9 with variables on every device backward path: with q > 0 every block keeps its sums (the backward skips
# the sums of drift-only blocks only when q = 0), so the sums of the large drift-only blocks (register path D <= 4,
# slab D = 6, owner variant D = 9 and 16) and the chain rule in v run on the device. For each case and path (:k2b;
# :k2a with the warp kernel; :k2a with the KernelAbstractions kernel, D <= 12): q_N, the gradients in u and in v of
# two adjoints (one at t_N, one at an internal instant), the gate and diagonal accumulators, device against the
# array path on the CPU, at the thresholds of T9 (1e-13 states, 1e-12 gradients in u and accumulators); the gradient
# in v at 1e-10, since for some seeds it is a small difference of large terms (see test/t09_ka2a_backward.jl). Then
# the NLP model on the device against the CPU one, with variables, a path constraint and a point constraint.
# Included by runtests_gpu.jl after t09_skip_drift_sums.jl (t9_two_variables from t09_ka2a_backward.jl).

using Test, CUDA, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, Propagator, propagate!, gradients, gate_sums_needed, diag_sums_needed, GateFunctional, quNLPModel
import Main.TestModels as B

const XVA = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)
t9v_rel(a, b) = (nb = norm(b); nb == 0 ? norm(a) : norm(a - b) / nb)

function t9v_check(model, v, vlo, vup; layout = :standard, composition = :bm4, bk, warp = true, N = 6)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 0.5 * N, g = (v, Q) -> 0.0, points = pts, vlo, vup)
    Pk = Propagator(prob; substeps = 1, layout, composition, device = :gpu, backward_kernel = bk)
    Pc = Propagator(prob; substeps = 1, layout, composition, threaded = false)
    rng = Xoshiro(29)
    U = 0.8 .* (2 .* rand(rng, model.m, N) .- 1)
    n, k = size(Pc.E)
    eq = t9v_rel(Array(propagate!(Pk, U, v).qN), propagate!(Pc, U, v).qN)
    seeds = [randn(rng, ComplexF64, n, k) for _ in 1:2]
    inst = [N, CTQuantum.point_indices(prob)[1]]
    gc, vc, Wc = gradients(Pc, U, v, seeds, inst)
    old = CTQuantum.BWD_GATE_GPU_ON[]
    CTQuantum.BWD_GATE_GPU_ON[] = warp
    p2b = XVA.K2B_BWD_PASSES[]
    pw = XVA.K2A_BWD_WARP_CALLS[]
    gk, vk, Wk = try
        gradients(Pk, U, v, seeds, inst)
    finally
        CTQuantum.BWD_GATE_GPU_ON[] = old
    end
    ran2b = XVA.K2B_BWD_PASSES[] > p2b
    ranwarp = XVA.K2A_BWD_WARP_CALLS[] > pw
    eu = maximum(t9v_rel(gk[l], gc[l]) for l in eachindex(seeds))
    ev = maximum(t9v_rel(vk[l], vc[l]) for l in eachindex(seeds))
    ea = t9v_rel(Array(Wk.gate), Wc.gate)
    ed = t9v_rel(Array(Wk.diag), Wc.diag)
    @test all(gate_sums_needed(Pk)) && all(diag_sums_needed(Pk))                       # q > 0: no sum skipped
    @test norm(Wc.gate) > 0 && all(x -> norm(x) > 0, vc)
    @test eq <= 1e-13
    @test eu <= 1e-12
    @test ea <= 1e-12
    @test ed <= 1e-12
    @test ev <= 1e-10
    bk === :k2b && @test ran2b
    bk === :k2a && @test !ran2b
    bk === :k2a && @test ranwarp == warp                                     # the (2a) kernel asked for ran
    return (; eq, eu, ev, ea, ed, D = sort(unique(b.D for b in Pk.layout.blocks)))
end

@testset "T9 with variables, device backward ($name, $comp, $bk$(warp ? "" : ", KA"))" for (name, mk, v, vlo, vup, Dmax) in
        (("B5(a) p=8 time-scaled (D <= 4)", () -> B.time_scaled(B.b5a(8)), [1.2], [0.5], [2.0], 4),
         ("B4 p=6 time-scaled (D = 6)", () -> B.time_scaled(B.b4(6)), [1.2], [0.5], [2.0], 6),
         ("B2(b) p=3 time-scaled (D = 9)", () -> B.time_scaled(B.b2b(3)), [1.2], [0.5], [2.0], 9),
         ("B5(b) p=3 time-scaled (D = 16)", () -> B.time_scaled(B.b5b(3)), [1.2], [0.5], [2.0], 16),
         ("B4 p=6, two variables (D = 6)", () -> t9_two_variables(B.b4(6)), [0.3, -0.2], [-0.5, -0.5], [0.5, 0.5], 6),
         ("B5(b) p=3, two variables (D = 16)", () -> t9_two_variables(B.b5b(3)), [0.3, -0.2], [-0.5, -0.5], [0.5, 0.5], 16)),
        comp in (:bm4, :strang), (bk, warp) in ((:k2b, true), (:k2a, true), (:k2a, false))
    # the KernelAbstractions (2a) backward forms sums up to D = 12 only (documented limit): not B5(b)
    (bk === :k2a && !warp && occursin("B5(b)", name)) && continue
    r = t9v_check(mk(), v, vlo, vup; composition = comp, bk, warp)
    @test maximum(r.D) == Dmax                                               # the block size the label claims
    comp === :bm4 && @info "T9 with variables $name, $bk$(warp ? "" : ", KA")" r.D q_N = r.eq grad_u = r.eu grad_v = r.ev acc = r.ea diag = r.ed
end

@testset "T9 with variables: the NLP model on the device against the CPU one ($name)" for (name, model, vlo, vup) in
        (("B4 p=6 time-scaled", B.time_scaled(B.b4(6)), [0.5], [2.0]),
         ("B2(b) p=3 time-scaled", B.time_scaled(B.b2b(3)), [0.5], [2.0]),
         ("B4 p=6, two variables", t9_two_variables(B.b4(6)), [-0.5, -0.5], [0.5, 0.5]))
    n = CTQuantum.dimension(model)
    cols = [1, 2, 3]
    V = Matrix(qr(randn(Xoshiro(5), ComplexF64, n, n)).Q)[:, cols]
    Pr = zeros(n, n); Pr[1, 1] = 1.0
    pts = [PointCondition(2.0, CTQuantum.Population(Pr), [0.0], [1.0])]
    m = model.m
    prob = quProblem(model; N = 8, tf = 4.0, g = GateFunctional(V), points = pts, columns = cols, vlo, vup,
                    ulo = fill(-1.0, m), uup = fill(1.0, m), c = (u, v) -> [sum(abs2, u)], clo = [-Inf], cup = [4.0])
    nc = quNLPModel(prob; layout = :standard, threaded = false)
    nk = quNLPModel(prob; layout = :standard, device = :gpu)
    NLPM = CTQuantum.NLPModels
    lo, up = nc.meta.lvar, nc.meta.uvar
    x = lo .+ (up .- lo) .* (0.25 .+ 0.5 .* rand(Xoshiro(6), nc.meta.nvar))
    eo = abs(NLPM.obj(nk, x) - NLPM.obj(nc, x)) / max(abs(NLPM.obj(nc, x)), 1e-300)
    eg = t9v_rel(NLPM.grad(nk, x), NLPM.grad(nc, x))
    ec = t9v_rel(NLPM.cons(nk, x), NLPM.cons(nc, x))
    ej = t9v_rel(NLPM.jac_coord(nk, x), NLPM.jac_coord(nc, x))
    @test max(eo, eg, ec, ej) <= 1e-12
    @info "T9 with variables, NLP model $name" obj = eo grad = eg cons = ec jac = ej
end
