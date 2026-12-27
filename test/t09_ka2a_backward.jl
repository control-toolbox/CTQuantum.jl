# T9, backward: the (2a) backward pass on the device against
# the array path: gradients, accumulators (gates and diagonal terms) and the drifts,
# relative error ≤ 1e-13 (≤ 1e-12 with atomics on a GPU); several adjoints, one of
# them at an internal point constraint. On the KernelAbstractions CPU backend (slow group)
# and, included from test/gpu/runtests_gpu.jl with `T9_BACKEND = CUDABackend()`, on the
# A100 and the H100. Cases: the mixed dimensions of T1, B0 (dense), B1 (best L ≥ 2 and
# standard, diagonal phases), B4 (p = 6, D = 6), B5(a) (p = 4 standard, p = 8 selected);
# BM4 (the default) and Strang; s = 1 and 2; a diagonal outer class merged across intervals.

using Test, LinearAlgebra, Random
using KernelAbstractions
using CTQuantum: quHamiltonian, Term, quProblem, PointCondition, Propagator, gradients, analyze_layers
import Main.TestModels as B

const T9B_KA = @isdefined(T9_BACKEND) ? T9_BACKEND : KernelAbstractions.CPU()
const T9B_TOL = T9B_KA isa KernelAbstractions.CPU ? 1e-13 : 1e-12
const T9B_LABEL = T9B_KA isa KernelAbstractions.CPU ? "the KernelAbstractions CPU backend" : string(nameof(typeof(T9B_KA)))

if !@isdefined(t9_mixed_model)
    function t9_mixed_model()
        dims = [3, 2, 2, 3, 2]
        rng = Xoshiro(91)
        supports = [[1], [2, 3], [4], [1, 4], [5], [3, 5]]
        terms = Term[Term(s, rand_hermitian(rng, prod(dims[s])), k <= 3) for (k, s) in enumerate(supports)]
        push!(terms, Term([2], ComplexF64[1 0; 0 -1], false))
        K = length(terms)
        return quHamiltonian(dims, terms, (u, v) -> vcat(fill(1.0 + zero(eltype(u)), 3), u[1:K-3]), K - 3, 0)
    end
end

function t9b_check(name, model; layout, composition = :bm4, substeps = 1, class_order = nothing, columns = :all, N = 6)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 0.5 * N, g = (v, Q) -> 0.0, points = pts, columns)
    kw = (; substeps, composition, layout, class_order)
    # the same layout on both sides, that of the device: the selection of :auto depends on the device
    Pk = Propagator(prob; kw..., device = :gpu, backend = T9B_KA)
    Pc = Propagator(prob; kw..., layout = layout === :auto ? Pk.analysis.selected : layout, threaded = false)
    rng = Xoshiro(93)
    U = 2 .* rand(rng, model.m, N) .- 1
    n, k = size(Pc.E)
    jp = CTQuantum.point_indices(prob)[1]
    seeds = [randn(rng, ComplexF64, n, k) for _ in 1:3]
    inst = [N, jp, N]                                   # two adjoints at t_N, one at the internal point
    gc, vc, Wc = gradients(Pc, U, Float64[], seeds, inst)
    gk, vk, Wk = gradients(Pk, U, Float64[], seeds, inst)
    eg = maximum(norm(gk[l] - gc[l]) / norm(gc[l]) for l in eachindex(seeds))
    ea = norm(Wc.gate) == 0 ? norm(Wk.gate) : norm(Wk.gate - Wc.gate) / norm(Wc.gate)   # all sums may be skipped
    ed = norm(Wc.diag) == 0 ? norm(Wk.diag) : norm(Wk.diag - Wc.diag) / norm(Wc.diag)
    @test eg <= T9B_TOL
    @test ea <= T9B_TOL
    @test ed <= T9B_TOL
    @test Wk.drift <= 1e-10 && Wk.drift_points <= 1e-10                       # T4 drift on the device
    @test abs(Wk.drift - Wc.drift) <= 1e-13 && abs(Wk.drift_points - Wc.drift_points) <= 1e-13
    return eg, ea, ed, Pc.layout.L
end

t9b_best_L2(model; ncol = CTQuantum.dimension(model)) = best_L2(analyze_layers(model; ncol))

@testset "T9 backward, (2a) on $T9B_LABEL ($name, $comp)" for (name, model) in
        (("T1 mixed dimensions", t9_mixed_model()), ("B0", B.b0()), ("B1", B.b1()), ("B4 p=6", B.b4(6)),
         ("B5(a) p=4", B.b5a(4)), ("B5(a) p=8", B.b5a(8))), comp in (:bm4, :strang)
    big = CTQuantum.dimension(model) >= 96
    cols = big && T9B_KA isa KernelAbstractions.CPU ? collect(1:8) : :all
    ncol = cols === :all ? CTQuantum.dimension(model) : length(cols)
    for (label, layout) in (("best L ≥ 2", :L2), ("standard", :standard), ("selected", :auto))
        lay = layout === :L2 ? t9b_best_L2(model; ncol) : layout
        for s in (1, 2)
            eg, ea, ed, L = t9b_check(name, model; layout = lay, composition = comp, substeps = s, columns = cols)
            s == 1 && @info "T9 backward $name, $comp, $label" L gradients = eg accumulators = ea diagonal = ed
        end
    end
end

@testset "T9 backward on $T9B_LABEL, merged phases across intervals (diagonal outer class)" begin
    model = diag_control_chain()
    an = analyze_layers(model)
    ib = best_L2(an)
    cls = an.candidates[ib].classes
    d = findfirst(C -> all(b -> b.diagonal, C), cls)
    for comp in (:bm4, :strang)
        t9b_check("diagonal C_1", model; layout = ib, class_order = vcat(d, setdiff(1:length(cls), d)), composition = comp)
    end
end

# With variables: every block keeps its sums (the backward skips the sums of drift-only blocks only when q =
# 0), so the sums of the drift-only blocks and the chain rule in v run on the (2a) backward. Gradients in u, the
# accumulators and the drifts at the thresholds above; the gradient in v at 1e-10: for some seeds it is a small
# difference of large terms (measured: an amplification of about 300 of a relative perturbation of the seeds into
# it, and 3e-12 between the serial and the threaded CPU passes), while the accumulators it is formed from are held
# at the tolerance of T9.
if !@isdefined(t9_two_variables)
    # v_1 scales the drift terms, v_2 the control terms
    function t9_two_variables(m0)
        coef = (u, v) -> begin
            a = m0.coef(u, eltype(v)[])
            [m0.terms[k].drift ? a[k] * (1 + v[1]) : a[k] * (1 + v[2]^2) for k in eachindex(a)]
        end
        return quHamiltonian(m0.dims, m0.terms, coef, m0.m, 2)
    end
end

function t9b_check_vars(model, v, vlo, vup; layout = :standard, composition = :bm4, columns = :all, N = 6)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf = 0.5 * N, g = (v, Q) -> 0.0, points = pts, columns, vlo, vup)
    Pk = Propagator(prob; substeps = 1, layout, composition, device = :gpu, backend = T9B_KA)
    Pc = Propagator(prob; substeps = 1, layout, composition, threaded = false)
    rng = Xoshiro(29)
    U = 0.8 .* (2 .* rand(rng, model.m, N) .- 1)
    n, k = size(Pc.E)
    seeds = [randn(rng, ComplexF64, n, k) for _ in 1:2]
    inst = [N, CTQuantum.point_indices(prob)[1]]
    gc, vc, Wc = gradients(Pc, U, v, seeds, inst)
    gk, vk, Wk = gradients(Pk, U, v, seeds, inst)
    eg = maximum(norm(gk[l] - gc[l]) / norm(gc[l]) for l in eachindex(seeds))
    ev = maximum(norm(vk[l] - vc[l]) / norm(vc[l]) for l in eachindex(seeds))
    ea = norm(Wk.gate - Wc.gate) / norm(Wc.gate)
    ed = norm(Wc.diag) == 0 ? norm(Wk.diag) : norm(Wk.diag - Wc.diag) / norm(Wc.diag)
    @test all(CTQuantum.gate_sums_needed(Pk)) && all(CTQuantum.diag_sums_needed(Pk))                   # q > 0: no sum skipped
    @test all(x -> norm(x) > 0, vc)
    @test eg <= T9B_TOL
    @test ea <= T9B_TOL
    @test ed <= T9B_TOL
    @test ev <= 1e-10
    @test abs(Wk.drift - Wc.drift) <= 1e-13 && abs(Wk.drift_points - Wc.drift_points) <= 1e-13
    return (; eg, ev, ea, ed, L = Pc.layout.L)
end

@testset "T9 backward with variables, (2a) on $T9B_LABEL ($name, $comp)" for (name, model, v, vlo, vup) in
        (("B5(a) p=4 time-scaled", B.time_scaled(B.b5a(4)), [1.2], [0.5], [2.0]),
         ("B4 p=6 time-scaled (D = 6)", B.time_scaled(B.b4(6)), [1.2], [0.5], [2.0]),
         ("B4 p=6, two variables", t9_two_variables(B.b4(6)), [0.3, -0.2], [-0.5, -0.5], [0.5, 0.5]),
         ("B3(c), v_1 in the drift", B.b3(:c), [0.2, 0.4], [-1.0, -1.0], [1.0, 1.0])),
        comp in (:bm4, :strang)
    cols = CTQuantum.dimension(model) >= 96 && T9B_KA isa KernelAbstractions.CPU ? collect(1:8) : :all
    r = t9b_check_vars(model, v, vlo, vup; composition = comp, columns = cols)
    @info "T9 backward with variables $name, $comp" r.L gradients_u = r.eg gradients_v = r.ev accumulators = r.ea diagonal = r.ed
end

# The transfers of one NLP iterate on the device (an objective, the constraints and their
# derivatives at a new point), measured by the ledger `CTQuantum.transfers()`. With built-in
# functionals no state and no seed crosses the link: the packed tables go up once, the
# accumulators come down once. A user function brings its state down (for its value and for
# its seed) and sends its seed up.
# (On the KernelAbstractions CPU backend the device arrays are host arrays, so the ledger cannot
# tell a copy from a reference: this test runs on a GPU only.)
T9B_KA isa KernelAbstractions.CPU || @testset "transfers per iterate on $T9B_LABEL" begin
    m = B.b1()
    n = CTQuantum.dimension(m)
    V = Matrix(qr(randn(Xoshiro(94), ComplexF64, n, n)).Q)[:, 1:3]
    pts = [PointCondition(1.5, CTQuantum.StateTransfer(V), [0.0], [1.0])]
    for (label, g) in (("built-in", CTQuantum.GateFunctional(V)), ("user", (v, Q) -> 1 - abs2(dot(V, Q)) / 9))
        prob = quProblem(m; N = 6, tf = 3.0, g, points = pts, columns = [1, 2, 3])
        nk = CTQuantum.quNLPModel(prob; layout = :standard, device = :gpu, backend = T9B_KA)
        x = 0.3 .* (2 .* rand(Xoshiro(95), nk.meta.nvar) .- 1)
        CTQuantum.reset_transfers!()
        NLPM = CTQuantum.NLPModels
        NLPM.obj(nk, x); NLPM.cons(nk, x); NLPM.grad(nk, x); NLPM.jac_coord(nk, x)
        t = CTQuantum.transfers()
        T = nk.P.tables
        dw = nk.OD.BW.dev
        @test t[:tables_up] == sizeof(T.G) + sizeof(T.dcoef)                     # one upload per iterate
        @test t[:accumulators_down] == sizeof(dw.Tacc) + sizeof(dw.Dacc)         # once per backward pass
        state = 16 * n * 3
        if label == "built-in"
            @test t[:states_down] == 0 && t[:seeds_up] == 0
        else
            @test t[:states_down] == 2state && t[:seeds_up] == state              # value and seed of g
        end
        @info "transfers per iterate, $label g" t state_bytes = state
    end
end
