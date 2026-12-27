# T9, forward: the (2a) kernels of KernelAbstractions against the array path, relative
# error ≤ 1e-13 on the states q_N and q_{j_i}, on the KernelAbstractions CPU backend (PoCL, host arrays). Cases:
# the mixed dimensions of T1, B0, B1, B4 (p = 6), B5(a) (p = 8), BM4 (the default, unequal weights) and Strang,
# the selected, best L ≥ 2 and standard layouts, s = 1 and 2, merged phases across intervals (a diagonal outer
# class). The gpu group includes this file with `T9_BACKEND = CUDABackend()` defined before
# (test/gpu/runtests_gpu.jl): the same checks on the A100 and the H100, with all columns. Slow group (the first
# launch of each specialisation compiles through PoCL).

using Test, LinearAlgebra, Random
using KernelAbstractions
using CTQuantum: quHamiltonian, Term, quProblem, PointCondition, Propagator, propagate!, analyze_layers
import Main.TestModels as B

const T9_KA = @isdefined(T9_BACKEND) ? T9_BACKEND : KernelAbstractions.CPU()
const T9_LABEL = T9_KA isa KernelAbstractions.CPU ? "the KernelAbstractions CPU backend" : string(nameof(typeof(T9_KA)))

"""The mixed-dimension model of T1: sites of dimensions (3, 2, 2, 3, 2), one- and two-site terms, a diagonal control."""
function t9_mixed_model()
    dims = [3, 2, 2, 3, 2]
    rng = Xoshiro(91)
    supports = [[1], [2, 3], [4], [1, 4], [5], [3, 5]]
    terms = Term[Term(s, rand_hermitian(rng, prod(dims[s])), k <= 3) for (k, s) in enumerate(supports)]
    push!(terms, Term([2], ComplexF64[1 0; 0 -1], false))        # a diagonal control term
    K = length(terms)
    return quHamiltonian(dims, terms, (u, v) -> vcat(fill(1.0 + zero(eltype(u)), 3), u[1:K-3]), K - 3, 0)
end

function t9_check(name, model; layout, composition = :bm4, substeps = 1, class_order = nothing, columns = :all,
                  N = 6, tf = 3.0)
    pts = [PointCondition(1.0, (v, Q) -> [0.0], [0.0], [0.0])]
    prob = quProblem(model; N, tf, g = (v, Q) -> 0.0, points = pts, columns)
    # the same layout on both sides, that of the device: the selection of :auto depends on the device
    Pk = Propagator(prob; substeps, composition, layout, class_order, device = :gpu, backend = T9_KA)
    Pc = Propagator(prob; substeps, composition, layout = layout === :auto ? Pk.analysis.selected : layout, class_order,
                    threaded = false)
    U = 2 .* rand(Xoshiro(92), model.m, N) .- 1
    rc, rk = propagate!(Pc, U, Float64[]), propagate!(Pk, U, Float64[])
    eN = norm(Array(rk.qN) - rc.qN) / norm(rc.qN)
    ej = norm(Array(rk.qj[1]) - rc.qj[1]) / norm(rc.qj[1])
    @test eN <= 1e-13 && ej <= 1e-13
    return eN, ej, Pc.layout.L
end

best_L2_of(model; ncol = CTQuantum.dimension(model)) = best_L2(analyze_layers(model; ncol))

@testset "T9 forward, (2a) on $T9_LABEL ($name, $comp)" for (name, model) in
        (("T1 mixed dimensions", t9_mixed_model()), ("B0", B.b0()), ("B1", B.b1()), ("B4 p=6", B.b4(6)),
         ("B5(a) p=8", B.b5a(8))), comp in (:bm4, :strang)
    big = CTQuantum.dimension(model) >= 96
    cols = big && T9_KA isa KernelAbstractions.CPU ? collect(1:8) : :all   # PoCL: a few columns on the large cases
    for (label, layout) in (("best L ≥ 2", :L2), ("standard", :standard), ("selected", :auto))
        lay = layout === :L2 ? best_L2_of(model; ncol = cols === :all ? CTQuantum.dimension(model) : length(cols)) : layout
        for s in (1, 2)
            eN, ej, L = t9_check(name, model; layout = lay, composition = comp, substeps = s, columns = cols)
            s == 1 && @info "T9 forward $name, $comp, $label" L errors = (eN, ej)
        end
    end
end

@testset "T9 forward on $T9_LABEL, merged phases across intervals (diagonal outer class)" begin
    model = diag_control_chain()
    an = analyze_layers(model)
    ib = best_L2(an)
    cls = an.candidates[ib].classes
    d = findfirst(C -> all(b -> b.diagonal, C), cls)
    for comp in (:bm4, :strang)
        t9_check("diagonal C_1", model; layout = ib, class_order = vcat(d, setdiff(1:length(cls), d)), composition = comp)
    end
end

@testset "T9 forward on $T9_LABEL, quNLPModel with device = :gpu (forward on the device, backward on the host)" begin
    NLPM = CTQuantum.NLPModels
    model = B.b1()
    n = CTQuantum.dimension(model)
    pts = [PointCondition(1.0, (v, Q) -> [real(Q[1, 1])], [-1.0], [1.0])]
    prob = quProblem(model; N = 6, tf = 3.0, g = CTQuantum.GateFunctional(Matrix{ComplexF64}(I, n, n)), points = pts)
    nk = CTQuantum.quNLPModel(prob; device = :gpu, backend = T9_KA)
    nc = CTQuantum.quNLPModel(prob; threaded = false, layout = nk.P.analysis.selected)   # the layout of the device
    x = 0.4 .* (2 .* rand(Xoshiro(93), nc.meta.nvar) .- 1)
    @test NLPM.obj(nk, x) ≈ NLPM.obj(nc, x) rtol = 1e-13
    @test NLPM.cons(nk, x) ≈ NLPM.cons(nc, x) rtol = 1e-13 atol = 1e-14
    @test NLPM.grad(nk, x) ≈ NLPM.grad(nc, x) rtol = 1e-12
    @test NLPM.jac_coord(nk, x) ≈ NLPM.jac_coord(nc, x) rtol = 1e-12 atol = 1e-14
end
