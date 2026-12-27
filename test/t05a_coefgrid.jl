# The backward pass: the accumulators, contracted by an oracle of the
# test (the Fréchet derivative of each gate by the exponential of a 2D × 2D block
# matrix, independent of the contraction), against central differences of
# J_ℓ = 2 Re Tr(Λ_ℓ' q) on every coefficient a_jk of a control term and every drift
# coefficient a_k. Cases: a forced layout with L ≥ 2, the dense layout, merged and
# unmerged diagonal classes, two adjoints with an internal point constraint, s = 2.

using Test, LinearAlgebra, Random
using CTQuantum: Term, quHamiltonian, quProblem, PointCondition, Propagator, propagate!, analyze_layers, substep, ngates
using CTQuantum: BackwardWork, backward!, point_indices
import Main.TestModels as B

"""
    coefgrid_model(model) -> (model2, kc, kd)

The model with the same terms whose coefficients are the decision variables: the
control terms `kc` take `u` (one entry each, `m = length(kc)`), the drift terms `kd`
take `v` (`q = length(kd)`). Central differences in `(u, v)` are then central
differences on the coefficient grid.
"""
function coefgrid_model(model)
    kd = [k for k in eachindex(model.terms) if model.terms[k].drift]
    kc = [k for k in eachindex(model.terms) if !model.terms[k].drift]
    K = length(model.terms)
    function coef(u, v)
        a = zeros(promote_type(eltype(u), eltype(v), Float64), K)
        a[kc] .= u
        a[kd] .= v
        return a
    end
    return quHamiltonian(model.dims, model.terms, coef, length(kc), length(kd)), kc, kd
end

"""The coefficient values of `model` at random controls in [-1, 1] and v = 0, as (U, v) of `coefgrid_model`."""
function coefgrid_point(model, kc, kd, N, rng)
    U0 = rand_controls(rng, model.m, N)
    A = reduce(hcat, [model.coef(U0[:, j], zeros(model.q)) for j in 1:N])
    return Matrix{Float64}(A[kc, :]), Vector{Float64}(A[kd, 1])
end

# Fréchet derivative of exp at A in the direction E: the upper right block of exp([A E; 0 A]).
function frechet_exp(A, E)
    D = size(A, 1)
    return exp([A E; zeros(ComplexF64, D, D) A])[1:D, D+1:2D]
end

"""
    contract_oracle(P, W, ℓ, U, v, kc, kd) -> (gc, gd)

`∂J_ℓ/∂u_{ij}` (`gc`, `m × N`) and `∂J_ℓ/∂v` (`gd`) of the coefgrid model from the
accumulators of the backward pass: `2 Re Tr((∂G/∂a_k) T̄)` for every gate of the
tables and every term of its block, plus the diagonal accumulators.
"""
function contract_oracle(P, W, ℓ, U, v, kc, kd)
    T = P.tables
    lay = T.layout
    model = P.prob.model
    σ = substep(lay, T.h)
    N = T.N
    gc = zeros(length(kc), N)
    gd = zeros(length(kd))
    function add!(k, j, x)
        if model.terms[k].drift
            gd[findfirst(==(k), kd)] += x
        else
            gc[findfirst(==(k), kc), j] += x
        end
    end
    for g in 1:ngates(T)
        i, D, _, w, j = T.index[:, g]
        b = lay.blocks[i]
        ω = lay.weights[b.class][w] * σ
        a = model.coef(U[:, max(j, 1)], v)
        Bm = sum(a[k] * b.mats[t] for (t, k) in enumerate(b.terms))
        Tb = W.gate[1:D, 1:D, g, ℓ]
        for (t, k) in enumerate(b.terms)
            add!(k, j, 2 * real(tr(frechet_exp(-im * ω * Bm, -im * ω * b.mats[t]) * Tb)))
        end
    end
    for (i, k) in enumerate(lay.dterms)
        if lay.ddrift[i]
            @test all(iszero, W.diag[2:end, i, ℓ])
            add!(k, 0, W.diag[1, i, ℓ])
        else
            for j in 1:N
                add!(k, j, W.diag[j, i, ℓ])
            end
        end
    end
    return gc, gd
end


"""
    check_coefgrid(model; N, tf, points, instants, layout, class_order, merge, substeps, seed)

Runs the forward and backward passes on the coefgrid model of `model`, one random
seed per output, and compares the contracted accumulators with central
differences: relative error ≤ 1e-6 (vector norm, all coefficients together).
Returns the relative errors, one per output.
"""
function check_coefgrid(model; N = 4, tf = 2.0, points = PointCondition[], instants = [N], layout = :auto,
                        class_order = nothing, merge = :all, substeps = 1, seed = 7)
    m2, kc, kd = coefgrid_model(model)
    rng = Xoshiro(seed)
    U, v = coefgrid_point(model, kc, kd, N, rng)
    prob = quProblem(m2; N, tf, g = (v, Q) -> 0.0, points)
    P = Propagator(prob; substeps, layout, class_order, merge, checks = true)
    n, k = size(P.E)
    seeds = [randn(rng, ComplexF64, n, k) for _ in instants]
    r = propagate!(P, U, v)
    W = BackwardWork(P, length(seeds))
    backward!(W, P, r.qN, r.qj, seeds, instants)
    @test W.drift <= 1e-12
    @test W.drift_points <= 1e-12
    fc, fd = fd_outputs(P, U, v, seeds, instants)
    errs = Float64[]
    for ℓ in eachindex(seeds)
        gc, gd = contract_oracle(P, W, ℓ, U, v, kc, kd)
        e = norm(vcat(vec(gc - fc[ℓ]), gd - fd[ℓ])) / norm(vcat(vec(fc[ℓ]), fd[ℓ]))
        push!(errs, e)
        @test e <= 1e-6
    end
    return errs, P, W
end

@testset "backward pass, accumulators on the coefficient grid" begin
    @testset "B1, best layout with L ≥ 2" begin
        errs, P, _ = check_coefgrid(B.b1(); layout = best_L2(analyze_layers(B.b1())))
        @test P.layout.L >= 2
        @info "coefficient grid, B1 L ≥ 2" errs
    end
    @testset "B1, dense layout" begin
        errs, P, _ = check_coefgrid(B.b1(); layout = :dense)
        @test P.layout.L == 1
        @info "coefficient grid, B1 dense" errs
    end
    @testset "B0, selected layout, s = 2" begin
        errs, _, _ = check_coefgrid(B.b0(); substeps = 2, layout = best_L2(analyze_layers(B.b0())))
        @info "coefficient grid, B0 s = 2" errs
    end
    @testset "diagonal C_1, merge = $merge" for merge in (:all, :none)
        model = diag_control_chain()
        an = analyze_layers(model)
        ib = best_L2(an)
        cls = an.candidates[ib].classes
        d = findfirst(C -> all(b -> b.diagonal, C), cls)
        class_order = vcat(d, setdiff(1:length(cls), d))
        errs, P, _ = check_coefgrid(model; N = 5, tf = 2.5, layout = ib, class_order, merge)
        merge === :all && @test any(op -> op.j2 > 0, P.ops)       # phases on two intervals
        merge === :none && @test all(op -> op.j2 == 0, P.ops)
        @info "coefficient grid, diagonal C_1, merge = $merge" errs
    end
    @testset "two adjoints with an internal point constraint (B5(a) p=4)" begin
        model = B.b5a(4)
        N, tf = 6, 3.0
        pts = [pc(1.0)]                                              # j_1 = 2
        errs, P, W = check_coefgrid(model; N, tf, points = pts, instants = [N, 2],
                                    layout = best_L2(analyze_layers(model)))
        @test point_indices(P.prob) == [2]
        @info "coefficient grid, two adjoints" errs
        # the adjoint of the internal point sees no gate after t_2: its accumulators of the
        # control gates of the intervals 3 to N are zero
        T = P.tables
        late = [g for g in 1:ngates(T) if T.index[5, g] > 2]
        @test all(iszero, W.gate[:, :, late, 2])
        @test all(iszero, W.diag[3:end, :, 2])
    end
    @testset "several adjoints in one pass equal separate passes" begin
        model, _, _ = coefgrid_model(B.b5a(4))
        N = 6
        prob = quProblem(model; N, tf = 3.0, g = (v, Q) -> 0.0, points = [pc(1.0), pc(2.0)])
        P = Propagator(prob; substeps = 1, layout = best_L2(analyze_layers(model)))
        rng = Xoshiro(11)
        U = randn(rng, model.m, N)
        v = randn(rng, model.q)
        r = propagate!(P, U, v)
        n, k = size(P.E)
        instants = [N, 2, 4, 0, 2]
        seeds = [randn(rng, ComplexF64, n, k) for _ in instants]
        W = BackwardWork(P, length(seeds))
        backward!(W, P, r.qN, r.qj, seeds, instants)
        for ℓ in eachindex(seeds)
            W1 = BackwardWork(P, 1)
            backward!(W1, P, r.qN, r.qj, seeds[ℓ:ℓ], instants[ℓ:ℓ])
            @test W.gate[:, :, :, ℓ] ≈ W1.gate[:, :, :, 1] rtol = 1e-13
            @test W.diag[:, :, ℓ] ≈ W1.diag[:, :, 1] rtol = 1e-13 atol = 1e-15
        end
        @test all(iszero, W.gate[:, :, :, 4]) && all(iszero, W.diag[:, :, 4])   # an output at t_0
        @test_throws ArgumentError backward!(W, P, r.qN, r.qj, seeds, [N, 2, 3, 0, 2])
    end
end
