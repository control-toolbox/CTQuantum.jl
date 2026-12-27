# T6, with Mooncake reverse mode in place of Enzyme: the
# hand-written derivatives of the objective and the point constraints against Mooncake
# through DifferentiationInterface on the array path, n ≤ 12 (B0, B1), relative error ≤
# 1e-10.
#
# Mooncake has no rule for LAPACK's complex Hermitian eigensolver (zheevr), which
# `update_tables!` calls, and ForwardDiff cannot enter the ComplexF64 buffers of the
# array path. So the AD side builds the same gate tables with an exponential of its
# own (scaling and squaring of a Taylor series), equal to the eigen-based gates to
# rounding; everything after the tables (run_ops!, the gate and phase kernels, the
# operation sequence with its merges, the stored states, the functionals) is the
# package code, differentiated by Mooncake as it is. The eigen-based derivative of a
# gate is checked against ForwardDiff in t05_gradient.jl.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, GateFunctional, StateTransfer, Population, Propagator, OutputDerivatives,
           output_derivatives!, GateTables, run_ops!, ApplyWork, timestep, substep, point_values, analyze_layers
using DifferentiationInterface: jacobian, AutoMooncake
import Main.TestModels as B

# exp(A) by scaling and squaring of a Taylor series (no LAPACK call)
function exp_taylor(A)
    s = max(0, ceil(Int, log2(max(opnorm(A, 1), 1e-300))) + 2)
    X = A / 2^s
    E = Matrix{eltype(A)}(I, size(A)...)
    t = copy(E)
    for i in 1:20
        t = t * X / i
        E = E + t
    end
    for _ in 1:s
        E = E * E
    end
    return E
end

# The gate tables that update_tables! fills, with the gates by exp_taylor.
function tables_by_exp!(T, model, U, v)
    lay = T.layout
    σ = substep(lay, T.h)
    a0 = model.coef(view(U, :, 1), v)
    for j in 1:T.N
        a = j == 1 ? a0 : model.coef(view(U, :, j), v)
        for (i, k) in enumerate(lay.dterms)
            T.dcoef[j, i] = lay.ddrift[i] ? a0[k] : a[k]
        end
        for (i, b) in enumerate(lay.blocks)
            b.drift && j > 1 && continue
            bm = sum((b.drift ? a0[k] : a[k]) .* b.mats[t] for (t, k) in enumerate(b.terms))
            for (w, wt) in enumerate(lay.weights[b.class])
                T.G[1:b.D, 1:b.D, T.gate[w, i, j]] .= exp_taylor(-im * (wt * σ) .* bm)
            end
        end
    end
    return T
end

# The outputs (g, then the components of the d_i) as a function of w = (vec U, v), on
# the array path with the tables above.
function outputs_array_path(P, w)
    prob = P.prob
    model = prob.model
    m, N = model.m, prob.N
    U = reshape(w[1:m*N], m, N)
    v = w[m*N+1:end]
    T = GateTables(P.layout, N, timestep(prob))
    tables_by_exp!(T, model, U, v)
    n, k = size(P.E)
    Q = reshape(Matrix{ComplexF64}(P.E), n, k, 1)
    stored = [zeros(ComplexF64, n, k) for _ in P.points]
    run_ops!(Q, T, P.ops, ApplyWork(T; threaded = false), stored, P.points)
    return vcat(prob.g(v, Q[:, :, 1]), (point_values(pt.d, v, stored[i]) for (i, pt) in enumerate(prob.points))...)
end

const CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]

function t6_case(name, model, v, g, pts, columns; layout, N = 5, tf = 2.5)
    prob = quProblem(model; N, tf, g, points = pts, columns)
    P = Propagator(prob; substeps = 1, layout, threaded = false)
    U = rand_controls(Xoshiro(91), model.m, N)
    OD = output_derivatives!(OutputDerivatives(P), U, v)
    D = reduce(vcat, [vcat(vec(OD.gu[ℓ]), OD.gv[ℓ])' for ℓ in eachindex(OD.gu)])
    w = vcat(vec(U), v)
    @test outputs_array_path(P, w) ≈ OD.values rtol = 1e-12
    Jm = jacobian(x -> outputs_array_path(P, x), AutoMooncake(; config = nothing), w)
    errs = [norm(D[ℓ, :] - Jm[ℓ, :]) / norm(Jm[ℓ, :]) for ℓ in axes(D, 1)]
    @test all(errs .<= 1e-10)
    @info "T6 $name" layout = P.layout.L == 1 ? "dense" : "L = $(P.layout.L)" errs
    return errs
end

@testset "T6, Mooncake through the array path ($name, $label)" for (name, model, v, g, pts, columns) in
        # two columns where a population enters: with all columns it is constant (Tr P / n)
        (("B0 time-scaled, built-in functionals", B.time_scaled(B.b0()), [1.2], GateFunctional(CNOT[:, 1:2]),
          [PointCondition(1.0, StateTransfer(CNOT[:, 1:2]), [0.0], [1.0]), PointCondition(2.0, Population(Diagonal([1.0, 0, 0, 1])), [0.0], [1.0])],
          [1, 2]),
         ("B0, user functions", B.b0(), Float64[], (v, Q) -> 1 - abs2(dot(CNOT, Q)) / 16,
          [PointCondition(1.5, (v, Q) -> [sum(abs2, view(Q, 1, 1:2)), real(Q[2, 3])], [-Inf, -Inf], [Inf, Inf])], :all),
         ("B3 (c), a variable in the drift", B.b3(:c), [0.4, 0.7],
          GateFunctional(Matrix{ComplexF64}(I, 12, 12)), [PointCondition(1.0, (v, Q) -> [real(Q[1, 1]) * v[2]], [-Inf], [Inf])], :all)),
        (label, layout) in (("dense", :dense), ("best L ≥ 2", :L2))
    lay = layout === :L2 ? best_L2(analyze_layers(model)) : layout
    t6_case(name, model, v, g, pts, columns; layout = lay)
end
