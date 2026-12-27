# T5, fast part: the derivatives of the outputs with respect
# to (u, v), from the backward pass, the contraction and the chain rule,
# against central differences (relative error ≤ 1e-6), on B0; and the
# contraction for equal, close and distinct eigenvalues against ForwardDiff
# through the exponential of a D × D block. The full set (B1, B3, the dense and
# mixed blocks, the time scaling, an internal point) is in t05_gradient_slow.jl.
# T5 runs under both groupings, the default :support and :drift. Errors
# caught here: in the contraction, F zeroed for equal or close eigenvalues (directions
# coupling a degenerate pair, u = 0 on an interval); in the chain rule, the drift
# term of a mixed block of grouping = :support credited for interval 1 only.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, Propagator, analyze_layers, gradients, contraction_F!, gate_sensitivity
using CTQuantum: PathJacobians, VJacobian, uv_jacobians!, v_jacobian!
import Main.TestModels as B
import ForwardDiff

@testset "contraction against ForwardDiff through exp ($case)" for case in (:equal, :close, :distinct)
    X, Y, Z = CTQuantum.spin_ops(3)
    b = case === :equal ? 1.3 * Z^2 :                                 # eigenvalues 1.3, 0, 1.3
        case === :close ? 1.3 * Z^2 + 1e-9 * Z : 1.3 * Z^2 + 0.4 * Z + 0.2 * X
    rng = Xoshiro(31)
    Tb = randn(rng, ComplexF64, 3, 3)
    ω = 0.37
    F = eigen(Hermitian(Matrix{ComplexF64}(b)))
    V, λ = F.vectors, F.values
    Fm = contraction_F!(zeros(ComplexF64, 3, 3), λ, ω)
    W = V' * Tb * V
    s = max(0, ceil(Int, log2(opnorm(ω * b, 1))) + 2)
    # X, Y, Z, Z^2 do not couple the equal (or close) pair, levels 1 and 3; X^2 and a random
    # Hermitian direction do
    for Pk in (X, Y, Z, Z^2, X^2, rand_hermitian(rng, 3))
        C = V' * Pk * V
        d = gate_sensitivity(Fm, C, W, ω)
        f(a) = 2 * real(tr(exp_generic(-im * ω * (b + a * Pk), s) * Tb))
        dad = ForwardDiff.derivative(f, 0.0)
        @test isapprox(d, dad; rtol = 1e-10, atol = 1e-13)
    end
end

@testset "contraction at b = 0 (u = 0 on an interval: all eigenvalues equal)" begin
    # every pair is equal, so only the diagonal of F would survive a zeroed F
    X, Y, Z = CTQuantum.spin_ops(2)
    rng = Xoshiro(32)
    Tb = randn(rng, ComplexF64, 2, 2)
    ω = 0.37
    Fm = contraction_F!(zeros(ComplexF64, 2, 2), zeros(2), ω)
    for Pk in (X, Y, rand_hermitian(rng, 2))
        d = gate_sensitivity(Fm, Pk, Tb, ω)                          # V = I
        dad = ForwardDiff.derivative(a -> 2 * real(tr(exp_generic(-im * ω * a * Pk, 2) * Tb)), 0.0)
        @test isapprox(d, dad; rtol = 1e-10, atol = 1e-13)
    end
end

# T5 under the default grouping (:support) and under :drift
@testset "T5, B0 ($label, grouping = :$grouping)" for grouping in (:support, :drift),
        (label, layout) in (("dense, the selected layout", :dense), ("best L ≥ 2", :L2))
    model = B.b0()
    lay = layout === :L2 ? best_L2(analyze_layers(model; grouping)) : layout
    check_T5("B0 $label, $grouping", model; layout = lay, grouping)
end

@testset "T5, B0, a seed at t_0 (no gate contribution) with one at t_N (grouping = :$grouping)" for grouping in (:support, :drift)
    check_T5("B0, instants 0 and N, $grouping", B.b0(); instants = [0, 4], grouping)
end

@testset "T5, B0, time scaling and an internal point (grouping = :$grouping)" for grouping in (:support, :drift)
    model = B.time_scaled(B.b0())
    check_T5("B0 time-scaled, internal point, $grouping", model; v = [1.3], N = 6, tf = 3.0, points = [pc(1.0)], instants = [6, 2],
             layout = best_L2(analyze_layers(model; grouping)), grouping)
end

# u = 0 on interval 2, so the control block of site 1 (X_1, Y_1, no drift term
# under either grouping in the best L ≥ 2 layout of B0) is exponentiated at b = 0, all its
# eigenvalues equal; its derivatives in u_{2,1}, u_{2,2} come from the off-diagonal of F only.
@testset "T5, B0, u = 0 on an interval (grouping = :$grouping)" for grouping in (:support, :drift)
    model = B.b0()
    an = analyze_layers(model; grouping)
    i = best_L2(an)
    # the layout has a block of controls only (the degenerate block at u = 0)
    @test any(!any(model.terms[k].drift for k in b.terms) for cl in an.candidates[i].classes for b in cl)
    check_T5("B0, u = 0 on interval 2, $grouping", model; layout = i, grouping, zero_intervals = [2])
end

# a drift term inside a mixed control block (grouping = :support, D < n) is
# exponentiated once per interval and gets one contribution per interval;
# its coefficient depends on v through the time scaling, so d/dv sums them all.
# B1 time-scaled: the first L ≥ 2 candidate (list order) with such a block.
@testset "T5, B1 time-scaled, a mixed block of grouping = :support" begin
    model = B.time_scaled(B.b1())
    an = analyze_layers(model; grouping = :support)
    n = CTQuantum.dimension(model)
    ismixed(b) = any(model.terms[k].drift for k in b.terms) && !all(model.terms[k].drift for k in b.terms) && b.D < n
    ix = [i for (i, c) in enumerate(an.candidates) if c.L >= 2 && any(ismixed(b) for cl in c.classes for b in cl)]
    @test !isempty(ix)
    check_T5("B1 time-scaled, mixed block", model; v = [1.3], N = 3, tf = 2.0, layout = first(ix), grouping = :support)
end

@testset "Jacobians of c and h against central differences" begin
    model = B.time_scaled(B.b3(:c))                                  # m = 2, q = 3
    c = (u, v) -> [u[1]^2 + u[2]^2, v[1] * u[1] - sin(v[2] * u[2])]
    h = v -> [v[1]^2 + v[3], exp(v[2]) * v[3]]
    N = 3
    prob = quProblem(model; N, tf = 1.0, g = (v, Q) -> 0.0, c, clo = fill(-Inf, 2), cup = fill(1.0, 2),
                    h, hlo = fill(-Inf, 2), hup = fill(1.0, 2))
    rng = Xoshiro(41)
    U = rand_controls(rng, 2, N)
    v = [1.2, 0.3, -0.5]
    PJ = PathJacobians(prob)
    uv_jacobians!(PJ, U, v)
    δ = 1e-6
    for j in 1:N
        w = vcat(U[:, j], v)
        cw(w) = c(w[1:2], w[3:end])
        fd = reduce(hcat, [(cw(w + δ * e) - cw(w - δ * e)) / 2δ for e in eachcol(Matrix(1.0I, 5, 5))])
        @test PJ.J[:, :, j] ≈ fd rtol = 1e-8
    end
    VJ = VJacobian(prob)
    v_jacobian!(VJ, v)
    fd = reduce(hcat, [(h(v + δ * e) - h(v - δ * e)) / 2δ for e in eachcol(Matrix(1.0I, 3, 3))])
    @test VJ.J ≈ fd rtol = 1e-8
    @test PathJacobians(quProblem(model; N, tf = 1.0, g = (v, Q) -> 0.0)) === nothing
end
