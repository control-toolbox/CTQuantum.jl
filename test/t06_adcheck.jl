# T6 (with Mooncake in place of Enzyme),
# fast part: `gradient_check` reproduces T5 on B0, with the
# built-in functionals and with user functions through the DI fallback, end to end.
# The reverse-mode check through the array path is in t06_adcheck_slow.jl.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, GateFunctional, StateTransfer, Population, gradient_check, analyze_layers
import Main.TestModels as B

const CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]

@testset "gradient_check reproduces T5 on B0 ($label)" for (label, layout) in (("dense", :dense), ("best L ≥ 2", :L2))
    model = B.time_scaled(B.b0())                                   # v_1: every coefficient scaled
    N = 6
    # two columns: with all four, Q is unitary and the population Tr(Q'PQ)/4 = Tr(P)/4 is constant
    pts = [PointCondition(1.0, StateTransfer(CNOT[:, 1:2]), [0.0], [1.0]),
           PointCondition(2.0, Population(Diagonal([1.0, 0, 0, 1])), [0.0], [1.0])]
    prob = quProblem(model; N, tf = 3.0, g = GateFunctional(CNOT[:, 1:2]), points = pts, columns = [1, 2])
    U = rand_controls(Xoshiro(81), model.m, N)
    lay = layout === :L2 ? best_L2(analyze_layers(model)) : layout
    r = gradient_check(prob, U, [1.2]; layout = lay)
    @test size(r.derivative) == (3, model.m * N + 1)
    @test all(r.relerr .<= 1e-6)
    @info "gradient_check, B0 time-scaled, $label" relerr = r.relerr
end

@testset "gradient_check with user functions (DI fallback, end to end)" begin
    model = B.time_scaled(B.b0())
    N = 6
    A = randn(Xoshiro(82), ComplexF64, 4, 4)
    g = (v, Q) -> 1 - abs2(dot(CNOT, Q)) / 16 + 0.1 * v[1]^2           # an explicit term in v
    d = (v, Q) -> [real(dot(A, Q)) * v[1], sum(abs2, view(Q, 1, 1:2))]
    prob = quProblem(model; N, tf = 3.0, g, points = [PointCondition(1.5, d, [-Inf, -Inf], [Inf, Inf])])
    U = rand_controls(Xoshiro(83), model.m, N)
    r = gradient_check(prob, U, [0.9]; layout = best_L2(analyze_layers(model)))
    @test all(r.relerr .<= 1e-6)
    # a subset of the variables
    rs = gradient_check(prob, U, [0.9]; components = [1, 5, model.m * N + 1])
    @test rs.components == [1, 5, model.m * N + 1] && all(rs.relerr .<= 1e-6) && isnan(rs.fd[1, 2])
    @info "gradient_check, user functions" relerr = r.relerr
end
