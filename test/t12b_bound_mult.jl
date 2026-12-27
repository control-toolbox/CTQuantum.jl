# The bound-multiplier start: the option, the default path unchanged, the start used by MadNLP (without the option in
# MadNLP 0.11: set after its initialisation) and by Ipopt; and the rank of an attempt.
using CTQuantum, Test, Random
using CTQuantum: solve_options, quProblem, GateFunctional, propagate_exact, solve_problem
import Main.TestModels as B

@testset "bound-multiplier start" begin
    @test solve_options().bound_mult_init == 1.0
    @test_throws ArgumentError solve_options(; bound_mult_init = 0.0)
    model = B.b0()
    N, tf = 10, 5.0
    Ustar = 0.4 .* (2 .* rand(Xoshiro(121), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Ustar, Float64[]).qN
    prob = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    kw = (; threaded = false, substeps = 1, verify = false, max_iter = 15)
    r0 = solve_problem(prob; kw...)
    @test solve_problem(prob; kw..., bound_mult_init = 1.0).u == r0.u                 # z = 1: MadNLP's own start, the same path
    rz = solve_problem(prob; kw..., bound_mult_init = 1e-4)
    @test rz.u != r0.u                                                         # the start is used
    @test solve_problem(prob; kw..., bound_mult_init = 1e-4).u == rz.u                 # and deterministic
    # Ipopt: its own option
    @test solve_problem(prob; kw..., solver = :ipopt, bound_mult_init = 1e-4).u != solve_problem(prob; kw..., solver = :ipopt).u
end

# the retry keeps the attempt of the lower rank, the first on a tie: feasible (converged or not) by the objective, then
# infeasible by the violation
@testset "the rank of an attempt" begin
    pick(r1, r2) = CTQuantum._attempt_rank(r2, 1e-8) < CTQuantum._attempt_rank(r1, 1e-8) ? 2 : 1
    st(status, f, primal = 0.0) = (; status, f, primal)
    @test pick(st(:stalled, 1e-3), st(:converged, 2e-3)) == 1                       # a lower f beats converged
    @test pick(st(:max_iter, 1e-3, 1e-8), st(:max_iter, 1e-4, 1e-1)) == 1           # feasible beats a lower f
    @test pick(st(:max_iter, 1e-3, 1e-1), st(:max_iter, 1e-4, 1e-9)) == 2
    @test pick(st(:stalled, 1e-3), st(:max_iter, 1e-4)) == 2                        # same class: the lower f
    @test pick(st(:stalled, 1e-3), st(:max_iter, 1e-3)) == 1                        # a tie keeps attempt 1
    @test pick(st(:max_iter, 1e-3, 1.0), st(:restoration_failed, 1e-1, 2.0)) == 1   # both infeasible: the lower violation
    @test pick(st(:max_iter, 1.0, 1e-2), st(:max_iter, 0.5, 1e-1)) == 1             # not the lower f
    @test pick(st(:max_iter, 0.5, NaN), st(:max_iter, 1.0, 1e-2)) == 2              # a NaN violation ranks last
    @test pick(st(:max_iter, NaN, 1e-9), st(:max_iter, 1.0, 1e-9)) == 2             # a NaN objective ranks last
end
