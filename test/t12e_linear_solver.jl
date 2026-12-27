# MadNLP's linear solver: LDLSolver by default, with or without constraints, MUMPS (MadNLP's default) on request;
# both solve B0 to convergence.
using CTQuantum, Test, Random
using CTQuantum: quProblem, GateFunctional, PointCondition, quNLPModel, propagate_exact, solve_problem
import Main.TestModels as B
import MadNLP
import Main: MadNLPExt

@testset "MadNLP linear solver by problem kind" begin
    model = B.b0()
    N, tf = 10, 5.0
    Ustar = 0.4 .* (2 .* rand(Xoshiro(122), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Ustar, Float64[]).qN
    box = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    pts = [PointCondition(0.5 * tf, (v, Q) -> [real(Q[1, 1])], [-2.0], [2.0])]   # inactive: the same optimum
    con = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0], points = pts)
    nb, nc = quNLPModel(box), quNLPModel(con)
    @test nb.meta.ncon == 0 && MadNLPExt._madnlp_linear_solver(CTQuantum._linear_solver(CTQuantum.solve_options())) === MadNLP.LDLSolver
    @test nc.meta.ncon > 0
    @test MadNLPExt._madnlp_linear_solver(:mumps) === MadNLP.MumpsSolver && MadNLPExt._madnlp_linear_solver(:ldl) === MadNLP.LDLSolver
    @test CTQuantum.solve_options().linear_solver === :auto
    @test_throws ArgumentError CTQuantum.solve_options(; linear_solver = :cholmod)
    for p in (box, con)
        r = solve_problem(p; threaded = false)
        @test r.converged && r.g <= 1e-8
    end
    for p in (box, con)
        rm = solve_problem(p; threaded = false, linear_solver = :mumps)                 # MadNLP's default, on request
        @test rm.converged && rm.g <= 1e-8 && rm.options.linear_solver === :mumps
    end
end
