# The first matrix of MadNLP's L-BFGS (madsuite-org/MadNLP.jl#751), fast group.
# MadNLP 0.11.0 starts at B0 = 2|f0|/‖g0‖² I: near g = 1 with a small gradient every update is then skipped and
# the solve stalls. `lbfgs_init_value = :auto` (the default) sets B0 = I. Case: the reproducer of the issue,
# B5(a) p = 5 (n = 32), N = 1000, a state transfer to a reachable target, start g = 0.969, 25 iterations
# (MadNLP 0.9648 with its own B0, Ipopt 8e-6).

using Test
using CTQuantum: quProblem, StateTransfer, solve_problem, solve_options, initial_guess, propagate
import CTQuantum
import Main.TestModels as B

@testset "T12 lbfgs_init_value" begin
    @test solve_options().lbfgs_init_value === :auto
    @test solve_options(lbfgs_init_value = 0.5).lbfgs_init_value == 0.5
    @test_throws ArgumentError solve_options(lbfgs_init_value = 0.0)
    @test_throws ArgumentError solve_options(lbfgs_init_value = Inf)
    @test_throws ArgumentError solve_options(lbfgs_init_value = :one)

    model = B.b5a(5); N = 1000; tf = 0.05N
    # the reachable target of the issue (TestModels.reachable_target, form :smooth, seed 11):
    # the flow at 4 substeps of controls of the start's family with another seed
    box = (ulo = fill(-1.0, model.m), uup = fill(1.0, model.m))
    p0 = quProblem(model; N, tf, g = (v, Q) -> 0.0, box...)
    V = Matrix{ComplexF64}(propagate(p0, initial_guess(p0; seed = 11)[1], zeros(model.q); substeps = 4).qN)
    prob = quProblem(model; N, tf, g = StateTransfer(V[:, 1:1]), columns = [1], box...)
    kw = (; solver = :madnlp, max_iter = 25, tol = 1e-8, seed = 1, substeps = 1, verify = false)
    r = solve_problem(prob; kw...)
    @info "T12: B5(a) p = 5, N = 1000, 25 iterations, lbfgs_init_value = :auto" r.g r.iterations
    @test r.g < 1e-2
    # sentinel: MadNLP's own first matrix (init_value = 1) still stalls with MadNLP's own barrier (monotone;
    # the quality function, the default, leaves this stall: 0.016) and its own reset of the memory (lbfgs_reset =
    # :none); when this fails, MadNLP has fixed madsuite-org/MadNLP.jl#751 and the default :auto can be revisited
    r1 = solve_problem(prob; kw..., lbfgs_init_value = 1.0, barrier = :monotone, lbfgs_reset = :none)
    @info "T12: the same with init_value = 1 (MadNLP's own B0)" r1.g
    @test r1.g > 0.9

    # the barrier options: the default :auto is resolved by the problem (here a transfer: the quality function);
    # :monotone, MadNLP's own default, is built as MadNLP builds it; the other updates run on the same case
    @test solve_options().barrier === :auto && solve_options().mu_init == 0.1
    @test CTQuantum._barrier(prob, solve_options()) === :quality_function
    @test MadNLPExt._madnlp_barrier(solve_options(), :quality_function) isa MadNLP.QualityFunctionUpdate
    @test_throws ArgumentError MadNLPExt._madnlp_barrier(solve_options(), :auto)
    @test_throws ArgumentError solve_options(barrier = :adaptive)
    @test_throws ArgumentError solve_options(mu_init = 0.0)
    bd, bm = MadNLPExt._madnlp_barrier(solve_options(), :monotone), MadNLP.MonotoneUpdate(1e-8, 10.0)
    @test all(getfield(bd, k) == getfield(bm, k) for k in fieldnames(typeof(bm)))
    @test MadNLPExt._madnlp_barrier(solve_options(mu_init = 1e-5), :loqo).mu_init == 1e-5
    rq = solve_problem(prob; kw..., barrier = :monotone)
    @info "T12: barrier = :monotone" rq.g
    @test isfinite(rq.g)
end
