# The option g_target: the stop at the target, its verification and refinement, what `converged` says, and the retry of
# a solve that misses it; the stop by a callback, verified; the warnings, only those about the result returned.
using CTQuantum, Test, LinearAlgebra
using Base.CoreLogging: with_logger, Warn          # no dependency on Logging

# ZZ bonds, X and Y drives; the target: a CNOT for two qubits, a controlled-Z on every bond above
function _target_chain(p; N, tf, kwargs...)
    X, Y, Z = spin_ops(2)
    terms = [[Term([a, a + 1], kron(Z, Z), true) for a in 1:p-1]; [Term([a], P, false) for a in 1:p for P in (X, Y)]]
    model = quHamiltonian(fill(2, p), terms, (u, v) -> [fill(1.0, p - 1); u]; m = 2p, q = 0)
    bit(k, a) = (k >> (p - a)) & 1
    V = Matrix{ComplexF64}(Diagonal([(-1)^sum(bit(k, a) * bit(k, a + 1) for a in 1:p-1) for k in 0:2^p-1]))
    p == 2 && (V = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0])
    return quProblem(model; N, tf, g = GateFunctional(V), ulo = fill(-1.0, 2p), uup = fill(1.0, 2p), kwargs...)
end
_exact(prob, r) = prob.g(r.v, propagate_exact(prob, r.u, r.v).qN)
function _warnings(f)
    log = Test.TestLogger(min_level = Warn)
    r = with_logger(f, log)
    return r, [string(l.message) for l in log.logs]
end

@testset "g_target ($solver)" for solver in (:madnlp, :ipopt)
    kw = (; solver, threaded = false)
    fine, coarse = _target_chain(2; N = 50, tf = 10.0), _target_chain(2; N = 5, tf = 10.0)
    r = solve_problem(fine; kw..., g_target = 1e-6)
    @test r.status === :target && r.converged && 1e-12 < r.g <= 1e-6 && _exact(fine, r) <= 1e-6
    @test r.total_iterations < solve_problem(fine; kw...).total_iterations
    # long intervals: the model is at the target with one substep and the reference is not, so the substeps are doubled
    c = solve_problem(coarse; kw..., g_target = 1e-9)
    @test c.status === :target && c.converged && c.refined && c.substeps > 1 && _exact(coarse, c) <= 1e-9
    @test all(h -> h.status === :target, c.history)
    # also when Δ is below refine_tol from the start
    l = solve_problem(coarse; kw..., g_target = 1e-9, refine_tol = 1.0)
    @test l.converged && l.substeps > 1 && _exact(coarse, l) <= 1e-9
    # a fixed number of substeps: the target is missed, and the result says so
    f, w = _warnings(() -> solve_problem(coarse; kw..., g_target = 1e-9, substeps = 1))
    @test f.status === :target_missed && !f.converged && f.g <= 1e-9 < f.verification.g_exact
    @test any(contains("is missed"), w) && !any(h -> haskey(h, :retry), f.history)       # other starts would not help
    # a start at the target is kept as it is
    k = solve_problem(fine; kw..., g_target = 1e-5, u0 = r.u)
    @test k.converged && k.total_iterations == 0 && k.u ≈ r.u
    # with constraints, they hold too
    amp = (; c = (u, v) -> [u[1]^2 + u[2]^2, u[3]^2 + u[4]^2], clo = [-Inf, -Inf], cup = [0.8, 0.8])
    a = solve_problem(_target_chain(2; N = 50, tf = 10.0, amp...); kw..., g_target = 1e-6)
    @test a.status === :target && a.converged && a.verification.g_exact <= 1e-6 && maximum(a.c) <= 0.8 + 1e-6
    # a probe at the target: verified and refined, with the multipliers of the probe and the options of a solve
    p = solve_problem(_target_chain(2; N = 50, tf = 10.0, amp...); kw..., g_target = 1e-6, multistart = 2, multistart_iter = 3000)
    @test p.converged && p.history[end].iterations == 0 && p.verification.g_exact <= 1e-6
    @test any(!iszero, p.multipliers.zL) && isfinite(p.optimality) && (p.options.lbfgs_init_value isa Float64) == (solver === :madnlp)
    # without verification, the model decides; the user callback still runs, and wins
    n = Ref(0)
    m = solve_problem(fine; kw..., g_target = 1e-6, substeps = 1, verify = false, callback = s -> (n[] += 1; false))
    @test m.converged && m.verification === nothing && n[] == m.iterations + 1
    @test solve_problem(fine; kw..., g_target = 1e-6, callback = s -> s.iteration >= 2).status === :user_stop
end

@testset "g_target: a poor local minimum is missed, and retried" begin
    prob = _target_chain(3; N = 50, tf = 10.0)
    kw = (; threaded = false, solver = :ipopt)             # converges to a local minimum, g = 0.33
    r0 = solve_problem(prob; kw...)
    @test r0.converged && r0.g > 0.1                       # without a target, converged is the solver's
    r1, w1 = _warnings(() -> solve_problem(prob; kw..., g_target = 1e-8, retry = :none))
    @test r1.status === :target_missed && !r1.converged && r1.u == r0.u && any(contains("is missed"), w1)
    r2, w2 = _warnings(() -> solve_problem(prob; kw..., g_target = 1e-8))
    @test r2.status === :target && r2.converged && _exact(prob, r2) <= 1e-8 && r2.verification !== nothing
    @test r2.history[1].kept == 2 && r2.history[1].status == (:target_missed, :target)
    @test isempty(w2)                                      # nothing about the solve abandoned
    @test occursin("misses g_target", autotune(prob; g_target = 1e-8).rules.retry)
    for bad in (NaN, Inf, :auto)
        @test_throws ArgumentError CTQuantum.solve_options(; g_target = bad)
    end
end

@testset "the retry shows the warnings of the result kept; a callback stop is verified" begin
    prob = _target_chain(3; N = 50, tf = 10.0)
    # MadNLP: the first solve stalls with Δ > refine_tol = 1e-10 and is abandoned
    r, w = _warnings(() -> solve_problem(prob; threaded = false, refine_tol = 1e-10))
    @test r.converged && r.refined && r.history[1].status[1] === :stalled && r.history[2].Δ > 1e-10
    @test !any(contains("not refined"), w)
    # a callback that stops a probe: the result is the probe, verified, with a warning if it is not refined
    coarse = _target_chain(2; N = 5, tf = 10.0)
    for extra in ((;), (; multistart = 2))
        s, ws = _warnings(() -> solve_problem(coarse; threaded = false, callback = i -> i.objective < 1e-8, exact_check = true, extra...))
        @test s.status === :user_stop && !s.converged && isapprox(s.exact_check.g_exact, _exact(coarse, s); atol = 1e-12)
        # five long intervals with one substep: the estimate is rough, and says that the result is not refined
        @test isapprox(s.verification.g_exact, s.exact_check.g_exact; rtol = 0.2)
        @test s.refined === false && any(contains("stopped by the callback"), ws)
    end
end
