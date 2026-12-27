# The multistart option: the checks, the probes (seeded starts, early stop), the
# continuation of the best probe, and the iterations and times that count the probes.
using CTQuantum, Test, Random, LinearAlgebra
using CTQuantum: solve_options, quProblem, GateFunctional, PointCondition, propagate_exact, solve_problem
import Main.TestModels as B

@testset "multistart" begin
    @test solve_options().multistart == 1 && solve_options().multistart_iter == 200 && solve_options().multistart_tol == 1e-6
    @test_throws ArgumentError solve_options(; multistart = 0)
    @test_throws ArgumentError solve_options(; multistart_iter = 0)
    @test_throws ArgumentError solve_options(; multistart_tol = 0.0)
    @test_throws ArgumentError solve_options(; multistart = 2, u0 = zeros(2, 10))
    model = B.b0()
    N, tf = 10, 5.0
    Ustar = 0.4 .* (2 .* rand(Xoshiro(121), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Ustar, Float64[]).qN
    prob = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    kw = (; threaded = false, substeps = 1, verify = false)
    pg = [solve_problem(prob; kw..., seed = s, max_iter = 5).g for s in 1:3]
    r = solve_problem(prob; kw..., multistart = 3, multistart_iter = 5, max_iter = 20, multistart_tol = 1e-12)
    probes = filter(h -> haskey(h, :probe), r.history)
    @test [h.probe for h in probes] == [1, 2, 3] && [h.g for h in probes] == pg
    best = argmin(pg)
    rc = solve_problem(prob; kw..., u0 = solve_problem(prob; kw..., seed = best, max_iter = 5).u, max_iter = 20,
               barrier = :monotone, mu_init = 1e-6)
    @test r.u == rc.u && r.g == rc.g                                            # the best probe, continued
    @test r.total_iterations == rc.total_iterations + sum(h.iterations for h in probes)
    # early stop: every probe is below multistart_tol = 1, so the first one alone is run
    r1 = solve_problem(prob; kw..., multistart = 3, multistart_iter = 5, max_iter = 20, multistart_tol = 1.0)
    @test count(h -> haskey(h, :probe), r1.history) == 1
    # with substeps = :auto and verification, the continuation verifies (the probes do not)
    ra = solve_problem(prob; threaded = false, multistart = 2, multistart_iter = 5)
    @test ra.verification !== nothing && ra.converged
end

# retry = :multistart: the solve as asked, then a multistart solve when it ends unconverged above retry_tol,
# and the better of the two by the rule of `_attempt_rank`
@testset "retry = :multistart" begin
    @test solve_options().retry === :multistart && solve_options().retry_multistart == 8 && solve_options().retry_tol == 1e-4
    @test_throws ArgumentError solve_options(; retry = :always)
    @test_throws ArgumentError solve_options(; retry_multistart = 1)
    @test_throws ArgumentError solve_options(; retry_tol = 0.0)
    model = B.b0()
    N, tf = 10, 5.0
    Ustar = 0.4 .* (2 .* rand(Xoshiro(121), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Ustar, Float64[]).qN
    prob = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    kw = (; threaded = false, substeps = 1, verify = false, max_iter = 5)
    # a converged or small-g solve is returned alone
    rc = solve_problem(prob; threaded = false, retry = :multistart)
    @test rc.converged && !any(h -> haskey(h, :retry), rc.history) && rc.u == solve_problem(prob; threaded = false).u
    # the guards: a max_iter below retry_after (here 5 < 500), or a multistart asked by the user, is
    # never retried, although the solve ends unconverged above retry_tol
    rs = solve_problem(prob; kw..., retry_tol = 1e-14)
    @test !rs.converged && !any(h -> haskey(h, :retry), rs.history) && rs.u == solve_problem(prob; kw..., retry = :none).u
    rm = solve_problem(prob; kw..., multistart = 3, multistart_iter = 3, retry_tol = 1e-14)
    @test !any(h -> haskey(h, :retry), rm.history) && count(h -> haskey(h, :probe), rm.history) >= 1
    # unconverged after 5 iterations above retry_tol, with retry_after = 5: the retry runs; the result is the better
    # one, with both counted (the first solve carries the stall window retry_after)
    r1 = solve_problem(prob; kw..., stall_window = 5)
    r2 = solve_problem(prob; kw..., multistart = 3, multistart_iter = 3)
    r = solve_problem(prob; kw..., retry = :multistart, retry_multistart = 3, multistart_iter = 3, retry_tol = 1e-14, retry_after = 5)
    h = r.history[1]
    @test haskey(h, :retry) && h.g == (r1.g, r2.g)
    @test r.options.rules.retry == "given"                        # also when the retry is run, whichever is kept
    @test r.u == (h.kept == 2 ? r2.u : r1.u) && r.g == min(r1.g, r2.g)
    @test r.total_iterations == r1.total_iterations + r2.total_iterations
    @test r.passes[:forward] == r1.passes[:forward] + r2.passes[:forward]                # both counted
    # no retry when the cost is not a built-in infidelity or there is a constraint; the
    # same settings that retry the gate problem above solve these as with retry = :none
    rk = (; kw..., retry = :multistart, retry_multistart = 3, multistart_iter = 3, retry_tol = 1e-14, retry_after = 5)
    pmt = quProblem(B.time_scaled(model); N, tf = 1.0, g = (v, Q) -> v[1],
                   points = [PointCondition(1.0, GateFunctional(V), [0.0], [1e-3])],
                   ulo = [-1.0, -1.0], uup = [1.0, 1.0], vlo = [0.5], vup = [20.0])       # a minimum time
    pcl = quProblem(model; N, tf, g = (v, Q) -> real(1 - abs2(tr(V' * Q)) / 4), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    for p in (pmt, pcl)
        rp = solve_problem(p; rk...)
        @test !any(h -> haskey(h, :retry), rp.history) && rp.u == solve_problem(p; kw..., retry = :none).u
    end
    @test CTQuantum._retryable(prob) && !CTQuantum._retryable(pmt) && !CTQuantum._retryable(pcl)
    # the rank of an attempt: feasible (converged or not) by g, then infeasible by the constraint violation
    rank(st, pr, f) = CTQuantum._attempt_rank((; status = st, primal = pr, f), 1e-8)
    @test rank(:max_iter, 0.0, 0.5) < rank(:converged, 0.0, 1.0) < rank(:max_iter, 1e-3, 0.1) < rank(:max_iter, 0.8, 0.0)
end

# stall_window (and retry_after, its use by retry): the stall test stops a MadNLP solve
@testset "stall_window, retry_after" begin
    @test solve_options().stall_window == 0 && solve_options().retry_after == 500
    @test_throws ArgumentError solve_options(; stall_window = -1)
    @test_throws ArgumentError solve_options(; retry_after = 0)
    @test_throws ArgumentError solve_options(; solver = :ipopt, stall_window = 10)
    model = B.b0()
    N, tf = 10, 5.0
    Ustar = 0.4 .* (2 .* rand(Xoshiro(121), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Ustar, Float64[]).qN
    prob = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    kw = (; threaded = false, substeps = 1, verify = false, max_iter = 300)
    r0 = solve_problem(prob; kw...)
    r = solve_problem(prob; kw..., stall_window = 1)          # stops at the first iteration that does not halve the objective
    @test r.status === :stalled && r.total_iterations < r0.total_iterations
    @test solve_problem(prob; kw..., stall_window = 1000).u == r0.u                     # a window longer than the solve: no change
    # a positive window holds for the first solve of the retry (max_iter ≥ retry_after: the retry applies)
    rt = (; threaded = false, substeps = 1, verify = false, max_iter = 600)
    rw = solve_problem(prob; rt..., retry_tol = 1.0, stall_window = 1)                       # g ≤ 1: no second solve
    @test rw.status === :stalled && rw.total_iterations == r.total_iterations && rw.u == r.u
    @test rw.options.retry === :multistart && rw.options.stall_window == 1 && rw.options.rules.stall_window == "given"
    a = autotune(prob; rt..., stall_window = 1)
    @test a.retry === :multistart && a.stall_window == 1 && a.rules.stall_window == "given"
    # and the retry follows it
    rr = solve_problem(prob; rt..., retry_tol = 1e-14, stall_window = 1, retry_multistart = 2, multistart_iter = 3)
    @test haskey(rr.history[1], :retry) && rr.history[1].status[1] === :stalled && rr.history[1].g[1] == r.g
    # 0, given or not, is retry_after: the options of a run record replay the same solve
    for kw0 in ((;), (; stall_window = 0))
        a = autotune(prob; rt..., kw0...)
        @test a.stall_window == 500 && occursin("retry_after", a.rules.stall_window)
        r1 = solve_problem(prob; rt..., retry_tol = 1.0, retry_after = 1, kw0...)
        @test r1.status === :stalled && r1.u == r.u && r1.options.stall_window == 1
    end
end

# the attempts and the starts: the rank of an attempt by its cost, converged or not; the threshold of the probes for the
# built-in infidelities only; a start for each seed inside bounds that do not contain zero; the variable drawn for the
# probes after the first; a solve that converges at the cost of its start is noted and retried
@testset "attempts and starts" begin
    rank(status, primal, f) = CTQuantum._attempt_rank((; status, primal, f), 1e-8)
    @test rank(:max_iter, 0.0, 1e-3) < rank(:converged, 0.0, 1.0)                # feasible: by the cost, converged or not
    @test rank(:converged, 1e-3, 5.0) < rank(:max_iter, 1e-2, 1.0)               # converged counts as feasible
    @test rank(:max_iter, 1e-3, 9.0) < rank(:max_iter, 1e-2, 1.0)                # infeasible: by the violation
    @test rank(:max_iter, 0.0, NaN) > rank(:max_iter, 0.0, 1e10)
    model = B.b0()
    N, tf = 10, 5.0
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), 0.4 .* (2 .* rand(Xoshiro(121), model.m, N) .- 1), Float64[]).qN
    # bounds that do not contain zero: one start per seed, inside the bounds, around their middle
    pb = quProblem(model; N, tf, g = GateFunctional(V), ulo = [0.5, -2.0], uup = [1.0, -1.0])
    U = [CTQuantum.initial_guess(pb; seed)[1] for seed in 1:4]
    @test length(unique(U)) == 4
    @test all(u -> all(0.5 .<= u[1, :] .<= 1.0) && all(-2.0 .<= u[2, :] .<= -1.0), U)
    @test all(u -> !all(x -> x in (0.5, 1.0), u[1, :]), U)                        # not on a bound
    # symmetric bounds: centre 0, amplitude a third of the bound, as before
    ps = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    us = CTQuantum.initial_guess(ps; seed = 3)[1]
    @test maximum(abs, us) ≈ 1 / 3
    # the threshold of the probes: a cost of one's own below it at every probe does not stop the probing
    pc = quProblem(model; N, tf, g = (v, Q) -> -1.0 - abs2(tr(Q)) / 16, ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    kw = (; threaded = false, substeps = 1, verify = false)
    r = solve_problem(pc; kw..., multistart = 3, multistart_iter = 3, max_iter = 5)
    @test count(h -> haskey(h, :probe), r.history) == 3
    # the variable of the probes after the first: drawn between its bounds
    @test CTQuantum._drawn_variable([1.0, -Inf], [3.0, Inf], Xoshiro(1))[2] == 0.0
    @test 1.0 <= CTQuantum._drawn_variable([1.0], [3.0], Xoshiro(1))[1] <= 3.0
end

@testset "stall_window where the retry does not apply" begin
    model = B.b0()
    N, tf = 10, 5.0
    pc = quProblem(model; N, tf, g = (v, Q) -> 1.0 - abs2(tr(Q)) / 16, ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    @test_throws "stall_window" solve_problem(pc; threaded = false, substeps = 1, stall_window = 10)
    @test_throws "stall_window" CTQuantum.autotune(pc; stall_window = 10)
end
