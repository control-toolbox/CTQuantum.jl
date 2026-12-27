# T11 (a): the verification and the `:auto`
# refinement. Doubling s divides the discrepancy Δ (and the propagator error δ) by
# 2^p under the default composition (BM4, p = 4: 16), within 30 % where δ > 1e-11, on
# a forced layout with L ≥ 2
# (Strang is checked for order 2 in T3 only). The options and their checks. The
# `:auto` loop doubles s until Δ ≤ refine_tol.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, GateFunctional, verification, analyze_layers, solve_problem, solve_options, initial_guess
import Main.TestModels as B

@testset "T11 (a): doubling s divides Δ by 2^p (BM4, best L ≥ 2, $name)" for (name, model) in
        (("B1", B.b1()), ("B5(a) p=4", B.b5a(4)))
    N, tf = 10, 5.0
    n = CTQuantum.dimension(model)
    V = Matrix{ComplexF64}(I, n, n)
    prob = quProblem(model; N, tf, g = GateFunctional(V))
    U = rand_controls(Xoshiro(111), model.m, N)
    lay = best_L2(analyze_layers(model))
    reps = [verification(prob, U, Float64[]; substeps = s, layout = lay, exact = true) for s in (1, 2, 4, 8)]
    δ = [r.δ for r in reps]
    Δ = [r.Δ for r in reps]
    @info "T11 (a) $name" δ Δ
    f = 2.0^CTQuantum.composition_order(CTQuantum.DEFAULT_COMPOSITION)
    for i in 1:3
        δ[i+1] > 1e-11 || continue
        @test f / 1.3 <= δ[i] / δ[i+1] <= f * 1.3
        Δ[i+1] > 1e-13 && @test f / 1.3 <= Δ[i] / Δ[i+1] <= f * 1.3
    end
    # the dense layout is exact: δ and Δ at rounding level
    rd = verification(prob, U, Float64[]; substeps = 1, layout = :dense, exact = true)
    @test rd.δ <= 1e-12 && rd.Δ <= 1e-12
end

# The verification compares s with 2s on the propagator of the model (Richardson at the order of the
# composition); checked here against the dense reference (exact = true)
@testset "refinement check ($name)" for (name, model) in
        (("B1", B.b1()), ("B5(a) p=4", B.b5a(4)))
    N, tf = 10, 5.0
    n = CTQuantum.dimension(model)
    prob = quProblem(model; N, tf, g = GateFunctional(Matrix{ComplexF64}(I, n, n)))
    U = rand_controls(Xoshiro(112), model.m, N)
    lay = best_L2(analyze_layers(model))
    for s in (1, 2)
        rd = verification(prob, U, Float64[]; substeps = s, layout = lay, exact = true)
        rr = verification(prob, U, Float64[]; substeps = s, layout = lay)
        @info "refinement check $name, s = $s" rd.δ rr.δ rd.Δ rr.Δ rd.time rr.time
        @test rd.reference === :dense && rd.reference_substeps == 0
        @test rr.reference === :refinement && rr.reference_substeps == 2s && rr.time >= 0
        @test rr.g_model == rd.g_model                                  # the same split values
        if rd.δ > 1e-11
            @test 1 / 1.3 <= rr.δ / rd.δ <= 1.3
            rd.Δ > 1e-13 && @test 1 / 1.3 <= rr.Δ / rd.Δ <= 1.3
            @test abs(rr.g_exact - rd.g_exact) <= 0.3 * rd.Δ + 1e-14   # the extrapolated reference
        end
    end
    rz = verification(prob, U, Float64[]; substeps = 1, layout = :dense)
    @test rz.reference === :refinement && rz.δ <= 1e-12 && rz.Δ <= 1e-12   # an exact layout gives Δ = 0
end

@testset "options" begin
    @test_throws ArgumentError solve_options(; tol = 1e-5)               # never above 1e-6
    @test_throws ArgumentError solve_options(; solver = :knitro)
    @test_throws ArgumentError solve_options(; substeps = 0)
    @test solve_options(; device = :gpu).device === :gpu                      # the passes on the device
    @test_throws ArgumentError solve_options(; device = :tpu)
    @test solve_options(; device = :gpu, backward_kernel = :k2b).backward_kernel === :k2b   # (2b) backward on the GPU
    # (2b) where it cannot run is an error, not ignored
    pk = CTQuantum.quProblem(B.b0(); N = 2, tf = 1.0, g = (v, Q) -> 0.0)
    @test_throws ArgumentError CTQuantum.Propagator(pk; substeps = 1, backward_kernel = :k2b)
    # the same for the internal setting of the forward kernel
    @test_throws ArgumentError CTQuantum.Propagator(pk; substeps = 1, gpu_knobs = (; forward_kernel = :k2b))
    # the GPU settings are checked where they are given: an unknown name, a bad value
    @test_throws r"unknown setting" CTQuantum.Propagator(pk; substeps = 1, gpu_knobs = (; foward_kernel = :k2a))
    for (k, bad) in ((:forward_kernel, :k2c), (:gpu_threads_forward, 48), (:gpu_threads_backward, 2048), (:k2a_warp_threads, 48),
                     (:forward_rows_min_D, -1), (:backward_shared_min_D, 4), (:backward_owner_min_D, 3), (:k2a_workgroup, 96),
                     (:k2a_workgroup, 512), (:k2a_cols_per_item, 0), (:k2a_warp_kernel, 1), (:k2a_warp_cols, -1), (:k2a_skip_max_D, -1))
        @test_throws ArgumentError CTQuantum.Propagator(pk; substeps = 1, gpu_knobs = (; k => bad))
    end
    @test CTQuantum._check_gpu_knobs((; forward_kernel = nothing, k2a_warp_threads = 64, backward_owner_min_D = typemax(Int))) === nothing
    @test_throws ArgumentError solve_options(; backward_kernel = :k3)
    @test_throws ArgumentError CTQuantum.Propagator(CTQuantum.quProblem(B.b0(); N = 2, tf = 1.0, g = (v, Q) -> 0.0); substeps = 1,
                                              backward_kernel = :k3)
    @test_throws ArgumentError solve_options(; frobnicate = 1)            # unknown option
    @test_throws ArgumentError solve_options(; lbfgs_init = :constant)    # madsuite-org/MadNLP.jl#740
    o = solve_options()
    @test o.solver === :madnlp && o.substeps === :auto && o.tol == 1e-8 && o.max_iter == 3000 && o.lbfgs_history == 100 && o.lbfgs_init === :scalar2 &&
          o.refine_tol == 1e-8 && o.max_doublings == 4 && o.verify && o.composition === :bm4
end

@testset "initial guess" begin
    model = B.b0()
    prob = quProblem(model; N = 30, tf = 5.0, g = (v, Q) -> 0.0, ulo = [-1.0, -0.5], uup = [1.0, 0.5])
    U, v = initial_guess(prob; seed = 7)
    @test size(U) == (2, 30) && all(-1 .<= U[1, :] .<= 1) && all(-0.5 .<= U[2, :] .<= 0.5)
    @test maximum(abs, U[1, :]) ≈ 1 / 3 && maximum(abs, U[2, :]) ≈ 0.5 / 3     # a third of κ_u
    @test U == initial_guess(prob; seed = 7)[1] && U != initial_guess(prob; seed = 8)[1]
    @test maximum(abs, diff(U[1, :])) < 0.3                                       # smooth
end

@testset "a small solve on B0 (fast group)" begin
    model = B.b0()
    N, tf = 10, 5.0
    Ustar = 0.4 .* (2 .* rand(Xoshiro(121), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Ustar, Float64[]).qN
    prob = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    r = solve_problem(prob; threaded = false)
    @test r.converged && r.g <= 1e-6 && r.verification.Δ <= 1e-8 && size(r.u) == (2, N)
    @test r.history[end].substeps == r.substeps && r.passes[:backward] <= r.passes[:forward]
    @info "small B0 solve" status = r.status iterations = r.iterations g = r.g passes = r.passes
    # the analysis, the layout and the drift are in the result
    @test r.analysis isa CTQuantum.LayerAnalysis && r.analysis.selected >= 1 && !isempty(r.layout)
    @test r.refined === true && 0 <= r.drift <= 1e-10
    @test r.verification.reference === :refinement && r.exact_check === nothing && !haskey(r.timings, :exact_check)
    # the time of the solve: the layers, the optimisation and the check; the passes are a part of the optimisation
    t = r.timings
    @test t[:layers] > 0 && t[:check] > 0 && t[:total] ≈ t[:layers] + t[:optimisation] + t[:check]
    @test t[:forward] + t[:backward] <= t[:optimisation]
    # the exact check, on request: once, on the result returned, its time apart
    rx = solve_problem(prob; threaded = false, exact_check = true, multistart = 2, multistart_iter = 5)
    @test rx.converged
    @test rx.exact_check.g_exact ≈ prob.g(rx.v, propagate_exact(prob, rx.u, rx.v).qN) atol = 1e-14
    @test rx.exact_check.Δ <= 1e-8 && rx.timings[:exact_check] == rx.exact_check.time > 0
    @test rx.timings[:total] ≈ rx.timings[:layers] + rx.timings[:optimisation] + rx.timings[:check]
    # a refinement that stops above refine_tol is not reported as converged; dense_max = 0 keeps
    # a split layout (B0's dense layout is exact, and Δ can round to 0: Julia 1.10, quality function)
    rm = @test_logs (:warn, r"not refined") match_mode = :any solve_problem(prob; threaded = false, refine_tol = 1e-30, max_doublings = 0, dense_max = 0)
    @test rm.refined === false && !rm.converged && rm.status === :converged
    @test_throws ArgumentError CTQuantum.solve_options(; substeps = :auto, verify = false)
    # an error in the exact check, or an interrupt, loses the report, not the result
    for e in (OutOfMemoryError(), InterruptException())
        notes = String[]
        @test CTQuantum._exact_check(prob, solve_options(; exact_check = true), r, notes; report = (p, r) -> throw(e)) === r
        @test occursin("not done", only(notes))
    end
    # what the exact check contradicts is no success: a result said to be refined, a target said to be reached
    good = CTQuantum._with(r; g = r.g + 1e-3)
    notes = String[]
    bad = CTQuantum._exact_check(prob, solve_options(; exact_check = true), good, notes)
    @test !bad.converged && bad.status === :converged && occursin("above refine_tol", only(notes))
    @test CTQuantum._exact_check(prob, solve_options(; exact_check = true, substeps = 1), good, String[]).converged
    notes = String[]
    bad = CTQuantum._exact_check(prob, solve_options(; exact_check = true, g_target = 0.0), CTQuantum._with(r; status = :target), notes)
    @test !bad.converged && bad.status === :target_missed && occursin("misses g_target", only(notes))
    r1 = solve_problem(prob; threaded = false, substeps = 1, verify = false)
    @test r1.refined === nothing && r1.verification === nothing && r1.converged
end

# no refinement after an unconverged stage; a warm-started refinement stage runs with the monotone barrier (with the
# adaptive one MadNLP 0.11 throws at iteration 0), and a stage that fails returns the previous stage, not refined.
@testset "refinement stages: no refinement after an unconverged stage, warm start, failure" begin
    m = B.b1(); N, tf, Ω = 20, 10.0, 1.0
    Us = 0.5 .* (2 .* rand(Xoshiro(3), m.m, N) .- 1)
    pr0 = CTQuantum.quProblem(m; N, tf, g = (v, Q) -> 0.0)
    T = CTQuantum.propagate_exact(pr0, Us, Float64[]).qN
    box = (; ulo = fill(-Ω, m.m), uup = fill(Ω, m.m), c = (u, v) -> [sum(abs2, u)], clo = [-Inf], cup = [Ω^2])
    # a B1 transfer, 5 iterations: the first stage stops at max_iter with Δ > refine_tol
    # and is not refined
    prob = CTQuantum.quProblem(m; N, tf, g = CTQuantum.StateTransfer(T[:, [1]]), columns = [1], box...)
    r = @test_logs (:warn, r"not refined") match_mode = :any CTQuantum.solve_problem(prob; max_iter = 5, retry = :none)
    @test r.status === :max_iter && length(r.history) == 1 && r.refined === false && !r.converged
    # the B1 gate under Strang: the first stage converges with Δ > refine_tol; the
    # warm-started second stage converges without the retry from the primal values
    gate = CTQuantum.quProblem(m; N, tf, g = CTQuantum.GateFunctional(T), box...)
    opts = (; composition = :strang, layout = :standard, threaded = false, retry = :none, max_doublings = 1)
    r2 = CTQuantum.solve_problem(gate; opts...)
    @test length(r2.history) == 2 && r2.history[1].status === :converged && r2.history[1].Δ > r2.verification.Δ
    @test r2.history[2].status === :converged && !r2.history[2].retried && r2.substeps == 2
    # barrier = :loqo keeps its own update for the warm stage: LOQOUpdate does not throw on a warm start
    # (madsuite-org/MadNLP.jl#764), so the stage converges without the retry from the primal values
    rl = CTQuantum.solve_problem(gate; opts..., barrier = :loqo)
    @test length(rl.history) == 2 && rl.history[1].status === :converged
    @test rl.history[2].status === :converged && !rl.history[2].retried
    # a refinement stage that throws: the user objective throws from its first call after the first stage (the
    # calls of the same solve without doubling bound those of its first stage)
    calls = Ref(0); limit = Ref(typemax(Int))
    gfun = (v, Q) -> ((calls[] += 1) > limit[] && error("planted failure"); 1 - abs2(sum(conj.(T) .* Q)) / size(T, 1)^2)
    pg = CTQuantum.quProblem(m; N, tf, g = gfun, box...)
    r1 = @test_logs (:warn, r"not refined") match_mode = :any CTQuantum.solve_problem(pg; opts..., max_doublings = 0)
    limit[] = calls[]; calls[] = 0
    rf = @test_logs (:warn, r"failed") match_mode = :any CTQuantum.solve_problem(pg; opts...)
    @test rf.substeps == 1 && rf.refined === false && !rf.converged && rf.status === :converged
    @test length(rf.history) == 2 && rf.history[2].status === :failed && rf.u ≈ r1.u
end

# The content of the warm start and max_time between two stages. The iteration count of the warm stage does not tell a
# wrong start from the right one (365 iterations here, 366 with a wrong barrier parameter, 376 without the multipliers),
# so the state at iteration 0 is tested.
struct _StubClock              # the clock of `solve` (`_clock`) with a deadline the test moves
    t0::Float64
    spent::Base.RefValue{Bool}
end
Base.getproperty(c::_StubClock, f::Symbol) = f === :deadline ? (getfield(c, :spent)[] ? 0.0 : Inf) : getfield(c, f)

@testset "refinement stages: the start of a warm stage, max_time between two stages" begin
    m = B.b1(); N, tf, Ω = 20, 10.0, 1.0
    Us = 0.5 .* (2 .* rand(Xoshiro(3), m.m, N) .- 1)
    T = CTQuantum.propagate_exact(CTQuantum.quProblem(m; N, tf, g = (v, Q) -> 0.0), Us, Float64[]).qN
    gate = CTQuantum.quProblem(m; N, tf, g = CTQuantum.GateFunctional(T), ulo = fill(-Ω, m.m), uup = fill(Ω, m.m),
                        c = (u, v) -> [sum(abs2, u)], clo = [-Inf], cup = [Ω^2])
    opts = (; composition = :strang, layout = :standard, threaded = false, retry = :none, max_doublings = 1)
    # the barrier parameter at iteration 0, 0.1 in the first stage and 1e-6 in the warm one
    for barrier in (:quality_function, :monotone, :loqo)
        mu0 = Float64[]
        r = CTQuantum.solve_problem(gate; opts..., barrier, callback = info -> (info.iteration == 0 && push!(mu0, info.mu); false))
        @test length(r.history) == 2 && !r.history[2].retried && mu0 ≈ [0.1, 1e-6]
    end
    # a warm stage stopped at iteration 0 still has the multipliers of the rows it was given; a cold one has its own
    # estimate. MadNLP 0.11.0 starts the bound multipliers at 1 in both: not tested
    o = solve_options(; opts..., callback = info -> true)
    U, v = initial_guess(gate)
    y = [1e-2 * (1 + sin(j)) for j in 1:N]
    nlp = CTQuantum._stage_model(gate, o, U, v, 2, y, CTQuantum._gpu_knobs(o, keys(opts)))
    @test nlp.meta.ncon == N
    x = copy(nlp.meta.x0)
    w = CTQuantum._run_solver(nlp, o, (; x, y, zL = zeros(length(x)), zU = zeros(length(x))))
    c = CTQuantum._run_solver(nlp, o, nothing)
    @test w.status === :user_stop && w.iter == 0 && w.y ≈ y
    @test c.status === :user_stop && c.iter == 0 && !isapprox(c.y, y; rtol = 1e-2)
    # the time is spent during the first stage, whose solver was started without a limit and converges (the clock is
    # read before a solver starts and between two stages): no second stage
    clock = _StubClock(time(), Ref(false))
    r = @test_logs (:warn, r"s = 2 is not started") match_mode = :any CTQuantum.solve_problem(gate; opts..., _clock = clock,
            callback = info -> (clock.spent[] = true; false))
    @test clock.spent[] && length(r.history) == 1 && r.history[1].status === :converged && r.substeps == 1
    @test r.status === :max_time && r.refined === false && !r.converged
end

@testset "MadNLP internals: checked version only" begin
    @test CTQuantum._solver_version(Val(:madnlp)) in CTQuantum._MADNLP_CHECKED             # the versions that Project.toml accepts
    @test CTQuantum._check_madnlp_internals("x", "y") === nothing
    @test_throws r"mirrors the internals of MadNLP 0.11.0 and 0.12.0, and MadNLP 0.12.1 is loaded" CTQuantum._check_madnlp_internals("x", "y", v"0.12.1")
    @test MadNLPExt._madnlp_warm_barrier(solve_options(; barrier = :loqo)) isa MadNLP.LOQOUpdate
    @test MadNLPExt._madnlp_warm_barrier(solve_options(; barrier = :loqo)).mu_init == CTQuantum._WARM_MU_INIT
    @test_throws r"and MadNLP \(no version\) is loaded" CTQuantum._check_madnlp_internals("x", "y", nothing)
    @test MadNLPExt._madnlp_warm_barrier(solve_options()) isa MadNLP.MonotoneUpdate
    @test MadNLPExt._madnlp_warm_barrier(solve_options(; barrier = :monotone)).mu_init == CTQuantum._WARM_MU_INIT
end

# the user chooses the device (default :cpu); :gpu needs a usable GPU (CUDA loaded and functional)
@testset "device: the user's choice, :gpu only on a usable GPU" begin
    @test solve_options().device === :cpu
    @test_throws ArgumentError solve_options(; device = :auto)
    prob = quProblem(B.b1(); N = 4, tf = 2.0, g = (v, Q) -> 0.0)
    saved = CTQuantum._GPU_AVAILABLE[]
    try
        CTQuantum._GPU_AVAILABLE[] = () -> false                                                          # no usable GPU
        @test !CTQuantum.gpu_available()
        @test_throws ArgumentError solve_problem(prob; device = :gpu, max_iter = 1)
    finally
        CTQuantum._GPU_AVAILABLE[] = saved
    end
    @test CTQuantum.gpu_available() === (saved() === true)
end
