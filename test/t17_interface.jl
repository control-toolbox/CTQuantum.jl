# The public functions on the models of OptimalControlModels (src/interface.jl): `using CTQuantum` is enough, the solve is that of
# the same problem written with the internal types, and the results are in the terms of the model.

module InterfaceTests

using CTQuantum, Test, LinearAlgebra, Random
import Main.TestModels as B

const CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
const P0 = B.PARAMETERS.b0

b0(V, tf) = @def begin
    t ∈ [0, tf], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * ($(P0.omega_I)*Z₂ + $(P0.A_par)*Z₁*Z₂ + $(P0.A_perp)*Z₁*X₂ + u₁(t)*X₁ + u₂(t)*Y₁) * U(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    gate_infidelity(U(tf), V) → min
end
# as the model of TestModels: three terms per bond
heisenberg(p, V, tf) = @def begin
    t ∈ [0, tf], time
    U ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (∑($(B.PARAMETERS.b5a.J)*(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1]) for a in 1:p-1) +
                   ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * U(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    gate_infidelity(U(tf), V) → min
end

# one spin from |0⟩ between the times 1 and 3, with the population of |1⟩ to maximise
flip() = @def begin
    t ∈ [1, 3], time
    ψ ∈ C², state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    ψ(1) == [1, 0]
    ψ̇(t) == -im * (0.3*Z₁ + u₁(t)*X₁ + u₂(t)*Y₁) * ψ(t)
    [u₁(t)^2 + u₂(t)^2, u₁(t) + u₂(t)] ≤ [1, 1.2], drives
    expectation(ψ(2), [0 0; 0 1]) ≤ 0.1, halfway
    expectation(ψ(3), [0 0; 0 1]) → max
end

@testset "exported names" begin
    @test all(n -> n in names(CTQuantum), (:solve, :autotune, :propagate, :propagate_exact, :option_table, Symbol("@def"), :gate_infidelity))
    @test !any(n -> n in names(CTQuantum), (:SolveResult, :quProblem, :quHamiltonian, :Term, :solve_problem, :StateTransfer, :quNLPModel))
end

@testset "the same solve as with the internal types: $name" for (name, model, def, tf) in (
        ("B0", B.b0(), b0, 10.0), ("B5(a), p = 3", B.b5a(3), (V, tf) -> heisenberg(3, V, tf), 10.0))
    N, m = 40, model.m
    kw = (; threaded = false, max_iter = 900)              # B5(a) does not converge within it
    box = (; ulo = fill(-1.0, m), uup = fill(1.0, m))
    us = 0.5 .* sin.((1:m) .+ range(0, 3; length = N)')
    V = propagate_exact(CTQuantum.quProblem(model; N, tf, g = (v, Q) -> 0.0), us, Float64[]).qN
    a = CTQuantum.solve_problem(CTQuantum.quProblem(model; N, tf, g = CTQuantum.GateFunctional(V), box...); kw...)
    r = solve(def(V, tf); N, kw..., display = false)
    @info "the same solve, $name" status(r) a.status objective(r) a.g iterations(r) a.total_iterations
    @test r isa Solution && status(r) == a.status && isapprox(objective(r), a.g; atol = 1e-8)
    # the terms can be in another order: the same path up to rounding
    @test abs(iterations(r) - a.total_iterations) <= 2
    d = infos(r)
    @test d[:substeps] == a.substeps && d[:options].layout == a.options.layout && d[:options].retry == a.options.retry
    @test time_grid(r) ≈ range(0, tf; length = N + 1)
    @test length(d[:constraints]) == 1 && only(values(d[:constraints])) == values(control(r))     # the line of bounds, by its label
    @test variable(r) === nothing
    # the solution of a solve as a start: without variable, v0 = nothing is as not given
    s = solve(def(V, tf); N, u0 = values(control(r)), v0 = variable(r), max_iter = 1, substeps = d[:substeps], retry = :none, threaded = false, display = false)
    @test s isa Solution
end

@testset "the labels of bounds, and the checks of the start" begin
    ql = @def begin
        δ ∈ R, variable
        t ∈ [0, 4], time
        ψ ∈ C², state
        u ∈ R³, control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * (δ*Z₁ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*Z₁) * ψ(t)
        -ones(2) ≤ u[1:2](t) ≤ ones(2), box
        -0.5 ≤ u₃(t) ≤ 0.5, third
        -1 ≤ δ ≤ 1, detuning
        u₁(t)^2 + u₂(t)^2 ≤ 1
        transfer_infidelity(ψ(4), [0, 1]) → min
    end
    N = 8
    r = solve(ql; N, max_iter = 5, retry = :none, substeps = 1, display = false)
    labels = Set(constraint_labels(ql))
    c, u = infos(r)[:constraints], values(control(r))
    @test Set(keys(c)) == labels && :box in labels && :third in labels && :detuning in labels
    @test c[:box] == u[1:2, :] && c[:third] == u[3:3, :] && c[:detuning] == [variable(r)]
    # what CTQuantum adds to a solution, documented in `solve`
    @test Set(keys(infos(r))) == Set([:verification, :exact_check, :constraints, :options, :refined, :substeps, :history, :solver_status,
                                      :last_iterations, :optimality, :primal_infeasibility, :timings, :passes, :counters, :drift,
                                      :layout, :analysis, :active_path, :solver_multipliers])
    # the start inside the bounds, the same errors in autotune and in solve
    for kw in ((; u0 = [zeros(2, N); fill(0.7, 1, N)]), (; v0 = 2.0), (; v0 = [NaN]), (; u0 = fill(NaN, 3, N)), (; device = "x"),
               (; seed = -1), (; g_target = -0.1))
        @test_throws ArgumentError autotune(ql; N, kw...)
        @test_throws ArgumentError solve(ql; N, max_iter = 2, retry = :none, kw..., display = false)
    end
    @test autotune(ql; N, u0 = [zeros(2, N); fill(0.5, 1, N)], v0 = -1.0) isa CTQuantum.ResolvedOptions
end

@testset "a Hamiltonian that depends on the time" begin
    timed = @def begin
        t ∈ [0, 4], time
        ψ ∈ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * (cos(t)*Z₁ + u(t)*X₁) * ψ(t)
        transfer_infidelity(ψ(4), [0, 1]) → min
    end
    e = try solve(timed; N = 8, display = false) catch err; err end
    @test e isa ArgumentError && occursin("explicitly on the time", e.msg) && occursin("With `@def`", e.msg)
end

@testset "a cost to maximise, constraints by label" begin
    qu, N = flip(), 40
    seen = Float64[]
    r = solve(qu; N, callback = s -> (push!(seen, s.objective); false), display = false)
    g, c, u = objective(r), infos(r)[:constraints], values(control(r))
    @test successful(r) && 0.1 < g <= 1
    @test infos(r)[:verification].g_exact ≈ g atol = 1e-7
    @test seen[end] ≈ g atol = 1e-6
    @test time_grid(r) ≈ range(1, 3; length = N + 1)
    @test Set(keys(c)) == Set([:drives, :halfway])
    @test c[:drives] ≈ [u[1, :]' .^ 2 + u[2, :]' .^ 2; u[1, :]' + u[2, :]']
    e = propagate_exact(r)
    @test e.t == time_grid(r) && e.q[1] == [1, 0] && all(q -> q isa Vector && norm(q) ≈ 1, e.q)
    @test abs2(e.q[end][2]) ≈ g atol = 1e-7
    @test only(c[:halfway]) ≈ abs2(e.q[N÷2+1][2]) atol = 1e-7
    @test only(c[:halfway]) <= 0.1 + 1e-7
    # the target has the sign of the model too
    target = 0.9 * g
    s = solve(qu; N, g_target = target, display = false)
    @test status(s) === :target && objective(s) >= target && infos(s)[:options].g_target == target && iterations(s) <= iterations(r)
    @test autotune(qu; N, g_target = target).g_target == target
    # the history of a multistart
    h = filter(x -> haskey(x, :probe), infos(solve(qu; N, multistart = 3, multistart_iter = 20, display = false))[:history])
    @test length(h) == 3 && all(x -> x.g >= 0, h)                 # every start is tried
    @test_throws "maximised" solve(qu; N, stall_window = 10, display = false)
    @test_throws ArgumentError solve(qu; N, g_target = true, display = false)         # not negated into a number
    # a target out of reach: the warning has the signs of the model
    w = @test_logs (:warn, r"g_target = 2.0 is missed: g = 0") match_mode = :any solve(qu; N, g_target = 2.0, display = false)
    @test !successful(w) && occursin("g_target = 2.0 is missed", message(w))
end

@testset "free final time" begin
    free = @def begin
        tf ∈ R, variable
        t ∈ [1, tf], time
        ψ ∈ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(1) == [1, 0]
        ψ̇(t) == -im * u(t)*X₁ * ψ(t)
        -1 ≤ u(t) ≤ 1
        transfer_infidelity(ψ(tf), [0, 1]) ≤ 1e-3, target
        tf → min
    end
    # cos²(T/2) = 1 - 1e-3 at T = 2 asin(√(1 - 1e-3)), with the control at its bound
    T = 2asin(sqrt(1 - 1e-3))
    @test_throws "v0" solve(free; N = 20, display = false)
    @test_throws "v0" autotune(free; N = 20)
    @test_throws ArgumentError solve(free; N = 20, v0 = 0.5, display = false)           # before the initial time
    @test_throws DimensionMismatch solve(free; N = 20, v0 = [4.0, 5.0], display = false)
    # a solve that ends at a final time that is not after the initial one is an error, with the status of the solver
    prob = CTQuantum.convert_problem(free; N = 20)
    s = CTQuantum.solve_problem(prob; v0 = [5.0], max_iter = 1, substeps = 1, verify = false)
    e = try CTQuantum.build_solution(free, prob, CTQuantum._with(s; v = [1 - 1e-8])) catch err; err end
    @test e isa ErrorException && occursin("max_iter", e.msg) && occursin("not after the initial time", e.msg)
    r = solve(free; N = 20, v0 = 5.0, display = false)
    @test successful(r)
    @test objective(r) ≈ 1 + T atol = 1e-5
    t = time_grid(r)
    @test t[1] == 1 && t[end] == variable(r) && length(t) == 21
    @test only(infos(r)[:constraints][:target]) ≈ 1e-3 atol = 1e-6
    p = propagate(r)
    @test p.t == t
    # one control and one variable: a vector and a number, accepted as a start
    @test values(control(r)) isa Vector && variable(r) isa Real
    @test solve(free; N = 20, u0 = values(control(r)), v0 = variable(r), max_iter = 1, display = false) isa Solution
    @test 1 - abs2(p.q[end][2]) ≈ 1e-3 atol = 1e-6
end

@testset "propagation" begin
    qu = b0(CNOT, 4.0)
    u = 0.8 .* randn(Xoshiro(5), 2, 12)
    e, p = propagate_exact(qu, u), propagate(qu, u; substeps = 8)
    @test length(e.q) == length(p.q) == 13 && e.t == p.t && e.q[1] == I
    @test all(isapprox(a, b; atol = 1e-6) for (a, b) in zip(e.q, p.q))
    @test propagate(qu, u, nothing; substeps = 8).q == p.q && propagate_exact(qu, u, nothing).q == e.q
    last = propagate(qu, u; substeps = 8, trajectory = false)
    @test last.t == [4.0] && only(last.q) ≈ p.q[end]
    @test_throws DimensionMismatch propagate(qu, u[1:1, :])
    # the propagation of a result is that of its solve
    r = solve(qu; N = 12, composition = :strang, substeps = 2, dense_max = 0, max_iter = 5, display = false)
    @test gate_infidelity(propagate(r).q[end], CNOT) ≈ objective(r) atol = 1e-12
    @test abs(gate_infidelity(propagate_exact(r).q[end], CNOT) - objective(r)) > 1e-9
    p = propagate(r)
    @test all(isapprox(state(r)(t), q; atol = 1e-12) for (t, q) in zip(p.t, p.q))
    @test only(propagate(r; trajectory = false).q) ≈ p.q[end]
    # a solution that does not come from `solve`
    t, U = time_grid(r), values(control(r))
    X = [propagate(r).q[j][a, b] for a in 1:4, b in 1:4, j in 1:13]
    own = Solution(qu; state = (t, X), control = (t[1:end-1], U), objective = 0.0, successful = true)
    @test propagate(own; substeps = 8).q[end] ≈ propagate(qu, U; substeps = 8).q[end]
    @test propagate_exact(own).q[end] ≈ propagate_exact(r).q[end]
    bent = Solution(qu; state = (t, X), control = (t[1:end-1] .^ 2 ./ t[end], U), objective = 0.0, successful = true)
    @test_throws "not uniform" propagate(bent)
    @test_throws "constant on each interval" propagate(Solution(qu; state = (t, X), control = s -> [s, 0.0], objective = 0.0, successful = true))
    # no warning about the cost, which a propagation does not use
    constant = @def begin
        t ∈ [0, 1], time
        U ∈ L(C²), state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        U̇(t) == -im * (Z₁ + u(t)*X₁) * U(t)
        expectation(U(1), [0 0; 0 1]) → min
    end
    @test_logs propagate(constant, ones(1, 4))
    @test_throws ArgumentError solve(qu; N = 0, display = false)
    @test_throws "unknown keyword" propagate(qu, u; nonsense = 1)
end

# the inputs and the starts: internal keywords are not options; the options of MadNLP with Ipopt are said to be unused; a
# multistart on an energy runs every probe; a solve that converges where it started says so, and the retry runs
@testset "inputs and starts" begin
    qs = @def begin
        t ∈ [0, 4], time
        ψ ∈ C², state
        u ∈ R², control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * (Z₁ + u₁(t)*X₁ + u₂(t)*Y₁) * ψ(t)
        -ones(2) ≤ u(t) ≤ ones(2)
        transfer_infidelity(ψ(4), [0, 1]) → min
    end
    for k in (:_notes, :_model, :_clock, :_note_start, :_kept)
        @test_throws "unknown option" solve(qs; N = 8, k => nothing, display = false)
        @test_throws "unknown option" autotune(qs; N = 8, k => nothing)
    end
    i = @test_logs (:warn, r"MadNLP only") match_mode = :any solve(qs; N = 8, solver = :ipopt, barrier = :monotone, display = false)
    @test startswith(message(i), "Ipopt: ") && occursin("MadNLP only", message(i))
    qe = @def begin
        t ∈ [0, 4], time
        ψ ∈ C², state
        u ∈ R², control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * (u₁(t)*X₁ + u₂(t)*Y₁) * ψ(t)
        -ones(2) ≤ u(t) ≤ ones(2)
        expectation(ψ(4), Z₁) → min
    end
    r = solve(qe; N = 8, multistart = 4, display = false)
    @test count(h -> haskey(h, :probe), infos(r)[:history]) == 4 && isapprox(objective(r), -0.5; atol = 1e-6)
    a = autotune(qs; N = 8, multistart = 3)
    @test a.lbfgs_init_value === :auto && occursin("each probe", a.rules.lbfgs_init_value)
    @test occursin("1 column,", repr("text/plain", a))
    # u0 = 0: |0⟩ is an eigenstate of the drift, the gradient is zero, and the solver stops at once at infidelity 1
    rz = @test_logs (:warn, r"converged at the cost of its start") match_mode = :any solve(qs; N = 8, u0 = zeros(2, 8), retry = :none, display = false)
    @test successful(rz) && objective(rz) ≈ 1
    rr = solve(qs; N = 8, u0 = zeros(2, 8), display = false)
    @test haskey(infos(rr)[:history][1], :retry) && objective(rr) < 1e-6
end

@testset "record of a model" begin
    d = mktempdir()
    solve(flip(); N = 10, max_iter = 2, substeps = 1, verify = false, record = d, display = false)
    s = read(only(filter(endswith(".json"), readdir(d; join = true))), String)
    for x in ("\"format\":4", "\"criterion\":\"max\"", "expectation(ψ(3)", "\"point\":[\"halfway\"]", "\"input\":[\"drives\"]", "\"initial_time\":1.0")
        @test occursin(x, s)
    end
end

end
