# The converter of the quantum models of OptimalControlModels (src/ocm.jl): the benchmark problems against those
# written by hand, values and derivatives; the functionals; the drift flags; the free final time; the refusals.

module OCMTests

using Test
import ForwardDiff
using CTQuantum: CTQuantum, convert_problem, shooting_grid, gradient_check, analyze_layers, propagate_exact
include("ocm_benchmarks.jl")

near(a, b) = isapprox(a, b; atol = 1e-12, rtol = 1e-12)
draw(rng, lo, up) = [isfinite(l) && isfinite(r) ? l + rand(rng) * (r - l) : 2rand(rng) - 1 for (l, r) in zip(lo, up)]
dense(M, u, v) = CTQuantum.hamiltonian!(zeros(ComplexF64, prod(M.dims), prod(M.dims)), M, M.coef(u, v))

"""The parts in which two problems differ, by their values at random points."""
function differences(p, r; rng = Xoshiro(2))
    out = String[]
    P, R = p.model, r.model
    P.dims == R.dims && P.m == R.m && P.q == R.q && p.N == r.N || return ["dimensions"]
    length(p.points) == length(r.points) || return ["number of points"]
    check(ok, what) = ok || push!(out, what)
    same(f, h, a...) = f === nothing || h === nothing ? f === h : near(f(a...), h(a...))
    for _ in 1:3
        u, v = draw(rng, p.ulo, p.uup), draw(rng, p.vlo, p.vup)
        Q = orthonormal(rng, prod(P.dims), CTQuantum.ncols(p))
        check(near(dense(P, u, v), dense(R, u, v)), "Hamiltonian")
        check(near(p.g(v, Q), r.g(v, Q)), "cost")
        check(same(p.c, r.c, u, v), "c")
        check(same(p.h, r.h, v), "h")
        for (a, b) in zip(p.points, r.points)
            check(a.tau ≈ b.tau && a.lo == b.lo && a.up == b.up && near(CTQuantum.point_values(a.d, v, Q), CTQuantum.point_values(b.d, v, Q)), "points")
        end
    end
    for f in (:tf, :clo, :cup, :hlo, :hup, :ulo, :uup, :vlo, :vup)
        check(getfield(p, f) == getfield(r, f), string(f))
    end
    check(p.columns == r.columns, "columns")
    return unique(out)
end

# the supports with their drift flags, in any order: a support can have several terms, and a term that is zero
# (one of B2(c)) is not in the model of OCM
supports(M, u, v) = sort(unique((t.sites, t.drift) for (t, a) in zip(M.terms, M.coef(u, v)) if a != 0))

@testset "OCM: benchmark problems" begin
    pairs = benchmark_pairs()
    @test length(pairs) == 15
    @testset "$name" for (name, qu, r) in pairs
        p = @test_logs convert_problem(qu; N = r.N)          # no warning
        @test isempty(differences(p, r))
        # the built-in functionals are recognised, in the cost and in the point constraints
        kind(f) = f isa CTQuantum.Functional ? typeof(f) : nothing
        @test kind(p.g) == kind(r.g) && [kind(x.d) for x in p.points] == [kind(x.d) for x in r.points]
        # derivatives of the cost and of the point constraints, with the exact flow, against differences and by hand
        rng = Xoshiro(3)
        u, v = 2 .* rand(rng, r.model.m, r.N) .- 1, draw(rng, r.vlo, r.vup)
        @test supports(p.model, u[:, 1], v) == supports(r.model, u[:, 1], v)
        some = unique([1, length(u), (length(u)+1:length(u)+length(v))...])
        # above 64, no dense layout: B4 has the same terms in both, hence the same splitting
        layout = prod(r.model.dims) <= 64 ? :dense : :auto
        a = gradient_check(p, u, v; layout, components = some)
        b = gradient_check(r, u, v; layout, components = some)
        @test isapprox(a.derivative, b.derivative; rtol = 1e-9, atol = 1e-11)
        @test isapprox(a.derivative[:, some], a.fd[:, some]; rtol = 1e-6, atol = 1e-8)
        if p.c !== nothing
            jac(f) = ForwardDiff.jacobian(w -> f(w[1:length(u[:, 1])], w[length(u[:, 1])+1:end]), [u[:, 1]; v])
            @test near(jac(p.c), jac(r.c))
        end
        p.h === nothing || @test near(ForwardDiff.jacobian(p.h, v), ForwardDiff.jacobian(r.h, v))
    end
    # the comparison sees a small change
    _, _, r = pairs[1]
    @test differences(convert_problem(b0(CNOT * Diagonal([1, 1, 1, cis(1e-4)])); N), r) == ["cost"]
    other = CTQuantum.quHamiltonian(r.model.dims, r.model.terms, (u, v) -> r.model.coef(u, v) .+ [1e-9, 0, 0, 0, 0], 2, 0)
    @test differences(CTQuantum.quProblem(other; N, tf = T, g = r.g, r.c, r.clo, r.cup), r) == ["Hamiltonian"]
end

# one spin, a state, one control and one variable: numbers, not vectors, in the functions of OCM
const X, Y, Z = spin_matrices(2)
function spin()
    pre = PreModel()
    time!(pre; t0 = 0, tf = 1)
    quantum_state!(pre, [2], :state, "ψ")
    control!(pre, 1)
    variable!(pre, 1)
    initial_state!(pre, [1, 0])
    hamiltonian_term!(pre, 1, X, (t, u, v) -> u; uses = :control, label = :drive)
    objective!(pre, :min; mayer = TransferInfidelity([0, 1]))
    time_dependence!(pre; autonomous = true)
    return pre
end

@testset "OCM: costs and constraints" begin
    P = [0.3 0.1im; -0.1im 0.8]
    function with(f)
        pre = spin()
        hamiltonian_term!(pre, 1, Z, (t, u, v) -> v; uses = :variable, label = :shift)
        f(pre)
        return convert_problem(build(pre); N)
    end
    cost(sense, g) = with(pre -> objective!(pre, sense; mayer = g, replace = true))
    u, v = [0.3 -0.7 0.5 0.9], [0.4]
    q = [0.6, 0.8im]
    Q = reshape(complex(q), 2, 1)
    @test cost(:min, Expectation(P)).g isa CTQuantum.Population
    for (g, value) in ((Expectation(P), expectation(q, P)), (TransferInfidelity([0, 1]), 1 - 0.64),
                       (GateInfidelity([0, 1]), 1 - 0.64), ((q0, qf, v) -> v * abs2(qf[2]) + real(q0[1]), 0.4 * 0.64 + 1)),
        (sense, s) in ((:min, 1), (:max, -1))

        p = cost(sense, g)
        @test p.g(v, Q) ≈ s * value
        r = gradient_check(p, u, v)
        @test isapprox(r.derivative, r.fd; rtol = 1e-6, atol = 1e-9) && maximum(abs, r.derivative) > 1e-3
    end
    @test cost(:max, Expectation(P)).g isa CTQuantum.Population          # the opposite operator, not a user function
    # a local operator, whose matrix is on some of the sites
    p = convert_problem((@def begin
        t ∈ [0, 1], time
        ψ ∈ C² ⊗ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == basis_state([2, 2], [0, 1])
        ψ̇(t) == -im * (Z₁*Z₂ + u(t)*X₂) * ψ(t)
        expectation(ψ(1), Z₂ + 2*X₁*X₂) → min
    end); N)
    @test p.g isa CTQuantum.Population && p.g.P ≈ kron(I(2), Z) + 2 * kron(X, X)
    @test p.columns == [2]                                           # a column of the identity

    # several labels in one block, in order, and user functions at a point
    p = with() do pre
        constraint!(pre, :input; f = (r, t, u, v) -> (r[1] = u^2 + v; nothing), ub = 2, label = :a)
        constraint!(pre, :input; f = (r, t, u, v) -> (r[1] = u * v; r[2] = v; nothing), lb = [-3, -4], ub = [3, 4], label = :b)
        constraint!(pre, :static; f = (r, v) -> (r[1] = v^2; nothing), ub = 5, label = :c)
        constraint!(pre, :static; f = (r, v) -> (r[1] = sin(v); nothing), lb = 0, label = :d)
        time_point!(pre, "half"; t = 0.5)
        constraint!(pre, :point; time = "half", f = (r, q, v) -> (r[1] = v * abs2(q[1]); r[2] = imag(q[2]); nothing), lb = [-1, -2], ub = [1, 2], label = :e)
        constraint!(pre, :point; f = GateInfidelity([0, 1]; phase = :fixed), ub = 0.9, label = :f)
        constraint!(pre, :control; lb = -1, ub = 2)
    end
    @test p.c([0.5], [0.4]) ≈ [0.65, 0.2, 0.4] && p.clo == [-Inf, -3, -4] && p.cup == [2, 3, 4]
    @test p.h([0.4]) ≈ [0.16, sin(0.4)] && p.hlo == [-Inf, 0] && p.hup == [5, Inf]
    @test [x.tau for x in p.points] == [0.5, 1.0] && CTQuantum.point_indices(p) == [N ÷ 2, N]
    @test p.points[1].d(v, Q) ≈ [0.4 * 0.36, 0.8] && p.points[2].d isa CTQuantum.GateFunctional && !p.points[2].d.free
    # an instant that is not on the grid
    off = @test_logs (:warn, r":late is at the time 0\.3, .* imposed at 0\.25") with() do pre
        time_point!(pre, "late"; t = 0.3)
        constraint!(pre, :point; time = "late", f = Expectation(P), ub = 0.5, label = :late)
    end
    @test CTQuantum.point_indices(off) == [1]
    @test (p.ulo, p.uup, p.vlo, p.vup) == ([-1], [2], [-Inf], [Inf])
    r = gradient_check(p, u, v)
    @test isapprox(r.derivative, r.fd; rtol = 1e-6, atol = 1e-9) && size(r.derivative, 1) == 4
end

@testset "OCM: initial states" begin
    function columns(E)
        pre = PreModel()
        time!(pre; t0 = 0, tf = 1)
        quantum_state!(pre, [2, 2], size(E, 2), "ψ")
        control!(pre, 1)
        initial_state!(pre, E)
        hamiltonian_term!(pre, 1, X, (t, u, v) -> u; uses = :control)
        objective!(pre, :min; mayer = TransferInfidelity(E))
        time_dependence!(pre; autonomous = true)
        return convert_problem(build(pre); N).columns
    end
    Id = Matrix{ComplexF64}(I, 4, 4)
    @test columns(Id) === :all
    @test columns(Id[:, [3, 1]]) == [3, 1]
    @test columns(Id[:, [2, 1, 3, 4]]) == [2, 1, 3, 4]
    E = [Id[:, 1] (Id[:, 2] + Id[:, 3]) / sqrt(2)]
    @test columns(E) == E
    @test columns(im * Id[:, 1:2]) == im * Id[:, 1:2]
    @test_throws "not orthonormal" columns(Id[:, [1, 1]])
    @test_throws "not orthonormal" columns([Id[:, 1] (Id[:, 1] + Id[:, 3]) / sqrt(2)])
end

@testset "OCM: drift flags" begin
    function shift(a; kw...)
        pre = spin()
        hamiltonian_term!(pre, 1, Z, a; label = :shift, kw...)
        return build(pre)
    end
    flag(p) = p.model.terms[2].drift
    written = @def begin
        v ∈ R, variable
        t ∈ [0, 1], time
        ψ ∈ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * (u(t)*X₁ + 2v*Z₁) * ψ(t)
        transfer_infidelity(ψ(1), [0, 1]) → min
    end
    declared = shift((t, u, v) -> 2v; uses = :variable)
    missing_uses = shift((t, u, v) -> 2v)
    # 1 to 3: written with @def, a number, a function with `uses`
    for qu in (written, shift(0.3), declared)
        @test flag(@test_logs convert_problem(qu; N))
    end
    # 4: without `uses`, a warning that names the term; the flag is not changed, and the problem is the same
    p = @test_logs (:warn, r"do not seem to depend on the control: :shift on site 1\..*uses") convert_problem(missing_uses; N)
    @test !flag(p)
    @test isempty(differences(p, convert_problem(declared; N)))
    # 5: a function of the control declared without it
    @test_throws r"depend on the control: :shift" convert_problem(shift((t, u, v) -> u + v; uses = :variable); N)
    @test_throws r"depend on the control: :shift" convert_problem(shift((t, u, v) -> u; uses = ()); N)
    # a control term without `uses` is not reported
    @test !flag(@test_logs convert_problem(shift((t, u, v) -> u * v); N))

    # a control fixed by its bounds is still a control
    pre = PreModel(shift((t, u, v) -> u * v))
    constraint!(pre, :control; lb = 0.5, ub = 0.5)
    @test !flag(@test_logs convert_problem(build(pre); N))
    # coefficients defined inside the bounds only
    pre = PreModel(shift((t, u, v) -> sqrt(u) + sqrt(v); uses = (:control, :variable)))
    constraint!(pre, :control; lb = 0, ub = 1)
    constraint!(pre, :variable; lb = 0, ub = 1)
    @test (@test_logs convert_problem(build(pre); N)).model.coef([0.25], [0.04]) ≈ [0.25, 0.7]

    # the same chain with both interfaces: the same terms, hence the same layers
    n = 4
    J = [1.0, 0.8, 1.2]
    V = Matrix{ComplexF64}(I, 2^n, 2^n)
    abstract_chain = @def begin
        v ∈ R, variable
        t ∈ [0, 1], time
        U ∈ L(C^fill(2, n)), state
        u ∈ R^n, control
        (X, Y, Z) = spin_matrices, operators
        U̇(t) == -im * (∑(J[a]*Z[a]*Z[a+1] for a in 1:n-1) + ∑(v*Z[a] for a in 1:n) + ∑(u[a](t)*X[a] for a in 1:n)) * U(t)
        gate_infidelity(U(1), V) → min
    end
    pre = PreModel()
    time!(pre; t0 = 0, tf = 1)
    quantum_state!(pre, fill(2, n), :propagator, "U")
    control!(pre, n)
    variable!(pre, 1)
    for a in 1:n-1
        hamiltonian_term!(pre, (a, a + 1), kron(Z, Z), J[a])
    end
    for a in 1:n
        hamiltonian_term!(pre, a, Z, (t, u, v) -> v; uses = :variable)
    end
    for a in 1:n
        hamiltonian_term!(pre, a, X, (t, u, v) -> u[a]; uses = :control)
    end
    objective!(pre, :min; mayer = GateInfidelity(V))
    time_dependence!(pre; autonomous = true)
    p, r = convert_problem(abstract_chain; N), convert_problem(build(pre); N)
    @test isempty(differences(p, r))
    @test [(t.sites, t.drift) for t in p.model.terms] == [(t.sites, t.drift) for t in r.model.terms]
    @test count(t -> t.drift, p.model.terms) == 2n - 1
    layers(q) = (an = analyze_layers(q.model); (an.selected, [(c.L, c.per_interval, [[b.terms for b in cl] for cl in c.classes]) for c in an.candidates]))
    @test layers(p) == layers(r)
end

# the CNOT in minimum time, with an initial time that is not zero
const SWITCH = 1.0
fastest() = @def begin
    tf ∈ R, variable
    t ∈ [SWITCH, tf], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * U(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ ones(2), disks
    gate_infidelity(U(tf), CNOT) ≤ ε, target
    2 ≤ tf ≤ 13
    tf → min
end
in_time(tf) = @def begin
    t ∈ [SWITCH, tf], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * U(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ ones(2), disks
    gate_infidelity(U(tf), CNOT) → min
end

"""The state at the end of the grid `ts`, by RK4 on the dynamics of OCM: independent of the change of time."""
function integrate(qu, ts, u, v; steps = 100)
    f! = dynamics(qu)
    f(t, q, w) = (dq = similar(q); f!(dq, t, q, w, v); dq)
    q = complex(float(initial_state(qu)))
    for j in 1:length(ts)-1
        h, w = (ts[j+1] - ts[j]) / steps, u[:, j]
        for i in 1:steps
            t = ts[j] + (i - 1) * h
            k1 = f(t, q, w)
            k2 = f(t + h / 2, q + h / 2 * k1, w)
            k3 = f(t + h / 2, q + h / 2 * k2, w)
            k4 = f(t + h, q + h * k3, w)
            q += h / 6 * (k1 + 2k2 + 2k3 + k4)
        end
    end
    return q
end

@testset "OCM: free final time" begin
    qu, n = fastest(), 50
    p = @test_logs convert_problem(qu; N = n)
    @test p.tf == 1 && p.vlo == [2] && p.vup == [13] && p.points[1].tau == 1
    @test [t.drift for t in p.model.terms] == [true, false, false, false, false]
    @test p.model.coef([1.0, 2, 3, 4], [6.0]) == 5 * [1, 1, 2, 3, 4]
    @test shooting_grid(qu, [6.0], 5) == 1:6 && shooting_grid(in_time(3.0), Float64[], 4) == 1:0.5:3
    @test_throws "not after the initial time" shooting_grid(qu, [1.0], 5)
    @test_throws DimensionMismatch shooting_grid(qu, Float64[], 5)

    # with a target below the bound ε = 1e-3 and above the local minimum near 1.05e-4 where most seeds end: which seeds
    # go below it depends on the version of MadNLP (2 of 24 with 0.11.0 and with 0.12.0, not the same ones)
    start = CTQuantum.solve_problem(convert_problem(in_time(8.5); N = n); g_target = 2e-4, seed = 2)
    @test start.converged && start.g <= 2e-4
    # a warm start from this feasible start: from the default barrier, the solve can leave it and end above it, at another
    # local minimum (10.3 on some machines). Warm, it ends at 8.427 or near 8.47, where MadNLP can stop on a feasible point
    # with infeasible_problem_detected: the test checks the decrease and the feasibility, and the active constraint when converged
    # the default options take it: barrier = :auto gives :monotone in minimum time, and mu_init = 1e-6 from a feasible u0
    a = CTQuantum.autotune(p; u0 = start.u, v0 = [8.5])
    @test a.barrier === :monotone && a.mu_init == 1e-6 && occursin("feasible u0", a.rules.mu_init)
    @test CTQuantum.autotune(p).mu_init == 0.1 && CTQuantum.autotune(p; u0 = start.u, v0 = [8.5], mu_init = 0.01).mu_init == 0.01
    # decided by the value: the options of the record, all given, repeat the run
    @test CTQuantum.autotune(p; u0 = start.u, v0 = [8.5], mu_init = 0.1).mu_init == 1e-6
    @test CTQuantum.autotune(p; u0 = start.u, v0 = [8.5], barrier = :monotone).mu_init == 0.1
    r = CTQuantum.solve_problem(p; u0 = start.u, v0 = [8.5])
    @test r.options.barrier === :monotone && (r.options.mu_init == 1e-6 || r.options.substeps > 1)
    @test r.converged || r.status in (:infeasible_problem_detected, :max_iter)   # a second solve can end at max_iter, lower
    ts = shooting_grid(qu, r.v, n)
    @test ts[1] == SWITCH && ts[end] ≈ r.v[1] && r.g ≈ r.v[1]
    @test r.v[1] < 8.49                                      # it was 8.5
    q = integrate(qu, ts, r.u, r.v[1])
    @test ε / 10 < gate_infidelity(q, CNOT) <= ε * (1 + 1e-3)                        # feasible, and near the bound
    r.converged || @warn "OCM, minimum time: MadNLP stopped at a feasible point" status = r.status tf = r.v[1]

    # a false infeasibility (_second_solve): from a feasible point that MadNLP declared infeasible (here the solution
    # above, given as such), a second solve, warm-started, is run and kept; from an infeasible point (the seeded start,
    # far from the target), or with Ipopt, nothing is done
    o = CTQuantum.solve_options()
    clock = CTQuantum._new_clock(o)
    nlp = CTQuantum._stage_model(p, o, r.u, r.v, r.substeps, nothing, CTQuantum._gpu_knobs(o, ()))
    st = (status = :infeasible_problem_detected, x = copy(nlp.meta.x0), f = r.g, iter = 0)
    @test CTQuantum._feasible(nlp, st.x)
    # the second solve is run; from a point that is already a minimum its outcome depends on the path (MadNLP can
    # stop there again), so only what the rule decides is checked: kept when converged or feasible and no higher
    st2 = CTQuantum._second_solve(nlp, o, st, clock)
    @test st2 !== nothing
    @test CTQuantum._keep_second(nlp, st, st2) == (st2.status in (:converged, :target) || (CTQuantum._feasible(nlp, st2.x) && st2.f <= st.f))
    @test CTQuantum._keep_second(nlp, st, (; st..., status = :converged))
    @test CTQuantum._keep_second(nlp, st, (; st..., status = :max_iter))                     # feasible, the same cost
    @test !CTQuantum._keep_second(nlp, st, (; st..., status = :max_iter, f = st.f + 1))      # higher
    @test !CTQuantum._keep_second(nlp, st, nothing)
    @test nlp.meta.x0 == st.x                                 # the start of the stage is restored
    @test CTQuantum._second_solve(nlp, o, (; st..., iter = o.max_iter), clock) === nothing   # no iteration left
    @test CTQuantum._second_solve(nlp, CTQuantum.solve_options(solver = :ipopt), st, clock) === nothing
    @test CTQuantum._second_solve(nlp, o, (; st..., status = :max_iter), clock) === nothing
    # the second solve uses LDLSolver, also after a first solve with MUMPS, without the options of MUMPS only
    om = CTQuantum.solve_options(linear_solver = :mumps, madnlp_options = (; mumps_pivtol = 1e-6, bound_push = 1e-3))
    ow = CTQuantum._second_options(om, (; st..., iter = 10))
    @test ow.linear_solver === :ldl && ow.barrier === :monotone && ow.mu_init == CTQuantum._WARM_MU_INIT
    @test ow.max_iter == om.max_iter - 10
    @test ow.madnlp_options == (; bound_push = 1e-3)
    @test CTQuantum._without_mumps_keys(Dict(:mumps_pivtol => 1e-6, "bound_push" => 1e-3)) == Dict("bound_push" => 1e-3)
    @test CTQuantum._without_mumps_keys(nothing) === nothing
    @test occursin("LDLSolver, without the options of MUMPS", CTQuantum._false_infeasible_rule(om))
    @test !occursin("without", CTQuantum._false_infeasible_rule(o))
    st3 = CTQuantum._second_solve(nlp, om, st, clock)     # with the options of MUMPS of the first solve: no error
    @test st3 !== nothing && nlp.meta.x0 == st.x
    far = CTQuantum._stage_model(p, o, CTQuantum.initial_guess(p; seed = 1)..., 1, nothing, CTQuantum._gpu_knobs(o, ()))
    @test !CTQuantum._feasible(far, far.meta.x0)
    @test CTQuantum._second_solve(far, o, (; st..., x = copy(far.meta.x0)), clock) === nothing
    r.converged && @test isapprox(gate_infidelity(q, CNOT), ε; rtol = 1e-3)         # the constraint is active
    @test isapprox(q, propagate_exact(p, r.u, r.v).qN; atol = 1e-6)
    @info "OCM, minimum time" duration = r.v[1] - SWITCH iterations = r.total_iterations status = r.status

    # without bounds, the final time stays after the initial one
    free = @def begin
        tf ∈ R, variable
        t ∈ [SWITCH, tf], time
        ψ ∈ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(SWITCH) == [1, 0]
        ψ̇(t) == -im * (Z₁ + u(t)*X₁) * ψ(t)
        transfer_infidelity(ψ(tf), [0, 1]) + 1 / (tf - SWITCH) → min
    end
    @test convert_problem(free; N).vlo == [SWITCH]             # the cost is not defined at this bound
end

# an argument after the variable, as an extension of OptimalControlModels can add
struct Parameter <: OptimalControlModels.AbstractArgument
    name::String
    components::Vector{String}
end

@testset "OCM: refusals" begin
    qu = b0(CNOT)
    refused(reason, m) = @test_throws reason convert_problem(m; N)
    refused("integral of the control", @update qu gate_infidelity(U(T), CNOT) + ∫(u₁(t)^2) → min, replace)
    refused("integral of the state", @update qu ∫(abs2(U[1, 1](t))) → min, replace)
    refused("explicitly on the time", @update qu U̇(t) == -im * (cos(t)*X₁) * U(t), replace)
    refused(r"on the state at all times: :along", @update qu abs2(U[1, 1](t)) ≤ 1, along)
    refused(r"fixed instant: :inside", @update b0_time() abs2(U[1, 1](0.05)) ≤ 1, inside)
    function model(f)
        pre = spin()
        f(pre)
        return build(pre)
    end
    refused(r"final states together: :both", model(pre -> constraint!(pre, :boundary; f = (r, q0, qf, v) -> (r[1] = abs2(qf[1]); nothing), ub = 1, label = :both)))
    refused("initial time is free", model(pre -> time!(pre; ind0 = 1, tf = 1, replace = true)))
    refused("upper bound", model(pre -> (time!(pre; t0 = 2, indf = 1, replace = true); constraint!(pre, :variable; ub = 1))))
    refused(r"free instant other than the final time: :moving", model() do pre
        time_point!(pre, "τ"; ind = 1)
        constraint!(pre, :point; time = "τ", f = TransferInfidelity([0, 1]), ub = 0.5, label = :moving)
    end)
    refused(r"more than two sites: :\w+ on sites 1, 2, 3", (@def begin
        t ∈ [0, 1], time
        ψ ∈ C² ⊗ C² ⊗ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == basis_state([2, 2, 2], [0, 0, 0])
        ψ̇(t) == -im * (Z₁*Z₂*Z₃ + u(t)*X₁) * ψ(t)
        abs2(ψ₁(1)) → min
    end))
    refused(r"other than the time, the state, the control and the variable: :λ", model(pre -> argument!(pre, :λ, Parameter("λ", ["λ"]))))
    # the hint of a refusal for the time fits both interfaces
    e = try convert_problem((@update qu U̇(t) == -im * (cos(t)*X₁) * U(t), replace); N) catch err; err end
    @test e isa ArgumentError && occursin("@def", e.msg) && occursin("u(t)", e.msg) && occursin("time_dependence!", e.msg)
    # a model declared autonomous whose coefficients depend on the time: they would be frozen at t0
    refused(r"declared autonomous.*depend on the time: :timed on site 1"s,
            model(pre -> hamiltonian_term!(pre, 1, Z, (t, u, v) -> 3cos(2t); uses = (), label = :timed)))
    refused(r"depend on the time: :timed"s,
            model(pre -> hamiltonian_term!(pre, 1, Z, (t, u, v) -> u * (1 + t); uses = :control, label = :timed)))
    refused(r"depend on the time: :timed"s, model() do pre          # a free final time
        time!(pre; t0 = 0, indf = 1, replace = true)
        constraint!(pre, :variable; lb = 0.5, ub = 2)
        hamiltonian_term!(pre, 1, Z, (t, u, v) -> sin(t); uses = (), label = :timed)
    end)
    # a coefficient that does not depend on the time is accepted, at any initial time
    @test convert_problem(model(pre -> (time!(pre; t0 = 3, tf = 5, replace = true);
                                        hamiltonian_term!(pre, 1, Z, (t, u, v) -> 2v; uses = :variable, label = :still))); N) isa CTQuantum.quProblem
    # all the reasons at once
    both = @update (@update qu abs2(U[1, 1](t)) ≤ 1, along) gate_infidelity(U(T), CNOT) + ∫(u₁(t)^2) → min, replace
    refused(r"integral of the control.*\n.*:along"s, both)
end

end # module
