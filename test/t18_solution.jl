# The result of a solve in the conventions of OptimalControlModels (src/solution.jl): the multipliers are those of the
# stationarity of the problem written with the functions of the model, and the constructor `Solution` accepts them.

module SolutionTests

using CTQuantum, Test, LinearAlgebra, Random
import CTQuantum, NLPModels
import OptimalControlModels as OCM
using OptimalControlModels.TestKit: check_solution

# a criterion to maximise, two constraints on the control, one on the state at an interior instant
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
# a free final time from t0 = 1, with a constraint at the final time
shortest() = @def begin
    tf ∈ R, variable
    t ∈ [1, tf], time
    ψ ∈ C², state
    u ∈ R, control
    (X, Y, Z) = spin_matrices, operators
    ψ(1) == [1, 0]
    ψ̇(t) == -im * (0.4*Z₁ + u(t)*X₁) * ψ(t)
    -1 ≤ u(t) ≤ 1
    0 ≤ tf ≤ 6
    transfer_infidelity(ψ(tf), [0, 1]) ≤ 2e-1, target
    tf → min
end
# a gate, a variable with bounds and constraints of its own, a control with equal bounds and one without
gate() = @def begin
    δ ∈ R², variable
    t ∈ [0, 3], time
    U ∈ L(C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (δ₁*Z₁ + δ₂*X₁ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*Z₁ + 0.1*u₄(t)*Y₁) * U(t)
    [-0.5, -0.4, 0.2] ≤ u[1:3](t) ≤ [0.5, 0.4, 0.2], box
    -0.1 ≤ δ₁ ≤ 0.1, detuning
    δ₁^2 + δ₂^2 ≤ 0.01, disk
    u₄(t) - 0.5*u₁(t) == 0, tied
    δ₁ - 2*δ₂ == 0.05, line
    gate_infidelity(U(3), [0 1; 1 0]) → min
end
# two constraints at the same interior instant, declared around one at the final time
points() = @def begin
    t ∈ [0, 3], time
    ψ ∈ C², state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    ψ(0) == [1, 0]
    ψ̇(t) == -im * (0.3*Z₁ + u₁(t)*X₁ + u₂(t)*Y₁) * ψ(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    expectation(ψ(1.5), [0 0; 0 1]) ≤ 0.2, first
    expectation(ψ(3), [0 1; 1 0]) == 0.3, last
    0.1 ≤ expectation(ψ(1.5), [0 1; 1 0]) ≤ 0.5, second
    expectation(ψ(3), [0 0; 0 1]) → max
end
# two spins, whose propagation is split when the dense layout is excluded
pair() = @def begin
    t ∈ [0, 3], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R³, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (0.8*(X₁*X₂ + Y₁*Y₂ + Z₁*Z₂) + 0.3*Z₁ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂) * U(t)
    -ones(3) ≤ u(t) ≤ ones(3)
    gate_infidelity(U(3), [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]) → min
end
# no bound at all
free() = @def begin
    t ∈ [0, 2], time
    ψ ∈ C², state
    u ∈ R, control
    (X, Y, Z) = spin_matrices, operators
    ψ(0) == [1, 0]
    ψ̇(t) == -im * (0.3*Z₁ + u(t)*X₁) * ψ(t)
    transfer_infidelity(ψ(2), [0, 1]) → min
end

solved(qu; N, vscale = 1.0, kw...) = (prob = CTQuantum.convert_problem(qu; N);
    (prob, CTQuantum.solve_problem(prob; threaded = false, tol = 1e-9, vscale, kw...)))

# -∇f + the constraints weighted by the multipliers of OCM, in the units of the model: zero at a solution. The gradient is
# that of the package (checked against finite differences elsewhere); the constraints are differentiated by differences
# of the functions of the model.
function residual(qu, prob, r, μ)
    m, N, q = prob.model.m, prob.N, prob.model.q
    o = r.options
    nlp = CTQuantum.quNLPModel(prob; r.substeps, layout = o.layout.candidate, o.composition, o.grouping, o.dense_max, threaded = false)
    κ = vcat(repeat(nlp.κu, N), nlp.κv)
    w = vcat(vec(r.u), r.v)
    res = -NLPModels.grad(nlp, w ./ κ) ./ κ
    t = CTQuantum._grid(qu, r.v, N)
    h = (t[end] - t[1]) / N
    # the weight of each row: that of OCM at a lower bound alone, its opposite otherwise
    function total(kind)
        b = OCM.constraint_block(qu, kind)
        x = μ[kind] isa Tuple ? μ[kind][2] : μ[kind]
        x = x isa AbstractVector && μ[kind] isa Tuple ? reshape(x, 1, :) : x
        return ifelse.(isfinite.(OCM.lower_bounds(b)) .& isinf.(OCM.upper_bounds(b)), x, .-x)
    end
    if haskey(μ, :control)
        i = OCM.component_indices(OCM.control_constraints_box(qu))
        Z = zeros(m, N); Z[i, :] = total(:control)
        res[1:m*N] .+= h .* vec(Z)
    end
    if haskey(μ, :variable)
        i = OCM.component_indices(OCM.variable_constraints_box(qu))
        res[m*N.+i] .+= total(:variable)
    end
    # the weighted sum of the rows, as one function of (u, v)
    ys = haskey(μ, :static) ? total(:static) : Float64[]
    yc = haskey(μ, :input) ? total(:input) : zeros(0, N)
    yp = haskey(μ, :point) ? total(:point) : Float64[]
    function weighted(w)
        U, v = reshape(w[1:m*N], m, N), w[m*N+1:end]
        s = isempty(ys) ? 0.0 : dot(ys, prob.h(v))
        isempty(yc) || (s += h * sum(dot(yc[:, j], prob.c(U[:, j], v)) for j in 1:N))
        isempty(yp) && return s
        e = CTQuantum.propagate!(nlp.P, U, v)
        b = OCM.constraint_block(qu, :point)
        for (l, p, q) in zip(CTQuantum._point_labels(qu), prob.points, e.qj)
            s += dot(yp[OCM.rows(b, l)], CTQuantum.point_values(p.d, v, q))
        end
        return s
    end
    if !(isempty(ys) && isempty(yc) && isempty(yp))
        for k in eachindex(w)
            e = zeros(length(w)); e[k] = 1e-5
            res[k] += (weighted(w + e) - weighted(w - e)) / 2e-5
        end
    end
    return norm(res, Inf)
end

function check(name, qu; N = 10, vscale = 1.0, tol = 1e-6, kw...)
    prob, r = solved(qu; N, vscale, kw...)
    # at a minimum; not r.converged: near the rounding, the status of the solver depends on the machine
    @test r.optimality <= 1e-8
    μ = CTQuantum.solution_multipliers(qu, prob, r; vscale)
    @test Set(keys(μ)) == Set(OCM.constraint_kinds(qu))
    e = residual(qu, prob, r, μ)
    @info "multipliers, $name" solver = r.options.solver r.status r.g r.optimality residual = e
    @test e <= tol
    viol = CTQuantum.largest_violation(qu, prob, r)
    @test 0 <= viol <= 1e-6
    # OCM checks the shapes, the zeros and the signs
    number(x) = length(x) == 1 ? x[1] : x
    t = CTQuantum._grid(qu, r.v, N)
    sol = OCM.Solution(qu; state = t -> OCM.Quantum.initial_state(qu), control = (t[1:N], size(r.u, 1) == 1 ? vec(r.u) : r.u),
                       multipliers = μ, objective = r.g, successful = r.converged,
                       (isempty(r.v) ? (;) : (; variable = number(r.v)))...)
    for k in keys(μ)
        b = OCM.constraint_block(qu, k)
        one = findall(isinf.(OCM.lower_bounds(b)) .| isinf.(OCM.upper_bounds(b)))
        x = μ[k] isa Tuple ? μ[k][2] : μ[k]
        @test isempty(one) || all(>=(0), x isa AbstractMatrix ? x[one, :] : length(OCM.lower_bounds(b)) == 1 ? x : x[one])
    end
    return (; prob, r, μ, sol, viol)
end

@testset "multipliers, $s" for s in (:madnlp, :ipopt)
    f = check("max, input and interior point", flip(); solver = s)
    @test f.μ.point > 1e-3
    @test maximum(f.μ.input[2]) > 1e-2
    u0 = fill(0.8, 1, 10)
    f = check("free final time", shortest(); solver = s, u0, v0 = 3.5)
    @test f.μ.point > 1e-2
    @test f.μ.variable < 1e-6
    f = check("variable, static, equal bounds, equality", gate(); solver = s)
    @test maximum(abs, f.μ.control[2][3, :]) > 1e-4
    @test length(f.μ.static) == 2 && f.μ.static[1] >= 0      # an upper bound alone, then an equality
    f = check("several points", points(); solver = s)
    b = OCM.constraint_block(points(), :point)
    @test f.μ.point[only(OCM.rows(b, :last))] != 0
    f = check("no bounds", free(); solver = s)
    @test isempty(f.μ)
end

@testset "scales of the variable" begin
    kw = (; solver = :ipopt, u0 = fill(0.8, 1, 10), v0 = 3.5)
    a, b = check("vscale = 1", shortest(); kw...), check("vscale = 3", shortest(); vscale = 3.0, kw...)
    @test a.μ.point ≈ b.μ.point rtol = 1e-4
end

@testset "multipliers of a solve that fails" begin
    for solver in (:madnlp, :ipopt)
        qu = gate()
        prob, r = solved(qu; N = 6, max_iter = 1, retry = :none, solver)
        @test !r.converged
        @test CTQuantum.largest_violation(qu, prob, r) >= 0
        @test CTQuantum.solution_multipliers(qu, prob, r) isa NamedTuple
    end
end

@testset "violation in the units of the model" begin
    qu = gate()
    prob, r = solved(qu; N = 6, max_iter = 1, retry = :none)
    u, v = zeros(4, 6), [0.0, -0.025]
    u[3, :] .= 0.2
    at(u, v) = CTQuantum.largest_violation(qu, prob, CTQuantum._with(r; u, v, c = reduce(hcat, prob.c(u[:, j], v) for j in 1:6), h = prob.h(v)))
    @test at(u, v) == 0
    u[1, 4] = 0.75
    u[4, 4] = 0.375
    @test at(u, v) ≈ 0.25
    @test at(u, [0.4, 0.175]) ≈ 0.3 atol = 1e-12
    @test isnan(at(u, [NaN, 0.0]))
end

# the bound t0 that the conversion adds to a free final time is not a bound of the model
@testset "the bound added to a free final time" begin
    qu = shortest()
    prob, r = solved(qu; N = 6, max_iter = 1, retry = :none, u0 = fill(0.8, 1, 6), v0 = 3.5)
    zL = zeros(7); zL[7] = 2.0
    s = CTQuantum._with(r; multipliers = (y = r.multipliers.y, zL, zU = zeros(7)))
    @test CTQuantum.solution_multipliers(qu, prob, s).variable == 0
    # a final time that is not after the initial one
    for tf in (1.0, 1 - 1e-8, NaN)
        @test_throws ArgumentError CTQuantum.solution_multipliers(qu, prob, CTQuantum._with(r; v = [tf]))
    end
end

# -∫ ∂H/∂u over each interval, without the multipliers, against the gradient of the solver weighted by the multipliers of the
# constraints on the state (Gauss, 3 points): the costate is right when they are equal
function average_error(qu, prob, r, sol)
    m, N, q = prob.model.m, prob.N, prob.model.q
    o = r.options
    nlp = CTQuantum.quNLPModel(prob; r.substeps, layout = o.layout.candidate, o.composition, o.grouping, o.dense_max, threaded = false)
    κ = vcat(repeat(nlp.κu, N), nlp.κv)
    x = vcat(vec(r.u), r.v) ./ κ
    y = zeros(nlp.meta.ncon)
    i = nlp.nc*N+1:nlp.nc*N+nlp.nd
    if !isempty(i)
        # those of the solution, where a multiplier of the wrong sign is zero
        μ, b = OCM.multipliers(sol, :point), OCM.constraint_block(qu, :point)
        z = CTQuantum._signed_multipliers(vcat(μ), OCM.lower_bounds(b), OCM.upper_bounds(b))
        y[i] = reduce(vcat, (z[OCM.rows(b, l)] for l in CTQuantum._point_labels(qu)))
    end
    G = NLPModels.grad(nlp, x) ./ κ
    isempty(y) || (G += NLPModels.jtprod(nlp, x, y) ./ κ)
    G = reshape(G[1:m*N], m, N)
    t = OCM.time_grid(sol)
    h = t[2] - t[1]
    f! = OCM.dynamics(qu)
    arg(w) = m == 1 ? w[1] : w
    H(s, w) = (X = OCM.state(sol)(s); d = zero(X); f!(d, s, X, arg(w), q == 0 ? nothing : OCM.variable(sol)); real(dot(OCM.costate(sol)(s), d)))
    c = sqrt(3 / 5) / 2
    e = 0.0
    for j in 1:N, i in 1:m
        δ = 1e-4 .* (1:m .== i)
        I = h * sum(w * (H(s, r.u[:, j] + δ) - H(s, r.u[:, j] - δ)) / 2e-4 for (w, s) in
                    ((5 / 18, t[j] + h * (0.5 - c)), (8 / 18, t[j] + h / 2), (5 / 18, t[j] + h * (0.5 + c))))
        e = max(e, abs(I + G[i, j]))
    end
    return e
end

stationarity(issues) = [i for i in issues if occursin("stationarity in the control", i.msg)]
middles(sol) = (t = OCM.time_grid(sol); (t[1:end-1] .+ t[2:end]) ./ 2)

@testset "solution and costate: $name" for (name, qu, kw) in (
        ("max, interior point", flip(), (;)), ("free final time", shortest(), (; u0 = fill(0.8, 1, 20), v0 = 3.5)),
        ("variable, static, equal bounds", gate(), (; solver = :ipopt)), ("several points", points(), (;)), ("no bounds", free(), (;)),
        ("split", pair(), (; solver = :ipopt, dense_max = 0, substeps = 4)))
    N = 20
    prob, r = solved(qu; N, kw...)
    sol = CTQuantum.build_solution(qu, prob, r)
    @test sol isa OCM.Solution
    X, P = OCM.state(sol), OCM.costate(sol)
    # nothing is computed or kept before a reading
    S = P.start
    @test X.last.Q === nothing && P.last.Q === nothing && S.p0 === nothing && isempty(S.jumps) && S.built
    t = OCM.time_grid(sol)
    t0, tf = t[1], t[end]
    @test t0 == OCM.initial_time(qu) && tf == OCM.final_time(qu, OCM.variable(sol))
    @test OCM.objective(sol) ≈ OCM.mayer(qu)(X(t0), X(tf), OCM.variable(sol)) atol = 1e-12
    @test OCM.successful(sol) == r.converged && OCM.status(sol) === r.status && r.optimality <= 1e-6 && OCM.iterations(sol) == r.total_iterations
    @test 0 <= OCM.constraints_violation(sol) <= 1e-6 && OCM.computed_violation(sol) <= 1e-6
    # the costate, at its first reading at the final time, is the one that the seeds give there
    ptf = copy(P(tf))
    @test S.p0 !== nothing && S.prob === nothing && length(S.jumps) == length(unique(j for j in CTQuantum.point_indices(prob) if j < N))
    Λ = CTQuantum.CostateStart(prob, S.layout, r.u, r.v, S.y, CTQuantum.DEFAULT_FUNCTIONAL_BACKEND, 1, nothing, S.initial, true, nothing, S.jumps)
    @test vec(ptf) ≈ -2 .* vec(CTQuantum._combined_seed(Λ, N, reshape(X(tf), CTQuantum.dimension(prob.model), :))) atol = 1e-11
    for (j, J) in S.jumps
        @test vec(P(t[j+1])) - vec(P(t[j+1] - 1e-9)) ≈ vec(J) atol = 1e-6
    end
    e = average_error(qu, prob, r, sol)
    name == "split" && @test S.layout.L > 1
    @test e <= (name == "split" ? 1e-7 : 1e-9)
    # the maximum principle: only the stationarity, which holds on average over an interval, and the jump are reported
    issues = check_solution(sol; grid = middles(sol))
    other = [i.msg for i in issues if !occursin("stationarity in the control", i.msg) && !occursin("the jump of the costate", i.msg)]
    @info "solution, $name" average = e length(issues) other
    @test isempty(other)
end

@testset "the stationarity is that of the discretisation" begin
    d = map((20, 40)) do N
        prob, r = solved(gate(); N, solver = :ipopt)
        sol = CTQuantum.build_solution(gate(), prob, r)
        tol = 1.0
        while isempty(stationarity(check_solution(sol; grid = middles(sol), tol))) && tol > 1e-9
            tol /= 1.2
        end
        tol
    end
    @info "largest defect of the stationarity at the middles, N = 20 and 40" d
    @test d[1] >= 3 * d[2]
end

@testset "a solve that stops" begin
    qu = free()
    cases = [((; g_target = 0.2), :target), ((; callback = s -> s.iteration >= 2), :user_stop), ((; max_iter = 2), :max_iter),
             ((; max_time = 1e-3), :max_time)]
    for (kw, status) in cases
        prob, r = solved(qu; N = 12, retry = :none, seed = 3, kw...)
        sol = CTQuantum.build_solution(qu, prob, r; notes = ["a warning"])
        @test OCM.status(sol) === r.status === status
        @test OCM.successful(sol) == r.converged && occursin("a warning", OCM.message(sol))
        @test OCM.costate(sol)(0.3) isa Vector{ComplexF64}
        @test average_error(qu, prob, r, sol) <= 1e-9
    end
    # multipliers of the wrong sign: the costate is that of the multipliers of the solution
    for qu in (flip(), points())
        prob, r = solved(qu; N = 24, max_iter = 2, retry = :none)
        for σ in (-1, 1)
            x = CTQuantum._with(r; multipliers = merge(r.multipliers, (; y = σ .* (1 .+ abs.(r.multipliers.y)))))
            sol = CTQuantum.build_solution(qu, prob, x)
            # the multipliers of an early iterate can be large, and the error of the quadrature follows the costate
            @test average_error(qu, prob, x, sol) <= 1e-10 * max(1, norm(OCM.costate(sol)(OCM.initial_time(sol))))
        end
    end
    # an instant that is not on the grid is said in the message
    notes = String[]
    @test_logs CTQuantum.convert_problem(flip(); N = 11, warn = false, notes)
    prob, r = solved(flip(); N = 11, max_iter = 1, retry = :none)
    @test occursin("not on the grid of 11 intervals", OCM.message(CTQuantum.build_solution(flip(), prob, r; notes)))
    qu = shortest()
    prob, r = solved(qu; N = 6, max_iter = 1, retry = :none, u0 = fill(0.8, 1, 6), v0 = 3.5)
    @test_throws "not after the initial time" CTQuantum.build_solution(qu, prob, CTQuantum._with(r; v = [1 - 1e-8]))
    @test_throws "not after the initial time" CTQuantum.build_solution(qu, prob, CTQuantum._with(r; v = [NaN]))
end

@testset "infos" begin
    qu = flip()
    prob, r = solved(qu; N = 10, exact_check = true)
    i = OCM.infos(CTQuantum.build_solution(qu, prob, r))
    @test Set(keys(i)) == Set([:verification, :exact_check, :substeps, :refined, :history, :solver_status, :last_iterations, :optimality,
                               :primal_infeasibility, :options, :timings, :passes, :counters, :drift, :layout, :analysis, :active_path,
                               :constraints, :solver_multipliers])
    @test i[:verification].g_exact ≈ -r.verification.g_exact && Set(keys(i[:constraints])) == Set([:drives, :halfway])
    @test i[:solver_multipliers].y == r.multipliers.y
    # the exact check, also with a constraint on the state and a cost to maximise
    x = i[:exact_check]
    @test x.g_exact ≈ i[:verification].g_exact atol = 1e-9
    @test x.g_exact == -r.exact_check.g_exact && x.Δ <= 1e-8 && length(x.d_exact) == length(prob.points) && x.violation <= 1e-6
end

end
