# The result of a solve in the conventions of OptimalControlModels (src/solution.jl): the multipliers are those of the
# stationarity of the problem written with the functions of the model, and the constructor `Solution` accepts them.

module SolutionTests

using quOC, Test, LinearAlgebra, Random
import quOC, NLPModels
import OptimalControlModels as OCM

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

solved(qu; N, vscale = 1.0, kw...) = (prob = quOC.convert_problem(qu; N);
    (prob, quOC.solve_problem(prob; threaded = false, tol = 1e-9, vscale, kw...)))

# -∇f + the constraints weighted by the multipliers of OCM, in the units of the model: zero at a solution. The gradient is
# that of the package (checked against finite differences elsewhere); the constraints are differentiated by differences
# of the functions of the model.
function residual(qu, prob, r, μ)
    m, N, q = prob.model.m, prob.N, prob.model.q
    o = r.options
    nlp = quOC.quNLPModel(prob; r.substeps, layout = o.layout.candidate, o.composition, o.grouping, o.dense_max, threaded = false)
    κ = vcat(repeat(nlp.κu, N), nlp.κv)
    w = vcat(vec(r.u), r.v)
    res = -NLPModels.grad(nlp, w ./ κ) ./ κ
    t = quOC._grid(qu, r.v, N)
    h = (t[end] - t[1]) / N
    λ(kind) = haskey(μ, kind) ? map(x -> x isa Tuple ? x[2] : x, μ[kind]) : nothing
    total(p) = p.lower .- p.upper .+ p.equality
    matrix(x) = x isa AbstractVector ? reshape(x, :, N) : x
    if haskey(μ, :control)
        i = OCM.component_indices(OCM.control_constraints_box(qu))
        Z = zeros(m, N); Z[i, :] = matrix(total(λ(:control)))
        res[1:m*N] .+= h .* vec(Z)
    end
    if haskey(μ, :variable)
        i = OCM.component_indices(OCM.variable_constraints_box(qu))
        res[m*N.+i] .+= total(λ(:variable))
    end
    # the weighted sum of the rows, as one function of (u, v)
    ys = haskey(μ, :static) ? collect(total(λ(:static))) : Float64[]
    yc = haskey(μ, :input) ? matrix(total(λ(:input))) : zeros(0, N)
    yp = haskey(μ, :point) ? collect(total(λ(:point))) : Float64[]
    function weighted(w)
        U, v = reshape(w[1:m*N], m, N), w[m*N+1:end]
        s = isempty(ys) ? 0.0 : dot(ys, prob.h(v))
        isempty(yc) || (s += h * sum(dot(yc[:, j], prob.c(U[:, j], v)) for j in 1:N))
        isempty(yp) && return s
        e = quOC.propagate!(nlp.P, U, v)
        b = OCM.constraint_block(qu, :point)
        for (l, p, q) in zip(quOC._point_labels(qu), prob.points, e.qj)
            s += dot(yp[OCM.rows(b, l)], quOC.point_values(p.d, v, q))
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
    @test r.converged
    μ = quOC.solution_multipliers(qu, prob, r; vscale)
    @test Set(keys(μ)) == Set(OCM.constraint_kinds(qu))
    e = residual(qu, prob, r, μ)
    @info "multipliers, $name" solver = r.options.solver r.status r.g r.optimality residual = e
    @test e <= tol
    viol = quOC.largest_violation(qu, prob, r)
    @test 0 <= viol <= 1e-6
    # OCM checks the shapes, the zeros and the signs
    number(x) = length(x) == 1 ? x[1] : x
    t = quOC._grid(qu, r.v, N)
    sol = OCM.Solution(qu; state = t -> OCM.Quantum.initial_state(qu), control = (t[1:N], size(r.u, 1) == 1 ? vec(r.u) : r.u),
                       multipliers = μ, objective = r.g, successful = r.converged,
                       (isempty(r.v) ? (;) : (; variable = number(r.v)))...)
    for k in keys(μ), part in (:lower, :upper)
        x = μ[k][part]
        @test all(>=(0), x isa Tuple ? x[2] : x)
    end
    return (; prob, r, μ, sol, viol)
end

@testset "multipliers, $s" for s in (:madnlp, :ipopt)
    f = check("max, input and interior point", flip(); solver = s)
    @test f.μ.point.upper > 1e-3 && f.μ.point.lower == 0
    @test maximum(f.μ.input.upper[2]) > 1e-2
    u0 = fill(0.8, 1, 10)
    f = check("free final time", shortest(); solver = s, u0, v0 = 3.5)
    @test f.μ.point.upper > 1e-2
    @test f.μ.variable.upper < 1e-6
    f = check("variable, static, equal bounds, equality", gate(); solver = s)
    @test maximum(abs, f.μ.control.equality[2][3, :]) > 1e-4 && all(iszero, f.μ.control.equality[2][1:2, :])
    @test f.μ.static.lower[1] == 0 && f.μ.static.equality[1] == 0 && f.μ.static.lower[2] == f.μ.static.upper[2] == 0
    f = check("several points", points(); solver = s)
    b = OCM.constraint_block(points(), :point)
    @test f.μ.point.equality[only(OCM.rows(b, :last))] != 0
    f = check("no bounds", free(); solver = s)
    @test isempty(f.μ)
end

@testset "scales of the variable" begin
    kw = (; solver = :ipopt, u0 = fill(0.8, 1, 10), v0 = 3.5)
    a, b = check("vscale = 1", shortest(); kw...), check("vscale = 3", shortest(); vscale = 3.0, kw...)
    @test a.μ.point.upper ≈ b.μ.point.upper rtol = 1e-4
end

@testset "multipliers of a solve that fails" begin
    for solver in (:madnlp, :ipopt)
        qu = gate()
        prob, r = solved(qu; N = 6, max_iter = 1, retry = :none, solver)
        @test !r.converged
        @test quOC.largest_violation(qu, prob, r) >= 0
        @test quOC.solution_multipliers(qu, prob, r) isa NamedTuple
    end
end

@testset "violation in the units of the model" begin
    qu = gate()
    prob, r = solved(qu; N = 6, max_iter = 1, retry = :none)
    u, v = zeros(4, 6), [0.0, -0.025]
    u[3, :] .= 0.2
    at(u, v) = quOC.largest_violation(qu, prob, quOC._with(r; u, v, c = reduce(hcat, prob.c(u[:, j], v) for j in 1:6), h = prob.h(v)))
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
    s = quOC._with(r; multipliers = (y = r.multipliers.y, zL, zU = zeros(7)))
    @test quOC.solution_multipliers(qu, prob, s).variable.lower == 0
    # a final time that is not after the initial one
    for tf in (1.0, 1 - 1e-8, NaN)
        @test_throws ArgumentError quOC.solution_multipliers(qu, prob, quOC._with(r; v = [tf]))
    end
end

end
