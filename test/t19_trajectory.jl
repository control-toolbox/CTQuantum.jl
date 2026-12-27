# The state of a solve as a trajectory propagated when it is read (src/trajectory.jl).

module TrajectoryTests

using CTQuantum, Test, LinearAlgebra, Random
import CTQuantum, KernelAbstractions
import OptimalControlModels as OCM
import OptimalControlModels.Trajectories as Tr

# one spin from a given state, with a free final time from t0 = 1
flip() = @def begin
    tf ∈ R, variable
    t ∈ [1, tf], time
    ψ ∈ C², state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    ψ(1) == [0.6, 0.8im]
    ψ̇(t) == -im * (0.3*Z₁ + u₁(t)*X₁ + u₂(t)*Y₁) * ψ(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    1 ≤ tf ≤ 6
    transfer_infidelity(ψ(tf), [0, 1]) → min
end
# a gate on three spins, whose outermost class of layers can merge across intervals
chain(p, T) = @def begin
    δ ∈ R, variable
    t ∈ [-1, T], time
    U ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (δ*Z[1] + ∑(0.7*(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1]) for a in 1:p-1) +
                   ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * U(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    -0.1 ≤ δ ≤ 0.1
    gate_infidelity(U(T), $(Matrix{ComplexF64}(I, 2^p, 2^p))) → min
end

function solved(qu; N, kw...)
    prob = CTQuantum.convert_problem(qu; N, warn = false)
    return prob, CTQuantum.solve_problem(prob; max_iter = 3, retry = :none, verify = false, kw...)
end
held(X) = X.last.Q

cases() = (("free final time", flip(), (; v0 = 3.5, substeps = 1)), ("gate, split", chain(3, 2), (; dense_max = 0, substeps = 2)),
           ("gate, merged across intervals", chain(3, 2), (; dense_max = 0, substeps = 1, composition = :strang)),
           ("gate, exact layers", chain(2, 1), (; substeps = 1)))

@testset "the state of the solve: $name" for (name, qu, kw) in cases()
    N = 12
    prob, r = solved(qu; N, kw..., (haskey(kw, :v0) ? (; v0 = [kw.v0]) : (;))...)
    X = CTQuantum.state_trajectory(qu, prob, r)
    p = propagate(CTQuantum.build_solution(qu, prob, r))
    t0, tf = OCM.initial_time(qu, r.v), OCM.final_time(qu, r.v)
    # the time is that of the model, also with a free final time
    @test Tr.domain(X) == (t0, tf) && Tr.time_grid(X) == p.t && first(p.t) == t0 && last(p.t) == tf
    @test held(X) === nothing
    @test X(t0) == OCM.Quantum.initial_state(qu) && held(X) === nothing
    @test size(X(tf)) == size(OCM.Quantum.initial_state(qu)) && eltype(X(tf)) == ComplexF64
    @test maximum(norm(X(p.t[j]) - p.q[j]) for j in 1:N+1) <= 1e-12
    # one state at most, the last of the grid reached
    @test held(X) isa Matrix{ComplexF64} && X.last.j == N
    X(p.t[4])
    @test X.last.j == 3
    # the value at a time is the same whatever was read before
    ts = t0 .+ (tf - t0) .* [0, 0.013, 0.2, 0.31, 0.5, 0.77, 0.9999, 1]
    up = [X(t) for t in ts]
    Y = CTQuantum.state_trajectory(qu, prob, r)
    @test all(i -> Y(ts[i]) == up[i], shuffle(Xoshiro(1), eachindex(ts)))
    @test [CTQuantum.state_trajectory(qu, prob, r)(t) for t in ts] == up
    # a value given is the caller's own
    Q = X(tf); Q .= 0
    @test X(tf) == up[end]
    # the same from several tasks
    Z = CTQuantum.state_trajectory(qu, prob, r)
    @test fetch.([Threads.@spawn(Z(t)) for t in ts]) == up
    # unitarity
    @test all(Q -> norm(reshape(Q, CTQuantum.dimension(prob.model), :)' * reshape(Q, CTQuantum.dimension(prob.model), :) - I) <= 1e-12, up)
end

@testset "with the device kernels, on the CPU backend: $name" for (name, qu, kw) in cases()
    N = 6
    prob, r = solved(qu; N, kw..., (haskey(kw, :v0) ? (; v0 = [kw.v0]) : (;))...)
    X = CTQuantum.state_trajectory(qu, prob, r)
    Y = CTQuantum.PropagatedTrajectory{size(X(first(X.times)))}(X.layout, X.model, X.u, X.v, X.h, X.times, X.start; backend = KernelAbstractions.CPU())
    t0, tf = X.times
    for s in (0.4, 0.1, 1.0)
        @test Y(t0 + s * (tf - t0)) ≈ X(t0 + s * (tf - t0)) rtol = 1e-12
    end
    @test held(Y) isa Matrix{ComplexF64}
end

@testset "between two instants of the grid" begin
    # against the exact flow over a part of the interval, at the order of the composition
    qu = chain(3, 2)
    err = map((1, 2, 4)) do s
        prob, r = solved(qu; N = 6, dense_max = 0, substeps = s, composition = :strang)
        X = CTQuantum.state_trajectory(qu, prob, r)
        t = Tr.time_grid(X)
        s = t[4] + 0.37 * (t[5] - t[4])
        U = [r.u[:, 1:3] r.u[:, 4:4]]
        a = CTQuantum.exact_flow(prob.model, U[:, 1:3], r.v, CTQuantum.timestep(prob), Matrix{ComplexF64}(I, 8, 8)).qN
        norm(X(s) - CTQuantum.exact_flow(prob.model, U[:, 4:4], r.v, 0.37 * CTQuantum.timestep(prob), a).qN)
    end
    @info "state inside an interval, error against the exact flow for 1, 2, 4 substeps" err
    @test err[1] > 3 * err[2] > 9 * err[3]
    # continuous at the instants of the grid
    prob, r = solved(qu; N = 6, dense_max = 0, substeps = 1)
    X = CTQuantum.state_trajectory(qu, prob, r)
    t = Tr.time_grid(X)
    @test all(norm(X(t[j] + e) - X(t[j])) <= 1e-5 for j in 2:6, e in (-1e-7, 1e-7))
    # a rounding error on an instant of the grid is this instant
    @test X(nextfloat(t[3])) == X(prevfloat(t[3])) == X(t[3])
end

@testset "a short horizon" begin
    T = 1e-12                                                   # in seconds: the steps are below eps()
    qu = @def begin
        t ∈ [0, T], time
        ψ ∈ C², state
        u ∈ R, control
        (X, Y, Z) = spin_matrices, operators
        ψ(0) == [1, 0]
        ψ̇(t) == -im * 1e12 * u(t)*X₁ * ψ(t)
        -1 ≤ u(t) ≤ 1
        transfer_infidelity(ψ(T), [0, 1]) → min
    end
    N = 250
    prob = CTQuantum.convert_problem(qu; N, warn = false)
    _, r = solved(qu; N, substeps = 1, max_iter = 1)
    X = CTQuantum.state_trajectory(qu, prob, CTQuantum._with(r; u = ones(1, N)))
    for s in (0.3, 0.5004, 0.7778)
        @test X(s * T) ≈ [cos(s / 2), -im * sin(s / 2)] atol = 1e-9
    end
end

@testset "as a trajectory of OCM" begin
    qu = flip()
    prob, r = solved(qu; N = 10, v0 = [3.5], substeps = 1)
    X = CTQuantum.state_trajectory(qu, prob, r)
    t0, tf = Tr.domain(X)
    sol = OCM.Solution(qu; state = X, control = (Tr.time_grid(X)[1:10], r.u), variable = only(r.v), objective = r.g, successful = r.converged)
    @test OCM.state(sol) === X && held(X) === nothing          # no propagation when the solution is built
    @test OCM.time_grid(sol) == Tr.time_grid(X)
    @test size(OCM.state(sol)([t0, 2.0, tf])) == (2, 3)
    @test_throws DomainError X(t0 - 1e-3)
    @test_throws DomainError X(tf + 1e-3)
    Y = Tr.with_domain(X, (2, 3))
    @test Tr.domain(Y) == (2.0, 3.0) && Y(2.5) == X(2.5) && Tr.with_domain(X, (t0, tf)) === X
    @test_throws DomainError Y(1.5)
    @test_throws OCM.IncorrectArgument Tr.with_domain(X, (0, 2))
    @test Tr.with_domain(X, (prevfloat(t0), nextfloat(tf))) === X
    @test all(t -> 2 <= t <= 3, Tr.time_grid(Y)) && size(Y(Tr.time_grid(Y)), 2) == length(Tr.time_grid(Y)) > 0
    # the arrays of the result are the caller's
    q = X(tf)
    r.u .= 0; r.v .= 2
    @test X(2.5) == Y(2.5) && X(tf) == q
end

end
