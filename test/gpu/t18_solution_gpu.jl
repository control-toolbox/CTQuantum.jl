# The solution of a solve on the device: the state and the costate propagated there are those of the CPU, no pass runs when
# the solution is built, and no memory of the device is held between two readings. Included by runtests_gpu.jl.

module SolutionGPUTests

using quOC, CUDA, Test, LinearAlgebra
import quOC
import OptimalControlModels as OCM

chain(p, T) = @def begin
    tf ∈ R, variable
    t ∈ [1, tf], time
    U ∈ L(C^fill(2, p)), state
    u ∈ R^(2p), control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (∑(0.7*(X[a]*X[a+1] + Y[a]*Y[a+1] + Z[a]*Z[a+1]) for a in 1:p-1) + 0.2*Z[1] +
                   ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * U(t)
    -ones(2p) ≤ u(t) ≤ ones(2p)
    1.5 ≤ tf ≤ T
    gate_infidelity(U(tf), $(Matrix{ComplexF64}(I, 2^p, 2^p))) → min
end
# a constraint at an interior instant, which gives a jump, and a cost differentiated automatically
flip() = @def begin
    t ∈ [1, 3], time
    ψ ∈ C² ⊗ C², state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    ψ(1) == [1, 0, 0, 0]
    ψ̇(t) == -im * (0.3*Z₁ + 0.5*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₂) * ψ(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    expectation(ψ(2), X₁) ≤ 0.1, halfway
    abs2(ψ₄(3)) → max
end

@testset "solution on the device: $name" for (name, qu, kw) in (("gate, free final time", chain(5, 4.0), (; v0 = 3.0)), ("jump, cost of one's own", flip(), (;)))
    N = 20
    prob = quOC.convert_problem(qu; N, warn = false)
    v = haskey(kw, :v0) ? (; v0 = [kw.v0]) : (;)
    r = quOC.solve_problem(prob; device = :gpu, substeps = 2, max_iter = 30, retry = :none, v...)
    h = quOC._with(r; options = quOC._merge_options(r.options, (; device = :cpu)))        # the same result, read on the CPU
    quOC.reset_transfers!()
    g, c = quOC.build_solution(qu, prob, r), quOC.build_solution(qu, prob, h)
    @test all(iszero, values(quOC.transfers()))                          # nothing runs on the device
    t = OCM.time_grid(g)
    for s in (0.0, 0.31, 0.5, 0.77, 1.0, 0.2), f in (OCM.state, OCM.costate)
        x = t[1] + s * (t[end] - t[1])
        a, b = f(g)(x), f(c)(x)
        @test a isa Array && norm(a - b) <= 1e-10 * max(1, norm(b))
    end
    @test quOC.transfers()[:states_down] > 0
    # the memory in use on the device does not grow with the readings
    used() = (GC.gc(true); CUDA.synchronize(); CUDA.used_memory())
    m = used()
    for _ in 1:20, f in (OCM.state, OCM.costate)
        f(g)(t[1] + rand() * (t[end] - t[1]))
    end
    @test used() - m <= 2^20
    # first reading of the costate against one iteration of the solver
    new = quOC.build_solution(qu, prob, r)
    s = @elapsed OCM.costate(new)(t[1])
    @info "solution on the device, $name" status = r.status first_costate = s iteration = r.timings[:solver] / max(r.total_iterations, 1)
end

end
