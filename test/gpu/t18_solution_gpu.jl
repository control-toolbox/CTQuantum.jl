# The solution of a solve on the device: the state and the costate propagated there are those of the CPU, no pass runs when
# the solution is built, and no memory of the device is held between two readings. Included by runtests_gpu.jl.

module SolutionGPUTests

using CTQuantum, CUDA, Test, LinearAlgebra
import CTQuantum
const OCM = CTQuantum.OCM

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
    prob = CTQuantum.convert_problem(qu; N, warn = false)
    v = haskey(kw, :v0) ? (; v0 = [kw.v0]) : (;)
    r = CTQuantum.solve_problem(prob; device = :gpu, substeps = 2, max_iter = 30, retry = :none, v...)
    h = CTQuantum._with(r; options = CTQuantum._merge_options(r.options, (; device = :cpu)))        # the same result, read on the CPU
    CTQuantum.reset_transfers!()
    g, c = CTQuantum.build_solution(qu, prob, r), CTQuantum.build_solution(qu, prob, h)
    @test all(iszero, values(CTQuantum.transfers()))                          # nothing runs on the device
    t = OCM.time_grid(g)
    for s in (0.0, 0.31, 0.5, 0.77, 1.0, 0.2), f in (OCM.state, OCM.costate)
        x = t[1] + s * (t[end] - t[1])
        a, b = f(g)(x), f(c)(x)
        @test a isa Array && norm(a - b) <= 1e-10 * max(1, norm(b))
    end
    @test CTQuantum.transfers()[:states_down] > 0
    # the memory of a reading is released at its end, without waiting for the garbage collector
    GC.gc(true); CUDA.synchronize()
    GC.enable(false)
    grown = try
        m = CUDA.used_memory()
        for _ in 1:20, f in (OCM.state, OCM.costate)
            f(g)(t[1] + rand() * (t[end] - t[1]))
        end
        CUDA.synchronize()
        CUDA.used_memory() - m
    finally
        GC.enable(true)
    end
    @info "memory of the device after 40 readings, $name" grown
    @test grown <= 2^12
    # first reading of the costate against one iteration of the solver
    new = CTQuantum.build_solution(qu, prob, r)
    s = @elapsed OCM.costate(new)(t[1])
    @info "solution on the device, $name" status = r.status first_costate = s iteration = r.timings[:optimisation] / max(r.total_iterations, 1)
end

@testset "solve and propagate on the device" begin
    sol = solve(chain(5, 4.0); N = 20, v0 = 3.0, device = :gpu, substeps = 2, max_iter = 30, display = false)
    @test sol isa Solution && infos(sol)[:options].device === :gpu
    for device in (:cpu, :gpu)
        p = propagate(sol; device)
        @test p.t == time_grid(sol) && all(isapprox(state(sol)(t), q; atol = 1e-10) for (t, q) in zip(p.t, p.q))
    end
end

@testset "the memory of a pass: $name" for (name, dense_max, on) in (("(2b)", 0, true), ("(2a)", 0, false), ("dense", 64, false))
    qu = chain(5, 4.0)
    prob = CTQuantum.convert_problem(qu; N = 10, warn = false)
    P = CTQuantum.Propagator(prob; substeps = 1, dense_max, threaded = false, layout = dense_max == 0 ? :standard : :dense)
    lay = CTQuantum.GateLayout(prob.model, P.analysis.candidates[P.analysis.selected]; P.analysis.composition, s = 1, merge = :interior)
    Q, u = Matrix{ComplexF64}(I, 32, 32), 2 .* rand(10, 10) .- 1
    old = CTQuantum.FORWARD_2B_ON[]
    CTQuantum.FORWARD_2B_ON[] = on
    pass!(Q) = CTQuantum.run_intervals!(Q, lay, prob.model, u, [3.0], 0.2; backend = CUDABackend())
    grown = try
        A = CTQuantum.run_intervals!(copy(Q), lay, prob.model, u, [3.0], 0.2)
        @test norm(pass!(copy(Q)) - A) <= 1e-12
        GC.gc(true); CUDA.synchronize()
        GC.enable(false)
        m = CUDA.used_memory()
        foreach(_ -> pass!(Q), 1:10)
        CUDA.synchronize()
        CUDA.used_memory() - m
    finally
        GC.enable(true)
        CTQuantum.FORWARD_2B_ON[] = old
    end
    @test grown <= 2^12
end

@testset "a pass back, with large phases" begin
    # the bound on the phases, which keeps the (2b) kernel in the range of its cosine, is that of the pass forward
    X2B = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)
    Q = Matrix(qr(randn(ComplexF64, 8, 8)).Q)
    u = 2 .* rand(6, 5) .- 1
    for ω in (1.0, 1e9)
        Z = ComplexF64[1 0; 0 -1] ./ 2
        sx, sy = ComplexF64[0 1; 1 0] ./ 2, ComplexF64[0 -im; im 0] ./ 2
        terms = [[CTQuantum.Term([a, a + 1], kron(Z, Z), true) for a in 1:2]; [CTQuantum.Term([a], s, false) for a in 1:3 for s in (sx, sy)]]
        model = CTQuantum.quHamiltonian([2, 2, 2], terms, (u, v) -> [ω, ω, u...], 6, 0)
        prob = CTQuantum.quProblem(model; N = 5, tf = 1.0, g = (v, Q) -> 0.0)
        P = CTQuantum.Propagator(prob; substeps = 1, dense_max = 0, threaded = false)
        lay = CTQuantum.GateLayout(model, P.analysis.candidates[P.analysis.selected]; P.analysis.composition, s = 1, merge = :interior)
        bound(h) = (T = CTQuantum.GateTables(lay, 5, h); CTQuantum.update_tables!(T, model, u, Float64[]);
                    X2B._k2b_theta_bound(CTQuantum.DeviceTables(T, CUDABackend())))
        @test bound(-0.2) == bound(0.2) > 0
        @test (bound(-0.2) < X2B.K2B_THETA_MAX) == (ω == 1.0)
        A = CTQuantum.run_intervals!(copy(Q), lay, model, u, Float64[], -0.2)
        B = CTQuantum.run_intervals!(copy(Q), lay, model, u, Float64[], -0.2; backend = CUDABackend())
        @test norm(A - B) <= (ω == 1.0 ? 1e-12 : 1e-5)          # the rounding of an angle of 1e8 is 1e-8
    end
end

end
