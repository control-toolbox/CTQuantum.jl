# The memory of a pass on the device: the count of `device_bytes` against the arrays of the tables, and the error when the
# device has not enough, with a backend that only says how much is free. Nothing here needs a GPU.

using Test, LinearAlgebra
using CTQuantum
using CTQuantum: Propagator, quProblem, device_bytes, check_device_memory
import Main.TestModels as B

struct MemoryBackend
    free::Int
end
CTQuantum._device_free_memory(b::MemoryBackend; collect::Bool = false) = b.free

@testset "memory of a pass on the device" begin
    model = B.b2c(); n = CTQuantum.dimension(model)
    problem(N) = quProblem(model; N, tf = 1.0, g = (v, Q) -> 0.0)
    P(N, s) = Propagator(problem(N); substeps = s, threaded = false)
    for (N, s) in ((5, 1), (5, 2), (10, 1))
        p = P(N, s)
        T, lay = p.tables, p.layout
        gates = sizeof(T.G) + sizeof(T.dcoef)
        diagonal = count(op -> op.kind == CTQuantum.SWEEP && !isempty(lay.class_diag[op.l]), p.ops)
        @test diagonal > 0
        b = device_bytes(T, p.ops, n, n; phases = true)
        @test b.nph == diagonal
        @test b.tables > gates + 16n * diagonal && b.states == 16n^2
        c = device_bytes(T, p.ops, n, n)                               # (2a): no table of phases
        @test c.nph == 0 && c.tables == gates
        @test device_bytes(T, p.ops, n, n; nout = 2).tables == 3gates
        @test device_bytes(T, p.ops, n, 1; points = 2).states == 3 * 16n             # (2a): no buffer for the points
        @test device_bytes(T, p.ops, n, 1; points = 2, phases = true).states == 5 * 16n
    end
    # the tables grow with N and with s, the states do not
    a, b, c = map(((5, 1), (10, 1), (5, 2))) do (N, s)
        p = P(N, s)
        device_bytes(p.tables, p.ops, n, n; phases = true)
    end
    @test a.tables < b.tables && a.tables < c.tables && a.states == b.states == c.states

    p = P(5, 2)
    need = (b = device_bytes(p.tables, p.ops, n, n; phases = true); b.tables + b.states)
    check(free; kw...) = check_device_memory(MemoryBackend(free), p.tables, p.ops, n, n; phases = true, kw...)
    @test check(need) === nothing
    e = try check(need - 1); nothing catch e; e end
    @test e isa CTQuantum.DeviceMemoryError
    for s in ("N = 5 intervals with s = 2 substeps", "are free", "Reduce N or substeps", "device = :cpu", "n = $n")
        @test occursin(s, e.msg)
    end
    @test check(need - 100; allocated = 100) === nothing               # a part of the pass is on the device already
    @test_throws CTQuantum.DeviceMemoryError check(need - 101; allocated = 100)
    # a backend that does not say how much is free: no check
    @test check_device_memory(nothing, p.tables, p.ops, n, n; phases = true) === nothing
end

@testset "a verification that does not fit keeps the result" begin
    notes = String[]
    @test CTQuantum._verified(() -> 1, notes) == 1 && isempty(notes)
    @test CTQuantum._verified(() -> throw(CTQuantum.DeviceMemoryError("too large")), notes) === nothing
    @test occursin("returned unverified", only(notes)) && occursin("too large", only(notes))
    @test_throws ArgumentError CTQuantum._verified(() -> throw(ArgumentError("another error")), notes)      # only for the memory
    @test length(notes) == 1
end

@testset "no retry for a result that only lacks its verification" begin
    m = B.b0(); n = CTQuantum.dimension(m)
    prob = quProblem(m; N = 10, tf = 2.0, g = CTQuantum.GateFunctional(Matrix{ComplexF64}(I, n, n)), ulo = fill(-1.0, m.m), uup = fill(1.0, m.m))
    r = CTQuantum.solve_problem(prob; substeps = 1, retry = :none, threaded = false)
    @test r.converged && r.verification !== nothing && CTQuantum._solver_converged(r)
    unverified = CTQuantum._with(r; verification = nothing, refined = nothing, converged = false)
    @test CTQuantum._solver_converged(unverified)
    @test !CTQuantum._solver_converged(CTQuantum._with(unverified; status = :max_iter))      # the solver itself did not converge
    @test !CTQuantum._solver_converged(CTQuantum._with(r; refined = false, converged = false))  # verified, and not refined: as before
end
