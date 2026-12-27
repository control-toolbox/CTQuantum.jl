# The forward pass, fast part: unitarity after a pass (T4 at small
# N; N = 1000 in t04_unitarity_slow.jl), merged and unmerged operation sequences,
# the stored states at the j_i, the options of propagate, no allocation in a pass.

using Test, LinearAlgebra, Random
using CTQuantum: Term, quHamiltonian, quProblem, PointCondition, propagate, propagate_exact, analyze_layers, spin_ops
using CTQuantum: Propagator, propagate!, op_sequence, run_ops!, check_unitarity, initial_states, SWEEP, STORE
import Main.TestModels as B

allocs_run_ops(Q, T, ops, ws, stored, pts) = @allocated run_ops!(Q, T, ops, ws, stored, pts)

g0 = (v, Q) -> 0.0

@testset "forward pass" begin
    @testset "T4, unitarity after a pass ($name)" for (name, model) in (("B0", B.b0()), ("B1", B.b1()))
        N = 100
        prob = quProblem(model; N, tf = 20.0, g = g0)
        U = rand_controls(Xoshiro(4), model.m, N)
        r = propagate(prob, U, Float64[]; substeps = 1, layout = best_L2(analyze_layers(model)), checks = true)
        @test opnorm(r.qN' * r.qN - I) <= 1e-12
        @test opnorm(propagate(prob, U, Float64[]; substeps = 2).qN' * propagate(prob, U, Float64[]; substeps = 2).qN - I) <= 1e-12
    end

    @testset "merged and unmerged sequences give the same q_N ($name)" for (name, model, order) in
            (("B1", B.b1(), nothing), ("B5(a) p=4", B.b5a(4), nothing), ("diagonal C_1", diag_control_chain(), :diag))
        an = analyze_layers(model)
        ib = best_L2(an)
        class_order = nothing
        if order === :diag
            cls = an.candidates[ib].classes
            d = findfirst(C -> all(b -> b.diagonal, C), cls)
            class_order = vcat(d, setdiff(1:length(cls), d))
        end
        N = 6
        rng = Xoshiro(5)
        U = rand_controls(rng, model.m, N)
        for pts in (PointCondition[], [pc(1.0), pc(2.0)])           # j_i = 2, 4: no merge across them
            prob = quProblem(model; N, tf = 3.0, g = g0, points = pts)
            for s in (1, 2)
                Ps = [Propagator(prob; substeps = s, layout = ib, class_order, merge = m) for m in (:all, :interior, :none)]
                @test Ps[1].layout.merge_eligible
                rs = [propagate!(P, U, Float64[]) for P in Ps]
                @test relerr(rs[2].qN, rs[1].qN) <= 1e-13 && relerr(rs[3].qN, rs[1].qN) <= 1e-13
                for i in eachindex(pts)
                    @test relerr(rs[2].qj[i], rs[1].qj[i]) <= 1e-13 && relerr(rs[3].qj[i], rs[1].qj[i]) <= 1e-13
                end
                # merging across intervals removes N - 1 - (number of j_i < N) sweeps of C_1
                nsw = [count(op -> op.kind == SWEEP, P.ops) for P in Ps]
                @test nsw[2] - nsw[1] == N - 1 - length(pts)
                @test nsw[3] > nsw[2]
                order === :diag && @test any(op -> op.j2 > 0, Ps[1].ops)    # phases of two intervals
            end
        end
    end

    @testset "stored states at the j_i ($name)" for (name, model) in (("B1", B.b1()), ("B5(a) p=4", B.b5a(4)))
        N, tf = 8, 4.0
        U = rand_controls(Xoshiro(6), model.m, N)
        pts = [pc(1.5), pc(0.5), pc(4.0), pc(1.5)]                  # j_i = 3, 1, 8, 3
        prob = quProblem(model; N, tf, g = g0, points = pts)
        ex = propagate_exact(prob, U, Float64[])
        # the dense layout is exact: the states against propagate_exact
        rd = propagate(prob, U, Float64[]; substeps = 1, layout = :dense)
        @test relerr(rd.qN, ex.qN) <= 1e-12
        @test all(relerr(rd.qj[i], ex.qj[i]) <= 1e-12 for i in eachindex(pts))
        # a split layout: the state at j_i is that of the same pass stopped at t_{j_i}
        ib = best_L2(analyze_layers(model))
        r = propagate(prob, U, Float64[]; substeps = 2, layout = ib)
        for (i, j) in enumerate((3, 1, 8, 3))
            pj = quProblem(model; N = j, tf = tf * j / N, g = g0)
            @test relerr(r.qj[i], propagate(pj, U[:, 1:j], Float64[]; substeps = 2, layout = ib).qN) <= 1e-13
            @test relerr(r.qj[i], ex.qj[i]) <= 1e-3                  # the splitting error at s = 2
        end
        @test r.qj[3] == r.qN && r.qj[1] == r.qj[4]
    end

    @testset "options of propagate" begin
        model = B.b1()
        N = 4
        prob = quProblem(model; N, tf = 2.0, g = g0)
        U = rand_controls(Xoshiro(7), model.m, N)
        v = Float64[]
        @test_throws ArgumentError propagate(prob, U, v)                          # substeps required
        @test_throws ArgumentError propagate(prob, U, v; substeps = :auto)       # :auto is a loop of solve
        @test_throws ArgumentError propagate(prob, U, v; substeps = 0)
        @test_throws ArgumentError propagate(prob, U, v; substeps = 1, device = :gpu)
        @test_throws DimensionMismatch propagate(prob, U, [1.0]; substeps = 1)
        r = propagate(prob, U, v; substeps = 2, layout = :standard)
        @test propagate(prob, vec(U), v; substeps = 2, layout = :standard).qN == r.qN
        rc = propagate(prob, U, v; substeps = 2, layout = :standard, columns = [3, 7])
        @test relerr(rc.qN, r.qN[:, [3, 7]]) <= 1e-13
        P = Propagator(prob; substeps = 1)
        @test P.layout.composition === :bm4                                     # the default
        @test size(P.E) == (12, 12) && P.E == initial_states(prob)
        # warning above 1e-12, error above 1e-10
        @test check_unitarity(Matrix{ComplexF64}(I, 4, 4)) == 0
        @test_logs (:warn,) check_unitarity(Matrix{ComplexF64}(I, 4, 4) * (1 + 1e-11))
        @test_throws ErrorException check_unitarity(Matrix{ComplexF64}(I, 4, 4) * (1 + 1e-9))
    end

    @testset "no allocation in the sequence of a pass" begin
        model = B.b4(6)
        prob = quProblem(model; N = 3, tf = 1.0, g = g0, points = [pc(0.5)])
        P = Propagator(prob; substeps = 2, layout = best_L2(analyze_layers(model)), threaded = false)
        propagate!(P, rand_controls(Xoshiro(8), model.m, 3), Float64[])
        Q = reshape(copy(P.E), size(P.E)..., 1)
        stored = [zeros(ComplexF64, size(P.E))]
        run_ops!(Q, P.tables, P.ops, P.work, stored, P.points)
        # measured inside a function: at testset scope Julia 1.10 calls dynamically and allocates
        @test allocs_run_ops(Q, P.tables, P.ops, P.work, stored, P.points) == 0
    end
end

# the threaded gate loop composes with other threaded code (no error when nested in
# Threads.@threads or run from concurrent tasks) and gives the serial result; meaningful
# with more than one thread (julia -t 4), trivially true with one
@testset "threaded passes nest and compose" begin
    model = B.b5a(4)
    N = 6
    prob = quProblem(model; N, tf = 3.0, g = g0)
    lay = best_L2(analyze_layers(model))
    U = rand_controls(Xoshiro(51), model.m, N)
    ref = propagate(prob, U, Float64[]; substeps = 1, layout = lay, threaded = false).qN
    Ps = [Propagator(prob; substeps = 1, layout = lay, threaded = true) for _ in 1:4]
    out = Vector{Matrix{ComplexF64}}(undef, 4)
    Threads.@threads for i in 1:4
        out[i] = propagate!(Ps[i], U, Float64[]).qN
    end
    @test all(q -> relerr(q, ref) <= 1e-14, out)
    ts = [Threads.@spawn propagate!(Ps[i], U, Float64[]).qN for i in 1:4]
    @test all(t -> relerr(fetch(t), ref) <= 1e-14, ts)
    # the tie-break inside the construction honours threaded = false (B5(a) p = 6, one
    # column: the selection is provisional)
    m6 = B.b5a(6)
    p6 = quProblem(m6; N = 4, tf = 2.0, g = g0, columns = [1])
    U6 = rand_controls(Xoshiro(52), m6.m, 4)
    Pt = Vector{Any}(undef, 2)
    Threads.@threads for i in 1:2
        Pt[i] = Propagator(p6; substeps = 1, threaded = false)
    end
    @test all(P -> P.analysis.tiebreak === :measured, Pt)
    @test relerr(propagate!(Pt[1], U6, Float64[]).qN, propagate!(Pt[2], U6, Float64[]).qN) <= 1e-14
    @info "threaded passes" nthreads = Threads.nthreads()
end
