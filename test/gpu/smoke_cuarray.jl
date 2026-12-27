# Smoke test of the array path on CuArrays: does it
# run at all. The gate tables stay on the host; the state is a CuArray. The
# array path indexes the state in explicit loops, so on a CuArray it needs scalar
# indexing: it is expected to fail without `CUDA.allowscalar` and to agree with the CPU
# with it (slowly, every access a transfer). The built-in functionals use dot,
# broadcasting and mul! only and should run as they are.

using Test, CUDA, LinearAlgebra, Random, CTQuantum
include("../internals.jl")
using CTQuantum: quProblem, Propagator, run_ops!, analyze_layers, GateFunctional, StateTransfer, Population, value_and_seed!
import Main.TestModels as B

function _best_L2(an)
    ix = [i for i in eachindex(an.candidates) if an.candidates[i].L >= 2]
    return ix[argmin([(an.candidates[i].per_interval, an.candidates[i].L, i) for i in ix])]
end

@testset "array path on CuArrays (smoke test)" begin
    for (name, model, layout) in (("B0, best L ≥ 2", B.b0(), :L2), ("B1, best L ≥ 2", B.b1(), :L2), ("B0, dense", B.b0(), :dense))
        N = 4
        prob = quProblem(model; N, tf = 2.0, g = (v, Q) -> 0.0)
        lay = layout === :L2 ? _best_L2(analyze_layers(model)) : layout
        P = Propagator(prob; substeps = 1, layout = lay, threaded = false)
        U = 2 .* rand(Xoshiro(201), model.m, N) .- 1
        CTQuantum.update_tables!(P.tables, model, U, Float64[])
        n, k = size(P.E)
        Qc = reshape(Matrix{ComplexF64}(P.E), n, k, 1)
        run_ops!(Qc, P.tables, P.ops, P.work)
        Qg = CuArray(reshape(Matrix{ComplexF64}(P.E), n, k, 1))
        # without scalar indexing the loops of the array path cannot run on a CuArray
        @test_throws Exception run_ops!(copy(Qg), P.tables, P.ops, P.work)
        t = @elapsed CUDA.@allowscalar run_ops!(Qg, P.tables, P.ops, P.work)
        rel = norm(Array(Qg) - Qc) / norm(Qc)
        @test rel <= 1e-12
        @info "array path on a CuArray ($name)" n ncol = k relative_difference = rel seconds_with_allowscalar = round(t; digits = 2) operations = length(P.ops)
    end

    @testset "built-in functionals on CuArrays" begin
        rng = Xoshiro(202)
        n, k = 12, 3
        V = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
        Q = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)[:, 1:k]
        for f in (GateFunctional(V[:, 1:k]), GateFunctional(V[:, 1:k]; phase = :fixed), StateTransfer(V[:, 1:k]))
            Λc = similar(Q)
            vc = value_and_seed!(Λc, f, Float64[], Q)
            fg = f isa StateTransfer ? StateTransfer(CuArray(f.Φ)) : GateFunctional(CuArray(f.V), f.free)
            Λg = CuArray(similar(Q))
            vg = value_and_seed!(Λg, fg, Float64[], CuArray(Q))
            @test vg ≈ vc rtol = 1e-13
            @test Array(Λg) ≈ Λc rtol = 1e-13
        end
        P = Diagonal(randn(rng, n))
        Λc = similar(Q)
        vc = value_and_seed!(Λc, Population(P), Float64[], Q)
        Λg = CuArray(similar(Q))
        vg = value_and_seed!(Λg, Population(Diagonal(CuArray(P.diag))), Float64[], CuArray(Q))
        @test vg ≈ vc rtol = 1e-13
        @test Array(Λg) ≈ Λc rtol = 1e-13
    end
end
