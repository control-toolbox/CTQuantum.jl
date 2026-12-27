# Gate tables and the array path: T1 (gate application
# against the dense kron embedding), the weights of the compositions, the content
# of the tables, T2 gate parts (class sweeps against the dense exponential of the
# class sum), diagonal phases, and no allocation in the gate loop.

using Test, LinearAlgebra, Random
using CTQuantum: Term, quHamiltonian, analyze_layers, dimension
using CTQuantum: GateLayout, GateTables, ApplyWork, update_tables!, apply_gate!, apply_phase!, class_sweep!, ngates,
           class_weights, composition_coefficients, substep, site_offsets
using CTQuantum.Layers: make_block
import Main.TestModels as B

state(E::AbstractMatrix) = reshape(Matrix{ComplexF64}(E), size(E, 1), size(E, 2), 1)
rel(A, Bm) = norm(A - Bm) / norm(Bm)

# Dense exp(-i ω Σ_{k in ks} a_k P_k) from the oracle.
function class_exp(model, ks, a, ω)
    H = dense_hamiltonian(model.dims, [(model.terms[k].sites, a[k], model.terms[k].mat) for k in ks])
    return dense_step(H, ω)
end

@testset "gates and array path" begin
    @testset "site offsets" begin
        dims = [3, 2, 2, 3, 2]
        for sites in ([1], [3], [5], [1, 2], [2, 4], [1, 5], [3, 4], [1, 2, 3, 4, 5])
            bases, offs = site_offsets(dims, sites)
            @test length(offs) == prod(dims[sites]) && length(bases) * length(offs) == 72
            @test sort(vec([b + o for o in offs, b in bases])) == 0:71
        end
    end

    @testset "T1: gate application against the dense kron embedding" begin
        rng = Xoshiro(101)
        dims = [3, 2, 2, 3, 2]
        n = 72
        # one term per support: one site, two adjacent and non-adjacent sites, both orders given
        supports = [[1], [3], [5], [2, 1], [2, 3], [4, 2], [1, 5], [3, 4], [5, 3]]
        terms = [Term(s, rand_hermitian(rng, prod(dims[s])), false) for s in supports]
        K = length(terms)
        model = quHamiltonian(dims, terms, (u, v) -> u[1:K], K, 0)
        # each term its own block and class, plus one block on all sites (the dense form)
        classes = [[make_block(model, model.terms[k].sites, [k])] for k in 1:K]
        lay = GateLayout(model, classes, false)                 # the default composition
        T = GateTables(lay, 1, 0.3)
        update_tables!(T, model, randn(rng, K, 1), Float64[])
        lay_all = GateLayout(model, [[make_block(model, 1:5, [4])]], false)
        T_all = GateTables(lay_all, 1, 0.3)
        update_tables!(T_all, model, randn(rng, K, 1), Float64[])
        for (TT, threaded) in ((T, false), (T, true), (T_all, false))
            ws = ApplyWork(TT; threaded)
            for g in 1:ngates(TT)
                b = TT.layout.blocks[TT.index[1, g]]
                D = b.D
                TT.G[1:D, 1:D, g] .= randn(rng, ComplexF64, D, D)       # random gate, not unitary
                # on all sites the embedding is the gate itself (the oracle embeds one or two sites)
                Gd = b.sites == 1:5 ? TT.G[1:D, 1:D, g] : dense_embed(dims, b.sites, TT.G[1:D, 1:D, g])
                for E in (Matrix{ComplexF64}(I, n, n), randn(rng, ComplexF64, n, 5), randn(rng, ComplexF64, n, 1))
                    Q = state(E)
                    apply_gate!(Q, TT, g, ws)
                    @test rel(Q[:, :, 1], Gd * E) <= 1e-14
                end
            end
        end
        # the same gate on a state with ne = 2 members
        ws = ApplyWork(T; threaded = false)
        E = randn(rng, ComplexF64, n, 3, 2)
        Q = copy(E)
        apply_gate!(Q, T, 4, ws)
        b = T.layout.blocks[T.index[1, 4]]
        Gd = dense_embed(dims, b.sites, T.G[1:b.D, 1:b.D, 4])
        @test rel(Q[:, :, 1], Gd * E[:, :, 1]) <= 1e-14 && rel(Q[:, :, 2], Gd * E[:, :, 2]) <= 1e-14
        @test_throws DimensionMismatch apply_gate!(zeros(ComplexF64, n - 1, 2, 1), T, 1, ws)
    end

    @testset "weights of the compositions" begin
        c = composition_coefficients(:yoshida)
        @test length(c) == 3 && sum(c) ≈ 1 && c[1] == c[3] && c[1] ≈ 1 / (2 - 2^(1 / 3))
        @test composition_coefficients(:strang) == [1.0]
        @test_throws ArgumentError composition_coefficients(:euler)
        c1, c2 = c[1], c[2]
        # Yoshida, L = 3, s = 1, C_1 not eligible: first/last halves and the merges inside a step
        w = class_weights(3, c, 1, false)
        @test w == [[c1 / 2, (c1 + c2) / 2], [c1 / 2, c2 / 2], [c1, c2]]
        # s = 2 or C_1 eligible: also the merge between steps, (c_3 + c_1)/2 = c_1
        @test class_weights(3, c, 2, false)[1] == [c1 / 2, (c1 + c2) / 2, c1]
        @test class_weights(2, c, 1, true) == [[c1 / 2, (c1 + c2) / 2, c1], [c1, c2]]
        # Strang
        @test class_weights(2, [1.0], 1, false) == [[0.5], [1.0]]
        @test class_weights(3, [1.0], 4, false) == [[0.5, 1.0], [0.5], [1.0]]
        # one class: one exact sweep per interval, σ = h
        @test class_weights(1, c, 4, true) == [[1.0]]
        # pairs of sweeps: a Strang substep c is the pair (c/2, c/2); Blanes-Moan
        # has unequal weights; Σ (α + β) = 1; the default is BM6
        @test CTQuantum.composition_pairs(:yoshida) == (c ./ 2, c ./ 2)
        for (comp, q) in ((:bm6, 10), (:bm4, 6))
            α, β = CTQuantum.composition_pairs(comp)
            @test length(α) == length(β) == q == CTQuantum.Layers.nsubsteps(comp)
            @test sum(α) + sum(β) ≈ 1 atol = 1e-14
            @test α ≈ reverse(β) atol = 1e-14                     # symmetric scheme
            @test any(abs.(α .- β) .> 1e-3)                       # not a composition of Strang substeps
            w = class_weights(3, α, β, 1, false)
            @test w[3] == unique(α .+ β) && w[2] == unique(vcat(α, β))
        end
        @test CTQuantum.DEFAULT_COMPOSITION === :bm4 && CTQuantum.composition_order(:bm6) == 6 && CTQuantum.composition_order(:bm4) == 4
        @test_throws ArgumentError CTQuantum.composition_pairs(:euler)
        @test_throws ArgumentError composition_coefficients(:bm6)
        lay = GateLayout(B.b0(), [[make_block(B.b0(), [1, 2], 1:5)]], false; s = 4)
        @test lay.s == 1 && substep(lay, 0.5) == 0.5
    end

    @testset "gate tables" begin
        rng = Xoshiro(202)
        model = B.b1()                          # drift and control blocks, n = 12
        an = analyze_layers(model)
        cand = an.candidates[best_L2(an)]
        N, h, s = 4, 0.4, 2
        lay = GateLayout(model, cand; s)
        T = GateTables(lay, N, h)
        U = randn(rng, model.m, N)
        update_tables!(T, model, U, Float64[])
        σ = h / s
        a0 = model.coef(U[:, 1], Float64[])
        Dmax = T.Dmax
        @test Dmax == maximum(b.D for b in lay.blocks)
        seen_control = false
        for g in 1:ngates(T)
            i, D, off, w, j = T.index[:, g]
            b = lay.blocks[i]
            @test D == b.D && off == (g - 1) * Dmax^2
            @test (j == 0) == b.drift
            # drift gates first
            seen_control |= j > 0
            seen_control && @test j > 0
            a = b.drift ? a0 : model.coef(U[:, j], Float64[])
            bm = sum(a[k] .* b.mats[t] for (t, k) in enumerate(b.terms))
            ω = lay.weights[b.class][w] * σ
            @test rel(T.G[1:D, 1:D, g], exp(-im * ω * Matrix(Hermitian(bm)))) <= 1e-13
            @test all(iszero, T.G[D+1:end, :, g]) && all(iszero, T.G[:, D+1:end, g])   # padding
            e = T.eig[i, max(j, 1)]
            V, λ = T.V[1:D, 1:D, e], T.lam[1:D, e]
            @test rel(V * Diagonal(λ) * V', bm) <= 1e-13
            @test T.gate[w, i, max(j, 1)] == g
        end
        # drift blocks: one eigendecomposition per iterate; control blocks: one per interval
        nd = count(b -> b.drift, lay.blocks)
        @test size(T.V, 3) == nd + N * (length(lay.blocks) - nd)
        @test ngates(T) == sum(length(lay.weights[b.class]) * (b.drift ? 1 : N) for b in lay.blocks)
        # u as the vector (u_0, ..., u_{N-1})
        T2 = GateTables(lay, N, h)
        update_tables!(T2, model, vec(U), Float64[])
        @test T2.G == T.G
    end

    @testset "T2 gate parts: class sweeps against the dense exponential of the class sum ($name)" for (name, model) in
            (("B0", B.b0()), ("B1", B.b1()), ("B4 p=6", B.b4(6)))
        rng = Xoshiro(303)
        an = analyze_layers(model)
        n = dimension(model)
        N, h = 2, 0.7
        U = randn(rng, model.m, N)
        a0 = model.coef(U[:, 1], Float64[])
        ibest = best_L2(an)
        name == "B4 p=6" && @test an.candidates[ibest].family.absorption
        for (ic, cand) in enumerate(an.candidates)
            cand.family.kind === :dense && continue
            lay = GateLayout(model, cand; s = 2)
            T = GateTables(lay, N, h)
            update_tables!(T, model, U, Float64[])
            ws = ApplyWork(T; threaded = false)
            for (l, C) in enumerate(cand.classes), w in eachindex(lay.weights[l]), j in 1:N
                ks = reduce(vcat, (b.terms for b in C))
                a = [model.terms[k].drift ? a0[k] : model.coef(U[:, j], Float64[])[k] for k in eachindex(a0)]
                ω = lay.weights[l][w] * substep(lay, h)
                Q = state(Matrix{ComplexF64}(I, n, n))
                class_sweep!(Q, T, l, w, j, ws)
                # every class of every candidate, the drift class of the best layout with L >= 2 among them
                @test rel(Q[:, :, 1], class_exp(model, ks, a, ω)) <= 1e-13
            end
        end
    end

    @testset "diagonal phases against the dense diagonal exponential" begin
        rng = Xoshiro(404)
        dims = [3, 2, 2, 3, 2]
        n = 72
        Z3 = Diagonal([1.0, 0.0, -1.0]); Z2 = Diagonal([0.5, -0.5])
        terms = [Term([1], Z3 * Z3, true), Term([2, 4], kron(Z2, Diagonal(randn(rng, 3))), true),
                 Term([5, 1], kron(Z2, Z3), false), Term([3], Z2, false),
                 Term([4, 5], rand_hermitian(rng, 6), true)]              # one non-diagonal block, commutes with term 4
        coef = (u, v) -> [0.9 + zero(eltype(u)), -1.3 + zero(eltype(u)), u[1], u[2], 0.6 + zero(eltype(u))]
        model = quHamiltonian(dims, terms, coef, 2, 0)
        blocks = [make_block(model, model.terms[k].sites, [k]) for k in 1:5]
        @test all(b -> b.diagonal, blocks[1:4]) && !blocks[5].diagonal
        # class 1: diagonal drift and control blocks only; class 2: a gate and a diagonal block
        classes = [blocks[[1, 2, 3]], blocks[[5, 4]]]
        lay = GateLayout(model, classes, false; s = 1)
        @test lay.dterms == [1, 2, 3, 4] && lay.class_diag == [[1, 2, 3], [4]] && length(lay.blocks) == 1
        for (i, k) in enumerate(lay.dterms)
            @test lay.dg[i, :] ≈ real(diag(dense_embed(dims, model.terms[k].sites, model.terms[k].mat))) rtol = 1e-15
        end
        N, h = 3, 0.45
        U = randn(rng, 2, N)
        T = GateTables(lay, N, h)
        update_tables!(T, model, U, Float64[])
        ws = ApplyWork(T; threaded = false)
        for j in 1:N, ω in (0.3, -1.7)
            a = coef(U[:, j], Float64[])
            Q = state(Matrix{ComplexF64}(I, n, n))
            apply_phase!(Q, T, 1, ω, j, ws)
            @test rel(Q[:, :, 1], class_exp(model, [1, 2, 3], a, ω)) <= 1e-14
            @test isdiag(Q[:, :, 1])
        end
        for j in 1:N, w in eachindex(lay.weights[2])
            a = coef(U[:, j], Float64[])
            Q = state(Matrix{ComplexF64}(I, n, n))
            class_sweep!(Q, T, 2, w, j, ws)
            @test rel(Q[:, :, 1], class_exp(model, [5, 4], a, lay.weights[2][w] * h)) <= 1e-13
        end
    end

    @testset "no allocation in the gate loop" begin
        model = B.b4(6)
        an = analyze_layers(model)
        cand = an.candidates[best_L2(an)]
        lay = GateLayout(model, cand; s = 2)
        T = GateTables(lay, 2, 0.5)
        update_tables!(T, model, randn(Xoshiro(5), model.m, 2), Float64[])
        ws = ApplyWork(T; threaded = false)
        Q = state(Matrix{ComplexF64}(I, lay.n, lay.n))
        sweep_all!(Q, T, ws) = (for l in 1:lay.L, w in eachindex(lay.weights[l]), j in 1:2
                                    class_sweep!(Q, T, l, w, j, ws)
                                end; Q)
        sweep_all!(Q, T, ws)
        @test (@allocated sweep_all!(Q, T, ws)) == 0
        @test (@allocated apply_gate!(Q, T, 1, ws)) == 0
        @test opnorm(Q[:, :, 1]' * Q[:, :, 1] - I) <= 1e-12
        # threaded and serial runs give the same state
        Q1 = state(Matrix{ComplexF64}(I, lay.n, lay.n)); Q2 = copy(Q1)
        sweep_all!(Q1, T, ws)
        sweep_all!(Q2, T, ApplyWork(T; threaded = true))
        @test rel(Q1, Q2) <= 1e-14         # muladd may fuse differently in the threaded code
    end
end
