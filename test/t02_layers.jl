# T2, layer parts and regression fixtures: blocks of a class commute, the
# product of the gates of a class is the exponential of the class sum, the selection on B0 and
# B1, and the costs and sets fixed by the cost model on B4 and B5 (the minimum, the standard
# cost and the set within five percent are asserted; which layout wins after the measured error
# is recorded, not asserted). The grouping is :drift (no block mixes
# drift and control terms) unless a test says otherwise, and the fixtures are those of Yoshida; the
# defaults, BM4 and :support, have their own tests.

using Test, LinearAlgebra, Random
using CTQuantum: quHamiltonian, analyze_layers
import Main.TestModels as B
const L = CTQuantum.Layers

# These are the references of grouping = :drift (hand-counted costs, the fixtures of an
# independent script, the structure of its blocks): pinned to it since :support became the
# default. An explicit `grouping` of a test still wins.
al_drift(m; kw...) = CTQuantum.analyze_layers(m; merge((; grouping = :drift), (; kw...))...)

# Dense matrix of a block with the given term coefficients (test oracle).
dense_block(m::quHamiltonian, b, a) = sum(a[k] * dense_embed(m.dims, m.terms[k].sites, m.terms[k].mat) for k in b.terms)

# Distinct candidates (one per layout) other than the dense one.
distinct_split(an) = [an.candidates[i] for i in L.distinct_layouts(an) if an.candidates[i].family.kind !== :dense]

# The best candidate with L >= 2, by the tie rules (cost, fewer classes, standard, list order),
# and its index. Under Yoshida it is the selected candidate unless the dense one is cheaper.
function best_split_index(an)
    ix = [i for i in eachindex(an.candidates) if an.candidates[i].L >= 2]
    return ix[argmin([(an.candidates[i].per_interval, an.candidates[i].L,
                       an.candidates[i].family.kind === :standard ? 0 : 1, i) for i in ix])]
end
best_split(an) = an.candidates[best_split_index(an)]


"""A chain of `p` spins 1/2: drift `X_a` (transverse field) and `Z_a Z_{a+1}`, controls `Y_a`."""
function tf_chain(p)
    X, Y, Z = CTQuantum.spin_ops(2)
    terms = CTQuantum.Term[]
    for a in 1:p
        push!(terms, CTQuantum.Term([a], X, true))
    end
    for a in 1:p-1
        push!(terms, CTQuantum.Term([a, a + 1], kron(Z, Z), true))
    end
    for a in 1:p
        push!(terms, CTQuantum.Term([a], Y, false))
    end
    return quHamiltonian(fill(2, p), terms, (u, v) -> vcat(fill(0.7 + zero(eltype(u)), p), fill(1.0, p - 1), u[1:p]), p, 0)
end

@testset "T2 layers" begin
    rng = Xoshiro(20261113)

    @testset "classes commute; product of gates = exponential of the class sum ($name)" for (name, m) in
            (("B0", B.b0()), ("B1", B.b1()), ("B4 p=6", B.b4(6)), ("B5 p=4", B.b5a(4)), ("B5 p=6", B.b5a(6)))
        an = al_drift(m)
        n = prod(m.dims)
        h = 0.37
        worst_comm = 0.0
        worst_exp = 0.0
        for c in distinct_split(an), C in c.classes
            a = randn(rng, length(m.terms))                      # random real coefficients
            mats = [dense_block(m, b, a) for b in C]
            for i in eachindex(mats), j in i+1:length(mats)
                A, Bm = mats[i], mats[j]
                worst_comm = max(worst_comm, norm(A * Bm - Bm * A) / (norm(A) * norm(Bm)))
            end
            G = Matrix{ComplexF64}(I, n, n)
            for M in mats
                G = dense_step(M, h) * G
            end
            E = dense_step(sum(mats), h)
            worst_exp = max(worst_exp, norm(G - E) / norm(E))
        end
        @test worst_comm <= 1e-13
        @test worst_exp <= 1e-13
    end

    @testset "B0 and B1: the best split layout has L = 2 and its drift class is the exact drift exponential ($name)" for (name, m) in
            (("B0", B.b0()), ("B1", B.b1()))
        an = al_drift(m)
        c = best_split(an)
        @test c.L == 2
        a = m.coef(zeros(m.m), zeros(m.q))
        drift = [k for k in eachindex(m.terms) if m.terms[k].drift]
        Hd = sum(a[k] * dense_embed(m.dims, m.terms[k].sites, m.terms[k].mat) for k in drift)
        C1 = c.classes[1]
        @test L.isdriftclass(C1)
        @test sort(vcat([b.terms for b in C1]...)) == drift
        h = 0.37
        n = prod(m.dims)
        G = Matrix{ComplexF64}(I, n, n)
        for b in C1
            G = dense_step(dense_block(m, b, a), h) * G
        end
        @test norm(G - dense_step(Hd, h)) / norm(dense_step(Hd, h)) <= 1e-13
    end

    @testset "selection on B0 and B1: dense when strictly cheaper ($name)" for (name, m, cdense, csplit) in
            (("B0", B.b0(), :split, 6), ("B1", B.b1(), :dense, 15))
        # the dense cost extended by its measured host work, one block of columns on the CPU and one BLAS
        # thread: B0 43.5 > 36 (split; measured dense/split 1.02), B1 79.2 < 90 (dense)
        y = al_drift(m; nblocks = 1)            # one block of columns, whatever the threads of the session
        K = length(m.terms)
        nn = CTQuantum.dimension(m)
        dc = y.candidates[findfirst(c -> c.family.kind === :dense, y.candidates)].per_interval
        @test dc == L.dense_interval_cost(nn, nn; K)
        rc = CTQuantum.Layers.nsubsteps(CTQuantum.DEFAULT_COMPOSITION) * csplit
        @test (L.dense_interval_cost(nn, nn; K, blas = 1) < rc) == (cdense === :dense)        # one BLAS thread
        sel = y.candidates[y.selected]
        @test (sel.family.kind === :dense) == (dc < best_split(y).per_interval)
        @test best_split(y).per_interval == CTQuantum.Layers.nsubsteps(CTQuantum.DEFAULT_COMPOSITION) * csplit   # r c, r = 6 under BM4
        @test !y.provisional
        y1 = al_drift(m; ncol = 1)
        sel = y1.candidates[y1.selected]
        # with one column the dense host work is not shared by columns; the split cost r c
        r = CTQuantum.Layers.nsubsteps(CTQuantum.DEFAULT_COMPOSITION)
        n = CTQuantum.dimension(m)
        dense1 = L.dense_interval_cost(n, 1; K)
        @test sel.per_interval == min(dense1, r * csplit) && !y1.provisional
        y1y = al_drift(m; ncol = 1, composition = :yoshida)
        sy = y1y.candidates[y1y.selected]
        @test sy.L == 2 && sy.c == csplit && sy.family == L.Family(:conflict, true, true, false)
        dense1 > r * csplit && @test sel.L == 2 && sel.c == csplit
    end

    # Regression fixtures (the distinct counts are those of an independent scratch script), under Yoshida
    # and grouping = :drift: number of candidates other than dense, minimum and standard cost per substep,
    # candidates within five percent per substep (raw), distinct layouts within five percent of the minimum
    # cost per interval, and the kind of the selected candidate. Under Yoshida (r = 3) the dense candidate,
    # costed with its host work, loses on B0 (43.5 > 18), B1 (79.2 > 45) and B5(a) at p = 4 (115.7 > 72; one
    # thread).
    fixtures = [
        ("B0", () -> B.b0(), 4, 5, 6, 8, 2, 1, :conflict),
        ("B1", () -> B.b1(), 12, 8, 15, 23, 2, 1, :conflict),
        ("B1, ncol = 1", () -> B.b1(), 1, 8, 15, 23, 2, 1, :conflict),
        ("B4 p=6", () -> B.b4(6), 96, 36, 33, 59, 2, 1, :conflict),
        ("B4 p=9", () -> B.b4(9), 768, 260, 51, 95, 4, 3, :conflict),
        ("B5 p=4", () -> B.b5a(4), 16, 19, 24, 26, 6, 2, :conflict),
        ("B5 p=4, ncol = 1", () -> B.b5a(4), 1, 19, 24, 26, 6, 2, :conflict),
        ("B5 p=6", () -> B.b5a(6), 64, 67, 40, 42, 19, 9, :conflict),
        ("B5 p=8", () -> B.b5a(8), 256, 259, 56, 58, 35, 17, :conflict),
        ("B5 p=10", () -> B.b5a(10), 1024, 1027, 72, 74, 67, 33, :conflict),
    ]
    @testset "cost-model fixtures, Yoshida ($name)" for (name, mk, ncol, ncand, cmin, cstd, nraw, ndistinct, kind) in fixtures
        an = al_drift(mk(); ncol, composition = :yoshida)     # the fixtures are those of the triple jump
        @test an.composition === :yoshida && an.r == 3
        nd = [c for c in an.candidates if c.family.kind !== :dense]
        cs = [c.c for c in nd]
        @test length(nd) == ncand
        @test minimum(cs) == cmin
        @test minimum(c.c for c in nd if c.family.kind === :standard) == cstd
        @test count(<=(1.05 * cmin), cs) == nraw
        @test length(an.near_minimum) == ndistinct
        @test an.provisional == (ndistinct > 1)
        @test an.candidates[an.selected].family.kind === kind
        @test all(g -> !g.capped, an.graphs)
    end

    # on B5(a) the minimum is reached by three-class layouts
    # only, and the standard layout lies within five percent; the measured error
    # chooses among them.
    @testset "B5(a): minimum by three-class layouts, standard within 5 % (p = $p)" for (p, cmin, cstd) in ((8, 56, 58), (10, 72, 74))
        an = al_drift(B.b5a(p))
        @test all(c -> c.L == 3, (c for c in an.candidates if c.c == cmin))
        @test minimum(c.c for c in an.candidates if c.family.kind === :standard) == cstd <= 1.05 * cmin
        @test an.provisional
    end

    # Strang is used only where asked for (the order-2 check of T3): one test of the option.
    @testset "the :strang option: one substep per interval, the same costs per substep" begin
        y = al_drift(B.b1(); composition = :yoshida)
        s = al_drift(B.b1(); composition = :strang)
        @test s.composition === :strang && s.r == 1 && y.r == 3
        @test [c.c for c in s.candidates] == [c.c for c in y.candidates]
        @test all(c -> c.per_interval == (c.family.kind === :dense ? L.dense_interval_cost(12, 12; K = 9, nblocks = L._auto_blocks(12, 12)) : c.c),
                  s.candidates)   # r c with r = 1; the dense cost with the blocks of columns the analysis uses (threads)
        @test s.candidates[s.selected].c == 15        # 15 < 79.2: the split layout under Strang
        @test_throws ArgumentError al_drift(B.b1(); composition = :leapfrog)
    end

    # grouping = :drift: no block mixes drift and control terms (except the dense one);
    # grouping = :support, the default, has the ten families.
    @testset "grouping" begin
        mixes(m, b) = !b.drift && any(k -> m.terms[k].drift, b.terms)
        for m in (B.b0(), B.b1(), B.b4(6), B.b5a(6))
            an = al_drift(m)
            @test an.grouping === :drift && length(an.graphs) == 5
            @test !any(mixes(m, b) for c in an.candidates if c.family.kind !== :dense for C in c.classes for b in C)
        end
        m = B.b4(6)
        an = al_drift(m; grouping = :support)
        @test length(an.graphs) == 9 && length([c for c in an.candidates if c.family.kind !== :dense]) == 55
        @test length(an.near_minimum) == 3 && an.provisional          # the exact tie on where γZ1^2 goes
        @test any(mixes(m, b) for c in an.candidates for C in c.classes for b in C)
        @test minimum(c.c for c in an.candidates) == 33
        @test_throws ArgumentError al_drift(m; grouping = :other)
    end

    @testset "B5(a) at p = 10: enumeration well under the cap" begin
        an = al_drift(B.b5a(10))
        @test all(g -> !g.capped && g.time < 10, an.graphs)
        @test an.time < 10
    end

    @testset "interaction graph" begin
        ig = al_drift(B.b5a(6)).interaction
        @test sort(ig.edges) == [(a, a + 1) for a in 1:5] && length(ig.components) == 1
        ig = al_drift(B.b4(6)).interaction
        @test sort(ig.edges) == [(1, ν) for ν in 2:6] && length(ig.components) == 1
        X, _, _ = CTQuantum.spin_ops(2)
        m = quHamiltonian([2, 2, 2], [CTQuantum.Term([1, 2], kron(X, X), true), CTQuantum.Term([3], X, false)], (u, v) -> [1.0, u[1]], 1, 0)
        @test al_drift(m).interaction.components == [[1, 2], [3]]
    end

    @testset "forcing a layout and the class order" begin
        m = B.b1()
        an = al_drift(m; layout = :standard)
        @test an.forced && an.candidates[an.selected].family.kind === :standard && an.candidates[an.selected].c == 23
        an = al_drift(m; layout = :dense)
        @test an.candidates[an.selected].family.kind === :dense
        @test al_drift(m; layout = 3).selected == 3
        @test_throws ArgumentError al_drift(B.b4(6); layout = :dense)       # n = 96 > dense_max
        @test_throws ArgumentError al_drift(m; layout = 10_000)
        i = best_split_index(al_drift(m))
        an = al_drift(m; layout = i)
        c0 = an.candidates[an.selected]
        an2 = al_drift(m; layout = i, class_order = [2, 1])
        c1 = an2.candidates[an2.selected]
        @test c1.classes == reverse(c0.classes)
        @test c1.c == 2 * 3 + 12 && c1.w1 == 2 && c1.per_interval == CTQuantum.Layers.nsubsteps(CTQuantum.DEFAULT_COMPOSITION) * 18   # control class outermost: w1 = 2
        @test_throws ArgumentError al_drift(m; class_order = [1, 1])
    end

    # :support is the default. On the benchmark cases it is never worse: the selected cost per
    # interval at most that of :drift, one class fewer on B5(b)
    @testset "grouping = :support is the default" begin
        for m in (B.b0(), B.b1(), B.b4(6), B.b5a(6), B.b2b(2))
            @test CTQuantum.analyze_layers(m).grouping === :support
        end
        for (m, ncol) in ((B.b4(6), 96), (B.b4(7), 192), (B.b5a(8), 256), (B.b2b(3), 27))
            s = CTQuantum.analyze_layers(m; ncol); d = al_drift(m; ncol)
            cs, cd = s.candidates[s.selected], d.candidates[d.selected]
            @test cs.per_interval <= cd.per_interval
            @info "grouping default" n = CTQuantum.dimension(m) support = (cs.L, cs.per_interval) drift = (cd.L, cd.per_interval)
        end
        # the class fewer of B5(b) (L = 3 against 4) is not reproduced on B2(b) (d = 3: 3 and 3 at
        # p = 4), and is not checked here
        @test occursin("grouping = :support", sprint(show, MIME"text/plain"(), CTQuantum.analyze_layers(B.b5a(4))))
    end

    # the dense candidate, exact, would win every tie-break by the measured error, so it is left out of the
    # near-minimum set unless it is itself selected. If a new calibration of the dense cost breaks the first
    # test below, take other ncol and nblocks for which it holds
    @testset "the dense candidate within five percent of the minimum is not in the tie-break ($name)" for (name, m, kw) in
            (("B1", B.b1(), (; ncol = 9, nblocks = 2)), ("B5(a) p=4", B.b5a(4), (; ncol = 6, nblocks = 1)))
        nt = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(1)                                  # the dense cost depends on the BLAS threads
            an = analyze_layers(m; composition = :bm6, kw...)
            d = findfirst(c -> c.family.kind === :dense, an.candidates)
            cmin = minimum(c.per_interval for c in an.candidates)
            @test cmin < an.candidates[d].per_interval <= 1.05 * cmin             # near the minimum (1.0075, 1.0078)
            @test an.selected != d && !(d in an.near_minimum) && an.selected in an.near_minimum
            @test d in L.near_minimum(an.candidates; keep = d)                    # kept when it is the selected one
        finally
            BLAS.set_num_threads(nt)
        end
    end

    @testset "report" begin
        s = sprint(show, MIME"text/plain"(), al_drift(B.b5a(8)))     # provisional under BM4 and BM6 (B5(a) p = 6 is dense there)
        @test occursin("Selected: #", s) && occursin("provisional", s) && occursin("Within 5 %", s) && occursin("grouping = :drift", s)
    end

    # a site with a non-diagonal drift term and a control term (a transverse field and
    # a drive): the standard layout used to put both blocks in one single-site class
    @testset "every class is a commuting set ($name, grouping = $grouping)" for (name, model) in
            (("transverse-field chain", tf_chain(3)), ("B0 with the nuclear drive", B.b0(; nuclear_drive = true)),
             ("B1", B.b1()), ("B5(a) p=4", B.b5a(4))), grouping in (:drift, :support)
        an = al_drift(model; grouping, ncol = 1)
        a = model.coef(randn(Xoshiro(3), model.m), randn(Xoshiro(4), model.q))
        dense(b) = sum(a[k] * dense_embed(model.dims, model.terms[k].sites, model.terms[k].mat) for k in b.terms)
        for c in an.candidates, C in c.classes, i in eachindex(C), j in i+1:length(C)
            A, Bm = dense(C[i]), dense(C[j])
            @test opnorm(A * Bm - Bm * A) <= 1e-10 * (1 + opnorm(A) * opnorm(Bm))
        end
    end

    @testset "transverse-field chain: two single-site classes in the standard layout, order 4" begin
        model = tf_chain(3)
        an = al_drift(model; ncol = 1)
        st = an.candidates[findfirst(c -> c.family.kind === :standard, an.candidates)]
        one_site = [C for C in st.classes if all(b -> length(b.sites) == 1 && !b.diagonal, C)]
        @test length(one_site) == 2
        s, errs = t3_errors(model; N = 4, tf = 2.0, layout = :standard, composition = :yoshida)
        @test abs(fitted_order(s, errs) - 4) <= 0.3
    end

end

# on a 3 by 3 Heisenberg lattice the joint conflict graph has 11.8 million minimum
# colourings, every one a candidate, and the analysis did not return. The count caps
# (`colour_max` per graph, `near_max` candidates for the tie-break) bound it.
@testset "T2, the layer analysis returns on a 3 by 3 lattice (count caps)" begin
    X = ComplexF64[0 1; 1 0]; Y = ComplexF64[0 -im; im 0]; Z = ComplexF64[1 0; 0 -1]
    H2 = kron(X, X) + kron(Y, Y) + kron(Z, Z)
    site(i, j) = (i - 1) * 3 + j
    bonds = vcat([(site(i, j), site(i, j + 1)) for i in 1:3 for j in 1:2], [(site(i, j), site(i + 1, j)) for i in 1:2 for j in 1:3])
    terms = vcat(Term[Term([a, b], H2, true) for (a, b) in bonds], Term[Term([s], X, false) for s in 1:9])
    model = quHamiltonian(fill(2, 9), terms, (u, v) -> vcat(fill(1.0 + zero(eltype(u)), length(bonds)), u), 9, 0)
    t = @elapsed an = al_drift(model)
    @test t < 120
    @test any(g -> g.capped, an.graphs)
    @test all(g -> length(g.colourings) <= 2001, an.graphs)          # the cap, plus the DSATUR colouring
    @test 1 <= length(an.near_minimum) <= 64 && an.selected in an.near_minimum
    @info "3 by 3 lattice" seconds = round(t; digits = 1) candidates = length(an.candidates) near_minimum = length(an.near_minimum)
end
