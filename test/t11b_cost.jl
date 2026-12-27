# T11 (b), the cost model step by step, under the default composition
# (BM4, r = 6 pairs of sweeps per interval; Yoshida has r = 3; the costs per substep c do not depend on it)
# and grouping = :drift (no block mixes drift and control terms). For each case the classes, their kind,
# the cost of each class (sum of D over the non-diagonal blocks, plus 1 for diagonal blocks), the weight w1
# of the outer class, the cost per substep c = w1 cost(C_1) + 2 Σ cost(middle) + cost(C_L), the cost per
# interval r c, and the dense cost n + 2.5 n^2 / ncol are checked against numbers worked out by hand.

using Test
using CTQuantum: analyze_layers
import Main.TestModels as B
const LL = CTQuantum.Layers
const RR = LL.nsubsteps(CTQuantum.DEFAULT_COMPOSITION)       # 6 under BM4

# These are the references of grouping = :drift (hand-counted costs, the fixtures of an
# independent script, the structure of its blocks): pinned to it since :support became the
# default. An explicit `grouping` of a test still wins.
@isdefined(al_drift) || (al_drift(m; kw...) = CTQuantum.analyze_layers(m; merge((; grouping = :drift), (; kw...))...))

# A class as the sorted list of its blocks (sites, terms, D; D = 0 for a diagonal block).
shape(C) = sort([(b.sites, b.terms, b.diagonal ? 0 : b.D) for b in C])

# The cheapest candidate with L >= 2 (ties: fewer classes, then list order), and the cheapest standard one.
function best_split(an)
    ix = [i for i in eachindex(an.candidates) if an.candidates[i].L >= 2]
    return an.candidates[ix[argmin([(an.candidates[i].per_interval, an.candidates[i].L, i) for i in ix])]]
end
function best_standard(an)
    ix = [i for i in eachindex(an.candidates) if an.candidates[i].family.kind === :standard]
    return an.candidates[ix[argmin([(an.candidates[i].per_interval, i) for i in ix])]]
end

# Check a candidate against its expected classes (in order), kinds, class costs, w1, c.
function check_steps(c, classes, kinds, costs, w1, cval)
    @test c.L == length(classes)
    @test [shape(C) for C in c.classes] == [sort(C) for C in classes]
    @test [LL.isdriftclass(C) ? :drift : :control for C in c.classes] == kinds
    @test c.class_costs == costs == LL.classcost.(c.classes)
    @test c.w1 == w1
    mid = sum(costs[2:end-1]; init = 0)
    @test c.c == cval == w1 * costs[1] + 2 * mid + costs[end]
    @test c.per_interval == RR * cval
end

@testset "T11 (b) cost model, step by step" begin
    @testset "B0 (n = 4, ncol = 4)" begin
        # terms: 1 Z2 (drift, diag), 2 Z1Z2 (drift, diag), 3 Z1X2 (drift), 4 X1, 5 Y1 (controls)
        an = al_drift(B.b0())
        # best split: the whole drift as one {1,2} block (D = 4) outermost, merged (w1 = 1);
        # the drive {1} (D = 2) innermost: c = 1*4 + 2 = 6, per interval 18
        check_steps(best_split(an), [[([1, 2], [1, 2, 3], 4)], [([1], [4, 5], 2)]], [:drift, :control], [4, 2], 1, 6)
        # standard: edge class {1,2} (4), diagonal class (1), drive (2): c = 4 + 2*1 + 2 = 8, per interval 24
        check_steps(best_standard(an), [[([1, 2], [3], 4)], [([1, 2], [2], 0), ([2], [1], 0)], [([1], [4, 5], 2)]],
                    [:drift, :drift, :control], [4, 1, 2], 1, 8)
        # dense, with its measured host work, one block of columns on the CPU, one
        # BLAS thread: 43.5 > 36 = 6 * 6, so the split layout (measured on one thread: dense/split 1.02)
        L = CTQuantum.Layers
        d = an.candidates[findfirst(c -> c.family.kind === :dense, an.candidates)]
        @test d.per_interval == L.dense_interval_cost(4, 4; K = 5)
        @test 43 < L.dense_interval_cost(4, 4; K = 5, blas = 1) < 44
        sel = an.candidates[an.selected]
        @test (sel.family.kind === :dense) == (d.per_interval < RR * 6)
        # more blocks of columns speed up the split passes only: the dense candidate costs more against them
        @test L.dense_interval_cost(4, 4; K = 5, nblocks = 16, blas = 1) > L.dense_interval_cost(4, 4; K = 5, blas = 1)
    end

    @testset "B1 (n = 12, ncol = 12)" begin
        # terms: 1-3 Z1^2, Z2, Z3; 4, 5 Z1Z2, Z1Z3; 6, 7 Z1X2, Z1X3 (drift); 8, 9 X1, Y1 (controls)
        an = al_drift(B.b1(); nblocks = 1)      # one block of columns, whatever the threads of the session
        # best split: drift {1,2} (D = 6) and {1,3} (D = 6) with Z1^2 absorbed into {1,2},
        # outermost and merged: 12; drive {1} (D = 3): c = 12 + 3 = 15, per interval 45
        check_steps(best_split(an), [[([1, 2], [1, 2, 4, 6], 6), ([1, 3], [3, 5, 7], 6)], [([1], [8, 9], 3)]],
                    [:drift, :control], [12, 3], 1, 15)
        # standard (control class innermost): {1,2} edge (6), diagonal (1), {1,3} edge (6),
        # drive (3): c = 6 + 2*(1 + 6) + 3 = 23, per interval 69
        check_steps(best_standard(an),
                    [[([1, 2], [6], 6)], [([1], [1], 0), ([2], [2], 0), ([3], [3], 0), ([1, 2], [4], 0), ([1, 3], [5], 0)],
                     [([1, 3], [7], 6)], [([1], [8, 9], 3)]],
                    [:drift, :drift, :drift, :control], [6, 1, 6, 3], 1, 23)
        # dense, with its measured host work, one block on the CPU: 79.2 < 90 = 6 * 15 (one BLAS thread;
        # fewer with more), selected (measured dense/split 0.77); with 16 blocks of columns
        # 293 > 90: the split layout (measured dense/split 2.41 with 16 threads)
        sel = an.candidates[an.selected]
        @test sel.family.kind === :dense && sel.per_interval == CTQuantum.Layers.dense_interval_cost(12, 12; K = 9)
        an16 = al_drift(B.b1(); nblocks = 16)
        @test an16.candidates[an16.selected].family.kind !== :dense && an16.candidates[an16.selected].per_interval == RR * 15
        # with one column the dense host work is not shared and the split layout is selected
        an1 = al_drift(B.b1(); ncol = 1)
        @test an1.candidates[an1.selected].per_interval == RR * 15 && !an1.provisional
    end

    @testset "B4 p = 6 (n = 96, no dense candidate)" begin
        # terms: 1-6 Z1^2, Zν; 7-11 Z1Zν; 12-16 Z1Xν (drift); 17, 18 X1, Y1 (controls)
        an = al_drift(B.b4(6))
        @test all(c -> c.family.kind !== :dense, an.candidates)            # 96 > dense_max = 64
        # best split: the five drift blocks {1,ν} (D = 6 each), Z1^2 absorbed into {1,2}: 30,
        # merged; drive (3): c = 30 + 3 = 33, per interval 99; selected, and the only layout within 5 %
        c = best_split(an)
        check_steps(c, [[([1, ν], ν == 2 ? [1, 2, 7, 12] : [ν, ν + 5, ν + 10], 6) for ν in 2:6], [([1], [17, 18], 3)]],
                    [:drift, :control], [30, 3], 1, 33)
        @test an.candidates[an.selected] === c && length(an.near_minimum) == 1 && !an.provisional
        # standard: five edge classes (6 each), the diagonal class (1), the drive (3):
        # c = 6 + 2*(1 + 4*6) + 3 = 59, per interval 177
        st = best_standard(an)
        @test st.class_costs == [6, 1, 6, 6, 6, 6, 3] && st.w1 == 1 && st.c == 6 + 2 * (1 + 24) + 3 == 59
        @test st.per_interval == RR * 59
    end

    @testset "B5(a) p = 8 (n = 256)" begin
        # terms 3(a-1)+1:3a: X_aX_{a+1}, Y_aY_{a+1}, Z_aZ_{a+1} (drift, a = 1..7); 22-37: X_a, Y_a (controls)
        an = al_drift(B.b5a(8))
        bond(a) = ([a, a + 1], [3a - 2, 3a - 1, 3a], 4)
        drive(a) = ([a], [20 + 2a, 21 + 2a], 2)
        # the minimum 56 is reached by three-class layouts only, among them even bonds (4 x 4 = 16,
        # outermost, merged), odd bonds (3 x 4 = 12), the drives (8 x 2 = 16, innermost):
        # c = 16 + 2*12 + 16 = 56, per interval 168
        mins = [c for c in an.candidates if c.c == 56]
        @test !isempty(mins) && all(c -> c.L == 3, mins)
        target = [sort([bond(a) for a in 1:2:7]), sort([bond(a) for a in 2:2:6]), sort([drive(a) for a in 1:8])]
        i = findfirst(c -> [shape(C) for C in c.classes] == target, mins)
        @test i !== nothing
        check_steps(mins[i], target, [:drift, :drift, :control], [16, 12, 16], 1, 56)
        # standard: even bonds without ZZ (16), the diagonal ZZ class (1), odd bonds (12), the drives (16):
        # c = 16 + 2*(1 + 12) + 16 = 58, per interval 174, within 5 % of 168 (176.4)
        st = best_standard(an)
        @test st.class_costs == [16, 1, 12, 16] && st.w1 == 1 && st.c == 58 && st.per_interval == RR * 58 <= 1.05 * RR * 56
        @test minimum(c.per_interval for c in an.candidates) == RR * 56
    end
end
