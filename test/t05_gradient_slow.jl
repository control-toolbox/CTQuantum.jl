# T5, full set: the derivatives with respect to (u, v)
# against central differences (relative error ≤ 1e-6) on B1 and B3, with a
# nonlinear coefficient (B3 (a), (b)), a variable in the drift (B3 (c)), the time
# scaling (a_k = v_1 ã_k), an internal point constraint (τ < t_f), the dense layout
# and a mixed block of grouping = :support (drift terms in a block exponentiated per interval),
# and the best layout with L ≥ 2. check_T5 is defined in t05_gradient.jl.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, Propagator, analyze_layers
import Main.TestModels as B


"""Index of the cheapest candidate with L ≥ 2 that has a block holding drift and control terms."""
function mixed_L2(model; grouping = :support)
    an = analyze_layers(model; grouping)
    mixed(c) = any(b -> !b.drift && any(k -> model.terms[k].drift, b.terms), Iterators.flatten(c.classes))
    ix = [i for i in eachindex(an.candidates) if an.candidates[i].L >= 2 && mixed(an.candidates[i])]
    return ix[argmin([an.candidates[i].per_interval for i in ix])]
end

@testset "T5, slow" begin
    @testset "B1 ($label)" for (label, layout) in (("dense, the selected layout", :dense), ("best L ≥ 2", :L2))
        model = B.b1()
        check_T5("B1 $label", model; layout = layout === :L2 ? best_L2(analyze_layers(model)) : layout)
    end
    @testset "B1, mixed block of grouping = :support" begin
        model = B.b1()
        check_T5("B1 mixed block", model; layout = mixed_L2(model), grouping = :support)
    end
    @testset "B3 ($variant), $label" for variant in (:a, :b, :c), (label, layout) in (("selected", :auto), ("best L ≥ 2", :L2))
        model = B.b3(variant)
        v = variant === :c ? [0.4, 0.7] : Float64[]
        check_T5("B3 ($variant) $label", model; v, layout = layout === :L2 ? best_L2(analyze_layers(model)) : layout)
    end
    @testset "time scaling on B3 (c), internal point, $label" for (label, layout) in (("selected", :auto), ("best L ≥ 2", :L2))
        model = B.time_scaled(B.b3(:c))
        check_T5("time-scaled B3 (c) $label", model; v = [1.3, 0.4, 0.7], N = 6, tf = 3.0, points = [pc(1.0)],
                 instants = [6, 2], layout = layout === :L2 ? best_L2(analyze_layers(model)) : layout)
    end
    @testset "B1, s = 2, merged across intervals" begin
        model = B.b1()
        check_T5("B1 s = 2", model; substeps = 2, layout = best_L2(analyze_layers(model)))
    end
end
