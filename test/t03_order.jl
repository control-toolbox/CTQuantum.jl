# T3 (fast part): order of the default composition, Blanes-Moan-4,
# on B0 and B1 with the layout forced to the best L >= 2
# candidate and to the standard layout. The full T3, with BM6, Yoshida and
# the order-2 check of Strang, is in t03_order_slow.jl.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, propagate, propagate_exact, analyze_layers
import Main.TestModels as B

@testset "T3 order, BM4, the default ($name, $lname)" for (name, model) in (("B0", B.b0()), ("B1", B.b1())),
                                                  lname in ("best L >= 2", "standard")
    an = analyze_layers(model)
    layout = lname == "standard" ? :standard : best_L2(an)
    s, errs = t3_errors(model; N = 10, tf = 5.0, layout, composition = CTQuantum.DEFAULT_COMPOSITION)
    keep = errs .> 1e-11
    @info "T3 $name, $lname, BM4" s errs
    @test count(keep) >= 2
    @test abs(fitted_order(s[keep], errs[keep]) - CTQuantum.composition_order(CTQuantum.DEFAULT_COMPOSITION)) <= 0.3
end
