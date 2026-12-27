# T3: order of the compositions on an NV model (B1, n = 12)
# and a chain (B5(a), p = 4), with the layout forced to the best L >= 2 candidate
# and with the standard layout, s = 1, 2, 4, 8, random controls. BM4 (the default) and
# Yoshida: slope 4 ± 0.3, BM6: 6 ± 0.3, over the s where the error is above 1e-11. Strang,
# the only place it is used (the order-2 check): slope 2 ± 0.1. The errors of both layouts
# are recorded (@info).

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, propagate, propagate_exact, analyze_layers
import Main.TestModels as B

@testset "T3 order ($name, $lname, $comp)" for (name, model) in (("B1", B.b1()), ("B5(a) p=4", B.b5a(4))),
                                              lname in ("best L >= 2", "standard"), comp in (:bm6, :bm4, :yoshida, :strang)
    an = analyze_layers(model)
    layout = lname == "standard" ? :standard : best_L2(an)
    s, errs = t3_errors(model; N = 10, tf = 5.0, layout, composition = comp)
    @info "T3 $name, $lname, $comp" s errs
    if comp !== :strang
        keep = errs .> 1e-11
        @test count(keep) >= 2
        @test abs(fitted_order(s[keep], errs[keep]) - CTQuantum.composition_order(comp)) <= 0.3
    else
        @test abs(fitted_order(s, errs) - 2) <= 0.1
    end
end
