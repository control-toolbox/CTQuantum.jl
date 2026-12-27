# T2, selection clauses (fast part): the fixtures of t02_layers.jl run again with the measured
# error (Yoshida, s = 1, step 0.5, 10 intervals, 8 random columns). B4 at
# p = 9 and B5(a) at p = 8, 10 are in t02_selection_slow.jl.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, analyze_layers, initial_states, Propagator, measured_errors
import Main.TestModels as B

@testset "T2 selection ($name)" for (name, model, columns) in
        (("B0", B.b0(), :all), ("B1", B.b1(), :all), ("B1, one column", B.b1(), [1]),
         ("B4 p=6", B.b4(6), :all), ("B5(a) p=4", B.b5a(4), :all), ("B5(a) p=4, one column", B.b5a(4), [1]),
         ("B5(a) p=6", B.b5a(6), :all))
    an = check_selection(name, model; columns)
    # B4: a winner other than the absorbed L = 2 layout is recorded, not asserted
    if startswith(name, "B4")
        c = an.candidates[an.selected]
        @info "B4 winner is the absorbed L = 2 layout: $(c.L == 2 && c.family.absorption)"
    end
end

# with a time scaling whose reference point is v_1 = 0, every coefficient vanishes
# where the error is measured; the tie-break warns and selects the cheapest candidate
@testset "measured errors at rounding level (time scaling, v_1 = 0)" begin
    model = B.time_scaled(B.b5a(6))
    prob = quProblem(model; N = 4, tf = 1.0, g = (v, Q) -> 0.0, columns = [1], vlo = [0.0], vup = [Inf])
    P = @test_logs (:warn, r"tie-break") match_mode = :any Propagator(prob; substeps = 1)
    an = P.analysis
    @test an.tiebreak === :measured && maximum(an.errors) <= 1e-12
    @test an.candidates[an.selected].per_interval == minimum(an.candidates[i].per_interval for i in an.near_minimum)
end
