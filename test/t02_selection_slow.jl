# T2, selection clauses (slow part): B4 at p = 9 and B5(a) at p = 8, 10, with the
# measured error (n ≤ dense_max_verify = 1024).

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, analyze_layers, initial_states, Propagator, measured_errors
import Main.TestModels as B

@testset "T2 selection ($name)" for (name, model) in (("B4 p=9", B.b4(9)), ("B5(a) p=8", B.b5a(8)), ("B5(a) p=10", B.b5a(10)))
    an = check_selection(name, model)
    if startswith(name, "B4")
        c = an.candidates[an.selected]
        @info "B4 winner is the absorbed L = 2 layout: $(c.L == 2 && c.family.absorption)"
    end
end
