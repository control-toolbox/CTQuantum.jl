# The options page, made from option_table() for the documentation, and solver_reserved_options.
using CTQuantum, Test

@testset "the options page" begin
    page = CTQuantum._options_page()
    @test all(s -> occursin("| `$(s.name)` |", page) && occursin("### `$(s.name)`\n", page), option_table())
end

@testset "solver_reserved_options" begin
    for (s, d) in ((:madnlp, CTQuantum.MADNLP_SET_BY_QUOC), (:ipopt, CTQuantum.IPOPT_SET_BY_QUOC))
        r = solver_reserved_options(s)
        @test r == d && r !== d                                    # a copy of the table the checks use
        for k in keys(r)                                          # every reserved key is refused
            kw = s === :madnlp ? (; madnlp_options = NamedTuple{(k,)}((1,))) : (; solver = :ipopt, ipopt_options = NamedTuple{(k,)}((1,)))
            e = try CTQuantum.solve_options(; kw...) catch err; err end
            @test e isa ArgumentError && occursin("`$k` is set by CTQuantum", e.msg)   # the passthrough refusal itself
        end
    end
    @test_throws ArgumentError solver_reserved_options(:knitro)
    @test CTQuantum.solve_options(; madnlp_options = (; bound_push = 1e-3)) isa CTQuantum.SolveOptions
    @test CTQuantum.solve_options(; solver = :ipopt, ipopt_options = (; mu_strategy = "adaptive")) isa CTQuantum.SolveOptions
end
