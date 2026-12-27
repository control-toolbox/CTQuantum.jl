# The reset of MadNLP's L-BFGS diagonal (option lbfgs_reset, madsuite-org/MadNLP.jl#751), fast group.
# MadNLP skips an update without curvature (sᵀy < √ε ‖s‖ ‖y‖), and after two skips empties its memory but keeps the last
# diagonal; with constraints every later pair can be skipped, and the solve goes on with that fixed step until max_iter.
# `lbfgs_reset = :auto` (the default) sets the diagonal to 1 when the memory is empty. Case: a small gate with
# constraints (that of t18_solution.jl), N = 20, where the default without the reset ends at max_iter at g = 0.78
# against the minimum 0.4229.

module LBFGSResetTests

using CTQuantum, Test
import CTQuantum

# a gate, a variable with bounds and constraints of its own, a control with equal bounds and one without
gate() = @def begin
    δ ∈ R², variable
    t ∈ [0, 3], time
    U ∈ L(C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (δ₁*Z₁ + δ₂*X₁ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*Z₁ + 0.1*u₄(t)*Y₁) * U(t)
    [-0.5, -0.4, 0.2] ≤ u[1:3](t) ≤ [0.5, 0.4, 0.2], box
    -0.1 ≤ δ₁ ≤ 0.1, detuning
    δ₁^2 + δ₂^2 ≤ 0.01, disk
    u₄(t) - 0.5*u₁(t) == 0, tied
    δ₁ - 2*δ₂ == 0.05, line
    gate_infidelity(U(3), [0 1; 1 0]) → min
end

@testset "T12j lbfgs_reset" begin
    @test CTQuantum.solve_options().lbfgs_reset === :auto
    @test CTQuantum.solve_options(lbfgs_reset = :none).lbfgs_reset === :none
    @test_throws ArgumentError CTQuantum.solve_options(lbfgs_reset = :always)

    prob = CTQuantum.convert_problem(gate(); N = 20)
    kw = (; threaded = false, tol = 1e-9)
    r = CTQuantum.solve_problem(prob; kw...)
    @info "T12j: constrained gate, N = 20, lbfgs_reset = :auto" r.status r.iterations r.g
    @test r.converged
    @test r.g ≈ 0.42289 atol = 1e-4
    @test r.options.lbfgs_reset === :auto && last(r.history).lbfgs_resets > 0
    # sentinel: without the reset MadNLP still freezes; when this fails, MadNLP has fixed madsuite-org/MadNLP.jl#751
    # (the diagonal kept by its reset) and the default :auto can be revisited
    r0 = CTQuantum.solve_problem(prob; kw..., lbfgs_reset = :none)
    @info "T12j: the same with lbfgs_reset = :none (MadNLP's own reset)" r0.status r0.g
    @test !r0.converged && r0.g > 0.5
    @test r0.options.rules.lbfgs_reset == "given" && last(r0.history).lbfgs_resets === nothing
    ri = CTQuantum.solve_problem(prob; kw..., solver = :ipopt, max_iter = 5)
    @test ri.options.lbfgs_reset === nothing && ri.options.rules.lbfgs_reset == "Ipopt: not used"
end

end
