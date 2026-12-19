# The internal names of quOC that the tests use. They are not exported.
using quOC: Term, quHamiltonian, spin_ops, ladder, analyze_layers, LayerAnalysis, PointCondition, quProblem, GateFunctional,
            StateTransfer, Population, gradient_check, quNLPModel, solve_problem
# The models of the tests, once: several files include this one
isdefined(Main, :TestModels) || include("models.jl")
