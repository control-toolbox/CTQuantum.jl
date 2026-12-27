# The internal names of quOC that the tests use. They are not exported.
using quOC: Term, quHamiltonian, spin_ops, ladder, analyze_layers, LayerAnalysis, PointCondition, quProblem, GateFunctional,
            StateTransfer, Population, gradient_check, quNLPModel, solve_problem
# The solvers, which the user loads, and the extensions of quOC that call them
import MadNLP, NLPModelsIpopt
# The derivatives of the functions of the state written by the user
import Mooncake
isdefined(Main, :MadNLPExt) || (const MadNLPExt = Base.get_extension(quOC, :quOCMadNLPExt))
# The models of the tests, once: several files include this one
isdefined(Main, :TestModels) || include("models.jl")
