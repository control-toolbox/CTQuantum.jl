"""Quantum optimal control by direct shooting on the unitary group."""
module quOC

using LinearAlgebra, Random
import OptimalControlModels

include("model.jl")
include("functionals.jl")
include("problem.jl")
include("exact.jl")
include("layers/Layers.jl")
include("gates.jl")
include("apply.jl")
include("pass.jl")
include("kernels/ka2a.jl")
include("backward.jl")
include("kernels/ka2a_bwd.jl")
include("contract.jl")
include("chainrule.jl")
include("gradcheck.jl")
include("nlp.jl")
include("options.jl")
include("result.jl")
include("solve.jl")
include("record.jl")
include("Benchmarks.jl")

using .Layers: analyze_layers, LayerAnalysis

export Term, quHamiltonian, spin_ops, ladder, analyze_layers, LayerAnalysis
export PointConstraint, quProblem, propagate_exact, propagate
export GateInfidelity, StateTransfer, Population, gradient_check, quNLPModel, solve, SolveResult, ResolvedOptions
export gpu_available, autotune, option_table, solver_reserved_options

end
