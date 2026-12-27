"""Quantum optimal control by direct shooting on the unitary group. `quOC` is another name of this module."""
module CTQuantum

using LinearAlgebra, Random
import OptimalControlModels as OCM
import OptimalControlModels.Quantum as OCMQuantum

# The modeller: the names exported by OptimalControlModels and by its module Quantum are exported again, so that
# `using CTQuantum` is enough to write a model and solve it.
_exported(M) = @static isdefined(Base, :isexported) ? filter(n -> Base.isexported(M, n), names(M)) : names(M)
for M in (OCM, OCMQuantum), n in _exported(M)
    n === nameof(M) && continue
    @eval import $(fullname(M)...): $n
    @eval export $n
end

include("model.jl")
include("functionals.jl")
include("problem.jl")
include("ocm.jl")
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
include("trajectory.jl")
include("solution.jl")
include("interface.jl")

using .Layers: analyze_layers, LayerAnalysis

export solve, autotune, propagate, propagate_exact, option_table, solver_reserved_options, gpu_available
export ResolvedOptions

"""
    quOC

The short name of `CTQuantum`: `quOC.SolveOptions` is `CTQuantum.SolveOptions`.
"""
const quOC = CTQuantum
export quOC

end
