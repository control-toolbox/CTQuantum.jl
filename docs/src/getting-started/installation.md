# [Installation](@id quoc-installation)

quOC is a submodule of [OptimalControl.jl](https://github.com/control-toolbox/OptimalControl.jl), for quantum control. The package [CTQuantum.jl](https://github.com/control-toolbox/CTQuantum.jl) is the vehicle of this integration: it has the code of quOC, and it is installed with OptimalControl.jl. Julia 1.10 or later is needed:

```julia
using Pkg
Pkg.add(["OptimalControl", "MadNLP"])     # MadNLP is the default solver
using OptimalControl.quOC, MadNLP
```

This is enough to write a problem and to solve it: the names of OptimalControlModels.jl are exported again by quOC.

The solvers are packages of their own, to be added and loaded: MadNLP for `solver = :madnlp`, the default, and NLPModelsIpopt for `solver = :ipopt`. If the solver is not loaded, `solve` stops with an error that names the package. `autotune` and `propagate` need no solver.

The derivatives of `gate_infidelity`, `transfer_infidelity` and `expectation` are part of quOC. Any other cost, the final time (`tf → min`) and an infidelity to maximise included, and any other constraint on the state need Mooncake.jl, also to be added and loaded: `using OptimalControl.quOC, MadNLP, Mooncake`. `solve` asks for it when it is missing.

!!! warning "MadNLP 0.11 or 0.12"
    quOC works with MadNLP 0.11.0 or 0.12.0. It cannot be installed in the same environment as a package that needs MadNLP 0.10.

## With a GPU

The propagation can run on an NVIDIA GPU. CUDA.jl is a package of its own, to be added and loaded:

```julia
Pkg.add("CUDA")
using OptimalControl.quOC, MadNLP, CUDA
gpu_available()             # true when `device = :gpu` can be used
```

The code is tested on the A100 and on the H100, with the CUDA 13.0 runtime and Julia 1.13. See [GPU](@ref quoc-solve-gpu).

## Threads

On the CPU, the columns of a gate are shared among the threads of Julia. Start it with several, for instance `julia -t 16`.
