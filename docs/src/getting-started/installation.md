# [Installation](@id installation)

quOC.jl needs Julia 1.10 or later. It is not registered yet, and one of its dependencies, [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl), is in the registry of control-toolbox, to be added once:

```julia
using Pkg
Pkg.Registry.add([RegistrySpec(name = "General"), RegistrySpec(url = "https://github.com/control-toolbox/ct-registry")])
Pkg.add(url = "https://github.com/control-toolbox/quOC.jl")
```

`using quOC` is then enough to write a problem and to solve it: the names of OptimalControlModels.jl are exported again, and the solvers MadNLP and Ipopt are installed with the package.

!!! warning "MadNLP 0.11 or 0.12"
    quOC.jl requires MadNLP 0.11.0 or 0.12.0. It cannot be installed in the same environment as a package that needs MadNLP 0.10, such as OptimalControl.jl today.

## With a GPU

The propagation can run on an NVIDIA GPU. CUDA.jl is a package of its own, to be added and loaded:

```julia
Pkg.add("CUDA")
using quOC, CUDA
gpu_available()             # true when `device = :gpu` can be used
```

The code is tested on the A100 and on the H100, with the CUDA 13.0 runtime and Julia 1.13. See [GPU](@ref solve-gpu).

## Threads

On the CPU, the columns of a gate are shared among the threads of Julia. Start it with several, for instance `julia -t 16`.
