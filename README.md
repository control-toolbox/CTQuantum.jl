# CTQuantum.jl

CTQuantum.jl is the vehicle for the integration of **quOC**, quantum optimal control in Julia, into [OptimalControl.jl](https://github.com/control-toolbox/OptimalControl.jl): this package has the code of quOC, which is used as a submodule, with `using OptimalControl.quOC`. It is part of the [control-toolbox ecosystem](https://github.com/control-toolbox), and it solves the quantum optimal control problems written with [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl).

| **Category** | **Badge** |
|:----------------------|:----------|
| **Documentation** | [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://control-toolbox.org/CTQuantum.jl/stable/) [![Dev](https://img.shields.io/badge/docs-dev-8A2BE2.svg)](https://control-toolbox.org/CTQuantum.jl/dev/) |
| **CI / Build** | [![Build Status](https://github.com/control-toolbox/CTQuantum.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/control-toolbox/CTQuantum.jl/actions/workflows/CI.yml?query=branch%3Amain) |
| **Citation** | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25828865.svg)](https://doi.org/10.5281/zenodo.25828865) |
| **License** | [![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/control-toolbox/CTQuantum.jl/blob/main/LICENSE) |

## About control-toolbox

The **control-toolbox** ecosystem ([control-toolbox.org](https://control-toolbox.org)) brings together [Julia](https://julialang.org) packages for mathematical control and its applications. Its root package, [OptimalControl.jl](https://github.com/control-toolbox/OptimalControl.jl), models and solves optimal control problems defined by ordinary differential equations. [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl) holds the models of the ecosystem, among them the quantum models of its submodule `OptimalControlModels.Quantum`, and quOC is the solver of the ecosystem for these quantum models.

## About quOC

Quantum optimal control by direct shooting on the unitary group, on CPU and GPU, in Julia.

quOC computes piecewise constant controls $u$ and parameters $v$ that minimise a final cost, for instance a gate infidelity, for a closed quantum system

$$
\dot q(t) = -i\thinspace H\big(u(t), v\big)\thinspace q(t), \qquad H(u, v) = \sum_{k=1}^{K} a_k(u, v)\thinspace P_k,
$$

where each $P_k$ acts on one or two sites and the coefficients $a_k$ are smooth functions of $(u, v)$, possibly nonlinear. Bounds on $u$ and $v$, constraints on each interval and constraints on the state at given times are allowed.

- **Direct shooting:** the unknowns of the optimisation problem are $u$ and $v$ only, not the state.
- **Splitting:** the state is propagated by products of small gates (by default the composition of order 4 of [Blanes and Moan](https://doi.org/10.1016/S0377-0427(01)00492-7)), so it stays unitary and the full Hamiltonian is never formed. Each result is checked against a more accurate propagation, and the time step is refined if needed.
- **Exact gradients** of the discretised problem, by a hand-written adjoint. A cost of one's own, or a minimum time, also needs `using Mooncake`.
- **Solvers:** MadNLP or Ipopt, on the CPU, loaded with `using MadNLP` or `using NLPModelsIpopt`. The propagation runs on the CPU or on an NVIDIA GPU.

## Installation

quOC is installed with OptimalControl.jl, and needs Julia 1.10 or later:

```julia
using Pkg
Pkg.add(["OptimalControl", "MadNLP"])
```

MadNLP is the default solver; Ipopt comes with NLPModelsIpopt. They are packages of their own, to be loaded with quOC, which works with MadNLP 0.11.0 or 0.12.0.

## Example

A CNOT gate on two coupled qubits, with two bounded controls on each:

```julia
using OptimalControl.quOC, MadNLP

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
qu = @def begin
    t ∈ [0, 10], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators               # Pauli matrices / 2
    q̇(t) == -im * (Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    gate_infidelity(q(10), CNOT) → min
end

sol = solve(qu; N = 50)                                # 50 intervals
status(sol), objective(sol)                            # the status and the infidelity
control(sol)(1.5), state(sol)(1.5)                     # the controls and the state are functions of the time
```

The problem is written with [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl), whose names quOC exports again, and the result is a `Solution` of that package: `costate(sol)` and `multiplier(sol, label)` are there too.

With `using CUDA`, `solve(qu; device = :gpu)` runs the propagation on the GPU, which pays off from a dimension of about 50 to 100. The GPU code is tested on the A100 and the H100, with the CUDA 13.0 runtime.

- `examples/cnot.jl`: the same gate with a parameter and constraints. The scripts of `examples/` run in their own environment: `julia --project=examples -e 'using Pkg; Pkg.instantiate()'`, then `julia --project=examples examples/cnot.jl` (Julia 1.11 or later).
- `examples/tutorial.jl`: a longer tour, with minimum time, a larger chain and the options.
- `?quOC.SolveOptions` describes the options of `solve`, and `option_table()` gives them as data. `autotune(qu; device = :cpu)` shows those it would choose for a problem, and why.

## Limits

The Hamiltonian does not depend explicitly on time, the time grid is uniform, the cost is a final cost, the system is closed, the terms act on at most two sites, and the computations are in double precision.

## Tests

```sh
julia --project -e 'using Pkg; Pkg.test()'                               # 25 to 45 minutes
QUOC_TEST_GROUP=all julia --project -e 'using Pkg; Pkg.test()'           # with the slow tests
julia --project=test/gpu test/gpu/runtests_gpu.jl                        # Julia 1.13, on an A100 or later
julia --project=test/makie test/makie/runtests_makie.jl                  # the plots with Makie
```

The code, the tests and the documentation are written with substantial AI assistance (Claude Code), and are reviewed and tested by the maintainer. The gradients are tested against finite differences and automatic differentiation, the propagation against a dense exact one, and the GPU kernels against the CPU.

## Reference

The method and its implementation are described in detail in:

> Caillau, J.-B., & Tinoco, D. (2026). *quOC: optimal control of quantum gates* (Version 0.1). Zenodo. [https://doi.org/10.5281/zenodo.25828865](https://doi.org/10.5281/zenodo.25828865)

Please cite it if you use quOC in your work:

```bibtex
@unpublished{caillau2026quoc,
  author = {Caillau, Jean-Baptiste and Tinoco, David},
  title  = {{quOC}: optimal control of quantum gates},
  year   = {2026},
  note   = {Preprint, version 0.1, Zenodo},
  doi    = {10.5281/zenodo.25828865},
  url    = {https://doi.org/10.5281/zenodo.25828865}
}
```

## Acknowledgements

quOC relies on the solvers [MadNLP.jl](https://github.com/madsuite-org/MadNLP.jl) and [Ipopt](https://github.com/coin-or/Ipopt), the latter through [NLPModelsIpopt.jl](https://github.com/JuliaSmoothOptimizers/NLPModelsIpopt.jl).

This work has received financial support from:

- the CNRS, through the project [conv](https://github.com/ljad-cnrs/conv-project) (control of NV centers) of the MITI interdisciplinary programs;
- the [FACCTS](https://fcc.uchicago.edu/faccts/) program (France and Chicago Collaborating in the Sciences) of the University of Chicago, through the project *Detecting Sparsity Patterns in Tapenade for Optimal Quantum Control Applications*.

The tests and the examples are run on Azzurra, the cluster of Université Côte d’Azur.[^azzurra]

[^azzurra]: This work was supported by the French government through the France 2030 investment plan managed by the National Research Agency (ANR), as part of the Initiative of Excellence Université Côte d’Azur under reference number ANR-15-IDEX-01. The authors are grateful to the Université Côte d’Azur’s Center for High-Performance Computing (OPAL infrastructure) for providing resources and support.

## Licence

MIT, see [LICENSE](LICENSE).
