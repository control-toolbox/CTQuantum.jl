```@raw html
---
layout: home

hero:
  name: quOC
  text: Quantum optimal control in Julia
  tagline: Part of the OptimalControl.jl ecosystem of control-toolbox. Write the quantum system as on paper with OptimalControlModels.jl, and compute its controls with the interior point solvers MadNLP and Ipopt, on CPU and GPU.
  actions:
    - theme: brand
      text: Get started
      link: /getting-started/installation
    - theme: alt
      text: Examples
      link: /examples/gallery
    - theme: alt
      text: GitHub
      link: https://github.com/control-toolbox/CTQuantum.jl
    - theme: alt
      text: control-toolbox
      link: https://control-toolbox.org

features:
  - title: Modelling with OptimalControlModels.jl
    details: quOC solves the quantum models of OptimalControlModels.jl, of the control-toolbox ecosystem, written with the same <code>@def</code> syntax as every optimal control problem of the ecosystem.
    link: https://github.com/control-toolbox/OptimalControlModels.jl
  - title: State-of-the-art solvers
    details: The optimisation is done by MadNLP or Ipopt, interior point solvers for large nonlinear problems, with the gradient computed exactly by an adjoint.
    link: /method#Optimisation
  - title: A modeller for quantum control
    details: Sites, operators, Hamiltonian, constraints and cost are written as formulas, with the <code>@def</code> macro of OptimalControlModels.Quantum.
    link: /problem
  - title: Constraints
    details: Bounds and nonlinear constraints on the controls, constraints on the state at given times, parameters, free final time.
    link: /problem#Constraints
  - title: Results that are checked
    details: Each solution is propagated again with more accuracy, and the integration is refined when needed.
    link: /solve/overview
  - title: GPU
    details: The same call, with <code>device = :gpu</code>, for systems of dimension 50 and above.
    link: /solve/gpu
  - title: Every option documented
    details: One description per option, with its values and when to change it, also available as data.
    link: /solve/options
  - title: Ready for agents
    details: A model, one function, explicit statuses, and a page on how to call it from a program.
    link: /solve/agents
---
```

## Basic usage

quOC relies on [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl) for the modelling, and on the interior point solvers [MadNLP](https://github.com/MadNLP/MadNLP.jl) and [Ipopt](https://github.com/coin-or/Ipopt) for the optimisation. The problem is a *model*, written with `@def` from [OptimalControlModels.Quantum](@ref quoc-problem): the sites, the operators, the Hamiltonian, the constraints and the cost, as on paper. Here, a CNOT gate on two coupled qubits, where the amplitude of the two controls of each qubit is limited:

```@example main
using OptimalControl.quOC, MadNLP

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
qu = @def begin
    t ∈ [0, 10], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    H = Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂
    q̇(t) == -im * H * q(t)
    u₁(t)^2 + u₂(t)^2 ≤ 1, disk₁
    u₃(t)^2 + u₄(t)^2 ≤ 1, disk₂
    gate_infidelity(q(10), CNOT) → min
end
```

No matrix of the whole system is written, nor formed: `Z₁*Z₂` is a term on two sites, and `solve` uses this structure.

```@example main
sol = solve(qu; N = 50, display = false)
```

The result is a *solution*, whose controls, state and costate are functions of the time:

```@example main
using Plots
t = time_grid(sol)
plot(t, control(sol)(t)'; seriestype = :steppost, label = ["u₁" "u₂" "u₃" "u₄"], xlabel = "t")
```

## Where to go next

| Page | What's there |
| :--- | :--- |
| [Tutorial](@ref quoc-tutorial) | A first gate, how to check it, constraints, minimum time, a larger chain. |
| [Examples](@ref quoc-examples-gallery) | Complete problems: gates, states, an energy, a minimum time, with their results on a GPU. |
| [Defining a problem](@ref quoc-problem) | All that can be written in a model for quOC, and what cannot. |
| [Solve](@ref quoc-solve-overview) | How `solve` works, [the solution](@ref quoc-solve-solution) it returns, [all its options](@ref quoc-solve-options), the [GPU](@ref quoc-solve-gpu), [what to do when it fails](@ref quoc-solve-failures), and [how to call it from an agent](@ref quoc-solve-agents). |
| [Reference](@ref quoc-method) | The method in short, and the [API](@ref quoc-api). |

## Reference

The method and its implementation are described in detail in:

> Caillau, J.-B., & Tinoco, D. (2026). *quOC: optimal control of quantum gates* (Version 0). Zenodo. [https://doi.org/10.5281/zenodo.25815401](https://doi.org/10.5281/zenodo.25815401)

Please cite it if you use quOC in your work:

```bibtex
@unpublished{caillau2026quoc,
  author = {Caillau, Jean-Baptiste and Tinoco, David},
  title  = {{quOC}: optimal control of quantum gates},
  year   = {2026},
  note   = {Preprint, version 0, Zenodo},
  doi    = {10.5281/zenodo.25815401},
  url    = {https://doi.org/10.5281/zenodo.25815401}
}
```

## Acknowledgements

quOC relies on the solvers [MadNLP.jl](https://github.com/madsuite-org/MadNLP.jl) and [Ipopt](https://github.com/coin-or/Ipopt), the latter through [NLPModelsIpopt.jl](https://github.com/JuliaSmoothOptimizers/NLPModelsIpopt.jl).

This work has received financial support from:

- the CNRS, through the project [conv](https://github.com/ljad-cnrs/conv-project) (control of NV centers) of the MITI interdisciplinary programs;
- the [FACCTS](https://fcc.uchicago.edu/faccts/) program (France and Chicago Collaborating in the Sciences) of the University of Chicago, through the project *Detecting Sparsity Patterns in Tapenade for Optimal Quantum Control Applications*.

The tests and the examples are run on Azzurra, the cluster of Université Côte d’Azur.[^azzurra]

[^azzurra]: This work was supported by the French government through the France 2030 investment plan managed by the National Research Agency (ANR), as part of the Initiative of Excellence Université Côte d’Azur under reference number ANR-15-IDEX-01. The authors are grateful to the Université Côte d’Azur’s Center for High-Performance Computing (OPAL infrastructure) for providing resources and support.
