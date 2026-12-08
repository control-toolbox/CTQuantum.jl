```@raw html
---
layout: home

hero:
  name: quOC.jl
  text: Quantum optimal control in Julia
  tagline: Write the quantum system as on paper, and compute controls that reach a gate or a state, on CPU and GPU.
  image:
    light: /logo.svg
    dark: /logo-dark.svg
    alt: quOC.jl logo
  actions:
    - theme: brand
      text: Get started
      link: /getting-started/installation
    - theme: alt
      text: Examples
      link: /examples/gallery
    - theme: alt
      text: GitHub
      link: https://github.com/control-toolbox/quOC.jl

features:
  - title: Close to the mathematics
    details: Sites, operators, Hamiltonian, constraints and cost are written with the <code>@def</code> macro of OptimalControlModels.jl.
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

A CNOT gate on two coupled qubits, with two bounded controls on each:

```@example main
using quOC

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
qu = @def begin
    t ∈ [0, 10], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * U(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    gate_infidelity(U(10), CNOT) → min
end

r = solve(qu; N = 50)
(r.converged, r.g)
```

The controls are in `r.u`, one row per control and one column per interval of the grid `r.t`:

```@example main
using Plots
plot(r.t, [r.u r.u[:, end]]'; seriestype = :steppost, label = ["u₁" "u₂" "u₃" "u₄"], xlabel = "t")
```

## Where to go next

| Page | What's there |
| :--- | :--- |
| [Tutorial](@ref tutorial) | A first gate, how to check it, constraints, minimum time, a larger chain. |
| [Examples](@ref examples-gallery) | Six complete problems, with their results on a GPU. |
| [Defining a problem](@ref problem) | All that can be written in a model for quOC.jl, and what cannot. |
| [Solve](@ref solve-overview) | How `solve` works, [all its options](@ref solve-options), the [GPU](@ref solve-gpu), [what to do when it fails](@ref solve-failures), and [how to call it from an agent](@ref solve-agents). |
| [Reference](@ref method) | The method in short, and the [API](@ref api). |
