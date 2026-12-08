# quOC.jl

Quantum optimal control by direct shooting on the unitary group, on CPU and GPU, in Julia.

quOC.jl computes piecewise constant controls $u$ and parameters $v$ that minimise a final cost, for instance a gate infidelity, for a closed quantum system

$$
\dot q(t) = -i\thinspace H\big(u(t), v\big)\thinspace q(t), \qquad H(u, v) = \sum_{k=1}^{K} a_k(u, v)\thinspace P_k,
$$

where each $P_k$ acts on one or two sites and the coefficients $a_k$ are smooth functions of $(u, v)$, possibly nonlinear. Bounds on $u$ and $v$, constraints on each interval and constraints on the state at given times are allowed.

- **Direct shooting:** the unknowns of the optimisation problem are $u$ and $v$ only, not the state.
- **Splitting:** the state is propagated by products of small gates (by default the composition of order 4 of [Blanes and Moan](https://doi.org/10.1016/S0377-0427(01)00492-7)), so it stays unitary and the full Hamiltonian is never formed. Each result is checked against a more accurate propagation, and the time step is refined if needed.
- **Exact gradients** of the discretised problem, by a hand-written adjoint.
- **Solvers:** MadNLP or Ipopt, on the CPU. The propagation runs on the CPU or on an NVIDIA GPU.

## Installation

quOC.jl needs Julia 1.10 or later and is not registered yet. One of its dependencies, [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl), is in the registry of control-toolbox, to be added once. From a clone of this repository:

```sh
julia -e 'using Pkg; Pkg.Registry.add([RegistrySpec(name = "General"), RegistrySpec(url = "https://github.com/control-toolbox/ct-registry")])'
julia --project -e 'using Pkg; Pkg.instantiate()'
```

quOC.jl requires MadNLP 0.11.0 exactly, so it cannot be installed in the same environment as a package that needs MadNLP 0.10, such as OptimalControl.jl today.

## Example

A CNOT gate on two coupled qubits, with two bounded controls on each:

```julia
using quOC

X, Y, Z = spin_ops(2)                                  # Pauli matrices / 2
terms = [Term([1, 2], kron(Z, Z), true),               # sites, matrix, true for a term without control
         Term([1], X, false), Term([1], Y, false),
         Term([2], X, false), Term([2], Y, false)]
model = quHamiltonian([2, 2], terms, (u, v) -> [1.0, u[1], u[2], u[3], u[4]]; m = 4, q = 0)      # 4 controls, no parameter

CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
prob = quProblem(model; N = 50, tf = 10.0, g = GateInfidelity(CNOT), ulo = fill(-1.0, 4), uup = fill(1.0, 4))

r = solve(prob)
r.status, r.g                                          # the status and the infidelity; r.u has the controls
```

With `using CUDA`, `solve(prob; device = :gpu)` runs the propagation on the GPU, which pays off from a dimension of about 50 to 100. The GPU code is tested on the A100 and the H100, with the CUDA 13.0 runtime.

- `examples/cnot.jl`: the same gate with a parameter and constraints.
- `examples/tutorial.jl`: a longer tour, with minimum time, a larger chain and the options.
- `?quOC.SolveOptions` describes the options of `solve`, and `option_table()` gives them as data. `autotune(prob; device = :cpu)` shows those it would choose for a problem, and why.

## Limits

The Hamiltonian does not depend explicitly on time, the time grid is uniform, the cost is a final cost, the system is closed, the terms act on at most two sites, and the computations are in double precision.

## Benchmarks

`bench/` has the benchmark problems and the dataset of all recorded runs: see [bench/README.md](bench/README.md).

## Tests

```sh
julia --project -e 'using Pkg; Pkg.test()'                               # about 15 minutes
QUOC_TEST_GROUP=all julia --project -e 'using Pkg; Pkg.test()'           # with the slow tests
julia --project=test/gpu test/gpu/runtests_gpu.jl                        # Julia 1.13, on an A100 or later
```

## Licence

MIT, see [LICENSE](LICENSE).
