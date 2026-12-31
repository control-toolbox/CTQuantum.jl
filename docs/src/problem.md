# [Defining a problem](@id quoc-problem)

quOC has no format of its own for a problem: it solves the quantum models of [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl), from its submodule `OptimalControlModels.Quantum`. The physics is written once, as formulas, and the model can be displayed, modified and inspected before it is solved. `using OptimalControl.quOC` gives all the names needed.

1. **Sites**, not one large space: `C³ ⊗ C² ⊗ C²` is a spin 1 and two qubits.
2. **Operators with a name and a site**: `Z₁*X₂`, `a[k]'*a[k]`, and sums over the sites. No Kronecker product is written.
3. **A Hamiltonian as on paper**: the modeller splits it into terms on one or two sites, and finds which ones are driven. `solve` works on these terms, and does not form the matrix of the whole system to propagate (only the operator of an `expectation` is a full matrix, and the optional `exact_check` of the result uses the full matrices).
4. **Costs and constraints as formulas**: infidelities, energies, times, limits on the amplitude of a drive.

This page has what is needed for `solve`; the documentation of the modeller has its whole syntax.

quOC solves, for a closed quantum system,

```math
\min_{u,\,v}\ g\bigl(v, q(t_f)\bigr), \qquad \dot q(t) = -i\,H\bigl(u(t), v\bigr)\,q(t), \quad q(t_0) = E, \qquad H(u, v) = \sum_{k=1}^{K} a_k(u, v)\,P_k,
```

where the controls ``u(t) \in \mathbf{R}^m`` are constant on each of ``N`` equal intervals, the variable ``v \in \mathbf{R}^q`` does not depend on the time, and each ``P_k`` acts on one or two sites.

## A complete model

```@example problem
using OptimalControl.quOC, MadNLP, Mooncake

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
J, Ω = 1.0, 1.0

qu = @def begin
    δ ∈ R, variable
    t ∈ [0, 10], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    H₀ = J*Z₁*Z₂ + δ*Z₂
    H = H₀ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂
    q̇(t) == -im * H * q(t)
    -Ω*ones(4) ≤ u(t) ≤ Ω*ones(4)
    -0.5 ≤ δ ≤ 0.5
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ Ω^2*ones(2), amplitudes
    gate_infidelity(q(10), CNOT) → min
end
```

Julia displays the model as it was understood, with the terms of the Hamiltonian and their sites. Read it before a long solve. `H₀` and `H` are only names for parts of a formula, and there can be as many as useful.

`g_target` is the infidelity needed: the solve stops there, with the status `:target`. Without it, the solver goes on to its own tolerance, which can take many more iterations, and the path it takes can change with the version of Julia (see the [tutorial](@ref quoc-tutorial)).

```@example problem
sol = solve(qu; N = 50, g_target = 1e-8, display = false)
(status(sol), objective(sol), variable(sol), maximum(infos(sol)[:constraints][:amplitudes]))
```

## Time, state, control, variable

| Line | Meaning |
| --- | --- |
| `t ∈ [0, 10], time` | Fixed times. They can be constants of the program, as `[0, T]`. |
| `t ∈ [0, tf], time` after `tf ∈ R, variable` | A free final time: see [below](@ref quoc-problem-free-time). |
| `q ∈ L(C² ⊗ C²), state` | A gate on two sites of dimension 2. It starts from the identity. |
| `q ∈ L(C^d), state` | The same, with the vector `d` of the dimensions of the sites. |
| `ψ ∈ C³ ⊗ C³, state` | A state, that is, a vector. Its initial value is needed: `ψ(0) == ...`. |
| `q ∈ (C^d)^k, state` | `k` states at once, the columns of a matrix, for instance a gate on a subspace. Their initial values are needed. |
| `u ∈ R⁴, control` | The controls, `u₁(t)`, ..., `u₄(t)`. With `u ∈ R^m`, also `u[i](t)`. |
| `v = (δ, φ) ∈ R², variable` | The parameters to optimise, constant in time. |

The basis is that of `kron(A₁, ..., A_p)`: the site 1 is the slowest index. Targets and initial states follow this order. The cost of a solve is proportional to the number of columns of the state: if only one state matters, do not ask for a gate.

## Hamiltonian

The names of the operators are declared first, then used with the index of a site, `Z₁` or `Z[k]`.

| Declaration | Operators |
| --- | --- |
| `(X, Y, Z) = spin_matrices, operators` | Spin operators of each site, of its own dimension: the Pauli matrices divided by 2 for a qubit |
| `a = ladder_matrix, operator` | The annihilation operator, truncated at the dimension of the site; `a[k]'` is its adjoint |
| `n = number, operator` | An operator of your own, here with `number(d) = ladder_matrix(d)'*ladder_matrix(d)`: any function of the dimension of the site that returns a matrix |
| `W = M, operator` | A matrix `M`, on one site, `W[a]`, or on two, `W[a, b]` |

1. Units: ``\hbar = 1``, so that the coefficients are angular frequencies. The Hamiltonian is given in the rotating frame, and does not depend explicitly on the time.
2. A term acts on one or two sites. `∑(... for k in 1:p)` writes sums, also of products on neighbouring sites.
3. The coefficients can be nonlinear in the controls and in the variable, as in `cos(u(t))*X₁` or `u₁(t)*u₂(t)*X₁`.
4. Terms whose coefficients do not contain the control are found by `@def`, and `solve` uses them to save time. With the functional interface, say it with `uses`.

## Cost

The cost is a function of the final state and of the variable, to minimise (`→ min`) or maximise (`→ max`).

| Cost | Value, with ``k`` columns | Use |
| --- | --- | --- |
| `gate_infidelity(q(tf), V)` | ``1 - \lvert\mathrm{Tr}(V^* q)\rvert^2 / k^2`` | A gate, up to a global phase |
| `gate_infidelity(q(tf), V; phase = :fixed)` | ``1 - \mathrm{Re}\,\mathrm{Tr}(V^* q) / k`` | A gate, with its phase |
| `transfer_infidelity(ψ(tf), φ)` | ``1 - \frac 1k \sum_c \lvert\langle\varphi_c, \psi_c\rangle\rvert^2`` | A state, or several |
| `expectation(ψ(tf), P)` | ``\frac 1k \sum_c \langle\psi_c, P\,\psi_c\rangle`` | A population, an energy. `P` is a matrix, or a formula with the operators of the model: `∑(Z[a]*Z[a+1] for a in 1:p-1)` |
| `tf` | the variable | Minimum time |
| any other expression | as written | Your own cost, which may depend on the variable |

The first four, to minimise, have derivatives written by hand. An infidelity to maximise and your own cost get theirs from automatic differentiation: it works on the CPU and on the GPU, but the evaluation of the cost itself is on the CPU.

For instance, to split the population of two qubits equally between ``|01\rangle`` and ``|10\rangle``, whatever the phases, write the cost with the entries of the state:

```@example problem
split = @def begin
    t ∈ [0, 6], time
    ψ ∈ C² ⊗ C², state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    ψ(0) == [1, 0, 0, 0]
    ψ̇(t) == -im * (Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * ψ(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    (abs2(ψ₂(6)) - 0.5)^2 + (abs2(ψ₃(6)) - 0.5)^2 → min
end
sol = solve(split; N = 60, display = false)
(successful(sol), objective(sol), abs2.(propagate_exact(sol).q[end]))
```

Its gradient comes from [Mooncake.jl](https://github.com/chalk-lab/Mooncake.jl), to be loaded with `using Mooncake`. It is the default of the option `functional_backend`, which takes any backend of [ADTypes.jl](https://github.com/SciML/ADTypes.jl): `functional_backend = AutoForwardDiff()`, after `using ADTypes, ForwardDiff`, compiles much faster on a small cost (seconds instead of minutes for the first solve above). The cost must be written with functions that the backend can differentiate.

The columns of a target must have norm 1 up to rounding. After a long computation, divide them by their norm: `V = V ./ norm.(eachcol(V))'` (this also works for a matrix of integers, where `./=` does not).

## Constraints

Each line can end with a label, as `, amplitudes` above, by which the result gives the values, in `infos(sol)[:constraints]`, and the multipliers, by `multiplier(sol, :amplitudes)`; a line without one has a label given automatically (`constraint_labels(qu)` lists them all). The value of a line of bounds is that of the components it bounds: rows of the controls, or entries of the variable.

| Line | Constraint | Imposed |
| --- | --- | --- |
| `-ones(2) ≤ u(t) ≤ ones(2)` | Bounds on the control | On every interval |
| `-0.5 ≤ δ ≤ 0.5` | Bounds on the variable | Once |
| `u₁(t)^2 + u₂(t)^2 ≤ 1, disk` | A disk: the amplitude of a drive with two quadratures | On every interval |
| `[u[2a-1](t)^2 + u[2a](t)^2 for a in 1:p] ≤ ones(p), disks` | One disk per site, in one line | On every interval |
| `u₁(t)*u₂(t) + δ ≤ 1` | Any function of the control and of the variable | On every interval |
| `δ^2 + φ^2 ≤ 9, ball` | A function of the variable | Once |
| `expectation(ψ(5), P) ≤ 0.1, leakage` | A function of the state at a given time, or at the final time | At the nearest instant of the grid |
| `ψ(10) == φ` | The state itself, with its phase, at a fixed time | At the nearest instant of the grid |

A warning says when the time of a constraint is not on the grid. Each real number constrained on the state costs about as much as the gradient of the cost: prefer one inequality to an equality on every entry. `transfer_infidelity(ψ(10), φ) ≤ 1e-6` leaves the phase free, which is another problem. To keep the phase, bound ``1 - \mathrm{Re}\,\langle\varphi, \psi(t_f)\rangle``, which is zero only at ``\psi(t_f) = \varphi``: for ``\varphi = (0, i)``, `1 - imag(ψ₂(tf)) ≤ 1e-8`.

With a free final time, use such an inequality, not `ψ(tf) == φ`: since the norm of the state is conserved, the equalities on its entries are dependent, and neither solver converges with them.

## [Free final time](@id quoc-problem-free-time)

The final time is a component of the variable:

```julia
tf ∈ R, variable
t ∈ [0, tf], time
...
1 ≤ tf ≤ 12
tf → min
```

This cost needs `using Mooncake`, as a cost of one's own does. The grid follows the final time, with the same number of intervals. Its lower bound should be strictly after the initial time: a solve that ends with no time left is an error. `solve` starts from `v0`, or else from the middle of the bounds; with a lower bound only, from that bound; with an upper bound only, from the middle of the initial time and that bound; without bounds, `v0` is needed. Start from controls that reach the target in a fixed time, as in the [tutorial](@ref quoc-tutorial).

## Changing and inspecting a model

`@update` makes a new model from another one: add a line, or write one again with `replace`. The operators keep their names.

```@example problem
weaker = @update qu begin
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ 0.25*ones(2), amplitudes, replace
end
objective(solve(weaker; N = 50, display = false))
```

With drives half as strong, this solve does not reach the gate in the same time.

The model also answers questions, which helps to check it, or to compare a result with the exact matrices on a small case:

```@example problem
drift = [term.sites for term in hamiltonian_terms(qu) if is_drift(term)]
driven = [term.sites for term in hamiltonian_terms(qu) if !is_drift(term)]
(; sites = site_dimensions(qu), drift, driven)
```

```@example problem
using LinearAlgebra
eigvals(Hermitian(Matrix(hamiltonian_matrix(qu, 0.0, zeros(4), 0.0))))      # without control, δ = 0
```

The same models can be built without a macro, with functions such as `quantum_state!` and `hamiltonian_term!`, for instance when a program generates them.

## [What is refused](@id quoc-problem-limits)

`solve` checks the model first, and an error gives all the reasons at once:

1. functions of other arguments than the time, the state, the control and the variable;
2. a term on more than two sites;
3. a Hamiltonian, a cost or a constraint that depends explicitly on the time: with `@def`, the time appears only as the argument of the state and of the control, as in `u(t)`; a model built with `hamiltonian_term!` and declared autonomous is refused when its coefficients change with the time;
4. an integral cost;
5. a constraint on the state at all times, or on the initial and final states together;
6. a free initial time;
7. a free final time with an upper bound that is not after the initial time;
8. a constraint at a free instant other than the final time;
9. a free final time together with a constraint on the state at a fixed time before it;
10. initial states that are not orthonormal.

The time grid is uniform, the systems are closed, and the computations are in double precision.
