# [Tutorial](@id quoc-tutorial)

For a reader who knows quantum control but not quOC. This page solves a first gate, checks it, adds constraints, looks for the shortest duration, and ends with a chain of qubits.

## A first gate

The system is a pair of qubits with a fixed coupling and two controls on each qubit,

```math
H(u) = J\,Z_1 Z_2 + u_1 X_1 + u_2 Y_1 + u_3 X_2 + u_4 Y_2, \qquad \lvert u_i \rvert \le 1,
```

where ``X``, ``Y``, ``Z`` are the spin operators, that is, the Pauli matrices divided by 2. The units are those of ``J = 1``, with ``\hbar = 1``. The target is a CNOT, up to a global phase. We write the problem in a function, to change the duration later.

```@example tutorial
using OptimalControl.quOC, MadNLP, Mooncake, NLPModelsIpopt, Plots

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
J = 1.0

cnot(tf) = @def begin
    t ∈ [0, tf], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    q̇(t) == -im * (J*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    gate_infidelity(q(tf), CNOT) → min
end

sol = solve(cnot(10); N = 50, display = false)
```

Read first whether the solve is successful, and the objective. The solver converged, and the cost, here the infidelity ``1 - \lvert \mathrm{Tr}(V^* q) \rvert^2 / 16`` between the target ``V`` and the gate ``q`` obtained, is zero up to rounding. Almost all the time of a first call is compilation.

The controls are constant on each of the `N` intervals. The solution is read with functions: `control(sol)` is itself a function of the time, `time_grid(sol)` has the `N + 1` instants of the grid, and `values(control(sol))` is the matrix of the controls, with one row per control and one column per interval.

```@example tutorial
plot(sol; layout = :group)
```

`plot(sol)` draws the controls, with their bounds; [The solution](@ref quoc-solve-solution) shows what else it can draw.

## Checking the result

On each interval, `solve` multiplies small gates, one per group of terms, instead of computing the exponential of the whole Hamiltonian. This is fast, but approximate. The solver therefore minimises the infidelity of a *model* of the propagator, and can bring it to zero while the true one is not. Five long intervals with a single step in each show it:

```@example tutorial
coarse = solve(cnot(10); N = 5, substeps = 1, display = false)
exact(sol) = infos(sol)[:verification].g_exact
(successful(coarse), infos(coarse)[:refined], objective(coarse), exact(coarse))
```

The third number is the infidelity of the model, the last one that of the same controls under a more accurate propagation. It is computed by the *verification* that ends every solve, and it is the number to quote. `infos(sol)` has what is specific to quOC, among which this check.

You do not have to choose the number of steps. By default `solve` starts with one per interval, verifies, and doubles it until the gap is below `refine_tol`, which is ``10^{-8}``:

```@example tutorial
auto = solve(cnot(10); N = 5, display = false)
(infos(auto)[:substeps], infos(auto)[:refined], exact(auto))
```

`state(sol)` is the state along the propagation of the solve, at any time, and `plot(sol, :state)` draws its populations. The third column of the gate is what the initial state ``|10\rangle`` becomes, which a CNOT sends to ``|11\rangle``:

```@example tutorial
plot(sol, :state; columns = 3)
```

`propagate_exact` gives the state without the error of the splitting, at all the instants of the grid:

```@example tutorial
e = propagate_exact(sol)
maximum(maximum(abs, q - state(sol)(t)) for (t, q) in zip(e.t, e.q))
```

## Constraints

Suppose that the amplitude of the drive of each qubit is limited, ``u_1^2 + u_2^2 \le 1`` and ``u_3^2 + u_4^2 \le 1``. `@update` adds a line to a model, here with the label `amplitudes`:

```@example tutorial
limit(qu) = @update qu [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ ones(2), amplitudes

limited = solve(limit(cnot(10)); N = 50, display = false)
(successful(limited), objective(limited), maximum(infos(limited)[:constraints][:amplitudes]))
```

## Minimum time

Now the duration is an unknown. It is declared as a variable, the cost is this variable, and the infidelity moves to a constraint at the final time. Such a cost needs `using Mooncake`, for its derivatives.

```@example tutorial
fastest = @def begin
    tf ∈ R, variable
    t ∈ [0, tf], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    q̇(t) == -im * (J*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ ones(2), amplitudes
    gate_infidelity(q(tf), CNOT) ≤ 1e-3, target
    1 ≤ tf ≤ 12
    tf → min
end
nothing # hide
```

Minimum time is harder than a fixed duration, because the cost and the constraint pull against each other. Two habits help: start from controls that already reach the gate, and try both solvers.

```@example tutorial
start = solve(limit(cnot(8)); N = 50, u0 = values(control(limited)), g_target = 1e-8, display = false)
quick = [solve(fastest; N = 50, solver, u0 = values(control(start)), v0 = 8.0, display = false) for solver in (:madnlp, :ipopt)]
[(infos(s)[:options].solver, status(s), infos(s)[:solver_status], objective(s), only(infos(s)[:constraints][:target])) for s in quick]
```

The two solvers can end at different durations from the same start, and one of them can stop without converging: Ipopt then returns `:unknown`, with its own reason in `infos(sol)[:solver_status]`, at a point that may still meet the constraints. Each converged result is a *local* minimum: the shorter one is an upper bound on the least duration, not a proof that nothing shorter exists. Another start, even a random one, can give a shorter duration.

```@example tutorial
plot(argmin(objective, filter(successful, quick)); layout = :group)
```

Each pair of controls turns at full amplitude almost all the time.

## A chain of qubits

The sums over the sites describe a chain of any length. The target is a controlled-Z on every bond at once.

```@example tutorial
using LinearAlgebra

function chain(p; tf = 20)
    bit(k, a) = (k >> (p - a)) & 1                  # the state of qubit a in the basis state k (qubit 1 first)
    V = Diagonal([(-1)^sum(bit(k, a) * bit(k, a + 1) for a in 1:p-1) for k in 0:2^p-1])
    return @def begin
        t ∈ [0, tf], time
        q ∈ L(C^fill(2, p)), state
        u ∈ R^(2p), control
        (X, Y, Z) = spin_matrices, operators
        q̇(t) == -im * (∑(J*Z[a]*Z[a+1] for a in 1:p-1) + ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * q(t)
        -ones(2p) ≤ u(t) ≤ ones(2p)
        gate_infidelity(q(tf), V) → min
    end
end

sol = solve(chain(4); N = 100, seed = 2, g_target = 1e-8, display = false)
(status(sol), exact(sol), iterations(sol))
```

By default the solver stops on its optimality conditions, not on the infidelity, and it can spend many iterations on a gate that is already good enough. `g_target` gives the infidelity you need, and the solve stops there, with the status `:target`. `seed` chooses the random start.

For longer chains, see the [GPU](@ref quoc-solve-gpu) page. If a solve does not give what you expect, see [When a solve fails](@ref quoc-solve-failures).
