# [Solve](@id solve-overview)

```julia
r = solve(qu; N = 250, options...)
```

`qu` is the [model](@ref problem) and `N` the number of intervals on which the controls are constant. The [options](@ref solve-options) are all keywords, and the defaults are meant to work.

## What it does

1. The model is checked and converted, and the Hamiltonian is split into layers of commuting terms.
2. An interior point solver, MadNLP or Ipopt, minimises the cost over the controls and the variable, from a random smooth start or from `u0` and `v0`.
3. The result is verified: the controls are propagated with more accuracy. If the gap is above `refine_tol`, the number of steps per interval is doubled and the solve goes on from where it was.
4. If the cost is an infidelity, the only constraints are bounds, and the solver did not converge (or converged where it started), other random starts are tried (`retry`), and the attempt with the lower cost is kept.

## How many intervals

The default, 250, was chosen on problems of duration 50 whose coefficients are at most 3: from there on, more intervals gave the same infidelity at a higher cost, and fewer were not always enough: one of them did not converge with 100. A longer duration, or controls that must vary faster, need more. If the infidelity stays above what you expect, try twice as many.

## The result

| Field | Content |
| --- | --- |
| `converged` | Whether the solver met its tolerance, or `g_target` is reached, and, with `substeps = :auto`, the result is refined |
| `status` | The reason of the end, in the table below |
| `solver_status` | The status of the solver itself, as MadNLP or Ipopt gives it |
| `g` | The cost, with the sign of the model |
| `t`, `u`, `v` | The grid (`N + 1` instants), the controls (one row per control, one column per interval), the variable |
| `constraints` | The values of the constraints, by label |
| `verification` | The check: `g_exact`, the cost by the more accurate propagation; `Δ`, the largest gap with `g` and with the constraints on the state; `violation`, the largest violation of the latter |
| `refined`, `substeps` | Whether `Δ ≤ refine_tol`, and the final number of steps per interval |
| `total_iterations`, `timings`, `history` | What was done, with one entry of `history` per solve |
| `options` | The options used, every `:auto` replaced by the choice made, and the reason of each in `options.rules` |

| `status` | Meaning |
| --- | --- |
| `:converged` | The optimality conditions hold. It can be a local minimum: read `g` |
| `:target` | `g_target` is reached, also by the check |
| `:target_missed` | The solver converged above `g_target`, or only the model is below it |
| `:max_iter`, `:max_time` | A limit was reached; the result is the last iterate of the solver, which need not be the best one it saw |
| `:stalled` | The cost stopped decreasing (`stall_window`) |
| `:user_stop` | The `callback` returned `true` |
| other | With MadNLP, its status, as `:restoration_failed` or `:infeasible_problem_detected`; with Ipopt, `:unknown` or `:infeasible`, and Ipopt's own status in `solver_status` |

With `substeps = :auto`, `converged` is also `false` when the solver converged and the discretisation could not be refined enough; `refined` is then `false`. With a fixed `substeps`, `converged` follows the solver (or `g_target`), and `refined` only reports whether the gap is below `refine_tol`.

## Looking at the choices

`autotune` returns the options that `solve` would use, without solving:

```@example overview
using quOC
qu = @def begin
    t ∈ [0, 20], time
    ψ ∈ C² ⊗ C², state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    ψ(0) == [1, 0, 0, 0]
    ψ̇(t) == -im * (Z₁*Z₂ + u₁(t)*(X₁ + X₂) + u₂(t)*(Y₁ + Y₂)) * ψ(t)
    -ones(2) ≤ u(t) ≤ ones(2)
    transfer_infidelity(ψ(20), [1, 0, 0, 1] / √2) → min
end
autotune(qu; N = 100)
```

## Checking by hand

`propagate(qu, r)` gives the state at every instant, with the steps of the solve, and `propagate_exact(qu, r)` with exact exponentials. Both also take controls that do not come from a solve: `propagate(qu, u, v)`.

```@example overview
r = solve(qu; N = 100)
e = propagate_exact(qu, r)
(r.g, transfer_infidelity(e.q[end], [1, 0, 0, 1] / √2))
```
