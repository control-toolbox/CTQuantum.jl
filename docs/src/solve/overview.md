# [Solve](@id quoc-solve-overview)

```julia
sol = solve(qu; N = 250, options...)
```

`qu` is the [model](@ref quoc-problem) and `N` the number of intervals on which the controls are constant. The [options](@ref quoc-solve-options) are all keywords, and the defaults are meant to work.

The solver and the device can also be given by symbols, in any order, and the options of the solver among the others, as in OptimalControl.jl:

```julia
solve(qu, :ipopt; N = 100, mu_strategy = "adaptive")
solve(qu, :madnlp, :gpu; N = 100, bound_push = 1e-3)
```

See [The options of the solver](@ref quoc-solve-options-passthrough) for the rule.

`solve` prints its configuration, with the main choices of `:auto`, then the log of the solver, and one line for each other start it tries. `display = false` prints nothing but the warnings, and `print_level = 0` keeps the configuration only.

## What it does

1. The model is checked and converted, and the Hamiltonian is split into layers of commuting terms.
2. An interior point solver, MadNLP or Ipopt, minimises the cost over the controls and the variable, from a random smooth start, or from the one given by `init`, or by `u0` and `v0`.
3. The result is verified: the controls are propagated with more accuracy. If the gap is above `refine_tol`, the number of steps per interval is doubled and the solve goes on from where it was. This check is a part of the solve, since it decides whether the solve stops.
4. If the cost is an infidelity, the only constraints are bounds, and the solver did not converge (or converged where it started), other random starts are tried (`retry`), and the attempt with the lower cost is kept.

## How many intervals

The default, 250, was chosen on problems of duration 50 whose coefficients are at most 3: from there on, more intervals gave the same infidelity at a higher cost, and fewer were not always enough: one of them did not converge with 100. A longer duration, or controls that must vary faster, need more. If the infidelity stays above what you expect, try twice as many.

## The result

`sol` is a `Solution` of OptimalControlModels.jl, read with its functions, all in the terms of the model (see [The solution](@ref quoc-solve-solution) for the state, the costate and the multipliers):

| Function | Value |
| --- | --- |
| `successful(sol)` | Whether the solver met its tolerance, or `g_target` is reached, and, with `substeps = :auto`, the result is refined |
| `status(sol)` | The reason of the end, in the table below |
| `message(sol)` | The status of the solver itself, as MadNLP or Ipopt gives it, and the warnings of the solve |
| `objective(sol)` | The cost |
| `time_grid(sol)` | The `N + 1` instants of the grid |
| `control(sol)`, `variable(sol)` | The controls, a function of the time constant on each interval, and the variable: `nothing` without one, a number when there is only one. `values(control(sol))` has the controls on the intervals, one column each (a vector for one control) |
| `state(sol)`, `costate(sol)` | The state and the costate, functions of the time |
| `multiplier(sol, label)` | The multipliers of a constraint |
| `iterations(sol)` | The iterations of all the solves made |
| `infos(sol)` | What is specific to quOC, below |

With Plots or Makie loaded, `plot(sol)` draws the controls, and on request the populations of the state, the costate and the multipliers: see [The solution](@ref quoc-solve-solution).

`infos(sol)` is a dictionary. Its main entries:

| Key | Content |
| --- | --- |
| `:verification` | The check: `g_exact`, the cost by the more accurate propagation; `Δ`, the largest gap with the cost and with the constraints on the state; `violation`, the largest violation of the latter. `g_exact` is an estimate, good when `Δ` is small: if `Δ` is above `refine_tol`, take the value of `exact_check`. It is `nothing` with `verify = false` |
| `:constraints` | The values of the constraints, by label |
| `:refined`, `:substeps` | Whether `Δ ≤ refine_tol`, and the final number of steps per interval |
| `:timings` | The times, below |
| `:history` | What was done, with one entry per solve |
| `:exact_check` | With `exact_check = true`, the same report as `:verification` against an exact propagation, else `nothing` |
| `:options` | The options used, every `:auto` replaced by the choice made, and the reason of each in `rules` |

| `status` | Meaning |
| --- | --- |
| `:converged` | The optimality conditions hold. It can be a local minimum: read the cost |
| `:target` | `g_target` is reached, also by the check |
| `:target_missed` | The solver converged above `g_target`, or only the model is below it |
| `:max_iter`, `:max_time` | A limit was reached; the result is the last iterate of the solver, which need not be the best one it saw |
| `:stalled` | The cost stopped decreasing (`stall_window`) |
| `:user_stop` | The `callback` returned `true` |
| other | With MadNLP, its status, as `:restoration_failed` or `:infeasible_problem_detected`; with Ipopt, `:unknown` or `:infeasible`, and Ipopt's own status in `message(sol)` |

With `substeps = :auto`, `successful(sol)` is also `false` when the solver converged and the discretisation could not be refined enough; `infos(sol)[:refined]` is then `false`. With a fixed `substeps`, `successful(sol)` follows the solver (or `g_target`), and `:refined` only reports whether the gap is below `refine_tol`.

### The time of a solve

`infos(sol)[:timings]` is a dictionary of times in seconds, added over all the stages and all the starts tried:

| Key | Time |
| --- | --- |
| `:layers` | The analysis of the layers, and the construction of the propagators |
| `:optimisation` | MadNLP or Ipopt, with the costs and the gradients they ask for |
| `:check` | The verifications |
| `:total` | The sum of the three: **the time of the solve**, the one to report |

The check counts in the time of the solve because it is a part of the stopping criterion: it decides whether more steps are needed, and whether `g_target` is reached. `:forward` and `:backward`, the propagations and the gradients, are a part of `:optimisation`. The time of the optional `exact_check` comes after the solve and is apart, in `:exact_check`. The conversion of the model is not counted, nor is the compilation separated: the first solve of a session is longer.

## Looking at the choices

`autotune` returns the options that `solve` would use, without solving:

```@example overview
using OptimalControl.quOC, MadNLP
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

`propagate(sol)` gives the state at every instant of the grid, with the steps of the solve, and `propagate_exact(sol)` with exact exponentials. Both also take controls that do not come from a solve: `propagate(qu, u, v)`.

```@example overview
sol = solve(qu; N = 100, display = false)
e = propagate_exact(sol)
(objective(sol), transfer_infidelity(e.q[end], [1, 0, 0, 1] / √2))
```
