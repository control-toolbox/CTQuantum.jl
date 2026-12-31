# [With an agent](@id quoc-solve-agents)

This page is for a program, or a language model, that writes and calls quOC on its own. It is a summary that can be given as it is in a prompt, with [Defining a problem](@ref quoc-problem) and [Options](@ref quoc-solve-options).

## The contract

1. The only entry point is `solve(qu; N = 250, options...)`. `qu` is a model written with `@def`; everything else is a keyword (`solver` and `device` can also be given as symbols: `solve(qu, :ipopt)`).
2. All the options are in `option_table()`, as data: name, default, values allowed, group, description. A wrong name or value is an `ArgumentError` that says what is allowed, also for a start `u0` or `v0` outside the bounds and for an option of MadNLP or Ipopt that the solver does not know; a start of a wrong size is a `DimensionMismatch`. No option is needed for a first call.
3. A call always ends with a `Solution` or with an error. A solve that fails is not an error: read `status(sol)`. The only exception is a free final time that ends at or before the initial one: give it a lower bound strictly after the initial time in the model.
4. **Success is `successful(sol) && infos(sol)[:verification].g_exact ≤ target`**, with the target you need, or `≥ target` for a cost to maximise. With `g_target`, `successful(sol)` is enough.
5. `display = true` by default: the configuration and the log of the solver are printed. Give `display = false`: only the warnings are left.

```@example agents
using OptimalControl.quOC, MadNLP
first(option_table(), 2)
```

## A loop that works

1. Write the model. If `solve` refuses it, the error lists what to change.
2. `autotune(qu; N, device)` shows the choices without solving: an error in the model or in an option appears here, at a low cost: `autotune` runs the same checks as `solve`.
3. First call: `solve(qu; N, g_target, max_time, display = false)`. Always give `max_time`, in seconds, and `g_target` when the infidelity needed is known.
4. Read `status(sol)`, and act:

| `status` | Next call |
| --- | --- |
| `:target` | Done if `successful(sol)`. Otherwise, if `infos(sol)[:refined]` is `false`, the propagation is not accurate enough: a larger `max_doublings` |
| `:converged` | Done if `g_exact` is low enough, otherwise as `:target_missed` |
| `:target_missed` | If `objective(sol)` reaches the target but `g_exact` does not, the propagation is not accurate enough: more `substeps`, or a larger `max_doublings`. Otherwise another `seed`, then `multistart = 8`, then a longer duration with more intervals |
| `:max_time`, `:max_iter` | If the cost was still falling, continue with `u0 = values(control(sol)), v0 = variable(sol), mu_init = 1e-5, bound_mult_init = 1e-4` and the same `N`; otherwise as `:target_missed` |
| `:stalled` | As `:target_missed` |
| other | the barrier update that `:auto` did not take, as named by `autotune(qu)` (`:monotone` or `:quality_function`; `infos(sol)[:options].barrier` is that of the last stage), then `solver = :ipopt` |

5. Change one option at a time, and compare `infos(sol)[:options]`, where every `:auto` is replaced by the value used.

```@example agents
CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
qu = @def begin
    t ∈ [0, 10], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    q̇(t) == -im * (Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -ones(4) ≤ u(t) ≤ ones(4)
    gate_infidelity(q(10), CNOT) → min
end

sol = solve(qu; N = 50, g_target = 1e-8, max_time = 300, display = false)
(; success = successful(sol), status = status(sol), cost = infos(sol)[:verification].g_exact, iterations = iterations(sol))
```

## Following and recording

`callback` is called at each iteration with `(; iteration, objective, inf_pr, inf_du, mu, time)`, and stops the solve when it returns `true`:

```julia
solve(qu; callback = s -> (s.iteration % 50 == 0 && println(s.iteration, " ", s.objective); false))
```

`record = "runs"` writes a JSON file per call in the folder `runs`: the versions, the machine, the statements of the model, every option, the start and the outcome. `record_tag` adds your own information, for instance the purpose of the run.

## Common mistakes

1. To ask for a gate when one state matters: the cost of a solve is proportional to the number of columns.
2. To use `device = :gpu` on a small system: below a dimension of about 50, the CPU is faster.
3. To forget that `spin_matrices` gives the Pauli matrices *divided by 2*, and that site 1 is the slowest index of the basis.
4. To read `objective(sol)` alone: `infos(sol)[:verification].g_exact` is the value to report.
5. To give `u0` with another number of intervals than `N`. `init = sol` puts the controls of a solution on the new grid.
