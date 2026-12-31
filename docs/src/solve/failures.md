# [When a solve fails](@id quoc-solve-failures)

## Converged does not mean solved

The solver looks for a local minimum, and can find one where the target is not reached. Always read the cost next to the status.

```@example failures
using OptimalControl.quOC, MadNLP, LinearAlgebra

function chain(p; tf)
    bit(k, a) = (k >> (p - a)) & 1
    V = Diagonal([(-1)^sum(bit(k, a) * bit(k, a + 1) for a in 1:p-1) for k in 0:2^p-1])
    return @def begin
        t ∈ [0, tf], time
        q ∈ L(C^fill(2, p)), state
        u ∈ R^(2p), control
        (X, Y, Z) = spin_matrices, operators
        q̇(t) == -im * (∑(Z[a]*Z[a+1] for a in 1:p-1) + ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * q(t)
        -ones(2p) ≤ u(t) ≤ ones(2p)
        gate_infidelity(q(tf), V) → min
    end
end

trapped = solve(chain(3; tf = 10); N = 50, retry = :none, display = false)
(status(trapped), objective(trapped))
```

Give a target, and `successful(sol)` means solved. With an infidelity and no constraint other than bounds, `solve` then tries other starts when the first one misses the target:

```@example failures
rescued = solve(chain(3; tf = 10); N = 50, g_target = 1e-8, display = false)
(status(rescued), objective(rescued))
```

```@example failures
infos(rescued)[:history]
```

## What to try, in this order

1. Read `status(sol)`, `objective(sol)` and `infos(sol)[:verification].g_exact`. If the objective is small and `g_exact` is not, there are too few steps per interval: leave `substeps` to `:auto`, or raise `max_doublings`.
2. If the status is `:max_iter` and the infidelity is already low enough, the gate is found: give your target as `g_target`.
3. Try other starts: a few values of `seed`, or `multistart = 8`. There is no automatic retry for a problem with constraints other than bounds or with a cost of your own, nor, without `g_target`, after a solve that converged to a poor value, unless it converged where it started (a stationary start, which the result notes in a warning).
4. Give the system more time, and more intervals with it. Then shorten it step by step, with the last controls as `u0`.
5. Of the two barrier updates, `:monotone` and `:quality_function`, try the one that `:auto` did not take: `autotune(qu)` names it, while `infos(sol)[:options].barrier` is the update of the last stage, `:monotone` after a refinement. Then `solver = :ipopt`. None is better on every problem.

While you experiment, set `max_time`, in seconds, and `record = "runs"` to keep a file with the model, the options and the outcome of each run.

## The duration may be too short

No option helps when the target cannot be reached in the time given. Solving for several durations shows it: the cost falls by orders of magnitude at some point. Below it, the target is probably out of reach, which a local search cannot prove.

## Errors

| Message | What to do |
| --- | --- |
| `quOC cannot solve this model` | The model is out of [scope](@ref quoc-problem-limits); the reasons are listed |
| `unknown option` | The message has the list of the options |
| `the final time is free, without a bound...` | Bound the final time in the model, or give `v0` |
| `the solve ended ... at a final time that is not after the initial time` | Give the final time a lower bound strictly after the initial time (`1 ≤ tf`, not `0 ≤ tf`), or another `v0` |
| `column ... of the target has norm ...` | Divide the columns of the target by their norm |
