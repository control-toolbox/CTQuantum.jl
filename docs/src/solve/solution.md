# [The solution](@id quoc-solve-solution)

`solve` returns a `Solution` of [OptimalControlModels.jl](https://github.com/control-toolbox/OptimalControlModels.jl), the type of the ecosystem for what a solver finds. It knows its model, and it is read with functions.

```@example solution
using OptimalControl.quOC, MadNLP, Plots, LinearAlgebra

qu = @def begin
    t ∈ [0, 4], time
    ψ ∈ C² ⊗ C², state
    u ∈ R², control
    (X, Y, Z) = spin_matrices, operators
    ψ(0) == [1, 0, 0, 0]
    ψ̇(t) == -im * (0.3*Z₁ + 0.5*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₂) * ψ(t)
    -ones(2) ≤ u(t) ≤ ones(2), box
    expectation(ψ(2), Z₁) ≥ 0.4, halfway
    transfer_infidelity(ψ(4), [0, 0, 1, 0]) → min
end
sol = solve(qu; N = 100, display = false)
```

The time is too short here to reach the target: the bounds and the constraint at half time are active, which makes their multipliers worth reading.

## Controls, state, costate

`control(sol)`, `state(sol)` and `costate(sol)` are functions of the time of the model, from the initial to the final time, also when the final time is free. Each takes a time, or a vector of times:

```@example solution
t = time_grid(sol)
p1 = plot(t, control(sol)(t)'; seriestype = :steppost, label = ["u₁" "u₂"])
p2 = plot(t, abs2.(state(sol)(t))'; label = ["|00⟩" "|01⟩" "|10⟩" "|11⟩"], xlabel = "t")
plot(p1, p2; layout = (2, 1))
```

The controls are constant on each interval, and `values(control(sol))` is the matrix that `solve` takes as `u0`, with one column per interval.

The state and the costate are not stored: for a gate on a large register, one state can take gigabytes. They are computed when they are read, by the propagation of the solve, with its steps and its layers, and on the same device.

- Nothing is computed for a solution whose state is not read.
- The last value read is kept, on the CPU. A reading at a later time goes on from there, and one at an earlier time starts again from the initial time: read the times in increasing order.
- The first reading of the costate takes one pass forward and one pass backward. The next ones are as those of the state.

`propagate_exact(sol)` gives the state without the error of the splitting, at all the instants of the grid.

## Multipliers

`multiplier(sol, label)` gives the multipliers of a constraint, one per row. For a constraint at all times, they are functions of the time, constant on each interval:

```@example solution
μ = multiplier(sol, :box)
plot(t, μ(t)'; seriestype = :steppost, label = ["u₁" "u₂"], xlabel = "t")
```

```@example solution
multiplier(sol, :halfway)
```

The conventions are those of OptimalControlModels.jl, for a criterion to minimise as to maximise: the multiplier is close to zero where the constraint is not active. With two finite bounds, as for `:box`, it is positive where the upper bound is active and negative where the lower one is. With one finite bound, as for `:halfway`, it is nonnegative.

## What the conditions mean here

The costate ``p`` follows the same equation as the state. With the inner product ``\mathrm{Re}\,\mathrm{tr}(p^* q)``, and for a cost ``g`` to minimise, ``p(t_f) = -\nabla g(q(t_f))`` when no constraint is put on the final state. At an interior instant where the state is constrained, the costate jumps, and its value there is the one after the jump:

```@example solution
norm(costate(sol)(2.0) - costate(sol)(2.0 - 1e-9))
```

Two points differ from a solution in continuous time.

1. The controls are constant on each interval, so the condition on the control, ``\partial H/\partial u`` balanced by the multipliers, holds *on average over each interval* and not at each time. The defect at a given time decreases with the length of the intervals.
2. A constraint on the state is imposed at the nearest instant of the grid. When its own is not on the grid, a warning and `message(sol)` say so, and `computed_violation(sol, label)`, evaluated at the instant of the model, can be larger than `constraints_violation(sol)`, which is that of the solve.

A solve that stops before convergence, at a target or at a limit, also gives a costate and multipliers. They are those of the last iterate, not of an optimum: `infos(sol)[:optimality]` says how far it is.

## What is specific to quOC

`objective(sol)` is the cost of the propagation of the solve, consistent with the state, the costate and the multipliers. The value to report is that of the more accurate propagation:

```@example solution
objective(sol), infos(sol)[:verification].g_exact
```

`infos(sol)` is a dictionary with the rest; the [overview](@ref quoc-solve-overview) gives its main entries:

```@example solution
sort(collect(keys(infos(sol))))
```

```@example solution
infos(sol)[:options]
```
