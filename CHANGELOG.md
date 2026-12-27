# Changelog

## 0.1.0 (unreleased)

First version, from the proof of concept qOC.jl.

- The package is named `quOC`. `QProblem`, `QModel` and `QOCNLPModel` of the proof of concept are now `quProblem`, `quHamiltonian` and `quNLPModel`.
- The modeller is OptimalControlModels.jl 0.4, whose solutions have one multiplier per row of a constraint: signed for two finite bounds, positive at the upper one, and nonnegative for one finite bound. The names that `using quOC` exports again include those of its solutions (`Solution`, `time_grid`, `multipliers`, ...); `definition!` is no longer one of them, and `OCMException` is now `CTException`.
- MadNLP and NLPModelsIpopt are weak dependencies: load the solver with the package, `using quOC, MadNLP`, or `using quOC, NLPModelsIpopt` with `solver = :ipopt`. The default solver is still MadNLP; if it is not loaded, `solve` is an error that names the package, and does not take the other solver. `autotune` and `propagate` need no solver.
- Mooncake is a weak dependency: `using Mooncake` is needed for a cost or a constraint on the state other than `gate_infidelity`, `transfer_infidelity` and `expectation`, minimum time and an infidelity to maximise included; `solve` stops with an error that says so. The derivatives do not change.
- `solve` returns a `Solution` of OptimalControlModels.jl, read with the functions of that package: `objective(sol)`, `status(sol)`, `successful(sol)`, `iterations(sol)`, `time_grid(sol)`, `control(sol)`, `variable(sol)`, and now `state(sol)`, `costate(sol)` and the multipliers of the constraints. What is specific to quOC.jl is in `infos(sol)`. `SolveResult` is no longer exported. `propagate(qu, r)` and `propagate_exact(qu, r)` are now `propagate(sol)` and `propagate_exact(sol)`.
- The check of a result compares `s` with `2s` substeps at every dimension, where it was an exact propagation up to 1024: about three propagations, 0.6 s in place of 7 min for a gate of dimension 768 on an H100. The states are extrapolated, and no longer the cost, whose extrapolation underestimated the error at a solution. The new option `exact_check = true` compares the result with the exact propagation, once, at the end (`infos(sol)[:exact_check]`). `dense_max_verify` only decides how a tie between layouts is broken.
- The times in `infos(sol)[:timings]` are `:layers`, `:optimisation`, `:check` and `:total`, their sum, the time of the solve. They replace `:preprocessing`, `:solver` and `:verification`.
- A solve with a free final time that ends at a time not after the initial one is now an error.
- The records of `solve(...; record = true)` are named `quoc-run-*.json`, with the keys `quOC_commit` and `quOC_modified`.
- On a GPU, a pass with more than 65535 phases (long horizons, or many substeps) no longer stops with an error of the kernel. A problem whose tables do not fit in the memory of the GPU stops with an error that says what to change, and a check that does not fit runs on the CPU, with a warning.
