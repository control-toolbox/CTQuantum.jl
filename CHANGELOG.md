# Changelog

## 0.1.0 (unreleased)

First version, from the proof of concept qOC.jl.

- The package is named `quOC`. `QProblem`, `QModel` and `QOCNLPModel` of the proof of concept are now `quProblem`, `quHamiltonian` and `quNLPModel`.
- The modeller is OptimalControlModels.jl 0.4, whose solutions have one multiplier per row of a constraint: signed for two finite bounds, positive at the upper one, and nonnegative for one finite bound. The names that `using quOC` exports again include those of its solutions (`Solution`, `time_grid`, `multipliers`, ...); `definition!` is no longer one of them, and `OCMException` is now `CTException`.
- `solve` returns a `Solution` of OptimalControlModels.jl, read with the functions of that package: `objective(sol)`, `status(sol)`, `successful(sol)`, `iterations(sol)`, `time_grid(sol)`, `control(sol)`, `variable(sol)`, and now `state(sol)`, `costate(sol)` and the multipliers of the constraints. What is specific to quOC.jl is in `infos(sol)`. `SolveResult` is no longer exported. `propagate(qu, r)` and `propagate_exact(qu, r)` are now `propagate(sol)` and `propagate_exact(sol)`.
- A solve with a free final time that ends at a time not after the initial one is now an error.
- The records of `solve(...; record = true)` are named `quoc-run-*.json`, with the keys `quOC_commit` and `quOC_modified`.
- On a GPU, a pass with more than 65535 phases (long horizons, or many substeps) no longer stops with an error of the kernel. A problem whose tables do not fit in the memory of the GPU stops with an error that says what to change, and a verification that does not fit no longer loses the result, which is returned unverified with a warning.
