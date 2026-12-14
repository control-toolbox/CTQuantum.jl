# Changelog

## 0.1.0 (unreleased)

First version, from the proof of concept qOC.jl.

- The package is named `quOC`. `QProblem`, `QModel` and `QOCNLPModel` of the proof of concept are now `quProblem`, `quHamiltonian` and `quNLPModel`.
- The modeller is OptimalControlModels.jl 0.3. The names that `using quOC` exports again include those of its solutions (`Solution`, `time_grid`, `multipliers`, ...); `definition!` is no longer one of them, and `OCMException` is now `CTException`.
- The records of `solve(...; record = true)` are named `quoc-run-*.json`, with the keys `quOC_commit` and `quOC_modified`.
