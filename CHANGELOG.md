# Changelog

## 0.1.0 (unreleased)

First version, from the proof of concept qOC.jl.

- The package is named `quOC`. `QProblem`, `QModel` and `QOCNLPModel` of the proof of concept are now `quProblem`, `quHamiltonian` and `quNLPModel`.
- The records of `solve(...; record = true)` are named `quoc-run-*.json`, with the keys `quOC_commit` and `quOC_modified`. `bench/dataset/build.jl` also reads the records of qOC.jl.
