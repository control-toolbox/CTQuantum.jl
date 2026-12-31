# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-12-31

### 📦 Dependencies

- **NLPModelsIpopt 0.12 is supported** alongside 0.11. With 0.12, the residuals of Ipopt are absolute, in the units of
  the problem, and no longer relative: this is what `infos(sol)[:optimality]` and `infos(sol)[:primal_infeasibility]` then hold.

### 📚 Documentation

- The preprint on the method is cited by the DOI of all its versions, which leads to the latest one.
- The help text of `plot` is on the API page, and the overview of `solve` says how to draw a solution.

### ✅ Compatibility

- No breaking change. See the note on the residuals in [BREAKING.md](BREAKING.md).

## [0.1.1] - 2026-12-31

### ✨ New Features

- **`plot(sol)`**, with Plots or Makie and the API of OptimalControl.jl: the controls with their bounds
  by default, and on request the populations of the state, the costate, the constraints on the control
  and the multipliers. The default figure starts no propagation. Plots and Makie are weak dependencies.
- **`solve` and `autotune` are called as in OptimalControl.jl.** Every call of v0.1.0 stays valid.
  - The solver and the device can be given by symbols: `solve(qu, :ipopt)`, `solve(qu, :madnlp, :gpu)`.
  - The options of MadNLP and Ipopt can be given among the others: `solve(qu, :ipopt; mu_strategy = "adaptive")`.
    `madnlp_options` and `ipopt_options` are kept.
  - A solver and its options make an object: `solve(qu; solver = quOC.Ipopt(mu_strategy = "adaptive"))`.
  - `route_to` and `bypass`, those of OptimalControl.jl, are accepted and exported.
  - `grid_size` is another name of `N`, and `init` (or `initial_guess`) gives the start: `(u = ..., v = ...)`, or a
    solution, whose controls are put on the new grid.
- **`solve` displays its configuration and the log of the solver by default**, as in OptimalControl.jl: `display = false`
  (or `show_trace = false`) prints nothing but the warnings, as in v0.1.0. `print_level = 0` keeps the configuration only.
- **`solve` is a method of `CommonSolve.solve`**, the function of OptimalControl.jl.

### 📚 Documentation

- The preprint on the method is cited by its DOI on Zenodo.

### 📦 Dependencies

- CTBase 0.30.22 and CommonSolve 0.2 are new dependencies; Plots 1 and Makie 0.24 are new weak dependencies.

### ✅ Compatibility

- **No breaking changes**: every call of v0.1.0 stays valid. `solve` now prints its configuration and the log of the
  solver by default. See [BREAKING.md](BREAKING.md).

## [0.1.0] - 2026-12-28

### ✨ New Features

- **First version.** quOC solves the quantum optimal control problems written with
  OptimalControlModels.jl, by direct shooting on the unitary group: piecewise constant controls and
  parameters, bounds and constraints on the controls, constraints on the state at given times, fixed or
  free final time.
- **`solve`** returns a `Solution` of OptimalControlModels.jl, with its state, its costate and its
  multipliers. Each result is checked against a more accurate propagation.
- **`autotune` and `option_table`** show the options chosen for a problem, and describe them all.
- **CPU and GPU:** `device = :gpu` runs the propagation on an NVIDIA GPU, after `using CUDA`.
- **MadNLP, NLPModelsIpopt, Mooncake and CUDA are weak dependencies**, loaded by the user when a
  problem needs them.
- **`quOC`** is the short name of the module, to be used as a submodule of OptimalControl.jl:
  `using OptimalControl.quOC`.

### ✅ Compatibility

- Julia 1.10 or later, OptimalControlModels.jl, and MadNLP 0.11.0 or 0.12.0 when it is the solver.
- No breaking change: this is the first version.
