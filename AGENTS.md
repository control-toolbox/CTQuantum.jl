# Guide for coding agents

CTQuantum.jl solves quantum optimal control problems by direct shooting on the unitary group. Start with `README.md`; `CLAUDE.md` is a link to this file.

## Layout

- `src/`: the package. `model.jl` and `problem.jl` (the problem), `ocm.jl` (conversion of the quantum models of OptimalControlModels.jl), `routing.jl` (the forms of the call of `solve` and `autotune`: symbols, options of the solver, aliases), `interface.jl` (the public functions on these models; `solve` returns a `Solution`), `trajectory.jl` (its state and its costate, propagated when they are read), `solution.jl` (the result of a solve as a `Solution` of that package; the calls to it are in these four files and in `plotting.jl`), `layers/` (choice of the commuting layers), `gates.jl`, `apply.jl`, `pass.jl` (forward), `backward.jl`, `contract.jl`, `chainrule.jl` (gradient), `kernels/` (KernelAbstractions), `nlp.jl`, `options.jl`, `display.jl` (what a solve prints), `solve.jl` (`solve_problem`, on the internal problem), `result.jl` (its result, internal), `record.jl`, `plotting.jl` (the figure of `plot(sol)`, on `CTBase.Plotting`, without a backend).
- `ext/CTQuantumCUDAExt/`: the kernels that need CUDA.
- `ext/CTQuantumMadNLPExt.jl`, `ext/CTQuantumIpoptExt.jl`: the calls to the solvers, which are weak dependencies. The rules of their options are in `src/solve.jl`, which names neither. Mooncake is a weak dependency too, without an extension: `src/functionals.jl` calls it through DifferentiationInterface.
- `ext/CTQuantumPlotsExt.jl`, `ext/CTQuantumMakieExt.jl`: the methods of `plot`, which only render the figure of `src/plotting.jl`.
- `test/`: `models.jl` (the models of the tests, also those of the measurements quoted in the options), `runtests.jl` (groups `fast` and `slow`, chosen with `QUOC_TEST_GROUP`), `gpu/` and `makie/`, each with its own environment.
- `docs/`: the documentation, built by `docs/make.jl` (its first lines say how). `docs/pages.jl` makes its pages, for this site and for another one that shows them; they show `using OptimalControl.quOC`, run with the released OptimalControl.jl (3.1 or later) and the CTQuantum of this repository; the labels of the pages start with `quoc-`, so that they do not clash with those of that site. The page of the options comes from `OPTION_SPECS`, and the pages of the gallery from `examples/gallery/`, with the results of `examples/gallery/run.jl` stored in `docs/results/`: run an example again when its script changes. The examples run in the environment `examples` (CTQuantum and both solvers), or `test/gpu` on a GPU. The mathematical statement of each example is in `docs/problems/`, and its illustration is drawn by `docs/illustrations.jl`: keep both consistent with the script.

## Conventions

- ħ = 1, coefficients are angular frequencies, and the model is given in the rotating frame.
- The basis order is that of `kron(A_1, ..., A_p)`: site 1 is the slowest index.
- Adjoints follow `Λ = ∂J/∂conj(Q)`, so `dJ = 2 Re tr(Λ' dQ)`.
- `Float64` and `ComplexF64` throughout, but the user function `coef(u, v)` must accept dual numbers.
- Terms are applied as gates on their sites, never expanded to the full space.

## Rules

- Check a new CPU kernel against the dense reference (`propagate_exact`, `test/oracles.jl`) and a gradient against finite differences, then the GPU kernel against the CPU.
- Kernels are in KernelAbstractions; CUDA-only code stays in the extension.
- An option of `solve` is described once, in `OPTION_SPECS` (`src/options.jl`).
- MadNLP is restricted to the versions checked, 0.11.0 and 0.12.0 (`_MADNLP_CHECKED` in `src/solve.jl`), since part of the code (`ext/CTQuantumMadNLPExt.jl`) mirrors its internals: do not add a version without checking this code and measuring the benchmarks again.
- The environment `test/gpu` is committed with its `Manifest.toml`: do not update it as a side effect.
- A change that affects speed is measured before and after, on the same machine. The benchmarks, their scripts and the records of the runs are kept outside this repository.
- Every relevant finding made while solving a problem or a class of problems (a failure, a local minimum, a start or an option that changes the outcome) is analysed, and its runs are added to the dataset of the runs, kept outside this repository. The rules of `autotune` are improved from that dataset, step by step, and come here as code and as the texts of the options.
- This repository has the code, its tests and its documentation. Internal notes, plans and comparisons with other tools do not go here: not in the files, nor in issues, pull requests, branch names or commit messages.
- Use `--startup-file=no` when running Julia.
- The public interface is made of the functions exported by `src/CTQuantum.jl`, on the models of OptimalControlModels. The internal types (`quProblem`, `quHamiltonian`, `Term`, ...) are not exported: the tests import them by `test/internals.jl`.
