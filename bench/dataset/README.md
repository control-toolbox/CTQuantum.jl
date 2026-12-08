# Dataset of the runs

`dataset.tsv` has one line per run. `build.jl` makes it from two sources:

- `runs/`: the records written by `solve(...; record = dir, record_tag = ...)`. Each has the problem, all the options, the machine, the versions, the start and the final controls. Large arrays are in the `.bin` file beside the `.json`.
- `logs.tsv`: 983 runs of the proof of concept, qOC.jl, made without a record (November and December 2026). This file does not change any more.

The 31 records named `qoc-run-*` also come from qOC.jl. The `.bin` file of `qoc-run-20261128T020357-240108-0` (17 MB) is not in the repository.

| Column | Meaning |
| --- | --- |
| `source` | `record`, `logs` (rebuilt from the logs) or `tables` (runs of qOC.jl taken from its result tables) |
| `benchmark`, `p`, `problem` | the case, its size, and `gate` or `transfer` |
| `n`, `m`, `N` | dimension, number of controls, number of intervals |
| `device`, `gpu`, `cpu`, `threads` | where it ran |
| `solver`, `barrier` | the solver and the barrier option, as given or by default |
| `barrier_run` | the barrier of the stage returned, when recorded (it changes after a warm start) |
| `linear_solver` | the linear solver of MadNLP that ran, `ldl` or `mumps` |
| `options` | the options given, or `default` |
| `start` | the seed of the start, or `given` for a start supplied by the user |
| `retry` | `none` (switched off), `not run`, or `run, kept k`: 1 for the first solve, 2 for the multistart |
| `status`, `converged` | the outcome |
| `g` | the final cost, here an infidelity. In the lines without a record, the value by exact propagation when it is known |
| `iterations`, `time_s` | all iterations; preprocessing and solver time, without the final check |
| `job`, `commit`, `file` | the job, the commit of the package and the record. For the runs of qOC.jl, the job and the commit are only labels, since qOC.jl is not public |

An empty cell means that the value was not recorded.

Some of the runs of `logs.tsv` need care:

- The runs with N = 20 or 40 belong to a study of the compositions, which the table does not name: runs that look alike can differ by their composition or their layers.
- `status = converged` with `converged = false`: the solver converged, but the discretisation error was still too large after the last refinement.
- `fallback`, `coarse`, `scale`, `lowfreq` and `multistart=8,200` are options or starting strategies that were tried and not kept.
- `p = 9+14N` is B4 with p = 9 and the nitrogen nucleus, of dimension 2304.
