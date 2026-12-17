# Benchmarks

- `cases.jl`: the benchmark problems.
- `target_controls.jl`, `target_controls.tsv`: the controls that define the target gates.
- `run.jl`: one solve with quOC, with its record.

The records of the runs, and the table built from them, are kept outside this repository. The rules of `autotune` were derived from them; the text of an option gives the measurements behind its rule where it has them (`barrier`, `linear_solver`, `multistart`, for example).

## The problems

| Case | System | Dimension | Controls |
| --- | --- | --- | --- |
| `B4_p<p>` | NV centre: a spin 1 coupled to $p-1$ spins 1/2 | $3 \cdot 2^{p-1}$ | 2 |
| `B5a_p<p>` | Heisenberg chain of $p$ qubits | $2^p$ | $2p$ |
| `B5b_p<p>` | chain of $p$ sites with four levels | $4^p$ | $2p$ |
| `B2b_p<p>` | chain of $p$ transmons with three levels | $3^p$ | $2p$ |
| `B2c` | a transmon and a cavity | 48 | 2 |

The models are in `src/Benchmarks.jl`, with dimensionless coefficients. Each problem has 1000 intervals, a duration of 50 and controls between −1 and 1. The target gate is reached exactly by known smooth controls (`target_controls.tsv`), so the optimal infidelity is 0. In a `transfer` problem only the first column of the gate matters.

A target computed again differs slightly, by $10^{-12}$ to $10^{-10}$, with the machine and the number of threads, which can change the path of the solver. `targets.sha256` has the checksums of the targets used for the recorded runs. The files themselves (49 MB) are not in the repository; with a copy of them, set `QUOC_TARGETS` to its folder.

The target controls and the starts must come from different seeds. The coefficients of `target_controls.tsv` are those of the start of seed 11 (`TARGET_SEED`), and a run tries consecutive seeds (its seed, then those of a multistart or of the retry): `bench/run.jl` refuses a run whose starts include seed 11. With the defaults (the retry tries 8 starts), take a seed from 1 to 3, or 12 and above.

The start of a run is drawn from its seed, whose numbers may change with a future version of Julia. Each record holds the controls of its start: compare them before comparing runs made with different versions.

## Running a case

The record of the run is written to `bench/runs/` (not tracked), or to the folder `QUOC_RECORD_DIR`:

```sh
julia --startup-file=no --project -t 16 bench/run.jl B4_p6 gate cpu
julia --startup-file=no --project=test/gpu -t 16 bench/run.jl B4_p6 gate gpu barrier=monotone
```

For a new problem, add its model to `src/Benchmarks.jl` and its name to `cases.jl`.
