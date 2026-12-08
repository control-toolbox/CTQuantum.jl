# Benchmarks

- `cases.jl`: the benchmark problems.
- `target_controls.jl`, `target_controls.tsv`: the controls that define the target gates.
- `run.jl`: one solve with quOC, recorded for the dataset.
- `dataset/`: all the recorded runs, as one table. The rules of `autotune` were derived from it, and it is meant to grow.

## The problems

| Case | System | Dimension | Controls |
| --- | --- | --- | --- |
| `B4_p<p>` | NV centre: a spin 1 coupled to $p-1$ spins 1/2 | $3 \cdot 2^{p-1}$ | 2 |
| `B5a_p<p>` | Heisenberg chain of $p$ qubits | $2^p$ | $2p$ |
| `B5b_p<p>` | chain of $p$ sites with four levels | $4^p$ | $2p$ |
| `B2b_p<p>` | chain of $p$ transmons with three levels | $3^p$ | $2p$ |
| `B2c` | a transmon and a cavity | 48 | 2 |

The models are in `src/Benchmarks.jl`, with dimensionless coefficients. Each problem has 1000 intervals, a duration of 50 and controls between −1 and 1. The target gate is reached exactly by known smooth controls (`target_controls.tsv`), so the optimal infidelity is 0. In a `transfer` problem only the first column of the gate matters.

A target computed again differs slightly, by $10^{-12}$ to $10^{-10}$, with the machine and the number of threads, which can change the path of the solver. `targets.sha256` has the checksums of the targets used for the stored runs. The files themselves (49 MB) are not in the repository; with a copy of them, set `QUOC_TARGETS` to its folder.

The start of a run is drawn from its seed, whose numbers may change with a future version of Julia. Each record holds the controls of its start: compare them before comparing runs made with different versions.

The dataset also has older runs on B1 (an NV centre with two nuclear spins) and B2(a) (one transmon), which `run.jl` does not offer, and runs with 20 or 40 intervals.

## Adding a run to the dataset

1. Run the case. The record is written to `dataset/runs/`:

   ```sh
   julia --startup-file=no --project -t 16 bench/run.jl B4_p6 gate cpu
   julia --startup-file=no --project=test/gpu -t 16 bench/run.jl B4_p6 gate gpu barrier=monotone
   ```

2. Rebuild the table:

   ```sh
   julia --startup-file=no --project=bench/dataset -e 'using Pkg; Pkg.instantiate()'
   julia --startup-file=no --project=bench/dataset bench/dataset/build.jl
   ```

3. Commit the record and the table, and open a pull request. A test checks that the table matches the records.

For a new problem, add its model to `src/Benchmarks.jl` and its name to `cases.jl`.
