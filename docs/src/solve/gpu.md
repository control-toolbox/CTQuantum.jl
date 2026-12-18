# [GPU](@id solve-gpu)

```julia
using quOC, CUDA
sol = solve(qu; device = :gpu)
```

Nothing else changes in the model. The result may differ by the error of the splitting: on a small system the GPU can group the terms into other layers than the CPU, and `propagate(sol; device = :gpu)` reproduces the layers of the solve. The state and the costate of the solution are computed on the GPU too, when they are read, and kept on the CPU. The propagation and its gradient run on the GPU, which is where the time goes on a large system; the optimisation solver stays on the CPU. One NVIDIA GPU is used.

## When it is worth it

It depends on the dimension ``n`` of the system and on the number of columns of the state.

1. *A gate*, with its ``n`` columns: the CPU is as fast or faster below ``n = 48``, and the GPU is faster above, by a factor that grows with ``n``.
2. *A state*, with one column: the CPU is close to the GPU up to ``n = 256`` (the GPU is 1.2 times faster there), and the GPU is 2.5 to 3 times faster from ``n = 384`` to ``n = 1024``. These factors are per iteration, for an H100 against 16 cores of an AMD EPYC 9124.

The [large register](../examples/large-register.md), of dimension 768, shows what can be gained. The other [examples](@ref examples-gallery) were run on the same GPU, but most of them are small enough for a CPU.

## Memory

The trajectory is not stored: the gradient computes the states again, backwards. The memory needed is that of a few copies of the state, and of the tables of the pass, which grow with the number ``N`` of intervals and the number ``s`` of substeps:

1. *The gates*: ``16 D^2`` bytes for each gate, where ``D`` is the size of the largest block, and twice that with the gradient of one output.
2. *The phases*: ``16 n`` bytes for each phase. The diagonal terms of the Hamiltonian that are not grouped with others are applied as phases. With the default composition, there are none on some systems, and ``6 N s + 1`` on many others.

For instance, a system of dimension ``n = 2304`` with phases takes 0.22 GB for them at ``N = 1000`` and ``s = 1``, and 1.8 GB at ``s = 8``, against 0.08 GB for one copy of the state of a gate.

quOC compares this memory with what is free on the GPU before it allocates the tables. If they do not fit, `solve` stops with an error that gives both figures: reduce `N` or `substeps`, or use `device = :cpu`. With `substeps = :auto`, a refinement stage that does not fit is not run: the result of the previous stage is returned, and a warning and `message(sol)` say so. Above ``n = 1024`` (`dense_max_verify`), the verification of the result runs a pass with twice the substeps on the GPU, whose tables must fit as well. If they do not, the result is returned unverified: `infos(sol)[:verification]` is `nothing`, and a warning and `message(sol)` say so. `successful(sol)` is then `false` with `substeps = :auto` or `g_target`, which promise a checked result; with a fixed `substeps` it follows the solver.

## The options of the GPU

The kernels and their sizes are chosen by rules. `autotune(qu; device = :gpu)` shows them, and the group [Device and kernels](@ref solve-options-device) of the options describes those that can be changed. A sweep over `gpu_threads_forward` in 32, 64, 128 and 256 can gain up to 10 %.

If `device = :gpu` gives an error, `gpu_available()` is `false`: load CUDA.jl, and look at `CUDA.functional(true)`.
