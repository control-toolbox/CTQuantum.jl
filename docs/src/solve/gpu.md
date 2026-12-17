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

The trajectory is not stored: the gradient computes the states again, backwards. The memory needed is that of a few copies of the state, whatever the number of intervals.

## The options of the GPU

The kernels and their sizes are chosen by rules. `autotune(qu; device = :gpu)` shows them, and the group [Device and kernels](@ref solve-options-device) of the options describes those that can be changed. A sweep over `gpu_threads_forward` in 32, 64, 128 and 256 can gain up to 10 %.

If `device = :gpu` gives an error, `gpu_available()` is `false`: load CUDA.jl, and look at `CUDA.functional(true)`.
