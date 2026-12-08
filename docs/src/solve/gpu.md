# [GPU](@id solve-gpu)

```julia
using quOC, CUDA
r = solve(qu; device = :gpu)
```

Nothing else changes, in the model or in the result. The propagation and its gradient run on the GPU, which is where the time goes on a large system; the optimisation solver stays on the CPU. One NVIDIA GPU is used.

## When it is worth it

It depends on the dimension ``n`` of the system and on the number of columns of the state.

1. *A gate*, with its ``n`` columns: the CPU is as fast or faster below ``n = 48``, and the GPU is faster above, by a factor that grows with ``n``.
2. *A state*, with one column: the GPU is about twice as fast from ``n = 768`` on, and slower below.

The [large register](../examples/large-register.md), of dimension 768, shows what can be gained. The other [examples](@ref examples-gallery) were run on the same GPU, but most of them are small enough for a CPU.

## Memory

The trajectory is not stored: the gradient computes the states again, backwards. The memory needed is that of a few copies of the state, whatever the number of intervals.

## The options of the GPU

The kernels and their sizes are chosen by rules. `autotune(qu; device = :gpu)` shows them, and the group [Device and kernels](@ref solve-options-device) of the options describes those that can be changed. A sweep over `gpu_threads_forward` in 32, 64, 128 and 256 can gain up to 10 %.

If `device = :gpu` gives an error, `gpu_available()` is `false`: load CUDA.jl, and look at `CUDA.functional(true)`.
