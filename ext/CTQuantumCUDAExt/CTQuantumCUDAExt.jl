"""CUDA.jl extension of CTQuantum: the backend of `device = :gpu`
for the KernelAbstractions kernels of (2a), the `CuArray` glue of the
backward pass and the (2b) kernels. The extension is a directory,
`ext/CTQuantumCUDAExt/`, so that the kernel files sit next to it; a file
`ext/CTQuantumCUDAExt.jl` would shadow it."""
module CTQuantumCUDAExt

using CTQuantum, CUDA
using CUDA: CUDABackend
using KernelAbstractions

include("k2b_forward.jl")
include("k2b_backward.jl")
include("k2a_bwd_warp.jl")

"""
    gpu_resolved(P) -> NamedTuple

The GPU choices for the propagator `P` (`SolveResult.options`, `autotune`): the kernels and threads launched by its
last forward and backward passes (recorded in `P.dtables.cache`), the (2b) launch shape, and the (2a) backward
settings per block size (the workgroup of the KernelAbstractions kernel, the columns per thread of the warp kernel),
from the options of the solve, `gpu_knobs` or the Refs.
"""
function gpu_resolved(P)
    DT = P.dtables
    k = size(P.E, 2)
    fwd = get(DT.cache, :launched_forward, nothing)
    bwd = get(DT.cache, :launched_backward, nothing)
    lay = DT.host.layout
    DS = _layout_DS(lay)
    kn = _bwd_knobs(DT)
    cw = CTQuantum._knob(DT, :k2a_warp_cols, K2A_BWD_WARP_CPW[])::Int
    tw = CTQuantum._knob(DT, :k2a_warp_threads, K2A_BWD_WARP_THREADS[])::Int
    wg = CTQuantum._knob(DT, :k2a_workgroup, CTQuantum.BWD_WG[])::Int
    dmin = CTQuantum._knob(DT, :forward_rows_min_D, K2B_FWD_DROW_REF[])::Int
    warp_cols = [(D = D, cols = cw > 0 ? cw : k2a_bwd_warp_cpw(maximum(length(b.bases) for b in lay.blocks if b.D == D), k))
                 for D in DS if D < lay.n]
    return (; forward = fwd, backward = bwd, forward_rows_min_D = dmin, backward_shared_min_D = kn.dshared,
            backward_owner_min_D = kn.downer,
            k2a_workgroup = [(D = D, workgroup = CTQuantum._bwd_wg(D, wg)) for D in DS if D < lay.n],
            k2a_warp_threads = tw > 0 ? tw : 128, k2a_warp_cols = warp_cols,
            device = CUDA.name(CUDA.device()))
end

function __init__()
    CTQuantum.GPU_BACKEND[] = CUDA.CUDABackend()
    CTQuantum.FORWARD_2B[] = forward_2b!            # the (2b) forward pass whenever the column fits
    CTQuantum.BACKWARD_2B[] = backward_2b!          # the (2b) backward pass when `k2b_bwd_select` picks it
    CTQuantum.BWD_GATE_GPU[] = bwd_gate_warp!       # the (2a) backward gate kernel with a warp reduction
    CTQuantum._GPU_AVAILABLE[] = () -> CUDA.functional()  # device = :gpu needs it
    CTQuantum.FORWARD_2B_REASON[] = k2b_fwd_reason       # the error of gpu_knobs = (; forward_kernel = :k2b)
    CTQuantum._GPU_RESOLVE[] = gpu_resolved              # the GPU part of SolveResult.options and autotune
    CTQuantum._GPU_INFO[] = () -> (dev = CUDA.device();     # the device of the run record (option record)
                             (; name = CUDA.name(dev), memory = Int(CUDA.totalmem(dev)), capability = string(CUDA.capability(dev)),
                              driver = string(CUDA.driver_version()), runtime = string(CUDA.runtime_version())))
    return nothing
end

end
