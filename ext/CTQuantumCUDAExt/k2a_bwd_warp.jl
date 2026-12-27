# The (2a) backward gate kernel with a warp-level reduction (CUDA only).
# The work split of the KernelAbstractions kernel (`_ka_bwd_gate_kernel!`): one thread per group of the
# block and stretch of `cpw` columns, Q ← G' Q, Λ_a ← G' Λ_a and the outer products summed in registers. The 2 D^2 sums
# are then reduced by recursive halving across the warp and across the warps of the block (`_block_reduce_gate!` of the
# (2b) backward), one atomic per value per block, in place of the tree in local memory with log2(WG) synchronised rounds
# over 2 D^2 values (87 percent of the B4 p = 6 backward: 26 µs per launch, H100).

using CTQuantum: _load_group, _store_group!

function k2a_bwd_warp_kernel!(Q, Λ, Tacc, G, g, bases, offs, ngroups, ncol, cpw, na, aslot, total, ::Val{D},
                              ::Val{NW}) where {D,NW}
    T = blockDim().x % Int32
    t = (threadIdx().x - 1) % Int32
    lane = t & Int32(31)
    warp = t >> Int32(5)
    w = (blockIdx().x - 1) % Int32 * T + t
    sh = @inbounds CuDynamicSharedArray(Float64, (2 * D * D, NW))
    valid = w < total
    ng = ngroups % Int32
    # unchecked division (ng > 0, set by the host): `÷` keeps a DivideError path whose frame sits in local memory
    cb = Core.Intrinsics.sdiv_int(w, ng)
    q = w - cb * ng
    b0 = valid ? (@inbounds bases[q+Int32(1)]) : Int32(0)
    c0 = cb * cpw + Int32(1)
    c1 = valid ? min(c0 + cpw - Int32(1), ncol) : c0 - Int32(1)
    if na == 0
        for c in c0:c1
            x = _load_group(Q, b0, offs, c, 1, Val(D))
            _store_group!(Q, b0, offs, c, 1, _adj_rows(G, g, x))
        end
    end
    for a in Int32(1):na
        acc = _zero_acc(Val(2 * D * D))
        for c in c0:c1
            if a == 1
                x = _load_group(Q, b0, offs, c, 1, Val(D))
                p = _adj_rows(G, g, x)
                _store_group!(Q, b0, offs, c, 1, p)
            else
                p = _load_group(Q, b0, offs, c, 1, Val(D))        # already G' Q
            end
            l = _load_group(Λ, b0, offs, c, a, Val(D))
            _store_group!(Λ, b0, offs, c, a, _adj_rows(G, g, l))
            acc = _outer_acc(acc, p, l)
        end
        @inbounds ℓ = aslot[a]
        _block_reduce_gate!(Tacc, sh, acc, g, ℓ, lane, warp, Val(D), Val(NW))
    end
    return
end

"""Threads per block of the warp-reduced (2a) backward (a multiple of 32) and columns per
thread; `K2A_BWD_WARP_THREADS[] > 0` and `K2A_BWD_WARP_CPW[] > 0` override the defaults
(tuning); they are the process-wide defaults of the internal settings k2a_warp_threads and
k2a_warp_cols, which override them when given."""
const K2A_BWD_WARP_THREADS = Ref(0)
const K2A_BWD_WARP_CPW = Ref(0)
const K2A_BWD_WARP_CALLS = Ref(0)

"""`k2a_bwd_warp_cpw(ngroups, ncol)`: columns per thread, the largest of 1, 2, 4, 8 that keeps
at least 16384 threads (the GPU filled: 132 SMs × 128 on the H100); from a sweep
(H100): best at 1 on B4 p = 6 (1536 threads) and B5(a) p = 8 (16384), at 4 on
B4 p = 9 (98304 / 4)."""
function k2a_bwd_warp_cpw(ngroups::Integer, ncol::Integer)
    c = 1
    for cc in (2, 4, 8)
        ngroups * cld(ncol, cc) >= 16384 && (c = cc)
    end
    return c
end

"""
    bwd_gate_warp!(dw, DT, g, i, b, na, sums = true) -> Bool

Gate `g` (block `b`, not the dense block) of the (2a) backward with the warp-level reduction;
`false` when the backend is not CUDA or the block needs no sums (`sums = false`):
the KernelAbstractions kernel, or its apply-only variant, runs.
"""
function bwd_gate_warp!(dw, DT, g::Int, i::Int, b, na::Int, sums::Bool = true)
    (DT.backend isa CUDABackend && sums) || return false
    k = size(dw.Q, 2)
    ngroups = length(b.bases)
    cw = CTQuantum._knob(DT, :k2a_warp_cols, K2A_BWD_WARP_CPW[])::Int
    cpw = cw > 0 ? cw : k2a_bwd_warp_cpw(ngroups, k)
    total = ngroups * cld(k, cpw)
    total < typemax(Int32) || throw(ArgumentError("(2a) backward: too many work items for 32-bit indices"))
    tw = CTQuantum._knob(DT, :k2a_warp_threads, K2A_BWD_WARP_THREADS[])::Int
    threads = tw > 0 ? tw : 128
    NW = threads ÷ 32
    D = b.D
    shmem = 8 * 2 * D^2 * NW
    # the static limit of dynamic shared memory (no opt-in here): a thread count too large for D is an error, not a
    # failed launch (k2a_warp_threads)
    shmem <= 48 * 1024 || throw(ArgumentError("k2a_warp_threads = $threads: the warp-reduced (2a) backward needs " *
                                              "$shmem B of shared memory for D = $D (at most 49152); use fewer threads"))
    @cuda always_inline = true threads = threads blocks = cld(total, threads) shmem = shmem k2a_bwd_warp_kernel!(
        dw.Q, dw.Λ, dw.Tacc, DT.G, g, DT.bases[i], DT.offs[i], Int32(ngroups), Int32(k), Int32(cpw), Int32(na),
        dw.aslot, Int32(total), Val(D), Val(NW))
    K2A_BWD_WARP_CALLS[] += 1
    return true
end
