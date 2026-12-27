# The column-resident (2b) forward kernel: one thread
# block per column, the column in dynamic shared memory for the whole pass, one launch per pass.
# The operation sequence is flattened into a device table: gate applications (with the
# block index data of `site_offsets`, so any mixed dimensions), phases of diagonal blocks
# (computed in the kernel from diag(P_k) and the coefficient grid), and copies of the column at
# the internal points. Gates are read from the packed tables in global memory (the fastest
# variant at these sizes); the gate product is generated, unrolled and inlined, and
# the kernel is specialised on the set of gate sizes D of the case. The phase vectors do not
# depend on the column: they are computed once per pass by `k2b_phase_table!` (one entry of the
# table per phase entry of the sequence) and applied by one coalesced load per entry
# (recomputed in every block they were 29 to 71 % of the pass).

using CTQuantum: Op, SWEEP, DeviceTables, substep

# entry kinds of the flattened sequence
const K2B_GATE = Int32(1)
const K2B_PHASE = Int32(2)
const K2B_STORE = Int32(3)

# exp(-iθ) without the slow-path reduction of libdevice (which uses local memory, refused
# by the tests): Cody-Waite reduction by π/2 in three 33-bit parts (exact products for |k| < 2^20,
# so |θ| < 1.6e6, bounded on the host before the launch) and the fdlibm kernels on [-π/4, π/4].
# The coefficients are those of fdlibm (k_sin.c, k_cos.c, e_rem_pio2.c), whose notice is:
#   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
#   Developed at SunPro, a Sun Microsystems, Inc. business.
#   Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice
#   is preserved.
const K2B_THETA_MAX = 1.6e6
@inline function _k2b_cis_neg(θ::Float64)
    k = round(θ * 0.63661977236758134308)                       # 2/π
    r = fma(-k, 1.57079632673412561417e+00, θ)
    r = fma(-k, 6.07710050630396597660e-11, r)
    r = fma(-k, 2.02226624871116645580e-21, r)
    z = r * r
    sp = fma(z, fma(z, fma(z, fma(z, fma(z, 1.58969099521155010221e-10, -2.50507602534068634195e-08),
             2.75573137070700676789e-06), -1.98412698298579493134e-04), 8.33333333332248946124e-03),
             -1.66666666666666324348e-01)
    sn = fma(r * z, sp, r)
    cp = fma(z, fma(z, fma(z, fma(z, fma(z, -1.13596475577881948265e-11, 2.08757232129817482790e-09),
             -2.75573143513906633035e-07), 2.48015872894767294178e-05), -1.38888888888741095749e-03),
             4.16666666666666019037e-02)
    hz = 0.5 * z
    w = 1.0 - hz
    cs = w + (((1.0 - w) - hz) + z * z * cp)
    q = unsafe_trunc(Int32, k) & Int32(3)
    sθ, cθ = q == 0 ? (sn, cs) : q == 1 ? (cs, -sn) : q == 2 ? (-sn, -cs) : (-cs, sn)
    return ComplexF64(cθ, -sθ)
end

# x ← G x on the group b0 + offs[o0 + 1 : o0 + D] of the shared column sh (ComplexF64)
@generated function _k2b_group!(sh, G, g, b0, offs, o0, ::Val{D}) where {D}
    os = [:($(Symbol(:o, h)) = @inbounds offs[o0+$h]) for h in 1:D]
    xs = [:($(Symbol(:x, h)) = @inbounds sh[b0+$(Symbol(:o, h))+1]) for h in 1:D]
    rows = map(1:D) do r
        acc = :(zero(ComplexF64))
        for h in 1:D
            acc = :(muladd(@inbounds(G[$r, $h, g]), $(Symbol(:x, h)), $acc))
        end
        :($(Symbol(:y, r)) = $acc)
    end
    st = [:(@inbounds sh[b0+$(Symbol(:o, h))+1] = $(Symbol(:y, h))) for h in 1:D]
    quote
        Base.@_inline_meta
        $(os...); $(xs...); $(rows...); $(st...)
        nothing
    end
end

# The row variant of one gate application (large D, few groups): thread t computes the row r = t mod D of the
# group q0 + t div D, each chunk holding whole groups (T div D of them), so that every read of a chunk precedes
# its writes (one barrier between), and n entries keep up to n threads busy, against ng = n / D with one thread
# per group. Per thread one row of the gate and no set of 2D values to keep in registers (one thread per group: 255
# registers and 664 B of spill at D = 9). The trip count is uniform over the block (the barriers); the caller's
# barrier after the entry closes the last chunk.
@generated function _k2b_rows!(sh, G, g, bases, bo, ng, offs, o0, t, T, ::Val{D}) where {D}
    acc = :(zero(ComplexF64))
    for h in 1:D
        acc = :(muladd(@inbounds(G[r+Int32(1), $h, g]), @inbounds(sh[b0+offs[o0+$h]+1]), $acc))
    end
    quote
        Base.@_inline_meta
        gpc = T ÷ Int32($D)
        qq = t ÷ Int32($D)
        r = t - qq * Int32($D)
        q0 = Int32(0)
        while q0 < ng
            q = q0 + qq
            act = (qq < gpc) & (q < ng)
            b0 = act ? (@inbounds bases[bo+q+1]) : Int32(0)
            y = act ? $acc : zero(ComplexF64)
            sync_threads()
            act && (@inbounds sh[b0+offs[o0+r+Int32(1)]+1] = y)
            q0 += gpc
            q0 < ng && sync_threads()
        end
        nothing
    end
end

# the groups q = t, t + T, ... of one gate application, for the gate size D of the entry; the row variant
# (`_k2b_rows!`) for the sizes D in ROWS (`k2b_fwd_rows`)
@generated function _k2b_gate_dispatch!(::Val{DS}, D, sh, G, g, bases, bo, ng, offs, o0, t, T,
                                        ::Val{ROWS} = Val(())) where {DS,ROWS}
    ex = :(nothing)
    for d in reverse(DS)
        ex = d in ROWS ? quote
            if D == $d
                _k2b_rows!(sh, G, g, bases, bo, ng, offs, o0, t, T, Val($d))
            else
                $ex
            end
        end : quote
            if D == $d
                q = t
                while q < ng
                    @inbounds b0 = bases[bo+q+1]
                    _k2b_group!(sh, G, g, b0, offs, o0, Val($d))
                    q += T
                end
            else
                $ex
            end
        end
    end
    quote
        Base.@_inline_meta
        $ex
    end
end

"""
    k2b_forward_kernel!(Q, S, G, PH, seq, bases, offs, blk, Dk, n, nseq, ::Val{DS}, ::Val{ROWS})

The (2b) forward pass. `Q` (`n × ncol`) is read once into shared memory and written once;
`seq` (`5 × nseq`, Int32): kind, then (gate: gate index, block); (phase: class, j1, j2, slot
`p` of the phase table `PH[:, p]`, weights in `wts[:, e]`); (store: point slot); `blk`
(`3 × nblocks`): offset into `bases`, number of groups, offset into `offs`; `Dk` the block
sizes; `PH` (`n × nph`) the phase vectors of the pass (`k2b_phase_table!`); `S`
(`n × ncol × M`) the states at the points; `DS` the gate sizes of the layout, `ROWS` those applied by rows
(`k2b_fwd_rows` at the threads of the launch: every size in `ROWS` at most the number of threads).
"""
function k2b_forward_kernel!(Q, S, G, PH, seq, bases, offs, blk, Dk, n, nseq, ::Val{DS}, ::Val{ROWS}) where {DS,ROWS}
    # unchecked conversions: a checked Int32(...) keeps an InexactError path whose frame sits
    # in local memory (the tests refuse it)
    col = blockIdx().x % Int32
    T = blockDim().x % Int32
    t = (threadIdx().x - 1) % Int32
    # @inbounds: the launch sets shmem = 16 n; the device-side size check keeps an exception
    # call whose frame is 32 B of local memory (the tests require CUDA.memory(k).local == 0)
    sh = @inbounds CuDynamicSharedArray(ComplexF64, n)
    i = t
    while i < n
        @inbounds sh[i+1] = Q[i+1, col]
        i += T
    end
    sync_threads()
    for e in 1:nseq
        @inbounds kind = seq[1, e]
        if kind == K2B_GATE
            @inbounds g = seq[2, e]
            @inbounds bi = seq[3, e]
            @inbounds bo = blk[1, bi]
            @inbounds ng = blk[2, bi]
            @inbounds o0 = blk[3, bi]
            @inbounds D = Dk[bi]
            _k2b_gate_dispatch!(Val(DS), D, sh, G, g, bases, bo, ng, offs, o0, t, T, Val(ROWS))
        elseif kind == K2B_PHASE
            @inbounds p = seq[5, e]
            x = t
            while x < n
                @inbounds sh[x+1] *= PH[x+1, p]
                x += T
            end
        else   # store: the column at an internal point
            @inbounds m = seq[2, e]
            x = t
            while x < n
                @inbounds S[x+1, col, m] = sh[x+1]
                x += T
            end
        end
        sync_threads()
    end
    i = t
    while i < n
        @inbounds Q[i+1, col] = sh[i+1]
        i += T
    end
    return
end

"""
    k2b_phase_table_kernel!(PH, dcoef, dg, seq, wts, cdk, cdterms, phe, n)

`PH[x, p] = exp(-i θ_p(x))` for the phase entry `e = phe[p]` of the sequence: class `l`,
coefficient columns `j1`, `j2` and weights `ω1`, `ω2` of the entry, `θ_p(x) = Σ_k (ω1 c_{j1,k}
+ ω2 c_{j2,k}) diag(P_k)_x` over the diagonal terms of the class (the same arithmetic, in the
same order, as the per-column computation it replaces). Grid: `p` over `blockIdx().x`, `x` over the threads
and `blockIdx().y`: CUDA allows 2^31 - 1 blocks in x and 65535 in y, and a long pass has more phases than that.
"""
function k2b_phase_table_kernel!(PH, dcoef, dg, seq, wts, cdk, cdterms, phe, n)
    x = ((blockIdx().y - 1) * blockDim().x + threadIdx().x - 1) % Int32
    p = blockIdx().x % Int32
    x < n || return
    @inbounds e = phe[p]
    @inbounds l = seq[2, e]
    @inbounds j1 = seq[3, e]
    @inbounds j2 = seq[4, e]
    @inbounds ω1 = wts[1, e]
    @inbounds ω2 = wts[2, e]
    @inbounds k0 = cdk[1, l]
    @inbounds k1 = cdk[2, l]
    θ = 0.0
    for tt in k0:k1
        @inbounds kk = cdterms[tt]
        @inbounds d = dg[kk, x+1]
        @inbounds θ = muladd(ω1 * dcoef[j1, kk], d, θ)
        if j2 > 0
            @inbounds θ = muladd(ω2 * dcoef[j2, kk], d, θ)
        end
    end
    @inbounds PH[x+1, p] = _k2b_cis_neg(θ)
    return
end

"""
    K2BData

The device data of the (2b) pass of one propagator (built once, cached in the device tables):
the flattened sequence, the block index data, the gate sizes, the diagonal terms per class.
"""
struct K2BData
    seq::CuMatrix{Int32}
    wts::CuMatrix{Float64}
    bases::CuVector{Int32}
    offs::CuVector{Int32}
    blk::CuMatrix{Int32}
    Dk::CuVector{Int32}
    cdk::CuMatrix{Int32}
    cdterms::CuVector{Int32}
    DS::Tuple
    nseq::Int
    M::Int
    stores::Vector{Tuple{Int,Int}}   # (j, position of the first store entry of interval j), for the backward
    phe::CuVector{Int32}             # the sequence entry of each phase slot p (the table PH[:, p])
    nph::Int
end

const K2B_PASSES = Ref(0)   # (2b) passes run (tests: (2b) did apply)

const K2B_DMAX = 16

# the forward applies a gate size D by rows (`_k2b_rows!`) when D ≥ K2B_FWD_DROW and its blocks have fewer groups
# than the block of the launch has threads (`k2b_fwd_rows`), otherwise one thread per group. The Refs (read at
# each launch: threshold, the group condition, the thread override with 0 for `k2b_threads`) are for the timing
# studies; the threshold and the threads are the process-wide defaults of the
# internal setting forward_rows_min_D and of the option gpu_threads_forward of solve, which override them when given;
# the group condition stays part of the rule (K2B_FWD_NGRULE[] = false: a study switch only)
const K2B_FWD_DROW = 9
const K2B_FWD_DROW_REF = Ref(K2B_FWD_DROW)
const K2B_FWD_NGRULE = Ref(true)
const K2B_FWD_THREADS = Ref(0)

"""`k2b_fwd_rows(lay, T)`: the gate sizes D the (2b) forward applies by rows at T threads per block: D ≥
`K2B_FWD_DROW` and every block of size D with fewer than T groups (A100: rows 1.7 to 2.5 times
faster on B2(b) p = 2 to 5 (D = 9: 1 to 27 groups at 128 threads) and 1.1 to 2.0 on B5(b) p = 3, 4
(D = 16: 4, 16 groups at 64), 0.75 on B5(b) p = 5 (64 groups at 64 threads), slower for D ≤ 6).

A size larger than T is never applied by rows (a chunk holds T div D ≥ 1 groups)."""
function k2b_fwd_rows(lay, T; dmin::Integer = K2B_FWD_DROW_REF[])
    Ds = sort(unique(b.D for b in lay.blocks))
    return Tuple(d for d in Ds if d >= dmin && d <= T &&
                 (!K2B_FWD_NGRULE[] || all(b -> length(b.bases) < T, (b for b in lay.blocks if b.D == d))))
end

function k2b_data(DT::DeviceTables, ops::Vector{Op}, points::AbstractVector{<:Integer})
    T = DT.host
    lay = T.layout
    σ = substep(lay, T.h)
    seq = Int32[]; wts = Float64[]
    stores = Tuple{Int,Int}[]
    phe = Int32[]
    function push_entry!(kind, a, b = 0, c = 0, d = 0; ω1 = 0.0, ω2 = 0.0)
        append!(seq, Int32[kind, a, b, c, d]); append!(wts, (ω1, ω2))
    end
    for op in ops
        if op.kind == SWEEP
            for i in lay.class_blocks[op.l]
                push_entry!(K2B_GATE, T.gate[op.w, i, op.j], i)
            end
            if !isempty(lay.class_diag[op.l])
                push!(phe, Int32(length(seq) ÷ 5 + 1))
                push_entry!(K2B_PHASE, op.l, op.j1, op.j2, length(phe); ω1 = op.p1 * σ, ω2 = op.p2 * σ)
            end
        else
            push!(stores, (op.j, length(seq) ÷ 5 + 1))
            for (m, ji) in enumerate(points)
                ji == op.j && push_entry!(K2B_STORE, m)
            end
        end
    end
    nseq = length(seq) ÷ 5
    bases = Int32[]; offs = Int32[]; blk = Int32[]; Dk = Int32[]
    for b in lay.blocks
        append!(blk, Int32[length(bases), length(b.bases), length(offs)])
        append!(bases, Int32.(b.bases)); append!(offs, Int32.(b.offs)); push!(Dk, b.D)
    end
    cdk = Int32[]; cdterms = Int32[]
    for l in 1:lay.L
        k0 = length(cdterms) + 1
        append!(cdterms, Int32.(lay.class_diag[l]))
        append!(cdk, Int32[k0, length(cdterms)])
    end
    isempty(cdterms) && push!(cdterms, Int32(1))
    DS = Tuple(sort(unique(Int.(Dk))))
    return K2BData(CuArray(reshape(seq, 5, :)), CuArray(reshape(wts, 2, :)), CuArray(bases), CuArray(offs),
                   CuArray(reshape(blk, 3, :)), CuArray(Dk), CuArray(reshape(cdk, 2, :)), CuArray(cdterms), DS, nseq,
                   length(points), stores, CuArray(isempty(phe) ? Int32[1] : phe), length(phe))
end

"""`k2b_phase_table!(DT, data)`: the phase vectors of the pass (`n × nph`, cached buffer),
from the coefficient grid of the current iterate (`DT.dcoef`); one launch, before the (2b)
forward or backward launch."""
function k2b_phase_table!(DT::DeviceTables, data::K2BData)
    n = DT.host.layout.n
    PH = get!(() -> CuArray{ComplexF64}(undef, n, max(data.nph, 1)), DT.cache, (:k2b_PH, n, data.nph))::CuMatrix{ComplexF64}
    data.nph == 0 && return PH
    th = min(256, n)
    @cuda threads = th blocks = (data.nph, cld(n, th)) k2b_phase_table_kernel!(PH, DT.dcoef, DT.dg, data.seq, data.wts,
        data.cdk, data.cdterms, data.phe, Int32(n))
    return PH
end

"""`k2b_threads(n, D)`: threads per block of the (2b) forward kernel, from the dimension n and the largest
block D of the layout (measured under BM4 on the selected layouts, H100 and A100): 32 when 6 ≤ D ≤ 8 and
512 ≤ n < 2048 (B4 p = 9: 10 % faster on the H100, 17 % on the A100); 64 when 6 ≤ D ≤ 8 and 256 ≤ n <
512 (B4 p = 8: the forward kernel 1.81 times faster than with 128 on the H100, and 1.43 times on the
A100; B4 p = 7 and 9 unchanged); 64 when D ≥ 16 and n < 512 (B5(b) p = 4: 37 % faster on the A100, H100
unchanged); otherwise the general rule, 128 below n = 512 and 64 from 512. No loss on the seven BM4
rows; B5(a) p = 10 and B5(b) p = 5, where the best count differs between the GPUs, keep
the general rule."""
function k2b_threads(n, D)
    6 <= D <= 8 && 512 <= n < 2048 && return 32
    6 <= D <= 8 && 256 <= n < 512 && return 64
    D >= 16 && n < 512 && return 64
    return n < 512 ? 128 : 64
end
k2b_maxD(DT) = maximum(b -> b.D, DT.host.layout.blocks)

"""`k2b_applicable(DT)`: the column fits in shared memory and every block has D ≤ 16 (larger blocks, the dense layout at n > 16, run (2a))."""
function k2b_applicable(DT::DeviceTables)
    DT.backend isa CUDABackend || return false
    return _k2b_fits(DT.host.layout)
end
_k2b_fits(lay) = 16 * lay.n <= CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) &&
                 all(b -> b.D <= K2B_DMAX, lay.blocks)

# the (2b) forward reads the phase table whenever it runs, the (2b) backward as well
CTQuantum._forward_phase_table(::CUDABackend, lay, forward_kernel::Symbol) = forward_kernel !== :k2a && _k2b_fits(lay)
CTQuantum._backward_phase_table(::CUDABackend, P) = P.backward_kernel !== :k2a && k2b_bwd_reason(P) === nothing

CTQuantum._out_of_device_memory(::CUDA.OutOfGPUMemoryError) = true

# the memory that an allocation can take: free on the device, or held by the pool of CUDA.jl and not used, within the
# hard limit of CUDA.jl. `collect`: after a garbage collection
function CTQuantum._device_free_memory(::CUDABackend; collect::Bool = false)
    collect && (GC.gc(true); CUDA.reclaim())
    used, cached = coalesce(CUDA.used_memory(), 0), coalesce(CUDA.cached_memory(), 0)
    free = CUDA.free_memory() + max(cached - used, 0)
    hard = CUDA.CUDACore.memory_limits().hard  # not exported by CUDA
    return hard > 0 ? clamp(Int(hard) - used, 0, free) : free
end

"""`k2b_fwd_reason(DT)`: `nothing` if the (2b) forward applies to the device tables at the current iterate, else why
not (the error of `forward_kernel = :k2b`)."""
function k2b_fwd_reason(DT::DeviceTables)
    DT.backend isa CUDABackend || return "not a CUDA backend"
    lay = DT.host.layout
    16 * lay.n <= CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) ||
        return "the column (16 n = $(16 * lay.n) B) does not fit in shared memory"
    all(b -> b.D <= K2B_DMAX, lay.blocks) || return "a block with D > $(K2B_DMAX)"
    _k2b_theta_bound(DT) < K2B_THETA_MAX || return "phase angles above $(K2B_THETA_MAX)"
    return nothing
end

"""`k2b_cached(DT, ops, points)`: the (2b) sequence of the propagator, built once. The cached
entry holds `ops`, so an identity test is safe (the gate indices are fixed when the tables
are built)."""
function k2b_cached(DT::DeviceTables, ops::Vector{Op}, points::AbstractVector{<:Integer})
    c = get(DT.cache, :k2b, nothing)
    if c === nothing || c[1] !== ops || c[2] != points
        c = (ops, collect(points), k2b_data(DT, ops, points))
        DT.cache[:k2b] = c
    end
    return c[3]::K2BData
end

"""`_k2b_theta_bound(DT)`: a bound on the phase angles |θ| of the pass, from the coefficient
grid of the current iterate (host copy), the weights and diag(P_k)."""
function _k2b_theta_bound(DT::DeviceTables)
    T = DT.host
    lay = T.layout
    isempty(lay.dterms) && return 0.0
    ωmax = abs(substep(lay, T.h)) *          # the step is negative on the way back of a costate
            maximum(w -> maximum(abs, w; init = 0.0), lay.weights; init = 0.0) * 2
    return ωmax * sum(i -> maximum(abs, view(T.dcoef, :, i); init = 0.0) * maximum(abs, view(lay.dg, i, :); init = 0.0),
                      eachindex(lay.dterms); init = 0.0)
end

"""
    forward_2b!(Q, DT, ops, stored, points) -> Bool

The (2b) forward pass (one launch); `false` when it does not apply.
"""
function forward_2b!(Q, DT::DeviceTables, ops::Vector{Op}, stored::AbstractVector, points::AbstractVector{<:Integer})
    k2b_applicable(DT) || return false
    _k2b_theta_bound(DT) < K2B_THETA_MAX || return false
    data = k2b_cached(DT, ops, points)
    K2B_PASSES[] += 1
    n, k = size(Q, 1), size(Q, 2)
    Q2 = reshape(Q, n, k)
    # the states at the points, written by the kernel (no zeroing needed), kept between passes
    S = get!(() -> CuArray{ComplexF64}(undef, max(n, 1), data.M == 0 ? 1 : k, max(data.M, 1)), DT.cache,
             (:k2b_S, n, k, data.M))::CuArray{ComplexF64,3}
    shmem = 16 * n
    PH = k2b_phase_table!(DT, data)
    tk = CTQuantum._knob(DT, :gpu_threads_forward, K2B_FWD_THREADS[])::Int              # option gpu_threads_forward
    T = tk > 0 ? tk : k2b_threads(n, k2b_maxD(DT))
    # the sizes by rows depend on the layout, T, the threshold and the study Ref only: computed once per such key
    dmin = CTQuantum._knob(DT, :forward_rows_min_D, K2B_FWD_DROW_REF[])::Int       # internal setting
    rows = get!(() -> Val(k2b_fwd_rows(DT.host.layout, T; dmin)), DT.cache, (:k2b_rows, T, dmin, K2B_FWD_NGRULE[]))
    DT.cache[:launched_forward] = (; kernel = :k2b, threads = T, rows = CTQuantum._dval(rows))
    kern = @cuda launch = false always_inline = true k2b_forward_kernel!(Q2, S, DT.G, PH, data.seq, data.bases, data.offs,
        data.blk, data.Dk, Int32(n), data.nseq, Val(data.DS), rows)
    shmem > 48 * 1024 && (CUDA.attributes(kern.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem)
    T <= CUDA.maxthreads(kern) ||
        throw(ArgumentError("gpu_threads_forward = $T: the (2b) forward kernel allows at most $(CUDA.maxthreads(kern)) threads here"))
    kern(Q2, S, DT.G, PH, data.seq, data.bases, data.offs, data.blk, data.Dk, Int32(n), data.nseq, Val(data.DS), rows;
         threads = T, blocks = k, shmem)
    for m in 1:data.M
        copyto!(stored[m], view(S, :, :, m))
    end
    KernelAbstractions.synchronize(DT.backend)
    return true
end
