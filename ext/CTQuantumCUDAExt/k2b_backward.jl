# The column-resident (2b) backward kernel:
# one launch per adjoint, one thread block per column, the state column and the adjoint
# column in dynamic shared memory for the whole pass. Each launch runs the (2b) sequence of the
# forward kernel in reverse from q_N: the state recomputed by G', the adjoint updated by G' once
# active (from the store of its instant down), the reductions summed over the block
# (warp-level halving, then across warps) and added to the accumulators by one Float64 atomic per
# value per block. The diagonal reductions of the phases are done in the kernel. One launch also
# records the states at the points and the recovered q_0 (the drifts). Rule per block size:
# D ≤ 4 sums in registers, D = 5, 6 accumulators in a shared slab, D = 7 to 16 the
# owner variant (the D × D sums split over the threads); both columns and the accumulators fit, n_col is
# at least the crossover, and k2b_bwd_select.

using CTQuantum: _adj_rows, _outer_acc, _zero_acc, DeviceBackwardWork

const FULLMASK = 0xffffffff

# One step of recursive halving across the warp (xor offset o): each lane keeps half of its
# values and receives the matching half of its partner's. After the five steps a lane holds
# a slice of the warp sums (see _halve_slot).
@inline function _halve(v::NTuple{L,Float64}, lane, o) where {L}
    if L == 1
        return (v[1] + shfl_xor_sync(FULLMASK, v[1], o % UInt32),)
    end
    h = (L + 1) ÷ 2
    up = (lane & o) != 0
    send = ntuple(@inline(k -> up ? v[k] : (h + k <= L ? v[h+k] : 0.0)), Val(h))
    keep = ntuple(@inline(k -> up ? (h + k <= L ? v[h+k] : 0.0) : v[k]), Val(h))
    return ntuple(@inline(k -> keep[k] + shfl_xor_sync(FULLMASK, send[k], o % UInt32)), Val(h))
end

# the slice a lane holds after the halving of L0 values: offset, number of real values (the
# rest is the zero padding of odd lengths), and whether it duplicates another lane (length 1
# reached before the last step: the xor sum leaves the total on both lanes)
@inline function _halve_slot(L0, lane)
    off = Int32(0); L = Int32(L0); cnt = Int32(L0); dup = false
    for o in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
        if L > 1
            h = (L + Int32(1)) ÷ Int32(2)
            if (lane & o) != 0
                off += h
                cnt = max(cnt - h, Int32(0))
            else
                cnt = min(cnt, h)
            end
            L = h
        else
            (lane & o) != 0 && (dup = true)
        end
    end
    return off, cnt, dup
end

@generated function _store_slice!(sh, v::NTuple{L,Float64}, off, cnt, warp) where {L}
    st = [:($k <= cnt && (@inbounds sh[off+$k, warp+1] = v[$k])) for k in 1:L]
    :(Base.@_inline_meta; $(st...); nothing)
end

# the block sum of the V values of every thread, added to Tacc[α, β, 1|2, g, ℓ] (warp 0, one atomic per value)
@inline function _block_reduce_gate!(Tacc, sh, acc::NTuple{V,Float64}, g, ℓ, lane, warp, ::Val{D}, ::Val{NW}) where {V,D,NW}
    # single-assignment names: a closure over a reassigned variable is boxed (no allocation on the device)
    v1 = _halve(acc, lane, Int32(16))
    v2 = _halve(v1, lane, Int32(8))
    v3 = _halve(v2, lane, Int32(4))
    v4 = _halve(v3, lane, Int32(2))
    v5 = _halve(v4, lane, Int32(1))
    off, cnt, dup = _halve_slot(V, lane)
    dup || _store_slice!(sh, v5, off, cnt, warp)
    sync_threads()
    if warp == 0
        k = lane + Int32(1)
        while k <= V
            s = 0.0
            for w in 1:NW
                @inbounds s += sh[k, w]
            end
            kk = k <= D * D ? k : k - D * D
            α = (kk - Int32(1)) % Int32(D) + Int32(1)
            β = (kk - Int32(1)) ÷ Int32(D) + Int32(1)
            @inbounds CUDA.@atomic Tacc[α, β, k <= D * D ? 1 : 2, g, ℓ] += s
            k += Int32(32)
        end
    end
    sync_threads()
    return nothing
end

# the block sum of one scalar per thread (thread 0 gets it)
@inline function _block_sum(s::Float64, shd, lane, warp, ::Val{NW}) where {NW}
    for o in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
        s += shfl_down_sync(FULLMASK, s, o % UInt32)   # unchecked: a checked UInt32(o) keeps an InexactError frame (32 B local)
    end
    lane == 0 && (@inbounds shd[warp+1] = s)
    sync_threads()
    tot = 0.0
    if warp == 0 && lane == 0
        for w in 1:NW
            @inbounds tot += shd[w]
        end
    end
    sync_threads()
    return tot
end

@generated function _k2b_load(sh, b0, offs, o0, ::Val{D}) where {D}
    xs = [:(@inbounds sh[b0+offs[o0+$h]+1]) for h in 1:D]
    :(Base.@_inline_meta; ($(xs...),))
end

@generated function _k2b_store!(sh, b0, offs, o0, y::NTuple{D}) where {D}
    st = [:(@inbounds sh[b0+offs[o0+$h]+1] = y[$h]) for h in 1:D]
    :(Base.@_inline_meta; $(st...); nothing)
end

# one gate application backwards for the block size D of the entry: Q ← G' Q; if active,
# T_r += Σ (G'Q) ⊗ conj(Λ) over the groups (Λ before its update) and Λ ← G' Λ
@inline function _k2b_bwd_gate_D!(::Val{D}, sq, sl, G, g, bases, bo, ng, offs, o0, t, T, active, sums, Tacc, sh, ℓ, lane,
                                  warp, ::Val{NW}) where {D,NW}
    acc = _zero_acc(Val(2 * D * D))
    q = t
    while q < ng
        @inbounds b0 = bases[bo+q+1]
        x = _k2b_load(sq, b0, offs, o0, Val(D))
        p = _adj_rows(G, g, x)
        _k2b_store!(sq, b0, offs, o0, p)
        if active
            l = _k2b_load(sl, b0, offs, o0, Val(D))
            _k2b_store!(sl, b0, offs, o0, _adj_rows(G, g, l))
            sums && (acc = _outer_acc(acc, p, l))
        end
        q += T
    end
    # `sums` is the same for every thread (one flag per block of the layout): the barriers stay uniform
    active && sums && _block_reduce_gate!(Tacc, sh, acc, g, ℓ, lane, warp, Val(D), Val(NW))
    return nothing
end

# the shared-accumulator variant: thread t accumulates the outer products of its groups into its own
# row of the slab A[t+1, k] (k = 1..2D^2, leading dimension T+1: the column sums below are free of
# bank conflicts); after the groups, thread k sums column k and adds it to Tacc by one Float64
# atomic. For D = 5, 6 the 2 D^2 = 50, 72 register accumulators hit 255 registers; in shared memory,
# B4 p = 6 is 0.47 times (2a).
@generated function _outer_slab!(A, r, p::NTuple{D}, l::NTuple{D}) where {D}
    DD = D * D
    st = Any[]
    for β in 1:D, α in 1:D
        k = α + (β - 1) * D
        push!(st, :(@inbounds A[r, $k] = muladd(real(p[$α]), real(l[$β]), muladd(imag(p[$α]), imag(l[$β]), A[r, $k]))))
    end
    for β in 1:D, α in 1:D
        k = DD + α + (β - 1) * D
        push!(st, :(@inbounds A[r, $k] = muladd(imag(p[$α]), real(l[$β]), muladd(-real(p[$α]), imag(l[$β]), A[r, $k]))))
    end
    :(Base.@_inline_meta; $(st...); nothing)
end

@inline function _k2b_bwd_gate_S!(::Val{D}, sq, sl, G, g, bases, bo, ng, offs, o0, t, T, active, sums, Tacc, A, ℓ) where {D}
    V = Int32(2 * D * D)
    r = t + Int32(1)
    if active && sums
        for k in Int32(1):V
            @inbounds A[r, k] = 0.0
        end
    end
    q = t
    while q < ng
        @inbounds b0 = bases[bo+q+1]
        x = _k2b_load(sq, b0, offs, o0, Val(D))
        p = _adj_rows(G, g, x)
        _k2b_store!(sq, b0, offs, o0, p)
        if active
            l = _k2b_load(sl, b0, offs, o0, Val(D))
            _k2b_store!(sl, b0, offs, o0, _adj_rows(G, g, l))
            sums && _outer_slab!(A, r, p, l)
        end
        q += T
    end
    if active && sums
        sync_threads()
        k = r
        while k <= V
            s = 0.0
            for w in Int32(1):T
                @inbounds s += A[w, k]
            end
            kk = k <= D * D ? k : k - D * D
            α = (kk - Int32(1)) % Int32(D) + Int32(1)
            β = (kk - Int32(1)) ÷ Int32(D) + Int32(1)
            @inbounds CUDA.@atomic Tacc[α, β, k <= D * D ? 1 : 2, g, ℓ] += s
            k += T
        end
        sync_threads()
    end
    return nothing
end

# the owner variant for large blocks: the register path (D ≤ 4) keeps 2D^2 sums per thread and the slab path (D =
# 5, 6) a row of 2D^2 doubles per thread, which spill or do not fit from D ≈ 9 (B2(b): D = 9; B5(b): D = 16; the
# (2a) backward ran 18 forward passes per gradient on B5(b) p = 5). Here the D × D matrix M = Σ_groups (G'Q)_group
# conj(Λ_group)^T is split over the threads instead: thread t owns the entries k = t, t + T, ... (k = α + (β - 1)
# D) and sums them over all the groups of the column, reading the updated state and the adjoint before its update
# from shared memory. Three phases per gate: Q ← G'Q (all groups); sync; the owned sums of M, one atomic per real
# value; sync; Λ ← G'Λ. No per-thread array of 2D^2 values. ATOM = false skips the atomics (timing ablation only:
# the gradient is then wrong).
@inline function _k2b_bwd_gate_O!(::Val{D}, sq, sl, G, g, bases, bo, ng, offs, o0, t, T, active, sums, Tacc, ℓ,
                                  ::Val{ATOM}) where {D,ATOM}
    q = t
    while q < ng
        @inbounds b0 = bases[bo+q+1]
        x = _k2b_load(sq, b0, offs, o0, Val(D))
        _k2b_store!(sq, b0, offs, o0, _adj_rows(G, g, x))
        q += T
    end
    active || return nothing
    # without sums: phase 3 updates the adjoint in the thread's own groups, untouched by phase 1, so
    # no barrier is needed; `sums` is uniform over the block
    if sums
        sync_threads()
        k = t
        while k < Int32(D * D)
            α = k % Int32(D)
            β = k ÷ Int32(D)
            @inbounds oa = offs[o0+α+Int32(1)]
            @inbounds ob = offs[o0+β+Int32(1)]
            s = zero(ComplexF64)
            qq = Int32(0)
            while qq < ng
                @inbounds b0 = bases[bo+qq+1]
                @inbounds s = muladd(sq[b0+oa+1], conj(sl[b0+ob+1]), s)
                qq += Int32(1)
            end
            if ATOM
                @inbounds CUDA.@atomic Tacc[α+Int32(1), β+Int32(1), 1, g, ℓ] += real(s)
                @inbounds CUDA.@atomic Tacc[α+Int32(1), β+Int32(1), 2, g, ℓ] += imag(s)
            elseif isnan(real(s))
                @inbounds Tacc[α+Int32(1), β+Int32(1), 1, g, ℓ] = 0.0
            end
            k += T
        end
        sync_threads()
    end
    q = t
    while q < ng
        @inbounds b0 = bases[bo+q+1]
        l = _k2b_load(sl, b0, offs, o0, Val(D))
        _k2b_store!(sl, b0, offs, o0, _adj_rows(G, g, l))
        q += T
    end
    return nothing
end

# one code path per block size D of the layout: registers for D < DMIN, the slab for DMIN ≤ D < DOWN, the owner
# variant for D ≥ DOWN
@generated function _k2b_bwd_dispatch!(::Val{DS}, ::Val{DMIN}, ::Val{DOWN}, ::Val{ATOM}, D, sq, sl, G, g, bases, bo, ng,
                                       offs, o0, t, T, active, sums, Tacc, sh, A, ℓ, lane, warp, ::Val{NW}) where {DS,DMIN,DOWN,ATOM,NW}
    ex = :(nothing)
    for d in reverse(DS)
        call = d >= DOWN ?
            :(_k2b_bwd_gate_O!(Val($d), sq, sl, G, g, bases, bo, ng, offs, o0, t, T, active, sums, Tacc, ℓ, Val($ATOM))) :
            d >= DMIN ?
            :(_k2b_bwd_gate_S!(Val($d), sq, sl, G, g, bases, bo, ng, offs, o0, t, T, active, sums, Tacc, A, ℓ)) :
            :(_k2b_bwd_gate_D!(Val($d), sq, sl, G, g, bases, bo, ng, offs, o0, t, T, active, sums, Tacc, sh, ℓ, lane, warp, Val(NW)))
        ex = :(if D == $d
                   $call
               else
                   $ex
               end)
    end
    :(Base.@_inline_meta; $ex)
end

"""
    k2b_backward_kernel!(Qin, Λ, a, Qout, S, Tacc, Dacc, G, PH, dg, ddrift, seq, wts, bases, offs, blk, Dk,
                         sumk, skipd, cdk, cdterms, n, nseq, eact, ℓ, record, ::Val{DS}, ::Val{NW}, ::Val{VMAX}, ::Val{VS},
                         ::Val{DMIN}, ::Val{DOWN}, ::Val{ATOM})

The (2b) backward pass of the adjoint in slot `a` of `Λ` (output `ℓ`): the sequence of the
forward kernel in reverse from `Qin = q_N`; the adjoint is active for the entries `e < eact`.
With `record = true`, the state at the points goes to `S` and the recovered `q_0` to `Qout`.
`sumk[bi] = 0` skips the sums for the gates of block `bi` (a drift-only block without
variables; `CTQuantum.gate_sums_needed`); Q and the adjoint are updated as for any block. `skipd = true`
skips those of the drift diagonal terms (`CTQuantum.diag_sums_needed`); the phases are undone as before. The
blocks with D ≥ `DMIN` accumulate in the shared slab of `VS` columns (`k2b_bwd_config`);
`VMAX` is the size of the warp slices of the register path (the blocks with D < `DMIN`).
"""
function k2b_backward_kernel!(Qin, Λ, a, Qout, S, Tacc, Dacc, G, PH, dg, ddrift, seq, wts, bases, offs, blk, Dk, sumk, skipd, cdk,
                              cdterms, n, nseq, eact, ℓ, record, ::Val{DS}, ::Val{NW}, ::Val{VMAX}, ::Val{VS},
                              ::Val{DMIN}, ::Val{DOWN}, ::Val{ATOM}) where {DS,NW,VMAX,VS,DMIN,DOWN,ATOM}
    col = blockIdx().x % Int32
    T = blockDim().x % Int32
    t = (threadIdx().x - 1) % Int32
    lane = t & Int32(31)
    warp = t >> Int32(5)
    # @inbounds: the launch sets the size (no device-side check, no exception frame in local memory)
    sq = @inbounds CuDynamicSharedArray(ComplexF64, n)
    sl = @inbounds CuDynamicSharedArray(ComplexF64, n, 16 * n)
    sh = @inbounds CuDynamicSharedArray(Float64, (VMAX, NW), 32 * n)
    shd = @inbounds CuDynamicSharedArray(Float64, NW, 32 * n + 8 * VMAX * NW)
    A = @inbounds CuDynamicSharedArray(Float64, (32 * NW + 1, VS), 32 * n + 8 * VMAX * NW + 8 * NW)
    i = t
    while i < n
        @inbounds sq[i+1] = Qin[i+1, col]
        @inbounds sl[i+1] = Λ[i+1, col, a]
        i += T
    end
    sync_threads()
    e = nseq
    while e >= 1
        active = e < eact
        @inbounds kind = seq[1, e]
        if kind == K2B_GATE
            @inbounds g = seq[2, e]
            @inbounds bi = seq[3, e]
            @inbounds bo = blk[1, bi]
            @inbounds ng = blk[2, bi]
            @inbounds o0 = blk[3, bi]
            @inbounds D = Dk[bi]
            @inbounds sums = sumk[bi] != Int32(0)
            _k2b_bwd_dispatch!(Val(DS), Val(DMIN), Val(DOWN), Val(ATOM), D, sq, sl, G, g, bases, bo, ng, offs, o0, t, T, active, sums, Tacc, sh, A,
                               ℓ, lane, warp, Val(NW))
        elseif kind == K2B_PHASE
            @inbounds l = seq[2, e]
            @inbounds j1 = seq[3, e]
            @inbounds j2 = seq[4, e]
            @inbounds ω1 = wts[1, e]
            @inbounds ω2 = wts[2, e]
            @inbounds k0 = cdk[1, l]
            @inbounds k1 = cdk[2, l]
            if active
                # s_i = Σ_x diag(P_i)_x Im Σ_c Q[x, c] conj(Λ[x, c]); Dacc[row, i, ℓ] += 2 ω s_i
                for tt in k0:k1
                    @inbounds kk = cdterms[tt]
                    # the same test for every thread: the barriers of _block_sum stay uniform
                    @inbounds left_out = skipd & (ddrift[kk] != 0)
                    left_out && continue
                    s = 0.0
                    x = t
                    while x < n
                        @inbounds s = muladd(dg[kk, x+1], imag(sq[x+1] * conj(sl[x+1])), s)
                        x += T
                    end
                    tot = _block_sum(s, shd, lane, warp, Val(NW))
                    if t == 0
                        @inbounds r1 = ddrift[kk] != 0 ? Int32(1) : j1
                        @inbounds CUDA.@atomic Dacc[r1, kk, ℓ] += 2ω1 * tot
                        if j2 > 0
                            @inbounds r2 = ddrift[kk] != 0 ? Int32(1) : j2
                            @inbounds CUDA.@atomic Dacc[r2, kk, ℓ] += 2ω2 * tot
                        end
                    end
                end
            end
            # the phase undone on the state, and on the adjoint once active (an inactive adjoint is
            # its seed until its instant: rotating it here was the bug of the first run); the phase
            # vector from the table of the pass (k2b_phase_table!), conjugated
            @inbounds p = seq[5, e]
            x = t
            while x < n
                @inbounds z = conj(PH[x+1, p])
                @inbounds sq[x+1] *= z
                active && (@inbounds sl[x+1] *= z)
                x += T
            end
        elseif record   # store: the recomputed state at a point (drift)
            @inbounds m = seq[2, e]
            x = t
            while x < n
                @inbounds S[x+1, col, m] = sq[x+1]
                x += T
            end
        end
        sync_threads()
        e -= 1
    end
    if record
        i = t
        while i < n
            @inbounds Qout[i+1, col] = sq[i+1]
            i += T
        end
    end
    return
end

"""Columns from which (2b) backward is selected under `backward_kernel = :auto`:
1, i.e. no threshold. The crossover was measured from 1 column:
(2b) is faster than (2a) at every count, 1.25 to 3.2
times on B5(a) p = 10 and 1.9 to 2.6 times on p = 8."""
const K2B_BWD_NCOL_MIN = Ref(1)
const K2B_BWD_PASSES = Ref(0)     # (2b) backward launches run (tests)

"""threads per block of the (2b) backward kernel on the register path (every block D ≤ 4): 32 below
n = 256, 64 from n = 256 (64 is the best of 32/64/128/256 on B5(a) p = 8 and p = 10, both
layouts, H100 and A100; 13 to 20 % faster than 32 at n = 256, 13 to 39 % faster than 128
at n = 1024)."""
k2b_bwd_threads(n) = n < 256 ? 32 : 64

"""threads per block when some block takes the owner variant (D ≥ `K2B_BWD_DOWNER[]`) and none the slab: 128 below
n = 256, 64 from n = 256, as measured on the H100: below n = 256, 128 threads are 5 to 19 percent faster than 32
(B2(b) p = 3, B5(b) p = 3, B2(b) p = 5: 0.294 against 0.363 s); from n = 256 the default 64 is the best or within 2
percent (B5(b) p = 4: 0.319 at 128 against 0.325 s; p = 5: 3.05 against 2.67 s). On the A100 128 threads were 6 to
10 percent faster at n ≤ 64 but slower at n = 243 (B2(b) p = 5).

Per device: 128 below n = 256 only from compute capability 9 (H100), else 64 (A100, V100; from n = 256 64
on every device). On the A100, on B2(b) p = 5 (n = 243) 64 threads give 0.390 s against 0.584 s at 128
(1.49 times) and 0.425 s at 32; at
n = 27 to 81 (B2(b) p = 3, 4, B5(b) p = 3) 32, 64 and 128 agree within 2 percent."""
k2b_bwd_threads_owner(n; dev = CUDA.device()) = n < 256 && CUDA.capability(dev) >= v"9" ? 128 : 64

"""Blocks with D ≥ `K2B_BWD_DSHARED[]` accumulate in shared memory (the D = 5, 6 blocks).
`K2B_BWD_SHARED_ON[] = false` switches this off ((2b) then needs every block D ≤ 4). `K2B_BWD_THREADS[] > 0`
overrides the threads of every rule: register path, slab and owner variant (benches). These Refs and `K2B_BWD_DOWNER`
are the process-wide defaults of the option gpu_threads_backward of solve and of the internal settings
backward_shared_min_D and backward_owner_min_D, which override them when given (`_bwd_knobs`)."""
const K2B_BWD_DSHARED = Ref(5)
const K2B_BWD_SHARED_ON = Ref(true)
const K2B_BWD_THREADS = Ref(0)
const K2B_BWD_DMAX = 6                       # the largest block of the slab path (B4: D = 3, 6)
"""Blocks with D ≥ `K2B_BWD_DOWNER[]` take the owner variant (`_k2b_bwd_gate_O!`), up to
`K2B_BWD_DMAX_OWNER` (B5(b): D = 16); `K2B_BWD_DOWNER[] = typemax(Int)` switches it off ((2a) above
D = 6). `K2B_BWD_ATOMICS[] = false` skips the atomics of the owner variant (timing ablation only)."""
const K2B_BWD_DOWNER = Ref(7)
const K2B_BWD_DMAX_OWNER = 16
const K2B_BWD_ATOMICS = Ref(true)   # false: timing ablation only, the gradient is then wrong

"""threads per block when some block uses the shared accumulators: 64 (the H100 tuning):
the best on 6 of the 10 rows and within 10 % of the best on 3 more (B4 p = 6: 128 is 4 % faster; 8 and
64 columns of p = 8: 128 is 10 % faster); the exception is B4 p = 7+14N (n = 576), where 32 is 1.46
times faster. No rule in n fits the H100 and A100 optima (A100: 32, 64 or 128 by case), hence a
constant.

The device rule: 128 threads when the 64-thread block leaves room for only one block per SM (shared memory per
SM over the block's shared memory plus the 1 KiB the driver reserves) and the 128-thread block still fits. One
resident block of 2 warps cannot hide the latency: on the A100 (164 KiB per SM) this is B4 p = 9 + 14N (n =
2304, 111 KiB per block), where (2b) at 64 threads is 1.10 to 1.71 times (2a) at 64 to 2304 columns, and at
128 threads 0.68 to 0.74 (1.06 at 256 columns). On the
H100 (228 KiB per SM) no B4 row has a single block per SM at 64 threads, so its choice does not change."""
function k2b_bwd_threads_shared(n, VMAX, VS; dev = CUDA.device())
    shsm = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
    shb = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    s64 = _k2b_bwd_shmem(n, VMAX, 2, VS)
    shsm ÷ (s64 + 1024) < 2 && _k2b_bwd_shmem(n, VMAX, 4, VS) <= shb && return 128
    return 64
end

# shared memory: the two columns (32 n), the warp slices of the register path (8 VMAX NW), the block
# sums (8 NW), the slab of the shared accumulators (8 (32 NW + 1) VS)
_k2b_bwd_shmem(n, VMAX, NW, VS = 0) = 32n + 8VMAX * NW + 8NW + 8 * (32NW + 1) * VS

"""
    k2b_bwd_config(n, DS) -> (; NW, VMAX, VS, DMIN, DOWN, shmem)

The launch shape of the (2b) backward for state size `n` and block sizes `DS`: warps per block, the
register-path slice size `VMAX = 2 max(D < min(DMIN, DOWN))^2`, the slab width `VS = 2 max(DMIN ≤ D < DOWN)^2`
(0: no block on the shared path), the first block size of the owner variant `DOWN` (past `maximum(DS)`: none)
and the dynamic shared memory in bytes. Without a slab block the threads are
`k2b_bwd_threads(n)` (32 below n = 256, 64 from it), and `k2b_bwd_threads_owner(n)` when some block takes the
owner variant (128 below n = 256 from compute capability 9, the H100; else 64).
`dev`: the device whose rules apply (default the task's current device).
"""
function k2b_bwd_config(n::Integer, DS; threads::Integer = K2B_BWD_THREADS[],
                        dshared::Integer = K2B_BWD_SHARED_ON[] ? K2B_BWD_DSHARED[] : typemax(Int),
                        downer::Integer = K2B_BWD_DOWNER[], dev = CUDA.device())
    dmin = dshared
    down = downer
    shared = any(d -> dmin <= d < down, DS)
    VMAX = 2 * maximum(d for d in DS if d < min(dmin, down); init = 1)^2       # register-path blocks only
    VS = shared ? 2 * maximum(d for d in DS if dmin <= d < down)^2 : 0
    owner = any(d -> d >= down, DS)
    T = threads > 0 ? threads : shared ? k2b_bwd_threads_shared(n, VMAX, VS; dev) :
        owner ? k2b_bwd_threads_owner(n; dev) : k2b_bwd_threads(n)
    NW = T ÷ 32
    DMIN = shared ? dmin : min(down, maximum(DS) + 1)
    DOWN = min(down, maximum(DS) + 1)
    return (; NW, VMAX, VS, DMIN, DOWN, shmem = _k2b_bwd_shmem(n, VMAX, NW, VS))
end

_layout_DS(lay) = Tuple(sort!(unique(b.D for b in lay.blocks)))

# the knobs of k2b_bwd_config for the propagator's device tables: the options of the solve, else the Refs
_bwd_knobs(DT) = (; threads = CTQuantum._knob(DT, :gpu_threads_backward, K2B_BWD_THREADS[]),
                  dshared = CTQuantum._knob(DT, :backward_shared_min_D, K2B_BWD_SHARED_ON[] ? K2B_BWD_DSHARED[] : typemax(Int)),
                  downer = CTQuantum._knob(DT, :backward_owner_min_D, K2B_BWD_DOWNER[]))

"""
    k2b_bwd_select(n, k, cfg; dev = CUDA.device()) -> Bool

Under `backward_kernel = :auto`, whether the (2b) backward runs rather than (2a), from the problem shape
(`n`, the columns `k`, the launch shape `cfg` of `k2b_bwd_config`) and the device (shared memory per
SM, SMs). Register path (VS = 0): always (no column threshold). Shared path: always: on the H100 (2b) is 0.45
to 0.73 times (2a) on all 10 rows at 64 threads (B4 p = 6 to 9, +14N p = 6 to 9, 8 and 64 columns of p = 8);
on the A100 it wins 9 of 10 rows (0.33 to 0.70 times) and loses B4 p = 9 (1.23 times). The H100 result is the
default; `dev` is kept for a device rule if a later GPU calls for one. A later A100 sweep puts the device
rule in the thread count (`k2b_bwd_threads_shared`), not here: with it, (2b) wins every A100 row but B4 p = 9
at all 768 columns (1.13 to 1.23 times (2a)); at 8 to 512 columns of the same problem it wins (0.71 to 0.89),
so a rule for that one shape would rest on a single point, and none is set.
"""
k2b_bwd_select(n::Integer, k::Integer, cfg; dev = CUDA.device()) = true

"""`k2b_bwd_reason(P)`: `nothing` if the (2b) backward applies to the propagator, else why not."""
function k2b_bwd_reason(P)
    DT = P.dtables
    DT.backend isa CUDABackend || return "not a CUDA backend"
    lay = DT.host.layout
    # per block size: D ≤ 4 the register path; D < K2B_BWD_DOWNER[] the slab (D ≤ K2B_BWD_DMAX, if on); from
    # K2B_BWD_DOWNER[] the owner variant, up to K2B_BWD_DMAX_OWNER
    kn = _bwd_knobs(DT)
    for D in _layout_DS(lay)
        D <= 4 && continue
        if D < kn.downer
            (kn.dshared < typemax(Int) && D <= K2B_BWD_DMAX) ||
                return "a block with D = $D: no (2b) path (the slab is off or D > $(K2B_BWD_DMAX), below the owner variant)"
        else
            D <= K2B_BWD_DMAX_OWNER || return "a block with D = $D > $(K2B_BWD_DMAX_OWNER) ((2a) above)"
        end
    end
    cfg = k2b_bwd_config(lay.n, _layout_DS(lay); kn...)
    cfg.shmem <= CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) ||
        return "the columns and accumulators do not fit in shared memory ($(cfg.shmem) B)"
    _k2b_theta_bound(DT) < K2B_THETA_MAX || return "phase angles above $(K2B_THETA_MAX)"
    return nothing
end

"""
    k2b_bwd_args(Q2, O2, S, dw, DT, PH, data, n, cfg, a, eact, ℓ, record) -> Tuple

The arguments of `k2b_backward_kernel!` in the order and with the types of its launch: the two state columns
`Q2`, `O2` (`n × k` views of the work arrays), the states at the points `S`, the device backward work `dw`, the
device tables `DT`, the phase table `PH` (`k2b_phase_table!`: ComplexF64), the (2b) data, `n`, the launch shape
`cfg` of `k2b_bwd_config`, the adjoint slot `a`, the entry `eact` from which it is active, the output index `ℓ` and
whether the launch records the drifts; `sumk`, the per-block flags of the sums (`k2b_sums_flags`, all ones by
default), and `skipd`, whether the sums of the drift diagonal terms are skipped (`false` by default). The one
place they are listed: `backward_2b!` compiles and launches with it, and the compile-time checks
of the tests (`test/gpu/t09_2b_backward.jl`) compile the same specialisation through it.
"""
k2b_bwd_args(Q2, O2, S, dw, DT, PH, data, n, cfg, a, eact, ℓ, record; sumk = k2b_sums_flags(DT, data), skipd::Bool = false) =
    (Q2, dw.Λ, a, O2, S, dw.Tacc, dw.Dacc, DT.G, PH, DT.dg, dw.ddrift, data.seq, data.wts, data.bases, data.offs,
     data.blk, data.Dk, sumk, skipd, data.cdk, data.cdterms, Int32(n), data.nseq, eact, ℓ, record, Val(data.DS), Val(cfg.NW),
     Val(cfg.VMAX), Val(cfg.VS), Val(cfg.DMIN), Val(cfg.DOWN), Val(K2B_BWD_ATOMICS[]))

"""`k2b_sums_flags(DT, data, P = nothing)`: the per-block `Int32` flags of the sums on the device:
`CTQuantum.gate_sums_needed(P)`, or all ones without `P`. Cached in `DT.cache` (the layout of `DT` is
fixed) by the switch `SKIP_DRIFT_SUMS[]` and the number of variables, so a pass builds no device array (the lookup itself allocates a few bytes: the Tuple key and the closure of `get!`)."""
function k2b_sums_flags(DT, data, P = nothing)
    key = P === nothing ? (:k2b_sums_all,) : (:k2b_sums, CTQuantum.SKIP_DRIFT_SUMS[], P.prob.model.q)
    return get!(DT.cache, key) do
        nb = length(data.Dk)
        need = P === nothing ? fill(true, nb) : CTQuantum.gate_sums_needed(P)
        length(need) == nb || throw(DimensionMismatch("$(length(need)) flags for $nb blocks"))
        CuArray(Int32.(need))
    end::CuVector{Int32}
end

"""
    backward_2b!(W, P, qN, qj, seeds, instants, choice) -> Bool

The (2b) backward pass with the semantics of `backward_device!`; `false` when it is not
selected (`choice === :auto` and the rule says (2a)); an error when `choice === :k2b` and it
does not apply.
"""
function backward_2b!(W, P, qN, qj, seeds, instants, choice::Symbol)
    choice === :k2a && return false
    why = k2b_bwd_reason(P)
    if why !== nothing
        choice === :k2b && throw(ArgumentError("backward_kernel = :k2b does not apply: $why"))
        return false
    end
    n, k = size(P.E)
    choice === :auto && k < K2B_BWD_NCOL_MIN[] && return false
    dw = W.dev::DeviceBackwardWork
    DT = P.dtables
    T = P.tables
    N = T.N
    data = k2b_cached(DT, P.ops, P.points)
    cfg = k2b_bwd_config(n, data.DS; _bwd_knobs(DT)...)
    choice === :auto && !k2b_bwd_select(n, k, cfg) && return false
    sortperm!(W.perm, instants; rev = true)
    for (a, ℓ) in enumerate(W.perm)
        copyto!(view(dw.Λ, :, :, a), seeds[ℓ])
        seeds[ℓ] isa Array && CTQuantum._count!(:seeds_up, sizeof(seeds[ℓ]))
    end
    fill!(dw.Tacc, 0)
    fill!(dw.Dacc, 0)
    fill!(W.dp2, 0)
    Qin = view(dw.Q, :, :, 1)
    copyto!(Qin, qN)
    Qout = view(dw.tmp, :, :, 1)
    S = get!(() -> CuArray{ComplexF64}(undef, n, data.M == 0 ? 1 : k, max(data.M, 1)), DT.cache,
             (:k2b_S, n, k, data.M))::CuArray{ComplexF64,3}
    (; NW, VMAX, VS, DMIN, DOWN, shmem) = cfg
    Q2 = reshape(dw.Q, n, k)
    O2 = reshape(dw.tmp, n, k)
    PH = k2b_phase_table!(DT, data)
    sumk = k2b_sums_flags(DT, data, P)
    skipd = !CTQuantum._needs_sums(true, P.prob.model.q)
    kern = @cuda launch = false always_inline = true k2b_backward_kernel!(
        k2b_bwd_args(Q2, O2, S, dw, DT, PH, data, n, cfg, Int32(1), data.nseq + 1, Int32(1), true; sumk, skipd)...)
    shmem > 48 * 1024 && (CUDA.attributes(kern.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem)
    32NW <= CUDA.maxthreads(kern) ||
        throw(ArgumentError("gpu_threads_backward = $(32NW): the (2b) backward kernel allows at most $(CUDA.maxthreads(kern)) threads here"))
    # the entry from which the adjoint of an instant is active (from the store of the latest
    # point j ≤ instant down; instant N from the start; none before t_0)
    function eact(I)
        I >= N && return data.nseq + 1
        best = 0; bj = -1
        for (j, pos) in data.stores
            j <= I && j > bj && (bj = j; best = pos)
        end
        return best
    end
    nact = length(W.perm)
    for a in 1:nact
        ea = eact(instants[W.perm[a]])
        record = a == nact                          # the last launch records the drifts
        ea == 0 && !record && continue              # an output at t_0: zero derivative, nothing to run
        kern(k2b_bwd_args(Q2, O2, S, dw, DT, PH, data, n, cfg, Int32(a), ea, Int32(W.perm[a]), record; sumk, skipd)...;
             threads = 32NW, blocks = k, shmem)
        K2B_BWD_PASSES[] += 1
    end
    DT.cache[:launched_backward] = (; kernel = :k2b, threads = 32NW, DMIN, DOWN, VS)    # SolveResult.options
    for (m, _) in enumerate(P.points)
        W.dp2[m] = CTQuantum._dev_dist2(view(S, :, :, m), qj[m] isa Array ? CuArray(qj[m]) : qj[m])
    end
    W.drift2 = CTQuantum._dev_dist2(Qout, view(dw.Ed, :, :, 1))
    CUDA.synchronize()
    CTQuantum._copy_accumulators!(W, dw, !isempty(T.layout.dterms))
    return true
end
