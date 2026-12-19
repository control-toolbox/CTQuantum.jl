# The (2a) backward pass on the device:
# the operation sequence in reverse, the state recomputed by G', all active adjoints
# updated by G', and the reductions accumulated on the device for the whole
# pass (Float64 atomics, native on A100 and H100), copied to the host once per pass.
# Backend-agnostic (KernelAbstractions): the CPU backend for the
# tests, CUDA through the extension.

using Atomix: @atomic

# y = G' x for one group: y_r = Σ_h conj(G[h, r, g]) x_h, unrolled and inlined
@generated function _adj_rows(G, g, x::NTuple{D,T}) where {D,T}
    rows = map(1:D) do r
        acc = :(zero($T))
        for h in 1:D
            acc = :(muladd(conj(@inbounds(G[$h, $r, g])), x[$h], $acc))
        end
        acc
    end
    quote
        Base.@_inline_meta
        ($(rows...),)
    end
end

@generated function _load_group(A, b0, offs, c, a, ::Val{D}) where {D}
    xs = [:(@inbounds A[b0+offs[$h]+1, c, a]) for h in 1:D]
    quote
        Base.@_inline_meta
        ($(xs...),)
    end
end

@generated function _store_group!(A, b0, offs, c, a, y::NTuple{D}) where {D}
    st = [:(@inbounds A[b0+offs[$h]+1, c, a] = y[$h]) for h in 1:D]
    quote
        Base.@_inline_meta
        $(st...)
        nothing
    end
end

# acc + the outer product p ⊗ conj(l) as 2 D^2 reals (re parts, then im parts, column-major in (α, β))
@generated function _outer_acc(acc::NTuple{V,Float64}, p::NTuple{D}, l::NTuple{D}) where {V,D}
    DD = D * D
    terms = Any[]
    for β in 1:D, α in 1:D
        k = α + (β - 1) * D
        push!(terms, :(muladd(real(p[$α]), real(l[$β]), muladd(imag(p[$α]), imag(l[$β]), acc[$k]))))
    end
    for β in 1:D, α in 1:D
        k = DD + α + (β - 1) * D
        push!(terms, :(muladd(imag(p[$α]), real(l[$β]), muladd(-real(p[$α]), imag(l[$β]), acc[$k]))))
    end
    quote
        Base.@_inline_meta
        ($(terms...),)
    end
end

@generated function _zero_acc(::Val{V}) where {V}
    z = [0.0 for _ in 1:V]
    :(($(z...),))
end


# sh[li, :] = acc (no synchronisation here)
@generated function _acc_to_local!(sh, li, acc::NTuple{V,Float64}) where {V}
    st = [:(@inbounds sh[li, $v] = acc[$v]) for v in 1:V]
    quote
        Base.@_inline_meta
        $(st...)
        nothing
    end
end

# One work item: one group q of the block, a stretch of `cpw` columns. For each active
# adjoint a (slot a, output aslot[a]): Q ← G' Q on the first adjoint (the recomputed
# state), Λ_a ← G' Λ_a, and T_r += Σ (G'Q) ⊗ conj(Λ_a before the update) over the
# columns. The 2 D^2 partial sums are reduced over the workgroup in local memory (tree),
# then added to Tacc by one atomic per value per workgroup (atomics per work item
# serialised on the same addresses, 17 to 80 times the forward pass). With na = 0, only Q.
# `total` work items, the ndrange padded to a multiple of the workgroup size WG (all items
# reach the synchronisations).
@kernel unsafe_indices = true function _ka_bwd_gate_kernel!(Q, Λ, Tacc, @Const(G), g, @Const(bases), @Const(offs), ngroups,
                                                            ncol, cpw, na, @Const(aslot), total, Dv, Vv, ::Val{WG}) where {WG}
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    sh = @localmem Float64 (WG, _dval(Vv))
    w = ((gi - 1) * WG + li - 1) % Int32
    valid = w < total % Int32
    ng = ngroups % Int32
    cb = w ÷ ng
    q = w - cb * ng
    b0 = valid ? (@inbounds bases[q+Int32(1)]) : zero(eltype(bases))
    c0 = cb * (cpw % Int32) + Int32(1)
    c1 = valid ? min(c0 + (cpw % Int32) - Int32(1), ncol % Int32) : c0 - Int32(1)
    if na == 0
        for c in c0:c1
            x = _load_group(Q, b0, offs, c, 1, Dv)
            _store_group!(Q, b0, offs, c, 1, _adj_rows(G, g, x))
        end
    end
    for a in 1:na
        acc = _zero_acc(Vv)
        for c in c0:c1
            if a == 1
                x = _load_group(Q, b0, offs, c, 1, Dv)
                p = _adj_rows(G, g, x)
                _store_group!(Q, b0, offs, c, 1, p)
            else
                p = _load_group(Q, b0, offs, c, 1, Dv)          # already G' Q
            end
            l = _load_group(Λ, b0, offs, c, a, Dv)
            _store_group!(Λ, b0, offs, c, a, _adj_rows(G, g, l))
            acc = _outer_acc(acc, p, l)
        end
        _acc_to_local!(sh, li, acc)
        @synchronize
        stride = WG ÷ 2
        while stride >= 1
            if li <= stride
                for v in 1:_dval(Vv)
                    @inbounds sh[li, v] += sh[li+stride, v]
                end
            end
            @synchronize
            stride ÷= 2
        end
        @inbounds ℓ = aslot[a]
        D = _dval(Dv)
        DD = D * D
        v = li
        while v <= _dval(Vv)
            k = v <= DD ? v : v - DD
            α = (k - 1) % D + 1
            β = (k - 1) ÷ D + 1
            @inbounds @atomic Tacc[α, β, v <= DD ? 1 : 2, g, ℓ] += sh[1, v]
            v += WG
        end
        @synchronize
    end
end

# G' on Q (slot 1) and on the na active adjoints, without the sums (a drift-only block without variables):
# one work item per group and block of columns, no local memory, no barrier
@kernel unsafe_indices = true function _ka_bwd_apply_kernel!(Q, Λ, @Const(G), g, @Const(bases), @Const(offs), ngroups,
                                                             ncol, cpw, na, total, Dv)
    w = (@index(Global, Linear) - 1) % Int32
    if w < total % Int32
        ng = ngroups % Int32
        cb = w ÷ ng
        q = w - cb * ng
        @inbounds b0 = bases[q+Int32(1)]
        c0 = cb * (cpw % Int32) + Int32(1)
        c1 = min(c0 + (cpw % Int32) - Int32(1), ncol % Int32)
        for c in c0:c1
            x = _load_group(Q, b0, offs, c, 1, Dv)
            _store_group!(Q, b0, offs, c, 1, _adj_rows(G, g, x))
            for a in 1:na
                l = _load_group(Λ, b0, offs, c, a, Dv)
                _store_group!(Λ, b0, offs, c, a, _adj_rows(G, g, l))
            end
        end
    end
end

# the workgroup size of the backward gate kernel: the local buffer WG × 2 D^2 doubles within
# 32 KB (static local memory is capped at 48 KB on CUDA), a power of 2, at most 256;
# BWD_WG[] > 0 overrides it and BWD_CPW[] sets the columns per work item; both, and BWD_GATE_GPU_ON, are
# the process-wide defaults of the internal settings k2a_workgroup, k2a_cols_per_item, k2a_warp_kernel (`_knob`), which override
# them when given
const BWD_WG = Ref(0)
const BWD_CPW = Ref(8)
# the skip of the sums on the (2a) backward: the largest block size D for which the sums
# of a drift-only block are skipped; the process-wide default of the option k2a_skip_max_D
# of solve
const K2A_SKIP_MAX_D = Ref(12)

"""
    BWD_GATE_GPU, BWD_GATE_GPU_ON

The (2a) backward gate kernel with a warp-level reduction, set by the CUDA extension:
`(dw, DT, g, i, b, na, sums) -> Bool` (`sums = false`: no sums), `false` when it does not apply
(another backend), in which case the KernelAbstractions kernel runs. `BWD_GATE_GPU_ON[] = false`
forces the KernelAbstractions kernel (tests and comparisons).
"""
const BWD_GATE_GPU = Ref{Any}(nothing)
const BWD_GATE_GPU_ON = Ref(true)
_bwd_wg(D::Int, wg::Integer = BWD_WG[]) = wg > 0 ? min(wg, clamp(prevpow(2, 4096 ÷ (2D^2)), 8, 256)) : clamp(prevpow(2, 4096 ÷ (2D^2)), 8, 256)

# The diagonal reductions of the phase of class l, from the state and adjoint a after
# the phase: s_i = Σ_x dg[i, x] Im Σ_c Q[x, c] conj(Λ_a[x, c]), then Dacc[row, i, ℓ] += 2 ω s_i
# (row j1, j2, or 1 for a drift term). imt[x] = Im Σ_c (...) by one work item per x, s = dg imt
# by a matrix-vector product on the device, the update of Dacc by one work item per term:
# no contention (the first version, atomics per x, was the other hot spot of the check).
# With `skipd`, the drift terms are left out (a model without variables: `diag_sums_needed`).
@kernel function _ka_bwd_imt!(imt, @Const(Q), @Const(Λ), ncol, a)
    x = @index(Global, Linear)
    s = 0.0
    for c in 1:ncol
        @inbounds s += imag(Q[x, c, 1] * conj(Λ[x, c, a]))
    end
    @inbounds imt[x] = s
end

@kernel function _ka_bwd_diag_update!(Dacc, @Const(sd), @Const(ks), @Const(ddrift), ℓ, ω1, j1, ω2, j2, skipd)
    t = @index(Global, Linear)
    @inbounds i = ks[t]
    @inbounds drift = ddrift[i] != 0
    if !(skipd && drift)
        @inbounds d = sd[i]
        r1 = drift ? 1 : j1
        @inbounds Dacc[r1, i, ℓ] += 2ω1 * d
        if j2 > 0
            r2 = drift ? 1 : j2
            @inbounds Dacc[r2, i, ℓ] += 2ω2 * d
        end
    end
end

# A[x, c, s] *= φ[x] for the first ns slices of A
@kernel function _ka_phase_apply3!(A, @Const(φ), n, ncol)
    w = @index(Global, Linear) - 1
    x = w % n + 1
    r = w ÷ n
    c = r % ncol + 1
    s = r ÷ ncol + 1
    @inbounds A[x, c, s] *= φ[x]
end

"""
    DeviceBackwardWork

Device buffers of a backward pass: the recomputed state `Q` (`n × ncol × 1`), the
adjoints `Λ` (`n × ncol × nout`, slots in order of activation), the accumulators
`Tacc` (`Dmax × Dmax × 2 × ngates × nout`, re and im) and `Dacc` (`N × K_diag ×
nout`), the slot-to-output map `aslot`, the drift flags of the diagonal terms, the
device copy of `E`, and the columns per work item `cpw` of the gate kernel.
"""
struct DeviceBackwardWork{AQ,AT,AD,AI,AB,AD1}
    Q::AQ
    Λ::AQ
    Tacc::AT
    Dacc::AD
    aslot::AI
    ddrift::AB
    Ed::AQ
    tmp::AQ
    imt::AD1
    sd::AD1
    cpw::Int
end

function DeviceBackwardWork(P, nout::Integer; cpw::Integer = _knob(P.dtables, :k2a_cols_per_item, BWD_CPW[])::Int)
    DT = P.dtables
    be = DT.backend
    T = P.tables
    n, k = size(P.E)
    phases = _backward_phase_table(be, P) || _forward_phase_table(be, T.layout, _forward_kernel(get(DT.cache, :knobs, NamedTuple())))
    check_device_memory(be, T, P.ops, n, k; points = length(P.points), nout, phases,
                        allocated = sizeof(T.G) + sizeof(T.dcoef) + _phase_table_bytes(DT))
    alloc(t, dims...) = KernelAbstractions.zeros(be, t, dims...)
    Ed = alloc(ComplexF64, n, k, 1)
    copyto!(Ed, reshape(P.E, n, k, 1))
    ddrift = _todevice(be, Int32.(T.layout.ddrift))
    return DeviceBackwardWork(alloc(ComplexF64, n, k, 1), alloc(ComplexF64, n, k, nout),
                              alloc(Float64, T.Dmax, T.Dmax, 2, ngates(T), nout),
                              alloc(Float64, T.N, max(length(T.layout.dterms), 1), nout),
                              alloc(Int32, nout), ddrift, Ed, alloc(ComplexF64, n, k, 1), alloc(Float64, n),
                              alloc(Float64, max(length(T.layout.dterms), 1)), Int(cpw))
end

# the skip with the warp kernel above k2a_skip_max_D: the sums of the skipped gates were formed (forced) and are cleared
# here, once per pass rather than once per application of the gate (a drift gate is applied at every interval)
function _clear_forced_sums!(dw::DeviceBackwardWork, DT, T, q)
    (BWD_GATE_GPU[] !== nothing && _knob(DT, :k2a_warp_kernel, BWD_GATE_GPU_ON[])::Bool) || return
    dmax = _knob(DT, :k2a_skip_max_D, K2A_SKIP_MAX_D[])::Int
    n = size(dw.Q, 1)
    for g in 1:ngates(T)
        b = T.layout.blocks[T.index[1, g]]
        (dmax < b.D <= 16 && b.D != n && !block_needs_sums(b, q)) && fill!(view(dw.Tacc, :, :, :, g, :), 0.0)
    end
    return
end

# G' on Q and on the na active adjoints, with the reductions, for gate g of the tables
function _bwd_gate_device!(dw::DeviceBackwardWork, DT, g::Int, na::Int, slots::AbstractVector{<:Integer} = Int[];
                           sums::Bool = true)
    T = DT.host
    i = T.index[1, g]
    b = T.layout.blocks[i]
    n, k = size(dw.Q, 1), size(dw.Q, 2)
    if b.D == n
        # the dense block (L = 1, D = n): matrix products on the device
        Gm = view(DT.G, 1:n, 1:n, g)
        Q2 = view(dw.Q, :, :, 1)
        t2 = view(dw.tmp, :, :, 1)
        mul!(t2, Gm', Q2)
        copyto!(Q2, t2)
        for a in 1:na
            ℓ = slots[a]                                    # the host copy of aslot (no device read per gate)
            Λa = view(dw.Λ, :, :, a)
            if sums                                         # no sums for a drift-only block without v
                Tr = Q2 * Λa'                               # Σ_c Q_{r-1}[α, c] conj(Λ_r[β, c])
                view(dw.Tacc, 1:n, 1:n, 1, g, ℓ) .+= real.(Tr)
                view(dw.Tacc, 1:n, 1:n, 2, g, ℓ) .+= imag.(Tr)
            end
            mul!(t2, Gm', Λa)
            copyto!(Λa, t2)
        end
        return
    end
    # the warp-reduced kernel of the CUDA extension takes any D up to 16 (B5(b): D = 16; above 6 the
    # 2 D^2 accumulators spill, and the result is correct)
    hw = BWD_GATE_GPU[]
    # the sums are skipped on the (2a) path only for D <= K2A_SKIP_MAX_D: above it the apply-only kernel (one work
    # item per group and column, D complex in registers) is slower than the warp kernel with its sums (H100, B5(b)
    # p=5, D = 16: 23.98 s against 11.18 s; D = 6 and 9: 0.68 s against 0.95 and 0.89 s).
    # The KernelAbstractions path below, without the warp kernel, keeps the skip at any D up to 16. The forced sums
    # are cleared once per pass, after the sweep, by _clear_forced_sums!: a skipped T̄_g stays zero, as on the other paths
    forced = !sums && b.D > _knob(DT, :k2a_skip_max_D, K2A_SKIP_MAX_D[])::Int     # option k2a_skip_max_D
    hw !== nothing && _knob(DT, :k2a_warp_kernel, BWD_GATE_GPU_ON[])::Bool && b.D <= 16 && hw(dw, DT, g, i, b, na, sums || forced) && return
    ngroups = length(b.bases)
    nb = cld(k, dw.cpw)
    total = ngroups * nb
    total < typemax(Int32) || throw(ArgumentError("(2a) backward: too many work items for 32-bit indices"))
    WG = _bwd_wg(b.D, _knob(DT, :k2a_workgroup, BWD_WG[])::Int)
    if !sums && b.D <= 16                           # G' on Q and Λ only (no accumulators, no local buffer)
        # one column per work item: with no sums to amortise, the cpw columns of the gate kernel only cut
        # the parallelism (H100: cpw = 8 made the skip 4.9x slower than the sums on B5(b) p=5)
        WA = DT.workgroupsize
        ta = ngroups * k
        ta < typemax(Int32) || throw(ArgumentError("(2a) backward: too many work items for 32-bit indices"))
        _ka_bwd_apply_kernel!(DT.backend, WA)(dw.Q, dw.Λ, DT.G, g, DT.bases[i], DT.offs[i], ngroups, k, 1, na, ta,
                                              Val(b.D); ndrange = cld(ta, WA) * WA)
        return
    end
    # D ≤ 6 keeps the 2 D^2 accumulators in registers; larger D (mixed blocks, up to 12) spills them: correct, not tuned
    b.D <= 12 || throw(ArgumentError("(2a) backward on the device: blocks of size D = $(b.D) > 12 (other than the dense block; 16 with the CUDA extension) are not supported"))
    _ka_bwd_gate_kernel!(DT.backend, WG)(dw.Q, dw.Λ, dw.Tacc, DT.G, g, DT.bases[i], DT.offs[i], ngroups, k,
                                         dw.cpw, na, dw.aslot, total, Val(b.D), Val(2 * b.D^2), Val(WG);
                                         ndrange = cld(total, WG) * WG)
    return
end

# the phase of class l undone on Q and the na active adjoints, after its reductions (none when no diagonal
# term of the class needs its sums; `q`: the number of variables of the model)
function _bwd_phase_device!(dw::DeviceBackwardWork, DT, l::Int, ω1::Float64, j1::Int, ω2::Float64, j2::Int, na::Int,
                            slots::Vector{Int}, q::Int)
    lay = DT.host.layout
    nk = length(lay.class_diag[l])
    nk == 0 && return
    n, k = size(dw.Q, 1), size(dw.Q, 2)
    skipd = !_needs_sums(true, q)
    for a in 1:(class_needs_diag_sums(lay, l, q) ? na : 0)
        _ka_bwd_imt!(DT.backend, DT.workgroupsize)(dw.imt, dw.Q, dw.Λ, k, a; ndrange = n)
        mul!(dw.sd, DT.dg, dw.imt)                     # s = dg imt (all diagonal terms; those of class l are used)
        _ka_bwd_diag_update!(DT.backend, DT.workgroupsize)(dw.Dacc, dw.sd, DT.class_diag[l], dw.ddrift, slots[a],
                                                           ω1, j1, ω2, j2, skipd; ndrange = nk)
    end
    ka_phase_vector!(DT, l, -ω1, j1, -ω2, j2)
    _ka_phase_apply3!(DT.backend, DT.workgroupsize)(dw.Q, DT.phase, n, k; ndrange = n * k)
    na > 0 && _ka_phase_apply3!(DT.backend, DT.workgroupsize)(dw.Λ, DT.phase, n, k; ndrange = n * k * na)
    return
end

_dev_dist2(A, B) = sum(abs2, A .- B)

# The accumulators to the host, once per pass, behind a function barrier: W.dev
# is an untyped field, and the conversion loop in backward_device! dispatched on every
# element (82 MB allocated and 300 ms per pass on B5(a) p = 10).
function _copy_accumulators!(W, dw::DeviceBackwardWork, diag::Bool)
    Th = Array(dw.Tacc)
    _count!(:accumulators_down, sizeof(Th) + (diag ? sizeof(dw.Dacc) : 0))
    _to_complex!(W.gate, Th)
    diag && copyto!(W.diag, Array(dw.Dacc))
    return nothing
end

function _to_complex!(gate::Array{ComplexF64,4}, Th::Array{Float64,5})
    @inbounds for ℓ in axes(gate, 4), g in axes(gate, 3), β in axes(gate, 2), α in axes(gate, 1)
        gate[α, β, g, ℓ] = complex(Th[α, β, 1, g, ℓ], Th[α, β, 2, g, ℓ])
    end
    return gate
end

"""
    backward_device!(W, P, qN, qj, seeds, instants) -> W

The backward pass on the device (`P.device === :gpu`), with the semantics of
`backward!` (same arguments and results). `qN`, the `qj` and the `seeds` may be device
arrays (they stay there) or host arrays (uploaded once). The accumulators are
accumulated on the device for the whole pass and copied into `W.gate` and `W.diag`
once at the end; the squared distances (`W.drift2`, `W.dp2`) are
computed on the device and only the scalars come down; `backward!` finalises them.
"""
function backward_device!(W, P, qN::AbstractMatrix, qj::AbstractVector, seeds::AbstractVector{<:AbstractMatrix},
                          instants::AbstractVector{<:Integer})
    # the (2b) backward when the extension has it and the rule selects it
    h = BACKWARD_2B[]
    if h !== nothing
        h(W, P, qN, qj, seeds, instants, P.backward_kernel) && return W
    elseif P.backward_kernel === :k2b
        throw(ArgumentError("backward_kernel = :k2b needs the CUDA extension (`using CUDA`)"))
    end
    P.dtables.cache[:launched_backward] = (; kernel = :k2a)                       # SolveResult.options
    dw = W.dev
    DT = P.dtables
    T, ops, pts = P.tables, P.ops, P.points
    lay = T.layout
    N = T.N
    n, k = size(P.E)
    sortperm!(W.perm, instants; rev = true)
    for (a, ℓ) in enumerate(W.perm)
        copyto!(view(dw.Λ, :, :, a), seeds[ℓ])
        seeds[ℓ] isa Array && _count!(:seeds_up, sizeof(seeds[ℓ]))
    end
    copyto!(dw.aslot, Int32.(W.perm))
    fill!(dw.Tacc, 0)
    fill!(dw.Dacc, 0)
    fill!(W.dp2, 0)
    copyto!(view(dw.Q, :, :, 1), qN)
    σ = substep(lay, T.h)
    na = _activate(W.perm, instants, 0, N)
    q = P.prob.model.q
    for o in length(ops):-1:1
        op = ops[o]
        if op.kind == SWEEP
            _bwd_phase_device!(dw, DT, op.l, op.p1 * σ, op.j1, op.p2 * σ, op.j2, na, W.perm, q)
            cb = lay.class_blocks[op.l]
            for ib in length(cb):-1:1
                _bwd_gate_device!(dw, DT, T.gate[op.w, cb[ib], op.j], na, W.perm; sums = block_needs_sums(lay.blocks[cb[ib]], q))
            end
        elseif op.j < N
            for (i, ji) in enumerate(pts)
                ji == op.j && (W.dp2[i] = _dev_dist2(view(dw.Q, :, :, 1), qj[i] isa Array ? _todevice(DT.backend, qj[i]) : qj[i]))
            end
            na = _activate(W.perm, instants, na, op.j)
        end
    end
    _clear_forced_sums!(dw, DT, T, q)
    W.drift2 = _dev_dist2(dw.Q, dw.Ed)
    KernelAbstractions.synchronize(DT.backend)
    # one copy of the accumulators per pass
    _copy_accumulators!(W, dw, !isempty(lay.dterms))
    return W                     # drift2 and dp2 filled; backward! finalises the drifts and warns
end
