# The (2a) forward kernels in KernelAbstractions. The package has two families of GPU kernels, named after their
# granularity: (2a), one launch per gate application, on any backend, and (2b), one launch for the whole pass with each
# column of the state resident in the shared memory of one thread block (CUDA only, ext/CTQuantumCUDAExt). In (2a):
# one launch per gate application (each work item applies the gate to one group of
# D entries of one column), and the phases of the diagonal blocks (the phase vector
# of the sweep, then an elementwise product). Backend-agnostic: the KernelAbstractions
# CPU backend (PoCL) on host arrays for validation, CUDA through the extension
# CTQuantumCUDAExt for `device = :gpu`.

using KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const

"""
    GPU_BACKEND

The KernelAbstractions backend of `device = :gpu`: set by the CUDA extension
(`CTQuantumCUDAExt`, loaded with `using CUDA`); `nothing` until then.
"""
const GPU_BACKEND = Ref{Any}(nothing)

"""
    FORWARD_2B, FORWARD_2B_ON

The (2b) forward pass, set by the CUDA extension: a function `(Q, DT, ops, stored, points)
-> Bool` that runs the whole pass in one launch and returns `true`, or returns `false` when it
does not apply (the column does not fit in shared memory, a block too large, another backend), in
which case (2a) runs. `FORWARD_2B_ON[] = false` forces (2a) (tests and comparisons): the
process-wide default of the internal setting `forward_kernel`, which overrides it when given (`_knob`).
`FORWARD_2B_REASON[]`, also set by the extension: `DT -> nothing` when (2b) applies, else why not.
"""
const FORWARD_2B = Ref{Any}(nothing)
const FORWARD_2B_ON = Ref(true)
const FORWARD_2B_REASON = Ref{Any}(DT -> "the CUDA extension is not loaded (`using CUDA`)")

"""
    _knob(DT, name, default)

The GPU setting `name` of the device tables `DT` (`DT.cache[:knobs]`: the keyword `gpu_knobs` of
`Propagator`, where `solve` passes its GPU options), or `default` (the process-wide `Ref` of the kernel) when the setting is
absent or `nothing`.
"""
function _knob(DT, name::Symbol, default)
    v = get(get(DT.cache, :knobs, NamedTuple()), name, nothing)
    return v === nothing ? default : v
end

"""
    BACKWARD_2B

The (2b) backward pass, set by the CUDA extension: a function
`(W, P, qN, qj, seeds, instants, choice) -> Bool` with the semantics of
`backward_device!`; `false` when it is not selected (`choice = P.backward_kernel`).
"""
const BACKWARD_2B = Ref{Any}(nothing)

function gpu_backend()
    b = GPU_BACKEND[]
    b === nothing && throw(ArgumentError("device = :gpu needs a GPU backend: load CUDA.jl (`using CUDA`)"))
    return b
end

"""
    default_workgroupsize(backend)

Work items per workgroup of the (2a) kernels: 64 on the KernelAbstractions CPU
backend (best or within 3 percent of the best of 64 to 1024 on B1 to B5(a) p = 10),
256 on a GPU.
"""
default_workgroupsize(backend) = backend isa KernelAbstractions.CPU ? 64 : 256

_dval(::Val{d}) where {d} = d

"""
    TRANSFERS

The ledger of host-device copies of the passes, in bytes per kind:
`:tables_up` (packed gates and coefficient grid), `:states_down` (states brought to
the host: user functions through DI, `verification`), `:seeds_up` (seeds of user
functions), `:accumulators_down` (the reductions, once per backward pass).
`transfers()` reads it, `reset_transfers!()` zeroes it. Scalars (values of the
built-in functionals, drifts) are not counted.
"""
const TRANSFERS = Dict{Symbol,Int}(:tables_up => 0, :states_down => 0, :seeds_up => 0, :accumulators_down => 0)
_count!(kind::Symbol, bytes::Integer) = (TRANSFERS[kind] += bytes; nothing)
transfers() = copy(TRANSFERS)
reset_transfers!() = (for k in keys(TRANSFERS); TRANSFERS[k] = 0; end; TRANSFERS)

# The gate product of one group, unrolled at compile time and forced inline: without
# inlining the operands of a closure-based product went to local memory and the
# complex arithmetic was not fused. x_h = Q[b0 + offs[h] + 1, c];
# y_r = Σ_h G[r, h, g] x_h; written back in place.
@generated function _apply_group!(Q, G, g, b0, offs, c, ::Val{D}, φ, ::Val{phase}) where {D,phase}
    loads = [:($(Symbol(:o, h)) = @inbounds offs[$h]) for h in 1:D]
    xs = [:($(Symbol(:x, h)) = @inbounds Q[b0+$(Symbol(:o, h))+1, c]) for h in 1:D]
    rows = map(1:D) do r
        acc = :(zero(eltype(Q)))
        for h in 1:D
            acc = :(muladd(@inbounds(G[$r, $h, g]), $(Symbol(:x, h)), $acc))
        end
        :($(Symbol(:y, r)) = $acc)
    end
    # with phase: the phase of the sweep fused into its last gate (each gate's groups partition the entries)
    stores = [phase ? :(@inbounds Q[b0+$(Symbol(:o, h))+1, c] = $(Symbol(:y, h)) * φ[b0+$(Symbol(:o, h))+1]) :
                      :(@inbounds Q[b0+$(Symbol(:o, h))+1, c] = $(Symbol(:y, h))) for h in 1:D]
    quote
        Base.@_inline_meta
        $(loads...)
        $(xs...)
        $(rows...)
        $(stores...)
        nothing
    end
end

# Gate g of the packed tables (column-major D × D inside a Dmax × Dmax slot) on the
# group of entries b0 + offs[1:D] of column c: x ← G x. Q is the n × ncol state (the
# device view of the first slice). With `Val(true)` the outputs are multiplied by the
# phase vector φ of the sweep.
@kernel function _ka_gate_kernel!(Q, @Const(G), g, @Const(bases), @Const(offs), ngroups, Dv, @Const(φ), Pv)
    # 32-bit index arithmetic: a 64-bit division costs several times more on the GPU;
    # n ncol < 2^31 in every supported case (checked at the launch)
    w = (@index(Global, Linear) - 1) % Int32
    ng = ngroups % Int32
    c = w ÷ ng
    q = w - c * ng
    @inbounds b0 = bases[q+Int32(1)]
    c += Int32(1)
    _apply_group!(Q, G, g, b0, offs, c, Dv, φ, Pv)
end

# The phase vector of a diagonal sweep: φ_x = exp(-i Σ_k (ω1 a_{j1,k} + ω2 a_{j2,k}) diag(P_k)_x).
@kernel function _ka_phase_vector!(φ, @Const(dg), @Const(dcoef), @Const(ks), nk, ω1, j1, ω2, j2)
    x = @index(Global, Linear)
    θ = 0.0
    for t in 1:nk
        @inbounds i = ks[t]
        @inbounds θ = muladd(ω1 * dcoef[j1, i], dg[i, x], θ)
        if j2 > 0
            @inbounds θ = muladd(ω2 * dcoef[j2, i], dg[i, x], θ)
        end
    end
    @inbounds φ[x] = cis(-θ)
end

@kernel function _ka_phase_apply!(Q, @Const(φ), n)
    w = @index(Global, Linear) - 1
    x = w % n + 1
    c = w ÷ n + 1
    @inbounds Q[x, c, 1] *= φ[x]
end

"""
    DeviceTables(T::GateTables, backend; workgroupsize = 256)

The gate tables of `T` on a KernelAbstractions backend: the packed gates
(`Dmax × Dmax × ngates`) and the coefficient grid of the diagonal terms, uploaded
once per iterate (`upload!`); the index data of every block (`bases`, `offs` of
`site_offsets`), the diagonals `diag(P_k)` and the diagonal terms of every class,
uploaded once per problem; a phase buffer of length `n`.
"""
struct DeviceTables{B,AG,AD,AI,AK,AC}
    backend::B
    host::GateTables
    G::AG
    dcoef::AD
    dg::AD
    bases::Vector{AI}
    offs::Vector{AI}
    class_diag::Vector{AK}
    phase::AC
    workgroupsize::Int
    cache::Dict{Any,Any}    # per-propagator device data of other kernels (the (2b) sequence)
end

"""
    device_bytes(T, ops, n, k; points = 0, nout = 0, phases = false) -> (; tables, states, nph)

The memory of a pass on the device, in bytes, with the gate tables `T` and the operation sequence `ops` on `k` columns of
length `n`, for `points` instants and, with `nout > 0`, the gradient of `nout` outputs. `tables` grows with the number of
intervals and of substeps: the gates and the coefficient grid, their accumulators for each output, and with `phases` (the
(2b) kernels) the sequence and the table of its `nph` phases, `16 n nph`. `states` does not. A lower bound, so that no
pass that fits is refused: the small arrays and the states kept by the caller are not counted.
"""
function device_bytes(T::GateTables, ops::Vector{Op}, n::Integer, k::Integer; points::Integer = 0, nout::Integer = 0,
                      phases::Bool = false)
    lay = T.layout
    tables = (1 + nout) * (sizeof(T.G) + sizeof(T.dcoef))
    nph = 0
    if phases
        entries = 0
        for op in ops
            op.kind == SWEEP || continue
            diagonal = !isempty(lay.class_diag[op.l])
            nph += diagonal
            entries += length(lay.class_blocks[op.l]) + diagonal
        end
        tables += 36entries + 16n * nph               # an entry: five Int32 and two Float64
    end
    # the state and those at the points, which the (2b) kernel writes in a buffer of its own; the arrays of the backward pass
    copies = nout == 0 ? 1 + (phases ? 2 : 1) * points : 3 + nout
    return (; tables, states = 16n * k * copies, nph)
end

# for a backend that can say so (the CUDA extension): the free memory in bytes, and whether a pass has a phase table
_device_free_memory(backend; collect::Bool = false) = nothing
_forward_phase_table(backend, lay, forward_kernel::Symbol) = false
_backward_phase_table(backend, P) = false

# the phase table that `DT` has already, after a (2b) pass
_phase_table_bytes(DT) = sum(16 * length(a) for (key, a) in DT.cache if key isa Tuple && first(key) === :k2b_PH; init = 0)

# the forward kernel asked for by the GPU settings `knobs` of a propagator (as `_knob`)
_forward_kernel(knobs::NamedTuple = NamedTuple()) =
    something(get(knobs, :forward_kernel, nothing), FORWARD_2B_ON[] ? :auto : :k2a)::Symbol

# an upper bound on the free memory of the device, in bytes (tests)
const DEVICE_MEMORY_LIMIT = Ref(typemax(Int))

"""
    DeviceMemoryError(msg)

The memory of the device is too small for the tables of a pass (`check_device_memory`).
"""
struct DeviceMemoryError <: Exception
    msg::String
end
Base.showerror(io::IO, e::DeviceMemoryError) = print(io, "DeviceMemoryError: ", e.msg)
# whether `e` says that the device has not enough memory: this error, or that of the backend (the CUDA extension)
_out_of_device_memory(e) = e isa DeviceMemoryError

"""
    check_device_memory(backend, T, ops, n, k; allocated = 0, kwargs...)

A `DeviceMemoryError` that says what to change when the pass of `device_bytes` (same keywords) does not fit in the free memory
of the device, of which `allocated` bytes hold a part of it already. Called once per propagator, before its tables are
allocated, and once per backward work, never in a pass.
"""
function check_device_memory(backend, T::GateTables, ops::Vector{Op}, n::Integer, k::Integer; allocated::Integer = 0, kwargs...)
    free = _device_free_memory(backend)
    free === nothing && return
    need = device_bytes(T, ops, n, k; kwargs...)
    total = need.tables + need.states
    available(f) = min(f, DEVICE_MEMORY_LIMIT[]) + allocated
    total <= available(free) && return
    free = available(_device_free_memory(backend; collect = true))      # without what is no longer used
    total <= free && return
    gb(b) = string(round(b / 1e9; sigdigits = 3), " GB")
    throw(DeviceMemoryError("device = :gpu: N = $(T.N) intervals with s = $(T.layout.s) substeps need $(gb(total)) on the GPU, " *
                            "$(gb(free)) are free. Reduce N or substeps, or use device = :cpu. The tables of the pass take " *
                            "$(gb(need.tables)) ($(need.nph) phases, n = $n), the states $(gb(need.states))"))
end

function _todevice(backend, a::AbstractArray)
    d = KernelAbstractions.allocate(backend, eltype(a), size(a))
    copyto!(d, a)
    return d
end

function DeviceTables(T::GateTables, backend; workgroupsize::Integer = 256)
    lay = T.layout
    G = KernelAbstractions.allocate(backend, ComplexF64, size(T.G))
    dcoef = KernelAbstractions.allocate(backend, Float64, size(T.dcoef))
    dg = _todevice(backend, lay.dg)
    bases = [_todevice(backend, Int32.(b.bases)) for b in lay.blocks]      # Int32: half the index traffic
    offs = [_todevice(backend, Int32.(b.offs)) for b in lay.blocks]
    cd = [_todevice(backend, isempty(c) ? zeros(Int, 1) : c) for c in lay.class_diag]
    phase = KernelAbstractions.allocate(backend, ComplexF64, lay.n)
    return DeviceTables(backend, T, G, dcoef, dg, bases, offs, cd, phase, Int(workgroupsize), Dict{Any,Any}())
end

"""`upload!(DT)`: the gates and the coefficient grid of the current iterate (in `DT.host`) to the device, one copy each."""
function upload!(DT::DeviceTables)
    copyto!(DT.G, DT.host.G)
    copyto!(DT.dcoef, DT.host.dcoef)
    _count!(:tables_up, sizeof(DT.host.G) + sizeof(DT.host.dcoef))
    return DT
end

"""`ka_gate!(Q, DT, g; phase = false)`: gate `g` of the tables applied to every column of the device state `Q` ((2a), one launch); with `phase = true`, followed by the phase vector in `DT.phase` (fused)."""
function ka_gate!(Q, DT::DeviceTables, g::Int; phase::Bool = false)
    T = DT.host
    i = T.index[1, g]
    b = T.layout.blocks[i]
    ngroups = length(b.bases)
    k = size(Q, 2)
    ngroups * k < typemax(Int32) || throw(ArgumentError("(2a): n ncol = $(ngroups * k * b.D) too large for 32-bit indices"))
    _ka_gate_kernel!(DT.backend, DT.workgroupsize)(reshape(Q, size(Q, 1), size(Q, 2)), DT.G, g, DT.bases[i], DT.offs[i],
                                                   ngroups, Val(b.D), DT.phase, Val(phase); ndrange = ngroups * k)
    return Q
end

"""`ka_phase_vector!(DT, l, ω1, j1, ω2, j2)`: the phase vector of the diagonal blocks of class `l` in `DT.phase`; `false` if the class has none."""
function ka_phase_vector!(DT::DeviceTables, l::Int, ω1::Float64, j1::Int, ω2::Float64, j2::Int)
    lay = DT.host.layout
    nk = length(lay.class_diag[l])
    nk == 0 && return false
    _ka_phase_vector!(DT.backend, DT.workgroupsize)(DT.phase, DT.dg, DT.dcoef, DT.class_diag[l], nk, ω1, j1, ω2, j2;
                                                    ndrange = lay.n)
    return true
end

"""`ka_phase!(Q, DT, l, ω1, j1, ω2, j2)`: the phase of the diagonal blocks of class `l`, unfused (two launches)."""
function ka_phase!(Q, DT::DeviceTables, l::Int, ω1::Float64, j1::Int, ω2::Float64, j2::Int)
    ka_phase_vector!(DT, l, ω1, j1, ω2, j2) || return Q
    n = DT.host.layout.n
    _ka_phase_apply!(DT.backend, DT.workgroupsize)(Q, DT.phase, n; ndrange = n * size(Q, 2))
    return Q
end

# the dense forward: Q ← G Q per sweep with the n × n gate of the tables (a device matrix product)
function _dense_forward_ka!(Q, DT::DeviceTables, ops::Vector{Op}, stored::AbstractVector, points::AbstractVector{<:Integer})
    T = DT.host
    n, k = size(Q, 1), size(Q, 2)
    Q2 = reshape(Q, n, k)
    tmp = get!(() -> KernelAbstractions.allocate(DT.backend, ComplexF64, n, k), DT.cache, (:dense_tmp, n, k))
    for op in ops
        if op.kind == SWEEP
            Gm = view(DT.G, 1:n, 1:n, T.gate[op.w, 1, op.j])
            mul!(tmp, Gm, Q2)
            copyto!(Q2, tmp)
            KernelAbstractions.unsafe_free!(Gm)            # this reference to the gates, not the gates
        else
            for (i, ji) in enumerate(points)
                ji == op.j && copyto!(stored[i], view(Q, :, :, 1))
            end
        end
    end
    KernelAbstractions.synchronize(DT.backend)
    return Q
end

"""
    run_ops_ka!(Q, DT, ops, stored, points)

The operation sequence on the device state `Q` (`n × ncol × 1`) with the (2a)
kernels: the phase vector of a sweep, then every gate of the sweep, one launch each,
the last one multiplying by the phase (fused); the states at the
`j_i` copied on the device into `stored`. Synchronises at the end.
"""
function run_ops_ka!(Q, DT::DeviceTables, ops::Vector{Op}, stored::AbstractVector = Any[],
                     points::AbstractVector{<:Integer} = Int[])
    # the column-resident (2b) kernel when the CUDA extension has it and the column fits;
    # it returns false when it does not apply, and (2a) runs
    h = FORWARD_2B[]
    fk = _knob(DT, :forward_kernel, FORWARD_2B_ON[] ? :auto : :k2a)       # internal setting forward_kernel
    fk !== :k2a && h !== nothing && h(Q, DT, ops, stored, points) && return Q
    fk === :k2b && throw(ArgumentError("forward_kernel = :k2b does not apply: $(something(FORWARD_2B_REASON[](DT), "(2b) declined"))"))
    DT.cache[:launched_forward] = (; kernel = :k2a, threads = DT.workgroupsize)
    T = DT.host
    lay = T.layout
    # the dense layout (one block, D = n) above the (2b) sizes: matrix products, as its backward,
    # not the gate kernel unrolled at D = n (at n = 64, 2.7 s per pass against 1.2 s for
    # matrix products)
    if length(lay.blocks) == 1 && lay.blocks[1].D == lay.n && isempty(lay.dterms)
        return _dense_forward_ka!(Q, DT, ops, stored, points)
    end
    σ = substep(lay, T.h)
    for op in ops
        if op.kind == SWEEP
            cb = lay.class_blocks[op.l]
            ph = ka_phase_vector!(DT, op.l, op.p1 * σ, op.j1, op.p2 * σ, op.j2)
            for (t, i) in enumerate(cb)
                ka_gate!(Q, DT, T.gate[op.w, i, op.j]; phase = ph && t == length(cb))
            end
            if ph && isempty(cb)            # a class of diagonal terms only: the product on its own
                n = lay.n
                _ka_phase_apply!(DT.backend, DT.workgroupsize)(Q, DT.phase, n; ndrange = n * size(Q, 2))
            end
        else
            for (i, ji) in enumerate(points)
                ji == op.j && copyto!(stored[i], view(Q, :, :, 1))
            end
        end
    end
    KernelAbstractions.synchronize(DT.backend)
    return Q
end
