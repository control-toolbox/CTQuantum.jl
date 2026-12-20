# The forward pass on the CPU array path, the
# measured-error tie-break, and the entry point `propagate`.

using LinearAlgebra, Random
using .Layers: LayerAnalysis, with_tiebreak

"""
    Op

One operation of the flattened sequence of a pass: `kind == SWEEP`, the
sweep of class `l`, its gates at weight index `w` of interval `j`, its phase at
weight `p1` (units of `σ`) for the coefficients of interval `j1` plus `p2` for
those of `j2` (`j2 = 0` for none; both nonzero for a merge across intervals);
`kind == STORE`, the state after interval `j` is stored.
"""
struct Op
    kind::Int8
    l::Int
    w::Int
    j::Int
    p1::Float64
    j1::Int
    p2::Float64
    j2::Int
end
const SWEEP = Int8(1)
const STORE = Int8(2)

function _weight_index(lay::GateLayout, l::Int, x::Float64)
    w = findfirst(==(x), lay.weights[l])
    w === nothing && throw(ArgumentError("weight $x not in the weights of class $l"))
    return w
end
_sweep(lay, l, x, j) = Op(SWEEP, l, _weight_index(lay, l, x), j, x, j, 0.0, 0)

"""
    op_sequence(lay, N, points) -> Vector{Op}

The flattened operation sequence of a pass over `N` intervals, for the
layout `lay` (its composition, `s` and merging), with the states stored after the
intervals listed in `points` (the `j_i`). For `L ≥ 2`, the `r s` pairs of an interval
(`composition_pairs`: a forward sweep `C_1, ..., C_L` at `α_i σ`, a backward sweep
`C_L, ..., C_1` at `β_i σ`; a Strang substep `c_i` is the pair `(c_i/2, c_i/2)`),
`C_1` outermost:

- `merge = :all` (default): consecutive half sweeps of `C_1` are merged inside an
  interval, and across the boundary `t_j` when `C_1` is eligible (a drift class or
  diagonal blocks only) and `j` is not a `j_i`;
- `:interior`: merged inside an interval only;
- `:none`: never merged.

For `L = 1` (one commuting class, or the dense candidate): one sweep of weight
`h` per interval.
"""
function op_sequence(lay::GateLayout, N::Integer, points::AbstractVector{<:Integer} = Int[])
    ops = Op[]
    L = lay.L
    store(j) = j in points && push!(ops, Op(STORE, 0, 0, j, 0.0, 0, 0.0, 0))
    if L == 1
        for j in 1:N
            push!(ops, _sweep(lay, 1, 1.0, j))
            store(j)
        end
        return ops
    end
    α, β = composition_pairs(lay.composition)
    as, bs = repeat(α, lay.s), repeat(β, lay.s)
    R = length(as)
    across = lay.merge === :all && lay.merge_eligible
    push!(ops, _sweep(lay, 1, as[1], 1))
    for j in 1:N, t in 1:R
        lay.merge === :none && t > 1 && push!(ops, _sweep(lay, 1, as[t], j))
        for l in 2:L-1                                   # forward sweep of pair t
            push!(ops, _sweep(lay, l, as[t], j))
        end
        push!(ops, _sweep(lay, L, as[t] + bs[t], j))      # C_L: the forward and backward sweeps meet
        for l in L-1:-1:2                                # backward sweep of pair t
            push!(ops, _sweep(lay, l, bs[t], j))
        end
        if t < R
            push!(ops, lay.merge === :none ? _sweep(lay, 1, bs[t], j) : _sweep(lay, 1, bs[t] + as[t+1], j))
        elseif across && j < N && !(j in points)
            # merged across t_j: the drift gates at the summed weight, the phases split over j and j + 1
            push!(ops, Op(SWEEP, 1, _weight_index(lay, 1, bs[R] + as[1]), j, bs[R], j, as[1], j + 1))
        else
            push!(ops, _sweep(lay, 1, bs[R], j))
            store(j)
            j < N && push!(ops, _sweep(lay, 1, as[1], j + 1))
        end
    end
    return ops
end

"""
    run_ops!(Q, T, ops, ws, stored, points)

Applies the operation sequence to `Q` in place; at a `STORE` after interval `j`,
copies the first member of `Q` into `stored[i]` for every `i` with
`points[i] == j`.
"""
function run_ops!(Q::AbstractArray{ComplexF64,3}, T::GateTables, ops::Vector{Op}, ws::ApplyWork,
                  stored::AbstractVector{<:AbstractMatrix{ComplexF64}} = Matrix{ComplexF64}[],
                  points::AbstractVector{<:Integer} = Int[])
    lay = T.layout
    σ = substep(lay, T.h)
    for op in ops
        if op.kind == SWEEP
            for i in lay.class_blocks[op.l]
                apply_gate!(Q, T, T.gate[op.w, i, op.j], ws)
            end
            apply_phase!(Q, T, op.l, op.p1 * σ, op.j1, op.p2 * σ, op.j2, ws)
        else
            for (i, ji) in enumerate(points)
                ji == op.j && copyto!(stored[i], view(Q, :, :, 1))
            end
        end
    end
    return Q
end

# Threading of the passes over blocks of columns. The columns of the state are independent
# in every gate and phase, so a pass is split into contiguous blocks of columns, one task
# per block for the whole operation sequence: one spawn per pass, not per gate.

"""
    column_blocks(ncol, nblocks) -> Vector{UnitRange{Int}}

`ncol` columns split into `min(nblocks, ncol)` contiguous blocks of nearly equal size.
"""
function column_blocks(ncol::Integer, nblocks::Integer)
    nb = clamp(Int(nblocks), 1, max(Int(ncol), 1))
    q, r = divrem(Int(ncol), nb)
    bounds = cumsum([0; [q + (b <= r) for b in 1:nb]])
    return [bounds[b]+1:bounds[b+1] for b in 1:nb]
end

# the rule of threaded = :auto lives in the layer analysis, whose dense cost depends on it
const AUTO_THREADED_MIN = Layers.AUTO_THREADED_MIN

"""
    pass_blocks(threaded, n, ncol) -> Int

The number of column blocks of a pass: `false`, 1; `true`, `min(nthreads, ncol)`;
`:auto`, `min(nthreads, ncol ÷ 2)` (blocks of two columns at least) when there are
several threads, at least four columns and `n ncol ≥ AUTO_THREADED_MIN`, else 1.
"""
function pass_blocks(threaded, n::Integer, ncol::Integer)
    nt = Threads.nthreads()
    threaded === false && return 1
    threaded === true && return max(1, min(nt, ncol))
    threaded === :auto || throw(ArgumentError("threaded must be true, false or :auto, got $threaded"))
    return Layers._auto_blocks(n, ncol)
end

"""
    run_blocks!(P, Q, stored)

The operation sequence of `P` on `Q` (`n × ncol × 1`, from `q_0`), the states at
the `j_i` into `stored`: serially with one block, else one task per block of
columns (`Threads.@spawn`, which composes with other threaded code).
"""
function run_blocks!(P, Q::AbstractArray{ComplexF64,3}, stored::AbstractVector{<:AbstractMatrix{ComplexF64}})
    if length(P.blocks) == 1
        run_ops!(Q, P.tables, P.ops, P.work, stored, P.points)
        return Q
    end
    @sync for (b, r) in enumerate(P.blocks)
        Qb = view(Q, :, r, :)
        sb = [view(s, :, r) for s in stored]
        wb = P.block_work[b]
        Threads.@spawn run_ops!(Qb, P.tables, P.ops, wb, sb, P.points)
    end
    return Q
end

"""
    run_intervals!(Q, lay, model, u, v, h; nblocks = 1, backend = nothing) -> Q

The pass over the intervals of the controls `u` (`m × M`, step `h`) from the state in `Q` (`n × ncol`), in place, with the
layout `lay`, on `nblocks` blocks of columns (one task each). The tables are those of these intervals only, and are
dropped at the end. With `lay.merge = :interior`, a pass cut at any instants of the grid does the same operations. With a
KernelAbstractions `backend`, the pass runs there, on a copy of `Q`, and the memory it takes on the device is released.
"""
function run_intervals!(Q::AbstractMatrix{ComplexF64}, lay::GateLayout, model::quHamiltonian, u::AbstractMatrix, v, h::Real;
                        nblocks::Integer = 1, backend = nothing)
    M = size(u, 2)
    T = GateTables(lay, M, h)
    update_tables!(T, model, u, v)
    ops = op_sequence(lay, M)
    backend === nothing || return _run_on_device!(Q, T, ops, backend)
    Q3 = reshape(Q, size(Q, 1), size(Q, 2), 1)
    blocks = column_blocks(size(Q, 2), nblocks)
    if length(blocks) == 1
        run_ops!(Q3, T, ops, ApplyWork(T; threaded = false))
    else
        @sync for r in blocks
            Threads.@spawn run_ops!(view(Q3, :, r, :), T, ops, ApplyWork(T; threaded = false))
        end
    end
    return Q
end

function _run_on_device!(Q::AbstractMatrix{ComplexF64}, T::GateTables, ops::Vector{Op}, backend)
    check_device_memory(backend, T, ops, size(Q, 1), size(Q, 2); phases = _forward_phase_table(backend, T.layout, _forward_kernel()))
    DT = DeviceTables(T, backend; workgroupsize = default_workgroupsize(backend))
    # a matrix, which the kernels use as it is: a reshaped array is one more reference to its memory, which is then kept
    Qd = KernelAbstractions.allocate(backend, ComplexF64, size(Q))
    try
        upload!(DT)
        copyto!(Qd, Q)
        run_ops_ka!(Qd, DT, ops)
        copyto!(Q, Qd)
        KernelAbstractions.synchronize(backend)
        _count!(:states_down, sizeof(Q))
    finally
        # at once, not at the next garbage collection: with the cache, where the kernels keep their own tables
        foreach(_free!, (Qd, DT.G, DT.dcoef, DT.dg, DT.phase, DT.bases, DT.offs, DT.class_diag))
        foreach(_free!, values(DT.cache))
    end
    return Q
end
# the device arrays in `x`, an array, a vector of arrays, or a tuple or a struct that has some; nothing for those of the host
_free!(x::AbstractArray{<:Number}) = KernelAbstractions.unsafe_free!(x)
_free!(x::AbstractArray) = eltype(x) <: AbstractArray ? foreach(_free!, x) : nothing
_free!(x) = foreach(i -> isdefined(x, i) && _free!(getfield(x, i)), 1:nfields(x))

"""
    measured_errors(prob, cands; substeps, composition = :bm4, layout_intervals = 10,
                    verify_columns = 8, draws = 1, rng = Xoshiro(0x55), threaded) -> Vector{Float64}
    measured_errors(prob, an::LayerAnalysis; ...)

The measured splitting error for each candidate of `cands` (for an
analysis, of `an.near_minimum`, with its composition): `layout_intervals`
intervals of the step of `prob`, at controls uniform in `[-κ_{u,i}, κ_{u,i}]`
and `v_0` (the reference point of the bounds), on `verify_columns` random
orthonormal columns (at most `n`), against the dense exact propagator, one
reference per draw of the controls; the error is `‖q_split - q_exact‖ /
‖q_exact‖` (Frobenius), the largest over the draws. The same `rng` seed gives the same
controls and columns for every call. `threaded` as in `ApplyWork` (per gate; off by
default: these passes have at most `verify_columns` columns, too few to thread).
"""
function measured_errors(prob::quProblem, cands::AbstractVector{<:Layers.Candidate}; substeps::Integer,
                         composition::Symbol = DEFAULT_COMPOSITION, layout_intervals::Integer = 10, verify_columns::Integer = 8,
                         draws::Integer = 1, rng::AbstractRNG = Xoshiro(0x55), threaded::Bool = false,
                         v_measure = nothing)
    model = prob.model
    n = dimension(model)
    Nm = Int(layout_intervals)
    h = timestep(prob)
    k = min(Int(verify_columns), n)
    E = Matrix(qr(randn(rng, ComplexF64, n, k)).Q)[:, 1:k]
    κ = control_scales(prob)
    # at the user's starting v when given (solve passes it), else the reference point of the bounds
    v0 = v_measure === nothing ? _reference_point(prob.vlo, prob.vup) : collect(Float64, v_measure)
    errs = zeros(length(cands))
    for _ in 1:draws
        U = (2 .* rand(rng, model.m, Nm) .- 1) .* κ
        Qex = exact_flow(model, U, v0, h, E).qN
        for (t, cand) in enumerate(cands)
            lay = GateLayout(model, cand; composition, s = substeps)
            T = GateTables(lay, Nm, h)
            update_tables!(T, model, U, v0)
            Q = reshape(copy(E), n, k, 1)
            run_ops!(Q, T, op_sequence(lay, Nm), ApplyWork(T; threaded))
            errs[t] = max(errs[t], norm(view(Q, :, :, 1) - Qex) / norm(Qex))
        end
    end
    return errs
end
measured_errors(prob::quProblem, an::LayerAnalysis; kwargs...) =
    measured_errors(prob, an.candidates[an.near_minimum]; composition = an.composition, kwargs...)

"""
    Propagator(prob; substeps, composition = :bm4, layout = :auto, class_order = nothing,
               columns = prob.columns, device = :cpu, checks = false, merge = :all,
               dense_max = 64, dense_max_verify = 1024, layout_intervals = 10,
               verify_columns = 8, grouping = :support, threaded = :auto, nblocks = nothing)

Everything a forward pass of `prob` needs, built once:

- the layer analysis (5), for the number of columns of `columns`, with the
  tie-break when the selection is provisional: the measured error when
  `n ≤ dense_max_verify`, the commutator proxy above;
- the application form of the selected layout, the gate tables of one iterate,
  the operation sequence with the states stored at the `j_i`, and the
  buffers.

`substeps` is the integer `s` (`:auto` is a loop of `solve`). `device = :gpu` runs the
forward pass with the (2a) kernels of KernelAbstractions on the backend of the
CUDA extension (`using CUDA`), or on `backend` when given (for instance
`KernelAbstractions.CPU()`, the CPU backend of the tests), with `workgroupsize`
work items per group (default `default_workgroupsize(backend)`: 64 on the CPU
backend, measured, 256 on the GPU); the gate tables are built on the host and uploaded once per
iterate. `checks = true` checks `‖q_N' q_N - I‖` after each pass:
a warning above `unitarity_bound` (at least `1e-12`), an error above `1e-10`. `threaded` (`:auto`, `true`,
`false`) sets the number of blocks of columns the passes are split into, one task
each (`pass_blocks`); `nblocks` forces it (tests). `gpu_knobs` (tests and timing studies), a `NamedTuple`, sets the GPU
settings of this propagator, the internal ones included (`GPU_KNOB_CHECKS` lists them with their values); a setting
absent or `nothing` follows its rule, or its process-wide `Ref`.
"""
struct Propagator{P<:quProblem}
    prob::P
    analysis::LayerAnalysis
    layout::GateLayout
    tables::GateTables
    ops::Vector{Op}
    work::ApplyWork
    E::Matrix{ComplexF64}
    points::Vector{Int}
    checks::Bool
    blocks::Vector{UnitRange{Int}}
    block_work::Vector{ApplyWork}
    device::Symbol
    dtables::Any            # DeviceTables for device = :gpu, else nothing
    Ed::Any                 # E on the device
    backward_kernel::Symbol # :auto, :k2a, :k2b
end

function Propagator(prob::quProblem; substeps = nothing, composition::Symbol = DEFAULT_COMPOSITION, layout = :auto,
                    class_order = nothing, columns = prob.columns, device::Symbol = :cpu, checks::Bool = false,
                    merge::Symbol = :all, dense_max::Integer = 64, dense_max_verify::Integer = 1024,
                    layout_intervals::Integer = 10, verify_columns::Integer = 8, grouping::Symbol = :support,
                    threaded::Union{Bool,Symbol} = :auto, nblocks::Union{Nothing,Integer} = nothing,
                    backend = nothing, workgroupsize::Union{Nothing,Integer} = nothing, v_measure = nothing,
                    backward_kernel::Symbol = :auto, gpu_knobs::NamedTuple = NamedTuple())
    substeps === nothing && throw(ArgumentError("substeps: give the number s of substeps per interval"))
    substeps === :auto && throw(ArgumentError("substeps = :auto is for solve (its refinement loop); give an integer"))
    substeps isa Integer && substeps >= 1 || throw(ArgumentError("substeps must be a positive integer, got $substeps"))
    device in (:cpu, :gpu) || throw(ArgumentError("device must be :cpu or :gpu, got :$device"))
    backward_kernel in (:auto, :k2a, :k2b) || throw(ArgumentError("backward_kernel must be :auto, :k2a or :k2b"))
    # (2b) backward only where it can run: on the GPU
    backward_kernel === :k2b && device !== :gpu &&
        throw(ArgumentError("backward_kernel = :k2b needs device = :gpu (got device = :$device)"))
    _check_gpu_knobs(gpu_knobs)
    get(gpu_knobs, :forward_kernel, nothing) === :k2b && device !== :gpu &&
        throw(ArgumentError("forward_kernel = :k2b needs device = :gpu (got device = :$device)"))
    model = prob.model
    n = dimension(model)
    E = initial_states(columns, n)
    nb = nblocks === nothing ? pass_blocks(threaded, n, size(E, 2)) : Int(nblocks)
    # the cost of the dense candidate depends on where the passes run;
    # the blocks the passes run on: at most one per column, and at most one task per thread at a time
    nbr = min(length(column_blocks(size(E, 2), nb)), Threads.nthreads())
    an = analyze_layers(model; ncol = size(E, 2), composition, dense_max, grouping, layout, class_order,
                        device, nblocks = nbr)
    if an.provisional && class_order === nothing
        if n <= dense_max_verify
            errs = measured_errors(prob, an; substeps, layout_intervals, verify_columns, threaded = false, v_measure)
            # all errors at rounding level: the coefficients vanish at v_0 (for instance a time
            # scaling v_1 = 0 at the reference point), so the measure says nothing; the wording: with q = 0
            # there is no v to blame, and the usual cause on the benchmarks is that `layout_intervals` short
            # intervals do not separate the candidates
            if maximum(errs) <= 1e-12
                v0 = something(v_measure, _reference_point(prob.vlo, prob.vup))
                why = isempty(v0) ? "" : " If the coefficients vanish at v_0 = $v0 (a time scaling at 0, for instance), " *
                                         "give bounds of v around the operating point."
                @warn "measured-error tie-break: the measured errors of the candidates are all ≤ 1e-12 over " *
                      "layout_intervals = $layout_intervals intervals, too small to separate them; the cheapest " *
                      "candidate is selected." * why * " To choose otherwise: a larger `layout_intervals`, or " *
                      "`layout`/`class_order`."
            end
            an = with_tiebreak(an, errs, :measured)
        else
            an = with_tiebreak(an, an.proxy, :proxy)
        end
    end
    lay = GateLayout(model, an.candidates[an.selected]; composition, s = substeps, merge)
    T = GateTables(lay, prob.N, timestep(prob))
    pts = point_indices(prob)
    blocks = column_blocks(size(E, 2), nb)
    ops = op_sequence(lay, prob.N, pts)
    DT, Ed = nothing, nothing
    if device === :gpu
        be = backend === nothing ? gpu_backend() : backend
        check_device_memory(be, T, ops, n, size(E, 2); points = length(pts),
                            phases = _forward_phase_table(be, lay, _forward_kernel(gpu_knobs)))
        DT = DeviceTables(T, be; workgroupsize = something(workgroupsize, default_workgroupsize(be)))
        DT.cache[:knobs] = gpu_knobs              # the GPU options of the solve, and internal settings
        Ed = _todevice(be, E)
    end
    return Propagator(prob, an, lay, T, ops, ApplyWork(T; threaded = false), E, pts, checks,
                      blocks, length(blocks) == 1 ? ApplyWork[] : [ApplyWork(T; threaded = false) for _ in blocks],
                      device, DT, Ed, backward_kernel)
end

# The propagator `P` with `s` substeps per interval: the same problem, layer analysis,
# selected candidate, composition, merge, columns, blocks and device, without a new layer
# analysis; the refinement check of `verification`. `device = :cpu`: the same pass on the host for a propagator of the GPU.
function with_substeps(P::Propagator, s::Integer; device::Symbol = P.device)
    prob, an = P.prob, P.analysis
    lay = GateLayout(prob.model, an.candidates[an.selected]; composition = P.layout.composition, s, merge = P.layout.merge)
    T = GateTables(lay, prob.N, timestep(prob))
    ops = op_sequence(lay, prob.N, P.points)
    DT = nothing
    if device === :gpu
        be, knobs = P.dtables.backend, get(P.dtables.cache, :knobs, NamedTuple())
        check_device_memory(be, T, ops, size(P.E)...; points = length(P.points),
                            phases = _forward_phase_table(be, lay, _forward_kernel(knobs)))
        DT = DeviceTables(T, be; workgroupsize = P.dtables.workgroupsize)
        DT.cache[:knobs] = knobs
    end
    return Propagator(prob, an, lay, T, ops, ApplyWork(T; threaded = false), P.E, P.points,
                      P.checks, P.blocks, length(P.blocks) == 1 ? ApplyWork[] : [ApplyWork(T; threaded = false) for _ in P.blocks],
                      device, DT, device === :gpu ? P.Ed : nothing, P.backward_kernel)
end

"""
    propagate!(P, u, v) -> (qN = ..., qj = ...)

One forward pass of the propagator `P` at `(u, v)`: the gate tables of the
iterate, then the operation sequence from `q_0 = E`. Returns `q_N` and the states
`q_{j_i}`, one per point constraint in the order of `prob.points`; with `device =
:gpu`, as arrays of the device.
"""
function propagate!(P::Propagator, u, v)
    model = P.prob.model
    length(v) == model.q || throw(DimensionMismatch("v has length $(length(v)), expected q = $(model.q)"))
    update_tables!(P.tables, model, u, v)
    n, k = size(P.E)
    if P.device === :gpu
        be = P.dtables.backend
        upload!(P.dtables)
        Q = KernelAbstractions.allocate(be, ComplexF64, n, k, 1)
        copyto!(view(Q, :, :, 1), P.Ed)
        stored = [KernelAbstractions.allocate(be, ComplexF64, n, k) for _ in P.points]
        run_ops_ka!(Q, P.dtables, P.ops, stored, P.points)
        qN = Q[:, :, 1]
        P.checks && check_unitarity(Array(qN), gate_applications(P))
        return (qN = qN, qj = stored)
    end
    Q = reshape(copy(P.E), n, k, 1)
    stored = [zeros(ComplexF64, n, k) for _ in P.points]
    run_blocks!(P, Q, stored)
    qN = Q[:, :, 1]
    P.checks && check_unitarity(qN, gate_applications(P))
    return (qN = qN, qj = stored)
end

"""
    forward!(P, Q, stored, u, v) -> Q

The forward pass of `P` at `(u, v)` into preallocated arrays: the gate tables of
the iterate, then the operation sequence from `q_0 = E` in `Q` (`n × ncol × 1`),
the states `q_{j_i}` in `stored` (one per point constraint). No allocation of its
own with one block of columns (`threaded = false`, or `:auto` on a small problem; the
user `coef` aside).
"""
function forward!(P::Propagator, Q::AbstractArray{ComplexF64,3}, stored::AbstractVector, u, v)
    model = P.prob.model
    length(v) == model.q || throw(DimensionMismatch("v has length $(length(v)), expected q = $(model.q)"))
    update_tables!(P.tables, model, u, v)
    if P.device === :gpu
        upload!(P.dtables)
        copyto!(view(Q, :, :, 1), P.Ed)
        run_ops_ka!(Q, P.dtables, P.ops, stored, P.points)
        P.checks && check_unitarity(Array(view(Q, :, :, 1)), gate_applications(P))
        return Q
    end
    copyto!(view(Q, :, :, 1), P.E)
    run_blocks!(P, Q, stored)
    P.checks && check_unitarity(view(Q, :, :, 1), gate_applications(P))
    return Q
end

"""
    propagate(prob, u, v; substeps, device = :cpu, composition = :bm4, layout = :auto,
              class_order = nothing, columns = prob.columns, checks = false, ...) -> (qN = ..., qj = ...)

The forward pass: builds a `Propagator` (same options) and runs one pass.
"""
propagate(prob::quProblem, u, v; kwargs...) = propagate!(Propagator(prob; kwargs...), u, v)

"""
    check_unitarity(Q; warn = 1e-12, fail = 1e-10)
    check_unitarity(Q, napp)

The unitarity check: `δ = ‖Q' Q - I‖₂`; a warning when `δ > warn`, an error when
`δ > fail`. Returns `δ`. With the number `napp` of gate applications of the pass, the
warning threshold is `max(1e-12, napp ε)`, the worst-case rounding bound of `napp`
unitary products in Float64 (under BM6 a pass at N = 1000 on B4 has 60 000 to 100 000 gate
applications and δ up to 1.7e-12, measured δ ≤ 0.27 napp ε); the error threshold stays
`1e-10`.
"""
check_unitarity(Q::AbstractMatrix, napp::Integer) = check_unitarity(Q; warn = unitarity_bound(napp))

"""`unitarity_bound(napp)`: the unitarity bound for a pass of `napp` gate applications, `max(1e-12, napp ε)`."""
unitarity_bound(napp::Integer) = max(1e-12, napp * eps(Float64))

"""`gate_applications(P)`: the number of gate applications of one pass of the propagator `P` (blocks of every sweep)."""
gate_applications(P) = sum((op.kind == SWEEP ? length(P.layout.class_blocks[op.l]) : 0 for op in P.ops); init = 0)

function check_unitarity(Q::AbstractMatrix; warn::Real = 1e-12, fail::Real = 1e-10)
    δ = opnorm(Q' * Q - I)
    δ > fail && error("unitarity check failed: ‖q_N' q_N - I‖ = $δ > $fail")
    δ > warn && @warn "unitarity check: ‖q_N' q_N - I‖ = $δ > $warn"
    return δ
end
