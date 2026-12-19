# The backward pass by recomputation on the CPU array
# path: the operation sequence of the forward pass run in reverse, the state
# rebuilt gate by gate with G', all adjoints carried by one pass, the reductions
# summed into one accumulator per (gate of the tables, output) and per
# (interval, diagonal term, output).

using LinearAlgebra

"""
    BackwardWork(P::Propagator, nout)

Buffers and accumulators of a backward pass of `P` with `nout` outputs:

- `Q`, `n × ncol × 1`, the recomputed state; `Λ`, `n × ncol × nout`, the
  adjoints, in the order of activation (latest instant first, `perm`);
- `gate`, `Dmax × Dmax × ngates × nout`: the accumulator `T̄` of every gate of the
  tables; a gate of the tables is one (block, weight, interval), and a drift
  gate one (block, weight) for the whole pass;
- `diag`, `N × K_diag × nout`: `Σ_r 2 ω_{r,j} Im Σ_x diag(P_k)_x t_{r,x}` per
  interval `j` and diagonal term (index into `layout.dterms`); for a drift diagonal
  term the sum over `j` is in row 1 (the drift coefficients are those of `j = 0`),
  the other rows are zero, and row 1 too when its sums are skipped (`diag_sums_needed`);
- `t`, length `n`, and `red`, `Dmax × Dmax`, the work of the reductions;
- `drift`: `‖Q - E‖_F` after the last pass, and `drift_points`: the largest
  `‖Q - q_{j_i}‖_F` at the injections;
- with several blocks of columns (`P.blocks`), `children`: one such work per
  block, with its own accumulators, summed into these after the pass.
"""
mutable struct BackwardWork
    Q::Array{ComplexF64,3}
    Λ::Array{ComplexF64,3}
    perm::Vector{Int}
    gate::Array{ComplexF64,4}
    diag::Array{Float64,3}
    t::Vector{ComplexF64}
    red::Matrix{ComplexF64}
    drift::Float64
    drift_points::Float64
    drift2::Float64
    dp2::Vector{Float64}
    children::Vector{BackwardWork}
    dev::Any                 # DeviceBackwardWork for device = :gpu, else nothing
end

function BackwardWork(P::Propagator, nout::Integer)
    nout >= 1 || throw(ArgumentError("nout must be positive"))
    T = P.tables
    n, k = size(P.E)
    M = length(P.points)
    acc() = (zeros(ComplexF64, T.Dmax, T.Dmax, ngates(T), nout), zeros(T.N, length(T.layout.dterms), nout))
    work(kb) = BackwardWork(zeros(ComplexF64, n, kb, 1), zeros(ComplexF64, n, kb, nout), collect(1:nout), acc()...,
                            zeros(ComplexF64, n), zeros(ComplexF64, T.Dmax, T.Dmax), 0.0, 0.0, 0.0, zeros(M),
                            BackwardWork[], nothing)
    if P.device === :gpu
        # the device pass: host accumulators for the results, device buffers for the pass
        W = work(0)
        W.dev = DeviceBackwardWork(P, nout)
        return W
    end
    length(P.blocks) == 1 && return work(k)
    # one work per block of columns, with its own accumulators, summed after the pass; the
    # parent holds the sums only (its Q and Λ have no columns)
    W = work(0)
    W.children = [work(length(r)) for r in P.blocks]
    return W
end

# The sums T̄ for a gate enter the gradient only through the
# derivatives of the coefficients of its block's terms. A block whose terms are all
# drift has coefficients independent of u (checked by `check_drift`), so without variables v
# (q = 0) its sums are never used: the backward skips them (Q and Λ are still updated) and its
# T̄ stays zero, which the contraction skips. The same holds for each drift diagonal term: its phase is
# still undone on Q and Λ, and its row of `diag` stays zero. `SKIP_DRIFT_SUMS[] = false` restores the sums
# (tests and benches only).
const SKIP_DRIFT_SUMS = Ref(true)

"""
    gate_sums_needed(P) -> Vector{Bool}

For every non-diagonal block of the layout of `P`, whether the backward must form its sums
T̄: `false` for a drift-only block when the model has no variables (`q = 0`), unless
`SKIP_DRIFT_SUMS[]` is `false`.
"""
gate_sums_needed(P) = gate_sums_needed(P.tables.layout, P.prob.model.q)
gate_sums_needed(lay, q::Integer) = Bool[block_needs_sums(b, q) for b in lay.blocks]

"""`block_needs_sums(b, q)`: the rule of `gate_sums_needed` for one block (no allocation: the passes call it per gate)."""
block_needs_sums(b, q::Integer) = _needs_sums(b.drift, q)

# the rule, for a block (all its terms drift or not) and for a diagonal term
_needs_sums(drift::Bool, q::Integer) = !(SKIP_DRIFT_SUMS[] && drift && q == 0)

"""
    diag_sums_needed(P) -> Vector{Bool}

For every diagonal term of the layout of `P` (index into `layout.dterms`), whether the backward must form
its sums: `false` for a drift term when the model has no variables, as in `gate_sums_needed`.
"""
diag_sums_needed(P) = diag_sums_needed(P.tables.layout, P.prob.model.q)
diag_sums_needed(lay, q::Integer) = Bool[_needs_sums(d, q) for d in lay.ddrift]

"""`class_needs_diag_sums(lay, l, q)`: whether some diagonal term of class `l` needs its sums (no allocation: the passes call it per phase)."""
function class_needs_diag_sums(lay, l::Integer, q::Integer)
    for i in lay.class_diag[l]
        _needs_sums(lay.ddrift[i], q) && return true
    end
    return false
end

# T̄[:, :, g, ℓ] += T_r with T_r[α, β] = Σ_c Σ_x Q[(α, x), c] conj(Λ_ℓ[(β, x), c]).
function _reduce_gate!(W::BackwardWork, T::GateTables, g::Int, ℓ::Int, a::Int)
    b = T.layout.blocks[T.index[1, g]]
    D, bases, offs, Q, Λ, red = b.D, b.bases, b.offs, W.Q, W.Λ, W.red
    fill!(red, 0)
    @inbounds for c in axes(Q, 2), b0 in bases, β in 1:D
        y = conj(Λ[b0+offs[β]+1, c, a])
        for α in 1:D
            red[α, β] = muladd(Q[b0+offs[α]+1, c, 1], y, red[α, β])
        end
    end
    @inbounds for β in 1:D, α in 1:D
        W.gate[α, β, g, ℓ] += red[α, β]
    end
    return nothing
end

# The diagonal accumulators of the phase of class l (weights ω1 on j1, ω2 on j2),
# from the state and the adjoint ℓ after the phase; the terms that need no sums are left out.
function _reduce_phase!(W::BackwardWork, T::GateTables, l::Int, ω1::Float64, j1::Int, ω2::Float64, j2::Int,
                        ℓ::Int, a::Int, q::Int)
    lay = T.layout
    ks = lay.class_diag[l]
    class_needs_diag_sums(lay, l, q) || return nothing
    Q, Λ, t = W.Q, W.Λ, W.t
    fill!(t, 0)
    @inbounds for c in axes(Q, 2), x in 1:lay.n
        t[x] = muladd(Q[x, c, 1], conj(Λ[x, c, a]), t[x])
    end
    @inbounds for i in ks
        _needs_sums(lay.ddrift[i], q) || continue
        s = 0.0
        for x in 1:lay.n
            s = muladd(lay.dg[i, x], imag(t[x]), s)
        end
        jj1 = lay.ddrift[i] ? 1 : j1
        W.diag[jj1, i, ℓ] += 2ω1 * s
        if j2 > 0
            jj2 = lay.ddrift[i] ? 1 : j2
            W.diag[jj2, i, ℓ] += 2ω2 * s
        end
    end
    return nothing
end

"""
    backward!(W, P, qN, qj, seeds, instants; checks = P.checks) -> W

The backward pass for the propagator `P`, after its forward pass
`(qN, qj) = propagate!(P, u, v)` at the same iterate (the gate tables of `P`):

- `seeds[ℓ]`, `n × ncol`, the seed `Λ_ℓ = ∂J_ℓ/∂conj(Q)` of output `ℓ`, and
  `instants[ℓ]` its grid index `j ∈ 0:N`: `N` for the objective, `j_i` for a
  component of `d_i` (one of `point_indices(P.prob)`, or `0`);
- from `Q = q_N`, the operation sequence in reverse: for each gate `r`, `Q ← G_r'
  Q`, then for each active adjoint the reduction and `Λ ← G_r' Λ`; a
  diagonal phase is reduced from the state and adjoints after it, then undone;
- the seeds at `t_N` are injected before the loop, those at `t_{j_i}` when the
  reverse sequence reaches the stored instant (`Q = q_{j_i}`),
  those at `t_0` after the loop (no gate contribution);
- the recomputed `q_{j_i}` is compared with the stored `qj[i]` at the injection,
  and `‖Q - E‖_F` after the loop (`W.drift`, `W.drift_points`), with a warning
  when either is above `1e-10`, whatever `checks`.

The accumulators `W.gate` and `W.diag` are zeroed first and then hold the sums
per output, in the order of `seeds`. With several blocks of columns, one task
per block (`Threads.@spawn`) and the block sums added in block order. No allocation
with one block.
"""
function backward!(W::BackwardWork, P::Propagator, qN::AbstractMatrix, qj::AbstractVector,
                   seeds::AbstractVector{<:AbstractMatrix}, instants::AbstractVector{<:Integer}; checks::Bool = P.checks)
    N, pts = P.tables.N, P.points
    nout = size(W.Λ, 3)
    length(seeds) == nout == length(instants) ||
        throw(DimensionMismatch("$(length(seeds)) seeds and $(length(instants)) instants for $nout outputs"))
    for j in instants
        (j == 0 || j == N || j in pts) ||
            throw(ArgumentError("instant $j is not 0, N = $N or a point of the problem ($pts)"))
    end
    if W.dev !== nothing
        backward_device!(W, P, qN, qj, seeds, instants)
    elseif isempty(W.children)
        _backward_block!(W, P, P.work, qN, qj, seeds, instants, P.E)
    else
        # one task per block of columns: Q and every adjoint evolve column by column, and the
        # reductions are sums over columns
        @sync for (b, r) in enumerate(P.blocks)
            Wb, wb = W.children[b], P.block_work[b]
            qNb, Eb = view(qN, :, r), view(P.E, :, r)
            qjb = [view(q, :, r) for q in qj]
            sb = [view(sd, :, r) for sd in seeds]
            Threads.@spawn _backward_block!(Wb, P, wb, qNb, qjb, sb, instants, Eb)
        end
        # the sums, in the order of the blocks (deterministic for a given number of blocks)
        fill!(W.gate, 0)
        fill!(W.diag, 0)
        fill!(W.dp2, 0)
        W.drift2 = 0.0
        for Wb in W.children
            W.gate .+= Wb.gate
            W.diag .+= Wb.diag
            W.dp2 .+= Wb.dp2
            W.drift2 += Wb.drift2
        end
    end
    # the drifts, once for the three paths
    W.drift = sqrt(W.drift2)
    W.drift_points = sqrt(maximum(W.dp2; init = 0.0))
    # the drift check is free (the distances are computed in any case): it warns
    # whatever `checks`; `checks` is kept for the call signature
    W.drift > 1e-10 && @warn "backward pass: ‖Q - E‖ = $(W.drift) > 1e-10" maxlog = 10
    W.drift_points > 1e-10 && @warn "backward pass: ‖Q - q_{j_i}‖ = $(W.drift_points) > 1e-10" maxlog = 10
    return W
end

# The backward pass on the columns of W (all, or a block): the reverse sequence from qN,
# the accumulators of W (zeroed first), the squared distances to the stored states and to E.
function _backward_block!(W::BackwardWork, P::Propagator, ws::ApplyWork, qN::AbstractMatrix, qj::AbstractVector,
                          seeds::AbstractVector{<:AbstractMatrix}, instants::AbstractVector{<:Integer}, E::AbstractMatrix)
    T, ops, pts = P.tables, P.ops, P.points
    lay = T.layout
    N = T.N
    # outputs in order of activation: latest instant first; the active ones are a prefix
    sortperm!(W.perm, instants; rev = true)
    for (a, ℓ) in enumerate(W.perm)
        copyto!(view(W.Λ, :, :, a), seeds[ℓ])
    end
    fill!(W.gate, 0)
    fill!(W.diag, 0)
    fill!(W.dp2, 0)
    copyto!(view(W.Q, :, :, 1), qN)
    σ = substep(lay, T.h)
    na = _activate(W.perm, instants, 0, N)
    q = P.prob.model.q
    for o in length(ops):-1:1
        op = ops[o]
        if op.kind == SWEEP
            Λa = view(W.Λ, :, :, 1:na)
            ω1, ω2 = op.p1 * σ, op.p2 * σ
            # the phase, applied last in the forward sweep, is undone first
            if !isempty(lay.class_diag[op.l])
                for a in 1:na
                    _reduce_phase!(W, T, op.l, ω1, op.j1, ω2, op.j2, W.perm[a], a, q)
                end
                apply_phase!(W.Q, T, op.l, -ω1, op.j1, -ω2, op.j2, ws)
                na > 0 && apply_phase!(Λa, T, op.l, -ω1, op.j1, -ω2, op.j2, ws)
            end
            cb = lay.class_blocks[op.l]
            for ib in length(cb):-1:1
                g = T.gate[op.w, cb[ib], op.j]
                apply_gate_adjoint!(W.Q, T, g, ws)
                if block_needs_sums(lay.blocks[cb[ib]], q)
                    for a in 1:na
                        _reduce_gate!(W, T, g, W.perm[a], a)
                    end
                end
                na > 0 && apply_gate_adjoint!(Λa, T, g, ws)
            end
        elseif op.j < N
            # Q = q_{j}: check against the stored states, inject the seeds of t_j
            for (i, ji) in enumerate(pts)
                ji == op.j && (W.dp2[i] = _dist2(view(W.Q, :, :, 1), qj[i]))
            end
            na = _activate(W.perm, instants, na, op.j)
        end
    end
    W.drift2 = _dist2(view(W.Q, :, :, 1), E)
    return W
end

# Number of active adjoints once the instants ≥ j are injected (perm sorts the instants down).
function _activate(perm, instants, na::Int, j::Int)
    while na < length(perm) && instants[perm[na+1]] >= j
        na += 1
    end
    return na
end

function _dist2(A::AbstractMatrix, B::AbstractMatrix)
    s = 0.0
    @inbounds for i in eachindex(A, B)
        s += abs2(A[i] - B[i])
    end
    return s
end
