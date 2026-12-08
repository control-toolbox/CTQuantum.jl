# CPU array path: gates and diagonal phases applied in place
# to the state `Q`, an `AbstractArray{ComplexF64,3}` of size `(n, ncol, ne)`,
# with preallocated buffers, threaded over the columns.
#
# A gate on the support `S` of size `D` multiplies, in every column, each group of
# `D` entries paired by `S` (the global indices `b + offs[l]`, `b ∈ bases`,
# `site_offsets`): cost `D n ncol` complex multiply-adds; the gate is never embedded
# in `n × n`. The loops index the column directly: one code path for every
# support, and faster than `mul!` on reshaped views when measured.

"""
    ApplyWork(T::GateTables; threaded = Threads.nthreads() > 1)

Buffers of the array path: one group of `Dmax` entries per chunk of columns (as
many chunks as threads), and the phase vector of length `n`. With `threaded =
true` the gate loop runs over the columns in one task per chunk
(`Threads.@spawn`, which allocates its tasks, and composes with other threaded
code); with `false` it runs on the calling thread and does not allocate.
"""
struct ApplyWork
    x::Matrix{ComplexF64}
    phase::Vector{ComplexF64}
    threaded::Bool
end
ApplyWork(T::GateTables; threaded::Bool = Threads.nthreads() > 1) =
    ApplyWork(zeros(ComplexF64, T.Dmax, Threads.maxthreadid()), zeros(ComplexF64, T.layout.n), threaded)

# One column: every group of D entries x ← G x (`adj = false`) or x ← G' x (`true`),
# G = Gp[1:D, 1:D, g]; `buf` is the column of the work buffer of the calling chunk.
@inline function _gate_column!(Q, Gp, g::Int, D::Int, bases, offs, x, buf::Int, c::Int, e::Int, ::Val{adj}) where {adj}
    @inbounds for b0 in bases
        for l in 1:D
            x[l, buf] = Q[b0+offs[l]+1, c, e]
        end
        for i in 1:D
            acc = zero(ComplexF64)
            for l in 1:D
                acc = adj ? muladd(conj(Gp[l, i, g]), x[l, buf], acc) : muladd(Gp[i, l, g], x[l, buf], acc)
            end
            Q[b0+offs[i]+1, c, e] = acc
        end
    end
    return nothing
end

# Gate g (or its adjoint) on every column of Q. Threaded: the columns are split into
# chunks, one task and one buffer column each (`Threads.@spawn`, composable: no error when
# nested in another threaded region or run from concurrent tasks).
function _apply_gate!(Q::AbstractArray{ComplexF64,3}, T::GateTables, g::Int, ws::ApplyWork, av::Val)
    b = T.layout.blocks[T.index[1, g]]
    D, bases, offs, Gp, x = b.D, b.bases, b.offs, T.G, ws.x
    size(Q, 1) == T.layout.n || throw(DimensionMismatch("state has $(size(Q, 1)) rows, expected n = $(T.layout.n)"))
    nc = size(Q, 2)
    for e in axes(Q, 3)
        nch = min(size(x, 2), nc)
        if ws.threaded && nch > 1
            @sync for ch in 1:nch
                Threads.@spawn for c in ch:nch:nc
                    _gate_column!(Q, Gp, g, D, bases, offs, x, ch, c, e, av)
                end
            end
        else
            for c in 1:nc
                _gate_column!(Q, Gp, g, D, bases, offs, x, 1, c, e, av)
            end
        end
    end
    return Q
end

"""
    apply_gate!(Q, T, g, ws)

Applies gate `g` of the tables `T` (its block's support, `D`) to every column of
`Q`, in place.
"""
apply_gate!(Q::AbstractArray{ComplexF64,3}, T::GateTables, g::Int, ws::ApplyWork) = _apply_gate!(Q, T, g, ws, Val(false))

"""
    apply_gate_adjoint!(Q, T, g, ws)

Applies `G'` for gate `g` of the tables to every column of `Q`, in place: the
exact inverse of `apply_gate!` for a unitary gate. The same kernel as
`apply_gate!`, with the conjugate transpose.
"""
apply_gate_adjoint!(Q::AbstractArray{ComplexF64,3}, T::GateTables, g::Int, ws::ApplyWork) =
    _apply_gate!(Q, T, g, ws, Val(true))

"""
    apply_phase!(Q, T, l, ω, j, ws)

Applies the phase of the diagonal blocks of class `l` at weight `ω` on interval
`j`: `φ_x = exp(-i ω Σ_k a_{jk} diag(P_k)_x)`, computed here from the
coefficient grid and the stored diagonals, then `Q[x, :, :] .*= φ_x`.
"""
function apply_phase!(Q::AbstractArray{ComplexF64,3}, T::GateTables, l::Int, ω::Real, j::Int, ws::ApplyWork)
    return apply_phase!(Q, T, l, ω, j, 0.0, 0, ws)
end

"""
    apply_phase!(Q, T, l, ω1, j1, ω2, j2, ws)

The phase of a diagonal sweep merged across the boundary of two intervals:
weight `ω1` for the coefficients of interval `j1` and `ω2` for those of `j2`,
`φ_x = exp(-i Σ_k (ω1 a_{j1,k} + ω2 a_{j2,k}) diag(P_k)_x)`; `j2 = 0` for none.
"""
function apply_phase!(Q::AbstractArray{ComplexF64,3}, T::GateTables, l::Int, ω1::Real, j1::Int, ω2::Real, j2::Int,
                      ws::ApplyWork)
    lay = T.layout
    ks = lay.class_diag[l]
    isempty(ks) && return Q
    φ, dg, dc = ws.phase, lay.dg, T.dcoef
    @inbounds for x in 1:lay.n
        θ = 0.0
        for i in ks
            θ = muladd(ω1 * dc[j1, i], dg[i, x], θ)
        end
        if j2 > 0
            for i in ks
                θ = muladd(ω2 * dc[j2, i], dg[i, x], θ)
            end
        end
        φ[x] = cis(-θ)
    end
    @inbounds for e in axes(Q, 3), c in axes(Q, 2), x in 1:lay.n
        Q[x, c, e] *= φ[x]
    end
    return Q
end

"""
    class_sweep!(Q, T, l, w, j, ws)

The sweep `C_l(ω)` on interval `j`, `ω` the weight `w` of class `l` times
`σ`: every non-diagonal gate of the class, then the phase of its diagonal blocks.
"""
function class_sweep!(Q::AbstractArray{ComplexF64,3}, T::GateTables, l::Int, w::Int, j::Int, ws::ApplyWork)
    lay = T.layout
    for i in lay.class_blocks[l]
        apply_gate!(Q, T, T.gate[w, i, j], ws)
    end
    apply_phase!(Q, T, l, lay.weights[l][w] * substep(lay, T.h), j, ws)
    return Q
end
