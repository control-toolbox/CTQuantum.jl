# Order of the classes and the cost model.

const Class = Vector{Block}

"""A class is a drift class when all its blocks are drift blocks."""
isdriftclass(C::Class) = all(b -> b.drift, C)

"""A class is eligible for merging across intervals when it is a drift class or contains only diagonal blocks."""
iseligible(C::Class) = isdriftclass(C) || all(b -> b.diagonal, C)

"""Cost of a class in units of `n n_col` complex multiply-adds: the sum of `D` over its non-diagonal blocks, plus 1 if it has diagonal blocks."""
classcost(C::Class) = sum((b.D for b in C if !b.diagonal); init = 0) + (any(b -> b.diagonal, C) ? 1 : 0)

"""
    order_classes(classes)

The classes in their order of application:

- `C_1` (outermost): the most expensive class eligible for merging across intervals;
  if none is eligible, the most expensive drift class, else the first class;
- `C_L` (innermost): the most expensive control class among the remaining ones if
  there is one, else the most expensive remaining class;
- in between: drift classes before control classes, then the colouring order.

Ties in "most expensive" go to the first class in colouring order.
"""
function order_classes(classes::Vector{Class})
    L = length(classes)
    L <= 1 && return copy(classes)
    cost = classcost.(classes)
    pick(ix) = ix[argmax(cost[ix])]           # argmax returns the first maximum
    elig = [i for i in 1:L if iseligible(classes[i])]
    drift = [i for i in 1:L if isdriftclass(classes[i])]
    outer = !isempty(elig) ? pick(elig) : !isempty(drift) ? pick(drift) : 1
    rest = [i for i in 1:L if i != outer]
    ctrl = [i for i in rest if !isdriftclass(classes[i])]
    inner = !isempty(ctrl) ? pick(ctrl) : pick(rest)
    middle = [i for i in rest if i != inner]
    sort!(middle; by = i -> (isdriftclass(classes[i]) ? 0 : 1, i))
    return classes[vcat(outer, middle, inner)]
end

"""
    substep_cost(classes) -> (c, w1)

Cost per substep of ordered classes: `c = w1 cost(C_1) + 2 Σ cost(C_l) + cost(C_L)`,
`w1 = 1` when `C_1` is eligible for merging across intervals and `2` otherwise;
`c = cost(C_1)` for `L = 1`.
"""
function substep_cost(classes::Vector{Class})
    L = length(classes)
    L == 1 && return (classcost(classes[1]), 1)
    w1 = iseligible(classes[1]) ? 1 : 2
    c = w1 * classcost(classes[1]) + 2 * sum((classcost(classes[l]) for l in 2:L-1); init = 0) + classcost(classes[L])
    return (c, w1)
end

"""Number of substeps `r` of a composition, the pairs of sweeps per interval:
10 for `:bm6`, 6 for `:bm4` (the default), 3 for `:yoshida`, 1 for `:strang`."""
function nsubsteps(composition::Symbol)
    # pairs of sweeps per interval (`composition_pairs`): each costs one Strang substep
    composition === :bm6 && return 10
    composition === :bm4 && return 6
    composition === :yoshida && return 3
    composition === :strang && return 1
    throw(ArgumentError("composition must be :bm6, :bm4, :yoshida or :strang, got :$composition"))
end

"""Smallest `n ncol` for which `threaded = :auto` splits a pass into blocks (measured: B1, `n ncol = 144`,
gains 2.5x on 32 threads, B0, `n ncol = 16`, loses)."""
const AUTO_THREADED_MIN = 128

"""The blocks of columns of `threaded = :auto` (`pass_blocks`): `min(nthreads, ncol ÷ 2)` with several threads, at
least four columns and `n ncol ≥ AUTO_THREADED_MIN`, else 1."""
function _auto_blocks(n::Integer, ncol::Integer)
    nt = Threads.nthreads()
    return nt > 1 && ncol >= 4 && n * ncol >= AUTO_THREADED_MIN ? min(nt, ncol ÷ 2) : 1
end

# The cost of the dense candidate, calibrated by measurement: N = 100, BM4, s = 1, gate (all columns) and transfer (one
# column); CPU AMD EPYC 9124 (1 to 32 threads), GPU A100. Seconds. Serial host work of the dense candidate per interval:
# its eigendecomposition, its gate and the polish (update_tables!), and per term the contraction V' P_k V
# (contract!), as a n^3 + b n^2 + c.
const _DENSE_HOST_TAB = (3.637e-9, 112.2e-9, 2410e-9)
const _DENSE_HOST_CON = (0.1233e-9, 12.36e-9, 160e-9)
# Gradient time of the passes per unit of cost (n n_col complex multiply-adds per interval), t / x^α + o / (n
# n_col): for the split candidates x = min(b, 32) with b the blocks of columns the passes run on; for the passes of the
# dense candidate (n x n gates on n x n_col states, through BLAS) x = min(BLAS threads, 6) with at least four columns,
# no gain with fewer; on the GPU, the A100 rates.
const _PASS_CPU = (split = (t = 4.124e-9, α = 0.87, cap = 32, o = 114.1e-9),
                   dense = (t = 4.671e-9, α = 1.13, cap = 6, o = 315.7e-9),
                   dense_few = (t = 5.777e-9, α = 0.0, cap = 1, o = 58.27e-9))
const _PASS_GPU = (split = (t = 0.003e-9, o = 1123e-9), dense = (t = 0.0, o = 2703e-9))

"""Gradient time of a pass per unit of cost (`n n_col` complex multiply-adds per interval), measured: for the
split candidates (`which = :split`, on `nblocks` blocks of columns) or the dense one (`:dense`, with `blas` BLAS
threads), on `device`."""
function pass_unit_time(which::Symbol, n::Integer, ncol::Integer; device::Symbol = :cpu, nblocks::Integer = 1,
                        blas::Integer = 1)
    s = n * ncol
    if device === :gpu
        p = getfield(_PASS_GPU, which)
        return p.t + p.o / s
    end
    p = which === :split ? _PASS_CPU.split : ncol >= 4 ? _PASS_CPU.dense : _PASS_CPU.dense_few
    x = which === :split ? nblocks : blas
    return p.t / min(max(x, 1), p.cap)^p.α + p.o / s
end

"""Serial host time per interval of the dense candidate (`K` terms): eigendecomposition, gate and polish, contraction."""
dense_host_time(n::Integer, K::Integer) = _cubic(_DENSE_HOST_TAB, n) + K * _cubic(_DENSE_HOST_CON, n)
_cubic((a3, a2, a0), n) = (a3 * n + a2) * n^2 + a0

"""
    dense_interval_cost(n, ncol; K, device = :cpu, nblocks = 1, blas = BLAS.get_num_threads())

Cost per interval at `s = 1` of the dense candidate, in the units of the split candidates (`n n_col` complex
multiply-adds per interval of a split pass): its gate of size `n`, weighted by the measured rate of its passes (with
`blas` BLAS threads) against that of the split passes, plus its serial host work per interval (the eigendecomposition
and gate of `update_tables!`, the contraction of the `K` terms) converted at the measured rate of the split passes on
`device` with `nblocks` blocks of columns. Selected only when strictly cheaper.
"""
function dense_interval_cost(n::Integer, ncol::Integer; K::Integer, device::Symbol = :cpu, nblocks::Integer = 1,
                             blas::Integer = BLAS.get_num_threads())
    ts = pass_unit_time(:split, n, ncol; device, nblocks)
    td = pass_unit_time(:dense, n, ncol; device, blas)
    return n * td / ts + dense_host_time(n, K) / (ts * n * ncol)
end
