# The NLP model: `quNLPModel <: AbstractNLPModel{Float64, Vector{Float64}}`
# (NLPModels 0.21) on the scaled variables, with the rows and the Jacobian
# structure, the callbacks (one forward pass and one backward pass per
# point, all outputs together) and the cache of the two most recent points.

using NLPModels: NLPModels, AbstractNLPModel, NLPModelMeta, Counters, increment!

# One cached point: x (copied, compared by exact equality), the states of its forward
# pass, the values (objective, constraints), and after the backward pass the gradient
# and the Jacobian values in the order of `jac_structure!`.
mutable struct _CacheEntry
    x::Vector{Float64}
    used::Bool
    stamp::Int
    hasfwd::Bool
    hasbwd::Bool
    qN::Matrix{ComplexF64}
    Q::Array{ComplexF64,3}                  # qN as n × ncol × 1, the same memory
    stored::Vector{Matrix{ComplexF64}}
    f::Float64
    c::Vector{Float64}
    g::Vector{Float64}
    jvals::Vector{Float64}
    dqN::Any            # device = :gpu: q_N (n × ncol), dQ the same memory as n × ncol × 1, and the q_{j_i},
    dQ::Any             # on the device (the states stay there; the built-in functionals are evaluated
    dstored::Any        # there); nothing on the CPU
end

"""
    quNLPModel(prob; substeps, vscale = 1, x0 = nothing, functional_backend, kwargs...)

The NLP for the problem `prob`, an `AbstractNLPModel{Float64,
Vector{Float64}}` usable with any NLPModels solver:

- *variables*: `x = (ũ_0, ..., ũ_{N-1}, ṽ)`, `u_ij = κ_{u,i} ũ_ij` with
  `κ_{u,i} = max(|ulo_i|, |uup_i|)` when finite and nonzero, else 1
  (`control_scales`), and `v = κ_v ⊙ ṽ` with `κ_v = vscale` (a number or a vector
  of length `q`); the bounds are scaled the same way. `x0` (unscaled `(u, v)` as
  the vector `(vec u, v)`) defaults to the initial guess;
- *constraints*, in this order: `c(u_j, v)` for `j = 0, ..., N-1` (`n_c N`
  rows), the components of the `d_i(v, q_{j_i})`, `h(v)`; the Jacobian has the
  patterns (`jac_structure!`);
- *callbacks*: `obj`, `cons!` (a forward pass), `grad!` and `jac_coord!` (one
  backward pass carrying all outputs serves both), `jprod!` and `jtprod!` from the
  stored Jacobian at that point, `hprod!` reserved (it throws);
- *cache*: by exact equality of `x`, `cache_size` points (default 3, at
  least 2). A new point evicts first the least recently used point without a
  backward pass (a trial point of the line search), so that the two most recent
  points whose derivatives were asked stay; a product `J' y` at the previous
  iterate is answered from its stored rows, with no new pass, and does not refresh
  the age of that point (so two slots suffice under MadNLP).

`substeps` (an integer, `:auto` is for `solve`), `functional_backend`
and the other keywords (`layout`, `composition`, `class_order`,
`checks`, ...) go to `Propagator`. The model counts its passes in `nlp.passes`
(`forward`, `backward`). With one block of columns (`threaded = false`, or `:auto` on a small problem)
the callbacks allocate nothing of their own after warm-up: what is left are the
allocations of the user functions and of DI evaluating them.
"""
struct quNLPModel{Pb<:quProblem,Pr<:Propagator,PJ,VJ} <: AbstractNLPModel{Float64,Vector{Float64}}
    meta::NLPModelMeta{Float64,Vector{Float64}}
    counters::Counters
    prob::Pb
    P::Pr
    OD::OutputDerivatives{Pr}
    PJ::PJ
    VJ::VJ
    κu::Vector{Float64}
    κv::Vector{Float64}
    U::Matrix{Float64}
    v::Vector{Float64}
    nc::Int
    nd::Int
    nh::Int
    rows::Vector{Int}
    cols::Vector{Int}
    cache::Vector{_CacheEntry}
    clock::Base.RefValue{Int}
    tables_x::Vector{Float64}
    tables_valid::Base.RefValue{Bool}
    passes::Dict{Symbol,Int}
    timers::Dict{Symbol,Float64}
    drift_max::Base.RefValue{Float64}   # the largest drift over the backward passes
end

function quNLPModel(prob::quProblem; substeps = 1, vscale = 1.0, x0 = nothing, y0 = nothing,
                     functional_backend = DEFAULT_FUNCTIONAL_BACKEND, cache_size::Integer = 3, kwargs...)
    cache_size >= 2 || throw(ArgumentError("cache_size must be at least 2, got $cache_size"))
    model = prob.model
    m, N, q = model.m, prob.N, model.q
    P = Propagator(prob; substeps, kwargs...)
    OD = OutputDerivatives(P; functional_backend)
    PJ = PathJacobians(prob)
    VJ = VJacobian(prob)
    κu = control_scales(prob)
    κv = vscale isa Number ? fill(Float64(vscale), q) : collect(Float64, vscale)
    length(κv) == q && all(>(0), κv) || throw(ArgumentError("vscale must be positive, a number or a vector of length q = $q"))
    nvar = m * N + q
    # scaled bounds and starting point
    lvar = vcat(repeat(prob.ulo ./ κu, N), prob.vlo ./ κv)
    uvar = vcat(repeat(prob.uup ./ κu, N), prob.vup ./ κv)
    # default start: the guess (at the reference point u = 0 of
    # symmetric bounds the gradient of B0 with the identity target vanishes)
    xu0 = x0 === nothing ? (g0 = initial_guess(prob); vcat(vec(g0[1]), g0[2])) : collect(Float64, x0)
    length(xu0) == nvar || throw(DimensionMismatch("x0 has length $(length(xu0)), expected m N + q = $nvar"))
    xs0 = vcat(xu0[1:m*N] ./ repeat(κu, N), xu0[m*N+1:end] ./ κv)
    # rows and their bounds
    nc, nh = length(prob.clo), length(prob.hlo)
    nd = OD.rows[end].stop - 1
    lcon = vcat(repeat(prob.clo, N), (pt.lo for pt in prob.points)..., prob.hlo)
    ucon = vcat(repeat(prob.cup, N), (pt.up for pt in prob.points)..., prob.hup)
    ncon = nc * N + nd + nh
    # Jacobian patterns, in this order of rows and, inside a row, of columns
    rows, cols = Int[], Int[]
    vcol(t) = m * N + t
    for j in 1:N, r in 1:nc
        row = (j - 1) * nc + r
        for i in 1:m
            push!(rows, row); push!(cols, (j - 1) * m + i)
        end
        for t in 1:q
            push!(rows, row); push!(cols, vcol(t))
        end
    end
    for (i, rr) in enumerate(OD.rows[2:end]), ℓ in rr
        row = nc * N + ℓ - 1
        ji = P.points[i]
        for jj in 1:ji, ii in 1:m
            push!(rows, row); push!(cols, (jj - 1) * m + ii)
        end
        for t in 1:q
            push!(rows, row); push!(cols, vcol(t))
        end
    end
    for r in 1:nh, t in 1:q
        push!(rows, nc * N + nd + r); push!(cols, vcol(t))
    end
    nnzj = length(rows)
    ys0 = y0 === nothing ? zeros(ncon) : collect(Float64, y0)
    length(ys0) == ncon || throw(DimensionMismatch("y0 has length $(length(ys0)), expected ncon = $ncon"))
    meta = NLPModelMeta(nvar; x0 = xs0, lvar, uvar, ncon, y0 = ys0, lcon, ucon, nnzj, nnzh = 0, minimize = true, name = "CTQuantum")
    n, k = size(P.E)
    function entry()
        qN = zeros(ComplexF64, n, k)
        dqN, dQ, dst = nothing, nothing, nothing
        if P.device === :gpu
            be = P.dtables.backend
            dQ = KernelAbstractions.zeros(be, ComplexF64, n, k, 1)
            dqN = reshape(dQ, n, k)
            dst = [KernelAbstractions.zeros(be, ComplexF64, n, k) for _ in prob.points]
        end
        return _CacheEntry(fill(NaN, nvar), false, 0, false, false, qN, reshape(qN, n, k, 1),
                           [zeros(ComplexF64, n, k) for _ in prob.points], NaN, zeros(ncon), zeros(nvar), zeros(nnzj),
                           dqN, dQ, dst)
    end
    return quNLPModel(meta, Counters(), prob, P, OD, PJ, VJ, κu, κv, zeros(m, N), zeros(q), nc, nd, nh, rows, cols,
                       [entry() for _ in 1:cache_size], Ref(0), fill(NaN, nvar), Ref(false),
                       Dict(:forward => 0, :backward => 0), Dict(:forward => 0.0, :backward => 0.0), Ref(0.0))
end

# the cached entry of x: a hit (exact equality) or the least recently used entry, reset.
# `touch = false` (the products J w and J'y) leaves the age of a hit unchanged: MadNLP's
# quasi-Newton update asks J'y at the previous iterate, and refreshing it there made the
# current iterate the oldest entry, evicted by the next trial point with two slots
function _entry!(nlp::quNLPModel, x::AbstractVector; touch::Bool = true)
    nlp.clock[] += 1
    for e in nlp.cache
        if e.used && e.x == x
            touch && (e.stamp = nlp.clock[])
            return e
        end
    end
    # victim: an unused entry; else the least recently used entry without a backward pass (a
    # trial point of a line search); else the least recently used. The points whose derivatives
    # were asked (the accepted iterates) thus outlive the trial points, and J'y at the previous
    # iterate, asked by the quasi-Newton update, is answered from the cache
    e = nothing
    for c in nlp.cache
        if !c.used
            e = c
            break
        end
    end
    if e === nothing
        for c in nlp.cache
            !c.hasbwd && (e === nothing || c.stamp < e.stamp) && (e = c)
        end
    end
    if e === nothing
        e = nlp.cache[1]
        for c in nlp.cache
            c.stamp < e.stamp && (e = c)
        end
    end
    copyto!(e.x, x)
    e.used, e.hasfwd, e.hasbwd, e.stamp = true, false, false, nlp.clock[]
    return e
end

# unscaled (u, v) of x into nlp.U, nlp.v
function _unscale!(nlp::quNLPModel, x::AbstractVector)
    m, N = size(nlp.U)
    @inbounds for j in 1:N, i in 1:m
        nlp.U[i, j] = nlp.κu[i] * x[(j-1)*m+i]
    end
    @inbounds for t in eachindex(nlp.v)
        nlp.v[t] = nlp.κv[t] * x[m*N+t]
    end
    return nothing
end

# the states of an entry where the passes run: on the device for device = :gpu
_states(e::_CacheEntry) = e.dQ === nothing ? (e.qN, e.stored) : (e.dqN, e.dstored)

# the gate tables of the propagator at the point of e (they are shared by the entries);
# on the device they are uploaded again after a rebuild
function _tables_at!(nlp::quNLPModel, e::_CacheEntry)
    if !(nlp.tables_valid[] && nlp.tables_x == e.x)
        update_tables!(nlp.P.tables, nlp.prob.model, nlp.U, nlp.v)
        nlp.P.device === :gpu && upload!(nlp.P.dtables)
        copyto!(nlp.tables_x, e.x)
        nlp.tables_valid[] = true
    end
    return nothing
end


function _forward!(nlp::quNLPModel, x::AbstractVector; touch::Bool = true)
    e = _entry!(nlp, x; touch)
    e.hasfwd && return e
    t0 = time_ns()
    prob, P, OD = nlp.prob, nlp.P, nlp.OD
    _unscale!(nlp, e.x)
    # forward! updates the tables itself
    if e.dQ === nothing
        forward!(P, e.Q, e.stored, nlp.U, nlp.v)
    else
        forward!(P, e.dQ, e.dstored, nlp.U, nlp.v)       # the states stay on the device
    end
    copyto!(nlp.tables_x, e.x)
    nlp.tables_valid[] = true
    output_values!(OD, nlp.v, _states(e)...)
    e.f = OD.values[1]
    N, nc = prob.N, nlp.nc
    if nc > 0
        for j in 1:N
            view(e.c, (j-1)*nc+1:j*nc) .= prob.c(view(nlp.U, :, j), nlp.v)
        end
    end
    view(e.c, nc*N+1:nc*N+nlp.nd) .= view(OD.values, 2:nlp.nd+1)
    nlp.nh > 0 && (view(e.c, nc*N+nlp.nd+1:nc*N+nlp.nd+nlp.nh) .= prob.h(nlp.v))
    e.hasfwd = true
    nlp.passes[:forward] += 1
    nlp.timers[:forward] += (time_ns() - t0) / 1e9
    return e
end

function _backward!(nlp::quNLPModel, x::AbstractVector; touch::Bool = true)
    e = _forward!(nlp, x; touch)
    e.hasbwd && return e
    t0 = time_ns()
    prob, P, OD = nlp.prob, nlp.P, nlp.OD
    m, N, q = prob.model.m, prob.N, prob.model.q
    _unscale!(nlp, e.x)
    _tables_at!(nlp, e)
    output_backward!(OD, nlp.U, nlp.v, _states(e)...)
    nlp.drift_max[] = max(nlp.drift_max[], OD.BW.drift, OD.BW.drift_points)
    κu, κv = nlp.κu, nlp.κv
    # objective gradient in the scaled variables
    g = e.g
    @inbounds for j in 1:N, i in 1:m
        g[(j-1)*m+i] = κu[i] * OD.gu[1][i, j]
    end
    @inbounds for t in 1:q
        g[m*N+t] = κv[t] * OD.gv[1][t]
    end
    # Jacobian values, in the order of the structure
    vals = e.jvals
    k = 0
    if nlp.nc > 0
        uv_jacobians!(nlp.PJ, nlp.U, nlp.v)
        J = nlp.PJ.J
        @inbounds for j in 1:N, r in 1:nlp.nc
            for i in 1:m
                vals[k += 1] = κu[i] * J[r, i, j]
            end
            for t in 1:q
                vals[k += 1] = κv[t] * J[r, m+t, j]
            end
        end
    end
    @inbounds for i in 1:length(OD.rows)-1, ℓ in OD.rows[i+1]
        ji = P.points[i]
        for jj in 1:ji, ii in 1:m
            vals[k += 1] = κu[ii] * OD.gu[ℓ][ii, jj]
        end
        for t in 1:q
            vals[k += 1] = κv[t] * OD.gv[ℓ][t]
        end
    end
    if nlp.nh > 0
        v_jacobian!(nlp.VJ, nlp.v)
        @inbounds for r in 1:nlp.nh, t in 1:q
            vals[k += 1] = κv[t] * nlp.VJ.J[r, t]
        end
    end
    e.hasbwd = true
    nlp.passes[:backward] += 1
    nlp.timers[:backward] += (time_ns() - t0) / 1e9
    return e
end

function NLPModels.obj(nlp::quNLPModel, x::AbstractVector)
    NLPModels.@lencheck nlp.meta.nvar x
    increment!(nlp, :neval_obj)
    return _forward!(nlp, x).f
end

function NLPModels.cons_nln!(nlp::quNLPModel, x::AbstractVector, cx::AbstractVector)
    increment!(nlp, :neval_cons_nln)
    cx .= _forward!(nlp, x).c
    return cx
end

function NLPModels.grad!(nlp::quNLPModel, x::AbstractVector, gx::AbstractVector)
    NLPModels.@lencheck nlp.meta.nvar x gx
    increment!(nlp, :neval_grad)
    gx .= _backward!(nlp, x).g
    return gx
end

function NLPModels.jac_nln_structure!(nlp::quNLPModel, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer})
    rows .= nlp.rows
    cols .= nlp.cols
    return rows, cols
end

function NLPModels.jac_nln_coord!(nlp::quNLPModel, x::AbstractVector, vals::AbstractVector)
    increment!(nlp, :neval_jac_nln)
    vals .= _backward!(nlp, x).jvals
    return vals
end

function NLPModels.jprod_nln!(nlp::quNLPModel, x::AbstractVector, w::AbstractVector, Jw::AbstractVector)
    increment!(nlp, :neval_jprod_nln)
    e = _backward!(nlp, x; touch = false)
    fill!(Jw, 0)
    @inbounds for t in eachindex(nlp.rows)
        Jw[nlp.rows[t]] += e.jvals[t] * w[nlp.cols[t]]
    end
    return Jw
end

function NLPModels.jtprod_nln!(nlp::quNLPModel, x::AbstractVector, y::AbstractVector, Jty::AbstractVector)
    increment!(nlp, :neval_jtprod_nln)
    e = _backward!(nlp, x; touch = false)
    fill!(Jty, 0)
    @inbounds for t in eachindex(nlp.rows)
        Jty[nlp.cols[t]] += e.jvals[t] * y[nlp.rows[t]]
    end
    return Jty
end

const _HPROD_MESSAGE = "hprod!: not implemented. The second derivatives are not available: use a limited-memory quasi-Newton " *
                       "approximation, as `solve` does."

NLPModels.hprod!(nlp::quNLPModel, x::AbstractVector, y::AbstractVector, v::AbstractVector, Hv::AbstractVector;
                 obj_weight::Real = 1.0) = throw(ErrorException(_HPROD_MESSAGE))
NLPModels.hprod!(nlp::quNLPModel, x::AbstractVector, v::AbstractVector, Hv::AbstractVector; obj_weight::Real = 1.0) =
    throw(ErrorException(_HPROD_MESSAGE))
# the Hessian itself is reserved too, with the same message
NLPModels.hess_structure!(nlp::quNLPModel, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer}) =
    throw(ErrorException(_HPROD_MESSAGE))
NLPModels.hess_coord!(nlp::quNLPModel, x::AbstractVector, vals::AbstractVector; obj_weight::Real = 1.0) =
    throw(ErrorException(_HPROD_MESSAGE))
NLPModels.hess_coord!(nlp::quNLPModel, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight::Real = 1.0) =
    throw(ErrorException(_HPROD_MESSAGE))
