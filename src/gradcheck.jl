# The derivatives of all outputs of a problem (the cost g and every component of the
# point constraints d_i) with respect to (u, v), assembled from the forward pass, the
# seeds, the backward pass, the contraction and the chain rule;
# and the public check `gradient_check` against central differences.

using LinearAlgebra

"""
    OutputDerivatives(P::Propagator; functional_backend)

The workspaces for the derivatives of the outputs of `P.prob`: `J_0 = g(v,
q_N)`, then the components of each `d_i(v, q_{j_i})` in the order of `prob.points`.
`nout = 1 + Σ_i n_{d,i}`. Built once: the derivatives of the functionals
(`FunctionalDiff`, the DI preparation of user functions with
`functional_backend`), the seeds, the backward pass, the contraction, the
Jacobians of `coef`. Filled by `output_derivatives!`.
"""
struct OutputDerivatives{Pr<:Propagator,Fs<:Tuple,Ds<:Tuple,CJT<:UVJacobians,Sd<:AbstractMatrix{ComplexF64}}
    P::Pr
    fs::Fs
    fds::Ds
    rows::Vector{UnitRange{Int}}
    instants::Vector{Int}
    seeds::Vector{Sd}
    gvx::Vector{Matrix{Float64}}
    BW::BackwardWork
    CW::ContractWork
    CJ::CJT
    Abar::Array{Float64,3}
    values::Vector{Float64}
    gu::Vector{Matrix{Float64}}
    gv::Vector{Vector{Float64}}
end

function OutputDerivatives(P::Propagator; functional_backend = DEFAULT_FUNCTIONAL_BACKEND)
    prob = P.prob
    model = prob.model
    n, k = size(P.E)
    q = model.q
    dev = P.device === :gpu ? P.dtables.backend : nothing
    # device = :gpu: the built-in functionals with their targets on the device, evaluated
    # where Q is; user functions stay on the host (through DI)
    ondev(f) = dev === nothing ? f : _ondevice(f, dev)
    fds = FunctionalDiff[FunctionalDiff(ondev(prob.g), 1, q, n, k; backend = functional_backend)]
    rows = UnitRange{Int}[1:1]
    instants = [prob.N]
    for (i, pt) in enumerate(prob.points)
        nd = length(pt.lo)
        push!(fds, FunctionalDiff(ondev(pt.d), nd, q, n, k; backend = functional_backend))
        push!(rows, rows[end].stop+1:rows[end].stop+nd)
        append!(instants, fill(P.points[i], nd))
    end
    nout = rows[end].stop
    # tuples of concrete types: the loops over the outputs below are type-stable (no
    # dynamic dispatch, no allocation of their own)
    fs = (ondev(prob.g), (ondev(pt.d) for pt in prob.points)...)
    seeds = dev === nothing ? [zeros(ComplexF64, n, k) for _ in 1:nout] :
            [KernelAbstractions.zeros(dev, ComplexF64, n, k) for _ in 1:nout]
    return OutputDerivatives(P, fs, Tuple(fds), rows, instants, seeds,
                             [zeros(length(r), q) for r in rows], BackwardWork(P, nout), ContractWork(P),
                             CoefJacobians(prob), zeros(length(model.terms), prob.N, nout), zeros(nout),
                             [zeros(model.m, prob.N) for _ in 1:nout], [zeros(q) for _ in 1:nout])
end

# The value of a functional at Q: a built-in through value_and_seed! into the seed buffer
# Λ (no allocation, also for Population), any other function as it is.
_value!(dest, f::Functional, Λ, v, Q) = (dest[1] = value_and_seed!(Λ, f, v, Q); dest)
_value!(dest, f, Λ, v, Q) = (dest .= f(v, _to_host(Q)); dest)   # a user function: on the host

# a state brought to the host, counted when it comes from the device
_to_host(Q::Array) = Q
_to_host(Q::AbstractArray) = (_count!(:states_down, sizeof(eltype(Q)) * length(Q)); Array(Q))

# A built-in functional with its target on the device (generic over the array type);
# a user function is returned as it is (evaluated on the host).
_ondevice(f, be) = f
_ondevice(f::GateInfidelity, be) = GateInfidelity(_todevice(be, Matrix{ComplexF64}(f.V)), f.free)
_ondevice(f::StateTransfer, be) = StateTransfer(_todevice(be, Matrix{ComplexF64}(f.Φ)))
_ondevice(f::Population, be) = Population(f.P isa Diagonal ? Diagonal(_todevice(be, collect(Float64, f.P.diag))) :
                                          _todevice(be, Matrix{ComplexF64}(f.P)))

# The loops over the outputs, unrolled at compile time over the tuples of functionals
# (type-stable over heterogeneous tuples, no closure: no allocation of their own).
_state(i, qN, qj) = i == 1 ? qN : qj[i-1]
@generated function _values_unrolled!(OD, fs::Tuple, v, qN, qj)
    ex = Expr(:block)
    for i in 1:length(fs.parameters)
        push!(ex.args, quote
            rr = OD.rows[$i]
            _value!(view(OD.values, rr), fs[$i], OD.seeds[first(rr)], v, $(i == 1 ? :qN : :(qj[$(i - 1)])))
        end)
    end
    push!(ex.args, :nothing)
    return ex
end
@generated function _seeds_unrolled!(OD, fds::Tuple, v, qN, qj)
    ex = Expr(:block)
    for i in 1:length(fds.parameters)
        push!(ex.args, :(functional_seeds!(view(OD.seeds, OD.rows[$i]), OD.gvx[$i], fds[$i], v,
                                           $(i == 1 ? :qN : :(qj[$(i - 1)])))))
    end
    push!(ex.args, :nothing)
    return ex
end

"""
    output_values!(OD, v, qN, qj) -> OD.values

The values of the outputs at the states of a forward pass: `g(v, q_N)`, then
the components of each `d_i(v, q_{j_i})`.
"""
function output_values!(OD::OutputDerivatives, v, qN::AbstractMatrix, qj::AbstractVector)
    _values_unrolled!(OD, OD.fs, v, qN, qj)
    return OD.values
end

"""
    output_backward!(OD, u, v, qN, qj) -> OD

The derivatives of the outputs at `(u, v)` from the states of its forward pass
(`qN`, `qj`, with the gate tables of `OD.P` at the same iterate): the seeds and
explicit derivatives in `v` (`functional_seeds!` at `q_N` and at the `q_{j_i}`),
one backward pass carrying all outputs, the contraction and the chain rule. Then
`OD.gu[ℓ]` (`m × N`) and `OD.gv[ℓ]` (length `q`) are the derivatives of output `ℓ`.
"""
function output_backward!(OD::OutputDerivatives, u, v, qN::AbstractMatrix, qj::AbstractVector)
    P = OD.P
    _seeds_unrolled!(OD, OD.fds, v, qN, qj)
    backward!(OD.BW, P, qN, qj, OD.seeds, OD.instants)
    contract!(OD.Abar, OD.CW, P, OD.BW)
    uv_jacobians!(OD.CJ, u, v)
    for (i, rr) in enumerate(OD.rows), (t, ℓ) in enumerate(rr)
        chain_rule!(OD.gu[ℓ], OD.gv[ℓ], OD.CJ, OD.Abar, ℓ; explicit_v = view(OD.gvx[i], t, :))
    end
    return OD
end

"""
    output_derivatives!(OD, u, v) -> OD

At `(u, v)`: one forward pass, the values of the outputs (`OD.values`,
`output_values!`), and their derivatives (`output_backward!`).
"""
function output_derivatives!(OD::OutputDerivatives, u, v)
    r = propagate!(OD.P, u, v)
    output_values!(OD, v, r.qN, r.qj)
    output_backward!(OD, u, v, r.qN, r.qj)
    return OD
end

"""
    gradient_check(prob, u, v; h = 1e-6, components = :all, substeps = 1,
                   functional_backend, kwargs...) -> NamedTuple

The hand-written derivatives of the outputs of `prob` (the objective `g`, then the
components of the point constraints in the order of `prob.points`) with respect to
`w = (vec u, v)`, against central differences:

- `derivative`: `nout × length(w)`, row 1 the gradient of the objective, the other
  rows the Jacobian rows of the point constraints;
- `fd`: the central differences on the same columns, step `h max(1, |w_i|)`
  divided by the step actually taken;
- `relerr`: per output, `‖derivative - fd‖ / ‖fd‖` over the columns checked;
- `values`: the outputs at `(u, v)`.

`components` (`:all`, or indices into `w`) restricts the columns to central
differences on fewer variables for a large problem; the other columns of `fd` are
`NaN`. The other keywords go to `Propagator` (`substeps`, `layout`, `composition`,
...). The path constraints `c` and the constraints `h` on `v` are not part of it:
their Jacobians come from DI directly (`PathJacobians`, `VJacobian`).
"""
function gradient_check(prob::quProblem, u, v; h::Real = 1e-6, components = :all, substeps = 1,
                        functional_backend = DEFAULT_FUNCTIONAL_BACKEND, kwargs...)
    m, N, q = prob.model.m, prob.N, prob.model.q
    U = Matrix{Float64}(_control_matrix(u, m, N))
    v = collect(Float64, v)
    P = Propagator(prob; substeps, kwargs...)
    OD = output_derivatives!(OutputDerivatives(P; functional_backend), U, v)
    nout = length(OD.values)
    D = reduce(vcat, [vcat(vec(OD.gu[ℓ]), OD.gv[ℓ])' for ℓ in 1:nout])
    w = vcat(vec(U), v)
    cols = components === :all ? collect(eachindex(w)) : collect(components)
    function outputs(w)
        Uw = reshape(w[1:m*N], m, N)
        vw = w[m*N+1:end]
        r = propagate!(P, Uw, vw)
        # device = :gpu: the states to the host for the host functionals
        qN, qj = _to_host(r.qN), map(_to_host, r.qj)
        return vcat(prob.g(vw, qN), (point_values(pt.d, vw, qj[i]) for (i, pt) in enumerate(prob.points))...)
    end
    fd = fill(NaN, nout, length(w))
    for c in cols
        hc = h * max(1, abs(w[c]))
        wp, wm = copy(w), copy(w)
        wp[c] += hc
        wm[c] -= hc
        fd[:, c] = (outputs(wp) - outputs(wm)) / (wp[c] - wm[c])
    end
    relerr = [norm(D[ℓ, cols] - fd[ℓ, cols]) / max(norm(fd[ℓ, cols]), eps()) for ℓ in 1:nout]
    return (derivative = D, fd = fd, relerr = relerr, values = copy(OD.values), components = cols)
end
