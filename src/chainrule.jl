# The chain rule to the decision vector and the Jacobians of the
# user maps `coef`, `c` and `h` by DifferentiationInterface with ForwardDiff,
# prepared once outside the iterations.

using DifferentiationInterface: prepare_jacobian, jacobian!
using ADTypes: AutoForwardDiff
import ForwardDiff

# w = (u, v) ↦ f(u, v), the form DI differentiates.
struct _UVMap{F}
    f::F
    m::Int
end
(M::_UVMap)(w) = M.f(view(w, 1:M.m), view(w, M.m+1:length(w)))
struct _VMap{F}
    f::F
end
(M::_VMap)(w) = M.f(w)

"""
    UVJacobians(f, m, q, nout, N; backend = AutoForwardDiff())

The Jacobians of a map `f(u, v)` with `nout` outputs with respect to `w = (u, v)`,
at every interval: `J[:, :, j]`, `nout × (m + q)`, at `(u_{j-1}, v)` (`j = 1, ...,
N`), filled by `uv_jacobians!`. The DI preparation is made once, here.
"""
struct UVJacobians{F,Pr,B}
    map::_UVMap{F}
    prep::Pr
    backend::B
    J::Array{Float64,3}
    Jw::Matrix{Float64}
    w::Vector{Float64}
end

function UVJacobians(f, m::Integer, q::Integer, nout::Integer, N::Integer; backend = AutoForwardDiff())
    map = _UVMap(f, Int(m))
    w = zeros(m + q)
    prep = prepare_jacobian(map, backend, w)
    return UVJacobians(map, prep, backend, zeros(nout, m + q, N), zeros(nout, m + q), w)
end

"""
    uv_jacobians!(UJ, U, v) -> UJ.J

Fills `UJ.J[:, :, j]` with the Jacobian of the map at `(u_{j-1}, v)`, `U` an
`m × N` matrix (or the vector `(u_0, ..., u_{N-1})`).
"""
function uv_jacobians!(UJ::UVJacobians, U, v)
    m = UJ.map.m
    N = size(UJ.J, 3)
    Um = _control_matrix(U, m, N)
    w = UJ.w
    for j in 1:N
        w[1:m] .= view(Um, :, j)
        w[m+1:end] .= v
        jacobian!(UJ.map, UJ.Jw, UJ.prep, UJ.backend, w)
        UJ.J[:, :, j] .= UJ.Jw
    end
    return UJ.J
end

"""
    CoefJacobians(prob; backend = AutoForwardDiff())

The Jacobians of `coef` with respect to `(u, v)` at every interval, `K × (m
+ q) × N`, for the chain rule.
"""
CoefJacobians(prob::quProblem; backend = AutoForwardDiff()) =
    UVJacobians(prob.model.coef, prob.model.m, prob.model.q, length(prob.model.terms), prob.N; backend)

"""
    PathJacobians(prob; backend = AutoForwardDiff())

The Jacobians of the path constraints `c(u, v)` with respect to `(u, v)` at every
interval, `n_c × (m + q) × N`; `nothing` when the problem has no `c`.
"""
PathJacobians(prob::quProblem; backend = AutoForwardDiff()) =
    prob.c === nothing ? nothing :
    UVJacobians(prob.c, prob.model.m, prob.model.q, length(prob.clo), prob.N; backend)

"""
    VJacobian(prob; backend = AutoForwardDiff())

The Jacobian of the constraints on the variables `h(v)`, `n_h × q`, filled
by `v_jacobian!`; `nothing` when the problem has no `h`.
"""
struct VJacobian{F,Pr,B}
    map::_VMap{F}
    prep::Pr
    backend::B
    J::Matrix{Float64}
end

function VJacobian(prob::quProblem; backend = AutoForwardDiff())
    prob.h === nothing && return nothing
    map = _VMap(prob.h)
    q = prob.model.q
    prep = prepare_jacobian(map, backend, zeros(q))
    return VJacobian(map, prep, backend, zeros(length(prob.hlo), q))
end

"""`v_jacobian!(VJ, v)`: the Jacobian of `h` at `v`, in `VJ.J` (no copy of a `Vector{Float64}`)."""
v_jacobian!(VJ::VJacobian, v::Vector{Float64}) = jacobian!(VJ.map, VJ.J, VJ.prep, VJ.backend, v)
v_jacobian!(VJ::VJacobian, v) = v_jacobian!(VJ, collect(Float64, v))

"""
    chain_rule!(gu, gv, CJ, Abar, ℓ; explicit_v = nothing) -> (gu, gv)

The chain rule for output `ℓ`, from the derivatives on the coefficient grid
`Abar` (`contract!`) and the Jacobians of `coef` (`CJ.J`, filled at the same
iterate):

- `gu[:, j] = ∂J/∂u_{j-1} = Σ_k ∂a_k/∂u (u_{j-1}, v) Abar[k, j, ℓ]`;
- `gv = Σ_j Σ_k ∂a_k/∂v (u_{j-1}, v) Abar[k, j, ℓ]`: the drift terms carry their
  whole derivative in column 1, at `u_0`, where their coefficients are taken;
  plus `explicit_v`, the explicit dependence of the functional on `v`,
  when given.
"""
function chain_rule!(gu::AbstractMatrix, gv::AbstractVector, CJ::UVJacobians, Abar::AbstractArray{Float64,3}, ℓ::Integer;
                     explicit_v = nothing)
    m = CJ.map.m
    K, _, N = size(CJ.J)
    q = size(CJ.J, 2) - m
    size(gu) == (m, N) && length(gv) == q ||
        throw(DimensionMismatch("gu is $(size(gu)) and gv has length $(length(gv)), expected ($m, $N) and $q"))
    # the reads below are @inbounds: Abar must match the Jacobians and hold output ℓ
    size(Abar, 1) == K && size(Abar, 2) == N && 1 <= ℓ <= size(Abar, 3) ||
        throw(DimensionMismatch("Abar is $(size(Abar)) for output $ℓ, expected ($K, $N, ≥ $ℓ)"))
    fill!(gv, 0)
    @inbounds for j in 1:N
        for i in 1:m
            s = 0.0
            for k in 1:K
                s = muladd(CJ.J[k, i, j], Abar[k, j, ℓ], s)
            end
            gu[i, j] = s
        end
        for i in 1:q
            s = 0.0
            for k in 1:K
                s = muladd(CJ.J[k, m+i, j], Abar[k, j, ℓ], s)
            end
            gv[i] += s
        end
    end
    explicit_v === nothing || (gv .+= explicit_v)
    return gu, gv
end

"""
    gradients(P, u, v, seeds, instants; backend = AutoForwardDiff()) -> (gu, gv, BW)

The derivatives of the outputs `J_ℓ` with seeds `seeds[ℓ]` at the grid indices
`instants[ℓ]` with respect to `u` (`gu[ℓ]`, `m × N`) and `v` (`gv[ℓ]`): one
forward pass, one backward pass, the contraction and the chain
rule. A convenience for the tests and the examples; the NLP model
keeps the workspaces.
"""
function gradients(P::Propagator, u, v, seeds::AbstractVector{<:AbstractMatrix}, instants::AbstractVector{<:Integer};
                   backend = AutoForwardDiff())
    prob = P.prob
    r = propagate!(P, u, v)
    BW = BackwardWork(P, length(seeds))
    backward!(BW, P, r.qN, r.qj, seeds, instants)
    Abar = zeros(length(prob.model.terms), prob.N, length(seeds))
    contract!(Abar, ContractWork(P), P, BW)
    CJ = CoefJacobians(prob; backend)
    uv_jacobians!(CJ, u, v)
    gu = [zeros(prob.model.m, prob.N) for _ in seeds]
    gv = [zeros(prob.model.q) for _ in seeds]
    for ℓ in eachindex(seeds)
        chain_rule!(gu[ℓ], gv[ℓ], CJ, Abar, ℓ)
    end
    return gu, gv, BW
end
