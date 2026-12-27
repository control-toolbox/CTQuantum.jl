# Functionals of the state: the built-in costs with hand-written
# values and seeds, generic over the array type, and the DifferentiationInterface
# fallback for any other g(v, Q) and d_i(v, Q). Seeds follow the Wirtinger
# convention: Λ = ∂J/∂conj(Q), dJ = 2 Re Tr(Λ' dQ).

using LinearAlgebra
using DifferentiationInterface: check_available, prepare_gradient, gradient!, prepare_jacobian, jacobian!
using ADTypes: AutoMooncake, AutoForwardDiff, AbstractADType

"""
    Functional

A built-in functional. Accepted as the cost `g` and as the `d` of a
`PointCondition` (one component). `f(v, Q)` is its value, `seed!(Λ, f, v, Q)`
writes its adjoint seed, the derivative `∂f/∂conj(Q)` from which the backward pass starts, into `Λ`, and `value_and_seed!` does both. A
built-in has no explicit dependence on `v`.
"""
abstract type Functional end

"""
    GateFunctional(V; phase = :free)

The gate infidelity for the target `V` (`n × ncol`, the columns of the gate
on the propagated columns), with `t = Tr(V' Q)` and `k = ncol` (`k = n` for a full
gate):

- `phase = :free`: `1 - |t|^2 / k^2`, seed `-(t / k^2) V`;
- `phase = :fixed`: `1 - Re t / k`, seed `-V / (2k)`.
"""
struct GateFunctional{M<:AbstractMatrix} <: Functional
    V::M
    free::Bool
end
function GateFunctional(V::AbstractMatrix; phase::Symbol = :free)
    phase in (:free, :fixed) || throw(ArgumentError("phase must be :free or :fixed, got :$phase"))
    return GateFunctional(V, phase === :free)
end

"""
    StateTransfer(Φ)

The state-transfer infidelity for the targets `φ_c` (the columns of `Φ`,
`n × ncol`): `1 - (1/ncol) Σ_c |⟨φ_c, q_c⟩|^2`, seed `Λ_c = -(1/ncol) ⟨φ_c, q_c⟩ φ_c`.
"""
struct StateTransfer{M<:AbstractMatrix} <: Functional
    Φ::M
end

"""
    Population(P)

The population for a Hermitian `P` (dense, diagonal or sparse, `n × n`):
`(1/ncol) Σ_c ⟨q_c, P q_c⟩`, seed `Λ = P Q / ncol`. `f(v, Q)` allocates `P Q`;
`value_and_seed!` does not. With `ncol = n` (a complete set of columns) it is the
constant `Tr P / n` for every control, and `quProblem` warns: use it with fewer
columns, as in state preparation.
"""
struct Population{M<:AbstractMatrix} <: Functional
    P::M
    # the value takes the real part and the seed is P Q / n_col, both right only for a
    # Hermitian P: a non-Hermitian P is refused
    function Population(P::M) where {M<:AbstractMatrix}
        size(P, 1) == size(P, 2) || throw(DimensionMismatch("Population: P must be square, got $(size(P))"))
        _is_hermitian(P) ||
            throw(ArgumentError("Population: P must be Hermitian (to 1e-14 of its norm); give (P + P')/2 if that is meant"))
        return new{M}(P)
    end
end

_is_hermitian(P::Diagonal{<:Real}) = true
_is_hermitian(P::AbstractMatrix) = norm(P - P') <= 1e-14 * max(norm(P), floatmin(Float64))

_check_target(A, Q, what) = size(A) == size(Q) ||
    throw(DimensionMismatch("$what is $(size(A)), the state is $(size(Q))"))

function (f::GateFunctional)(v, Q::AbstractMatrix)
    _check_target(f.V, Q, "GateFunctional: V")
    k = size(Q, 2)
    t = dot(f.V, Q)                                   # Tr(V' Q)
    return f.free ? 1 - abs2(t) / k^2 : 1 - real(t) / k
end

function (f::StateTransfer)(v, Q::AbstractMatrix)
    _check_target(f.Φ, Q, "StateTransfer: Φ")
    k = size(Q, 2)
    s = 0.0
    for c in 1:k
        s += abs2(dot(view(f.Φ, :, c), view(Q, :, c)))
    end
    return 1 - s / k
end

(f::Population)(v, Q::AbstractMatrix) = real(dot(Q, f.P * Q)) / size(Q, 2)

"""
    value_and_seed!(Λ, f::Functional, v, Q) -> value

The value of `f` at `Q` and its seed `∂f/∂conj(Q)` written into `Λ` (same size as
`Q`), with no allocation.
"""
function value_and_seed!(Λ::AbstractMatrix, f::GateFunctional, v, Q::AbstractMatrix)
    _check_target(f.V, Q, "GateFunctional: V")
    k = size(Q, 2)
    t = dot(f.V, Q)
    if f.free
        Λ .= (-t / k^2) .* f.V
        return 1 - abs2(t) / k^2
    end
    Λ .= (-1 / (2k)) .* f.V
    return 1 - real(t) / k
end

function value_and_seed!(Λ::AbstractMatrix, f::StateTransfer, v, Q::AbstractMatrix)
    _check_target(f.Φ, Q, "StateTransfer: Φ")
    k = size(Q, 2)
    s = 0.0
    for c in 1:k
        t = dot(view(f.Φ, :, c), view(Q, :, c))
        s += abs2(t)
        view(Λ, :, c) .= (-t / k) .* view(f.Φ, :, c)
    end
    return 1 - s / k
end

function value_and_seed!(Λ::AbstractMatrix, f::Population, v, Q::AbstractMatrix)
    k = size(Q, 2)
    mul!(Λ, f.P, Q)
    Λ ./= k
    return real(dot(Q, Λ))
end

"""Values of the `d` of a point constraint: a built-in has one component."""
point_values(d::Functional, v, Q) = [d(v, Q)]
point_values(d, v, Q) = d(v, Q)

"""`seed!(Λ, f, v, Q)`: the seed of a built-in functional, in place (see `value_and_seed!`)."""
seed!(Λ::AbstractMatrix, f::Functional, v, Q::AbstractMatrix) = (value_and_seed!(Λ, f, v, Q); Λ)

# ---------------------------------------------------------------------------------
# Derivatives of the functionals for the backward pass: the seeds Λ_ℓ of each output
# component and the explicit derivative in v.

# w = (v, vec Re Q, vec Im Q) ↦ f(v, Q), the real form DI differentiates
struct _WMap{F}
    f::F
    q::Int
    n::Int
    k::Int
end
function (M::_WMap)(w)
    q, nk = M.q, M.n * M.k
    Q = reshape(complex.(view(w, q+1:q+nk), view(w, q+nk+1:q+2nk)), M.n, M.k)
    return M.f(view(w, 1:q), Q)
end

"""
    FunctionalDiff(f, nout, q, n, ncol; backend = AutoMooncake(; config = nothing))

The derivatives of a functional `f(v, Q)` with `nout` outputs (1 for a cost `g`,
`n_d` for the `d` of a point constraint), `v ∈ R^q`, `Q` of size `n × ncol`, for
the seeds of the backward pass:

- a built-in `Functional` (`nout = 1`): its hand-written seed, no explicit term in
  `v`, `backend` not used;
- any other function: DifferentiationInterface on the real vector `w = (v, vec Re
  Q, vec Im Q)`, the gradient (`nout = 1`, `f` returns a real) or the Jacobian
  (`f` returns a vector), with the preparation made once here. The `Q` part gives
  `Λ = (∂/∂Re Q + i ∂/∂Im Q)/2`, the `v` part the explicit term. The
  default backend is reverse mode (Mooncake), since `w` has `2 n ncol + q` entries;
  the option `functional_backend` changes it.

Filled by `functional_seeds!`.
"""
abstract type FunctionalDiff end

struct BuiltinDiff{F<:Functional} <: FunctionalDiff
    f::F
end

struct UserDiff{F,Pr,B} <: FunctionalDiff
    map::_WMap{F}
    nout::Int
    scalar::Bool
    prep::Pr
    backend::B
    w::Vector{Float64}
    J::Matrix{Float64}
    g::Vector{Float64}
end

const DEFAULT_FUNCTIONAL_BACKEND = AutoMooncake(; config = nothing)

# Mooncake is a weak dependency: only the functions that are not a built-in `Functional` need it
function _check_functional_backend(backend)
    check_available(backend) && return nothing
    what = "a cost or a constraint on the state without a derivative written by hand (`tf → min`, an infidelity to maximise, a " *
           "function of your own) needs"
    throw(ArgumentError(backend isa AutoMooncake ?
        "$what the package Mooncake for its derivatives, which is not loaded: add `using Mooncake`" :
        "$what the package of functional_backend = $backend for its derivatives, which is not loaded"))
end

function FunctionalDiff(f, nout::Integer, q::Integer, n::Integer, k::Integer; backend = DEFAULT_FUNCTIONAL_BACKEND)
    if f isa Functional
        nout == 1 || throw(ArgumentError("a built-in functional has one output, got nout = $nout"))
        return BuiltinDiff(f)
    end
    _check_functional_backend(backend)
    map = _WMap(f, Int(q), Int(n), Int(k))
    len = q + 2n * k
    w = zeros(len)
    w[q+1:q+n*k] .= vec(Matrix{Float64}(I, n, k))     # a state of the right shape for the preparation
    scalar = !(f(zeros(q), Matrix{ComplexF64}(I, n, k)) isa AbstractVector)
    scalar && nout != 1 && throw(ArgumentError("f returns a real: nout must be 1, got $nout"))
    prep = scalar ? prepare_gradient(map, backend, w) : prepare_jacobian(map, backend, w)
    return UserDiff(map, Int(nout), scalar, prep, backend, w, zeros(nout, len), zeros(len))
end

"""
    functional_seeds!(Λs, gv, D::FunctionalDiff, v, Q) -> (Λs, gv)

The seeds `Λs[ℓ] = ∂f_ℓ/∂conj(Q)` of the `nout` outputs of the functional, each
`n × ncol`, and the explicit derivatives `gv[ℓ, :] = ∂f_ℓ/∂v` (`nout × q`, zero for
a built-in), at `(v, Q)`.
"""
function functional_seeds!(Λs::AbstractVector{<:AbstractMatrix}, gv::AbstractMatrix, D::BuiltinDiff, v, Q::AbstractMatrix)
    seed!(Λs[1], D.f, v, Q)
    fill!(gv, 0)
    return Λs, gv
end

function functional_seeds!(Λs::AbstractVector{<:AbstractMatrix}, gv::AbstractMatrix, D::UserDiff, v, Q::AbstractMatrix)
    if !(Q isa Array)
        # device = :gpu: a user function goes through DI on the host; its state comes down
        # and its seeds go up
        Λh = [Matrix{ComplexF64}(undef, size(Q)) for _ in Λs]
        functional_seeds!(Λh, gv, D, v, _to_host(Q))
        foreach(copyto!, Λs, Λh)
        _count!(:seeds_up, sum(sizeof, Λh))
        return Λs, gv
    end
    q, n, k = D.map.q, D.map.n, D.map.k
    nk = n * k
    w = D.w
    w[1:q] .= v
    w[q+1:q+nk] .= vec(real(Q))
    w[q+nk+1:end] .= vec(imag(Q))
    if D.scalar
        gradient!(D.map, D.g, D.prep, D.backend, w)
        D.J[1, :] .= D.g
    else
        jacobian!(D.map, D.J, D.prep, D.backend, w)
    end
    for ℓ in 1:D.nout
        gv[ℓ, :] .= view(D.J, ℓ, 1:q)
        Λ = Λs[ℓ]
        for i in 1:nk
            Λ[i] = complex(D.J[ℓ, q+i], D.J[ℓ, q+nk+i]) / 2
        end
    end
    return Λs, gv
end
