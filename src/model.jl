# Model input: terms with their support, local matrix and
# drift flag, the coefficient map, and the checks at construction.

using LinearAlgebra, Random

"""
    Term(sites, mat, drift)

One term of the Hamiltonian: a local Hermitian matrix `mat` on `sites` (one or two
site indices), with the flag `drift` (true when the coefficient does not depend
on the controls). The local basis of `mat` is that of `kron` over `sites` in the
order given. `quHamiltonian` stores the terms with sorted sites, the matrix permuted
accordingly.
"""
struct Term
    sites::Vector{Int}
    mat::Matrix{ComplexF64}
    drift::Bool
end
Term(sites, mat::AbstractMatrix, drift::Bool) = Term(collect(Int, sites), Matrix{ComplexF64}(mat), drift)

"""
    quHamiltonian(dims, terms, coef, m, q; check = true)
    quHamiltonian(dims, terms, coef; m, q, check = true)

The model: local dimensions `dims`, `terms`, the coefficient map
`coef(u, v)` (a vector of length `length(terms)`, written generically so that
dual numbers pass through it), the number `m` of controls and `q` of variables.
Two-site terms given with decreasing sites are stored with sorted sites and the
local matrix permuted to the order `kron(op_a, op_b)`, `a < b`.

The checks run at construction unless `check = false`.
"""
struct quHamiltonian{F}
    dims::Vector{Int}
    terms::Vector{Term}
    coef::F
    m::Int
    q::Int
    function quHamiltonian(dims, terms, coef::F, m::Integer, q::Integer; check::Bool = true) where {F}
        d = collect(Int, dims)
        all(>=(1), d) || throw(ArgumentError("site dimensions must be positive, got $d"))
        m >= 0 && q >= 0 || throw(ArgumentError("m and q must be nonnegative"))
        ts = Term[_normalise(t, d, k) for (k, t) in enumerate(terms)]
        model = new{F}(d, ts, coef, Int(m), Int(q))
        check && check_model(model)
        return model
    end
end

# The form with m and q as keywords.
quHamiltonian(dims, terms, coef; m::Integer, q::Integer, check::Bool = true) = quHamiltonian(dims, terms, coef, m, q; check)

"""
    site_offsets(dims, sites) -> (bases, offs)

Index arithmetic of the basis order of `kron(A_1, ..., A_p)` (site 1 the slowest
index) for the sorted `sites`: `offs[l]` is the offset in the global index
(0-based) of the local index `l` (first site slowest, the order of `kron` over
`sites`), and `bases` lists the global indices (0-based) whose digits on `sites`
are zero. The global index `b + offs[l]`, `b ∈ bases`, `l = 1, ..., D`, runs over
`0:n-1` once.
"""
function site_offsets(dims::AbstractVector{<:Integer}, sites::AbstractVector{<:Integer})
    p = length(dims)
    stride = [prod(dims[a+1:p]; init = 1) for a in 1:p]
    ds = [dims[a] for a in sites]
    D = prod(ds; init = 1)
    offs = zeros(Int, D)
    for l in 0:D-1
        r, o = l, 0
        for t in length(sites):-1:1
            o += (r % ds[t]) * stride[sites[t]]
            r = div(r, ds[t])
        end
        offs[l+1] = o
    end
    n = prod(dims; init = 1)
    bases = [x for x in 0:n-1 if all(a -> div(x, stride[a]) % dims[a] == 0, sites)]
    return bases, offs
end

"""Number of terms `K`."""
nterms(model::quHamiltonian) = length(model.terms)

# the dimension n = prod(dims): a method of the function of the modeller
dimension(model::quHamiltonian) = prod(model.dims)

# A term with its sites checked (one or two distinct sites in range), its matrix of
# the right size, and its sites sorted (the matrix permuted when they were not).
function _normalise(t::Term, dims::Vector{Int}, k::Int)
    s = t.sites
    p = length(dims)
    1 <= length(s) || throw(ArgumentError("term $k: empty support"))
    length(s) <= 2 || throw(ArgumentError("term $k: at most two sites per term, got $(length(s))"))
    all(a -> 1 <= a <= p, s) || throw(ArgumentError("term $k: site out of range 1:$p in $s"))
    allunique(s) || throw(ArgumentError("term $k: repeated site in $s"))
    D = prod(dims[s])
    size(t.mat) == (D, D) || throw(DimensionMismatch("term $k: local matrix is $(size(t.mat)), expected ($D, $D) for sites $s"))
    if length(s) == 2 && s[1] > s[2]
        return Term([s[2], s[1]], _swap_sites(t.mat, dims[s[1]], dims[s[2]]), t.drift)
    end
    return Term(copy(s), copy(t.mat), t.drift)
end

# The matrix of kron(A, B) (A of size da, B of size db) as the matrix of kron(B, A).
function _swap_sites(M::AbstractMatrix, da::Int, db::Int)
    # index of (i on the first site, j on the second) is (i - 1) * db + j
    perm = [(i - 1) * db + j for j in 1:db for i in 1:da]   # new order: second site slowest
    return M[perm, perm]
end

"""
    check_model(model)

The checks at construction:

- supports and sizes (already enforced when the terms are stored);
- every local matrix Hermitian to `1e-14` times its norm;
- `coef` returns `K` finite reals;
- for every drift term, the coefficient unchanged to `1e-14` (relative) at three
  random controls.

The model does not know the initial guess `v0` of the variables (it belongs to
the problem), so the last check is made at three pseudo-random `v`, each with
three random controls, from a fixed seed. A draw where `coef` throws or is not finite (a
`v` outside its domain) is skipped; the problem repeats the check at its `v_0`, inside the
bounds.
"""
function check_model(model::quHamiltonian)
    for (k, t) in enumerate(model.terms)
        nt = norm(t.mat)
        norm(t.mat - t.mat') <= 1e-14 * max(nt, floatmin(Float64)) ||
            throw(ArgumentError("term $k: local matrix not Hermitian to 1e-14 of its norm"))
    end
    rng = Xoshiro(0x51)
    for _ in 1:3
        v = randn(rng, model.q)
        # a pseudo-random v may lie outside the domain of coef (sqrt, log, 1/v of a variable):
        # such a draw is skipped, and the problem checks again at its own v_0
        if model.q > 0
            a = try
                model.coef(zeros(model.m), v)
            catch
                nothing
            end
            (a isa AbstractVector && all(x -> x isa Real && isfinite(x), a)) || continue
        end
        check_drift(model, zeros(model.m), v, rng)
    end
    return nothing
end

"""
    check_drift(model, u0, v, rng; ulo, uup)

`coef` returns `K` finite reals at `(u0, v)` and at three random controls, inside the
bounds `ulo`, `uup` (none by default), and the
coefficient of every drift term is the same at all four to `1e-14` (relative).
"""
function check_drift(model::quHamiltonian, u0, v, rng::AbstractRNG; ulo = fill(-Inf, model.m), uup = fill(Inf, model.m))
    drift = findall(t -> t.drift, model.terms)
    a0 = _coef_checked(model, u0, v)
    for _ in 1:3
        a = _coef_checked(model, _random_point(rng, ulo, uup), v)
        for k in drift
            abs(a[k] - a0[k]) <= 1e-14 * max(abs(a0[k]), abs(a[k]), floatmin(Float64)) ||
                throw(ArgumentError("term $k is flagged drift but its coefficient depends on the controls"))
        end
    end
    return nothing
end

# uniform inside finite bounds, otherwise at a random distance from the finite bound, or from zero
_random_point(rng, lo, up) = Float64[isfinite(l) && isfinite(r) ? l + rand(rng) * (r - l) : isfinite(l) ? l + abs(randn(rng)) :
                                     isfinite(r) ? r - abs(randn(rng)) : randn(rng) for (l, r) in zip(lo, up)]

function _coef_checked(model::quHamiltonian, u, v)
    a = model.coef(u, v)
    a isa AbstractVector || throw(ArgumentError("coef must return a vector"))
    length(a) == nterms(model) || throw(ArgumentError("coef returns $(length(a)) values, expected $(nterms(model))"))
    eltype(a) <: Real || throw(ArgumentError("coef must return real values, got eltype $(eltype(a))"))
    all(isfinite, a) || throw(ArgumentError("coef returns non-finite values"))
    return a
end

"""
    spin_ops(d) -> (X, Y, Z)

Spin operators of dimension `d` (spin `S = (d - 1)/2`), basis ordered by
decreasing `m`: `Z = diag(S, ..., -S)`, `X = (S₊ + S₋)/2`, `Y = (S₊ - S₋)/(2i)`.
"""
function spin_ops(d::Integer)
    d >= 1 || throw(ArgumentError("d must be positive"))
    S = (d - 1) / 2
    ms = [S - (i - 1) for i in 1:d]
    Sp = zeros(ComplexF64, d, d)
    for i in 2:d                     # S₊ |m⟩ = sqrt(S(S+1) - m(m+1)) |m+1⟩, |m+1⟩ is the previous basis vector
        m = ms[i]
        Sp[i-1, i] = sqrt(S * (S + 1) - m * (m + 1))
    end
    X = (Sp + Sp') / 2
    Y = (Sp - Sp') / (2im)
    Z = Matrix{ComplexF64}(Diagonal(ms))
    return X, Y, Z
end

"""
    ladder(d)

Truncated annihilation operator of dimension `d`, basis by increasing occupation:
`a[k, k+1] = sqrt(k)` for `k = 1, ..., d - 1`.
"""
function ladder(d::Integer)
    d >= 1 || throw(ArgumentError("d must be positive"))
    a = zeros(ComplexF64, d, d)
    for k in 1:d-1
        a[k, k+1] = sqrt(k)
    end
    return a
end
