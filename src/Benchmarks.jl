"""
    quOC.Benchmarks

Models of the benchmark cases (B0, B0-paper, B1, B2, B3, B4, B5(a), B5(b)),
as `quHamiltonian`s. The coefficients, in `PARAMETERS`, are dimensionless and not physical values. They define
the benchmark problems: the targets and all the recorded runs of `bench/run.jl` depend on them, so they must not change.
"""
module Benchmarks

using LinearAlgebra, Random
using ..quOC: Term, quHamiltonian, spin_ops, quProblem, propagate, initial_guess

"""The coefficients of the models (dimensionless angular frequencies, in units where the drive bound is Ω = 1: the RWA-frame form
of B1)."""
const PARAMETERS = (
    b0 = (omega_I = 0.2, A_par = 1.0, A_perp = 0.5),
    b0_paper = (A_par = 1.0, Omega_R = 1.0),
    b1 = (gamma = 1.0, omega_I = 0.1, alpha = [0.4, 0.3], beta = [0.2, 0.15]),
    # B4: nucleus ν = 2, ..., p gets alpha_0 + alpha_step (ν - 2) and beta_0 + beta_step (ν - 2)
    b4 = (gamma = 1.0, omega_I = 0.1, alpha_0 = 0.4, alpha_step = 0.05, beta_0 = 0.2, beta_step = 0.03,
          delta_N = 0.5, omega_N = 0.08, alpha_N = 0.25),
    b5a = (J = 1.0,),
    # B3: the coupling κ and the detuning Δ of the added term
    b3 = (kappa = 0.3, Delta = 2.0),
    # B2 (the cavity detuning kept with coefficient 0, a frame
    # resonant with the cavity), in units of the drive bound Ω = 1
    b2 = (Delta = 0.1, eta = -3.0, J = 0.2, Delta_t = 0.1, eta_t = -3.0, chi = -0.5, Delta_c = 0.0),
)

const X2, Y2, Z2 = spin_ops(2)
const X3, Y3, Z3 = spin_ops(3)

"""
    b0(; nuclear_drive = false)

B0: NV centre as two spins 1/2, `d = (2, 2)`.
Terms: `Z_2`, `Z_1 Z_2`, `Z_1 X_2` (drift), `X_1`, `Y_1` (controls `u_1`, `u_2`),
and `X_2` (control `u_3`) with `nuclear_drive = true`.
"""
function b0(; nuclear_drive::Bool = false)
    P = PARAMETERS.b0
    terms = [Term([2], Z2, true), Term([1, 2], kron(Z2, Z2), true), Term([1, 2], kron(Z2, X2), true),
             Term([1], X2, false), Term([1], Y2, false)]
    if nuclear_drive
        push!(terms, Term([2], X2, false))
        return quHamiltonian([2, 2], terms, (u, v) -> [P.omega_I, P.A_par, P.A_perp, u[1], u[2], u[3]], 3, 0)
    end
    return quHamiltonian([2, 2], terms, (u, v) -> [P.omega_I, P.A_par, P.A_perp, u[1], u[2]], 2, 0)
end

"""
    b0_paper()

B0-paper: `Z_1 Z_2` with `A_∥`, and the phase
control `u_1` with the nonlinear coefficients `Ω_R cos u_1` on `X_1` and
`-Ω_R sin u_1` on `Y_1`.
"""
function b0_paper()
    P = PARAMETERS.b0_paper
    terms = [Term([1, 2], kron(Z2, Z2), true), Term([1], X2, false), Term([1], Y2, false)]
    return quHamiltonian([2, 2], terms, (u, v) -> [P.A_par + zero(eltype(u)), P.Omega_R * cos(u[1]), -P.Omega_R * sin(u[1])], 1, 0)
end

# NV centre with an electron spin 1 on site 1 and nuclear spins 1/2 on sites 2, ..., p.
function _nv(p::Int, gamma, omega_I, alpha::Vector{Float64}, beta::Vector{Float64}; nitrogen = nothing)
    dims = [3; fill(2, p - 1)]
    terms = Term[Term([1], Z3^2, true)]
    vals = Float64[gamma]
    for ν in 2:p
        push!(terms, Term([ν], Z2, true)); push!(vals, omega_I)
    end
    for ν in 2:p
        push!(terms, Term([1, ν], kron(Z3, Z2), true)); push!(vals, alpha[ν-1])
    end
    for ν in 2:p
        push!(terms, Term([1, ν], kron(Z3, X2), true)); push!(vals, beta[ν-1])
    end
    if nitrogen !== nothing
        N = p + 1
        push!(dims, 3)
        push!(terms, Term([N], Z3^2, true)); push!(vals, nitrogen.delta_N)
        push!(terms, Term([N], Z3, true)); push!(vals, nitrogen.omega_N)
        push!(terms, Term([1, N], kron(Z3, Z3), true)); push!(vals, nitrogen.alpha_N)
    end
    push!(terms, Term([1], X3, false), Term([1], Y3, false))
    coef = (u, v) -> vcat(vals, [u[1], u[2]])
    return quHamiltonian(dims, terms, coef, 2, 0)
end

"""
    b1()

B1: NV centre with two spin-1/2 nuclei,
`d = (3, 2, 2)`, `K = 9`: `Z_1^2`, `Z_ν`, `Z_1 Z_ν`, `Z_1 X_ν` (drift), `X_1`, `Y_1`
(controls).
"""
b1() = (P = PARAMETERS.b1; _nv(3, P.gamma, P.omega_I, P.alpha, P.beta))

"""
    b4(p; nitrogen = false)

B4: B1 with `p - 1` nuclear spins 1/2
(`p = 3` to `9` in the benchmarks), and with `nitrogen = true` one more site, the ¹⁴N nucleus
(`d = 3`, terms `Z_N^2`, `Z_N`, `Z_1 Z_N`).
"""
function b4(p::Integer; nitrogen::Bool = false)
    P = PARAMETERS.b4
    alpha = [P.alpha_0 + P.alpha_step * (ν - 2) for ν in 2:p]
    beta = [P.beta_0 + P.beta_step * (ν - 2) for ν in 2:p]
    return _nv(Int(p), P.gamma, P.omega_I, alpha, beta; nitrogen = nitrogen ? P : nothing)
end

"""
    b5a(p)

B5(a): Heisenberg chain of `p` spins 1/2,
`J (X_a X_{a+1} + Y_a Y_{a+1} + Z_a Z_{a+1})` on the bonds (drift), and the drives
`u_{2a-1} X_a + u_{2a} Y_a` on every site, `m = 2p`.
"""
function b5a(p::Integer)
    J = PARAMETERS.b5a.J
    terms = Term[]
    for a in 1:p-1, P in (X2, Y2, Z2)
        push!(terms, Term([a, a + 1], kron(P, P), true))
    end
    for a in 1:p, P in (X2, Y2)
        push!(terms, Term([a], P, false))
    end
    nb = 3 * (p - 1)
    return quHamiltonian(fill(2, p), terms, (u, v) -> vcat(fill(J, nb), u[1:2p]), 2p, 0)
end

"""
    b3(variant)

B3: B1 with one added term, `variant`:

- `:a`: `Z_1` with `a = κ (u_1^2 + u_2^2)` (a control term, nonlinear in `u`,
  on a diagonal local matrix);
- `:b`: `X_1` (a second term on `X_1`) with `a = u_1 u_2 / (2 Δ)`;
- `:c`: `Z_1` with `a = v_1`, a detuning, and a second variable `v_2`, the free phase of
  the target, which enters the cost only (`q = 2`).

`Z_1` is the spin-1 `diag(1, 0, -1)` and `X_1` the spin-1 `X`.
"""
function b3(variant::Symbol)
    P = PARAMETERS.b1
    base = _nv(3, P.gamma, P.omega_I, P.alpha, P.beta)
    κ, Δ = PARAMETERS.b3.kappa, PARAMETERS.b3.Delta
    f0 = base.coef
    if variant === :a
        terms = vcat(base.terms, Term([1], Z3, false))
        return quHamiltonian(base.dims, terms, (u, v) -> vcat(f0(u, v), κ * (u[1]^2 + u[2]^2)), 2, 0)
    elseif variant === :b
        terms = vcat(base.terms, Term([1], X3, false))
        return quHamiltonian(base.dims, terms, (u, v) -> vcat(f0(u, v), u[1] * u[2] / (2Δ)), 2, 0)
    elseif variant === :c
        terms = vcat(base.terms, Term([1], Z3, true))
        return quHamiltonian(base.dims, terms, (u, v) -> vcat(f0(u, v), v[1] + zero(eltype(u))), 2, 2)
    end
    throw(ArgumentError("B3 variant must be :a, :b or :c, got :$variant"))
end

"""
    time_scaled(model)

The model with a free duration: a time-scaling variable `v_1`
in front of the variables of `model`, every coefficient (drift included) scaled,
`a_k(u, v) = v_1 ã_k(u, v_2, ..., v_q)`.
"""
function time_scaled(model::quHamiltonian)
    f0 = model.coef
    return quHamiltonian(model.dims, model.terms, (u, v) -> v[1] .* f0(u, v[2:end]), model.m, model.q + 1)
end

# oscillator operators truncated at d levels: lowering a, number N, a'a'aa
_lower(d) = (a = zeros(ComplexF64, d, d); for k in 1:d-1; a[k, k+1] = sqrt(k); end; a)
_number(d) = Matrix{ComplexF64}(Diagonal(ComplexF64.(0:d-1)))
_kerr(d) = (a = _lower(d); a' * a' * a * a)
_drives(d) = (a = _lower(d); ((a + a') / 2, im * (a' - a) / 2))

"""
    b2a()

B2(a): one transmon, `d = 3`. Terms: `N` (detuning `Δ`),
`a'a'aa` (anharmonicity `η`), drift; `(a + a')/2`, `i(a' - a)/2`, controls `u_1`, `u_2`.
"""
function b2a()
    P = PARAMETERS.b2
    Dx, Dy = _drives(3)
    terms = Term[Term([1], _number(3), true), Term([1], _kerr(3), true), Term([1], Dx, false), Term([1], Dy, false)]
    return quHamiltonian([3], terms, (u, v) -> [P.Delta + zero(eltype(u)), P.eta, u[1], u[2]], 2, 0)
end

"""
    b2b(p)

B2(b): a chain of `p` transmons (`d = 3` each): on every site the four terms of B2(a)
(drives `u_{2a-1}`, `u_{2a}` on transmon `a`), and the exchange `a_a' a_{a+1} + a_a a_{a+1}'`
(coupling `J`, drift) between neighbours.
"""
b2b(p::Integer) = _transmon_chain(p, 3)

"""
    b5b(p)

B5(b): a chain of `p` four-level
sites (`d = 4`), the B2-like assumption: on every site the detuning `Δ N_a` and the
anharmonicity `η K_a` (drift) and the drives `D_x`, `D_y` (controls `u_{2a-1}`, `u_{2a}`),
and the exchange `a_a' a_{a+1} + a_a a_{a+1}'` (coupling `J`, drift) on the `p - 1` bonds,
with the values of B2 (`PARAMETERS.b2`). `K = (p - 1) + 2p + 2p` (`p = 4`: `n = 256`,
`K = 19`); the bonds are blocks of size `D = 16`.
"""
b5b(p::Integer) = _transmon_chain(p, 4)

# B2(b) and B5(b): a chain of p sites of dimension d, in this term order (the layouts and the stored
# B4/B5 results depend on it): N_a, K_a on every site (drift), the exchange on the bonds (drift), then D_x, D_y on
# every site (controls u_{2a-1}, u_{2a}); the values of B2 (PARAMETERS.b2)
function _transmon_chain(p::Integer, d::Integer)
    P = PARAMETERS.b2
    a = _lower(d)
    Dx, Dy = _drives(d)
    terms = Term[]
    for s in 1:p
        push!(terms, Term([s], _number(d), true), Term([s], _kerr(d), true))
    end
    for s in 1:p-1
        push!(terms, Term([s, s + 1], kron(a', a) + kron(a, a'), true))
    end
    for s in 1:p
        push!(terms, Term([s], Dx, false), Term([s], Dy, false))
    end
    drift = vcat(repeat([P.Delta, P.eta], p), fill(P.J, p - 1))
    return quHamiltonian(fill(d, p), terms, (u, v) -> vcat(drift .+ zero(eltype(u)), u[1:2p]), 2p, 0)
end

"""
    b2c()

B2(c): a transmon (`d = 4`, site 1) and a cavity (`d = 12`, site 2). Drift: `N_1` (`Δ_t`),
`a'a'aa` (`η_t`), `N_2` (`Δ_c`, kept with coefficient 0 in a frame resonant with the cavity),
`N_1 N_2` (dispersive `χ`, on both sites, diagonal); controls: the transmon drives.
"""
function b2c()
    P = PARAMETERS.b2
    Dx, Dy = _drives(4)
    terms = Term[Term([1], _number(4), true), Term([1], _kerr(4), true), Term([2], _number(12), true),
                 Term([1, 2], kron(_number(4), _number(12)), true), Term([1], Dx, false), Term([1], Dy, false)]
    return quHamiltonian([4, 12], terms, (u, v) -> [P.Delta_t + zero(eltype(u)), P.eta_t, P.Delta_c, P.chi, u[1], u[2]], 2, 0)
end

"""
    reachable_target(model; N, tf, seed = 1, form = :smooth, amplitude = 0.5, substeps = 4, kwargs...) -> (V, Ustar)

A reachable gate for the benchmark solves: the propagator
`V = q_N` of random admissible controls `Ustar`, all columns, by the package's propagator
at `substeps` substeps per interval (BM4, the selected layout; `kwargs` go to `propagate`,
e.g. `device = :gpu`). With `substeps = 4` the splitting error of `V` is far below the
`refine_tol` of the solves, so `g = 0` is attainable up to it.

- `form = :smooth` (default): controls of the form of the solver's start
  (`initial_guess`: three low-frequency sinusoids per component, amplitude a third of the
  box `|u_i| ≤ 1`) with the seed `seed`, so that the target is reachable from a start of the
  same family (a different seed);
- `form = :noise`: uniform in `[-amplitude, amplitude]` independently on every interval (the
  B4 gate solves did not move from such targets, 0.878 to 0.837 in 3000 iterations).
"""
function reachable_target(model::quHamiltonian; N::Integer, tf::Real, seed::Integer = 1, form::Symbol = :smooth,
                          amplitude::Real = 0.5, substeps::Integer = 4, kwargs...)
    prob = quProblem(model; N, tf, g = (v, Q) -> 0.0, ulo = fill(-1.0, model.m), uup = fill(1.0, model.m))
    if form === :smooth
        Ustar = initial_guess(prob; seed)[1]
    elseif form === :noise
        rng = Random.Xoshiro(seed)
        Ustar = amplitude .* (2 .* rand(rng, model.m, N) .- 1)
    else
        throw(ArgumentError("form must be :smooth or :noise, got :$form"))
    end
    r = propagate(prob, Ustar, zeros(model.q); substeps, kwargs...)
    return Matrix{ComplexF64}(Array(r.qN)), Ustar
end

end # module
