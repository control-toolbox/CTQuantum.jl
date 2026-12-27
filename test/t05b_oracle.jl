# The derivatives against an oracle that shares no code with the package (fast group). The oracle builds each class
# C_l(u_j, v) as a dense n × n matrix from the terms of the class (`dense_embed`, the basis order),
# applies the step as unmerged sweeps (C_1 outermost, C_L innermost; BM4, the default, BM6 and the triple
# jump), with a generic exponential, and is differentiated by ForwardDiff. It takes from the package only the model
# and the list of terms of each class. Model: mixed dimensions (3, 2, 2), a variable in a drift coefficient and in
# a control coefficient, a two-site control term, a diagonal control term. Relative error ≤ 1e-10 (T5 at 1e-8).

using Test, LinearAlgebra, Random
using CTQuantum: quHamiltonian, Term, quProblem, Propagator, propagate!, gradients, GateFunctional, value_and_seed!, analyze_layers
import ForwardDiff

function oracle_model()
    rng = Xoshiro(501)
    dims = [3, 2, 2]
    Zs = ComplexF64[1 0; 0 -1]
    terms = [Term([1, 2], rand_hermitian(rng, 6), true),        # drift, two sites
             Term([3], rand_hermitian(rng, 2), true),           # drift, scaled by v[1]
             Term([1], rand_hermitian(rng, 3), false),          # control
             Term([2, 3], rand_hermitian(rng, 4), false),       # two-site control
             Term([2], Zs, false)]                              # diagonal control
    coef = (u, v) -> [one(eltype(v)), v[1], u[1], u[2] * (1 + v[1]^2), u[1] * u[2]]
    return quHamiltonian(dims, terms, coef, 2, 1)
end

# exp(-i t H) by scaling and squaring of a Taylor series, generic (dual numbers pass)
function oracle_exp(H, t)
    A = -im * t * H
    s = max(0, ceil(Int, log2(max(opnorm(ForwardDiff.value.(real.(A)), 1) + opnorm(ForwardDiff.value.(imag.(A)), 1), 1e-300))) + 1)
    X = A / 2^s
    E = Matrix{eltype(X)}(I, size(X)...)
    term = copy(E)
    for i in 1:24
        term = term * X / i
        E = E + term
    end
    for _ in 1:s
        E = E * E
    end
    return E
end

# the pairs (α_i, β_i) of forward and backward sweeps, written here from the published
# coefficients, independently of the package: Blanes-Moan order 4 (the default)
# and order 6 (two-operator form a_1 b_1 a_2 ..., Ostmeyer 2023, arXiv:2211.02691) and the
# triple jump (Strang substeps c_i, the pairs (c_i/2, c_i/2))
function oracle_pairs(comp)
    if comp === :yoshida
        c1 = 1 / (2 - cbrt(2.0))
        c = [c1, 1 - 2c1, c1]
        return c ./ 2, c ./ 2
    end
    a, b = comp === :bm6 ?
        ([0.0502627644003922, 0.413514300428344, 0.0450798897943977, -0.188054853819569, 0.54196067845078],
         [0.148816447901042, -0.132385865767784, 0.067307604692185, 0.432666402578175]) :
        ([0.07920369643119569, 0.353172906049774, -0.0420650803577195], [0.209515106613362, -0.143851773179818])   # BM4
    a = vcat(a, 1 - 2sum(a), reverse(a))
    b = vcat(b, 0.5 - sum(b), 0.5 - sum(b), reverse(b))
    α, β = zeros(length(b)), zeros(length(b))
    α[1] = a[1]
    for i in eachindex(b)
        β[i] = b[i] - α[i]
        i < length(b) && (α[i+1] = a[i+1] - β[i])
    end
    return α, β
end

# the step as unmerged sweeps: for each pair, C_1 .. C_L at α h, then C_L .. C_1 at β h
function oracle_qN(model, classterms, U, v, h, E; comp = :bm4)
    α, β = oracle_pairs(comp)
    L = length(classterms)
    T = promote_type(eltype(U), eltype(v))
    Q = Matrix{Complex{T}}(E)
    for j in axes(U, 2)
        a = model.coef(U[:, j], v)
        C = [sum(a[k] * dense_embed(model.dims, model.terms[k].sites, model.terms[k].mat) for k in ks) for ks in classterms]
        for i in eachindex(α)
            for l in 1:L
                Q = oracle_exp(C[l], α[i] * h) * Q
            end
            for l in L:-1:1
                Q = oracle_exp(C[l], β[i] * h) * Q
            end
        end
    end
    return Q
end

@testset "gradient against an independent split oracle (mixed dimensions, $label, $comp)" for (label, layout) in
        (("best L ≥ 2", :L2), ("standard", :standard)), comp in (:bm4, :bm6, :yoshida)
    model = oracle_model()
    n = 12
    N, tf = 4, 2.0
    V = rand_unitary(Xoshiro(502), n)
    prob = quProblem(model; N, tf, g = GateFunctional(V))
    lay = layout === :L2 ? best_L2(analyze_layers(model)) : layout
    P = Propagator(prob; substeps = 1, layout = lay, threaded = false, composition = comp)
    gl = P.layout
    gl.L >= 2 || error("the oracle is for split layouts")
    classterms = [vcat(reduce(vcat, [gl.blocks[i].terms for i in gl.class_blocks[l]]; init = Int[]),
                       gl.dterms[gl.class_diag[l]]) for l in 1:gl.L]
    rng = Xoshiro(503)
    U = 0.8 .* (2 .* rand(rng, model.m, N) .- 1)
    v = [0.7]
    h = tf / N
    E = Matrix{ComplexF64}(I, n, n)
    # the states
    qN = propagate!(P, U, v).qN
    qo = oracle_qN(model, classterms, U, v, h, E; comp)
    @test norm(qN - qo) / norm(qo) <= 1e-13
    # the derivative of g with respect to (u, v)
    f(x) = GateFunctional(V)(nothing, oracle_qN(model, classterms, reshape(x[1:end-1], model.m, N), x[end:end], h, E; comp))
    go = ForwardDiff.gradient(f, vcat(vec(U), v))
    Λ = similar(qN)
    value_and_seed!(Λ, GateFunctional(V), v, qN)
    gu, gv, _ = gradients(P, U, v, [Λ], [N])
    gp = vcat(vec(gu[1]), gv[1])
    err = norm(gp - go) / norm(go)
    @test err <= 1e-10
    @info "oracle gradient ($label, $comp)" L = gl.L state = norm(qN - qo) / norm(qo) gradient = err
end
