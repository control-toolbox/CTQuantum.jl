# The benchmark problems, used by run.jl.
#
# A case is a model of quOC.Benchmarks and its size: B4_p6, B5a_p4, B5b_p4, B2b_p3, B2c, ... The problem is to
# reach a gate V (or the transfer of its first column) that some controls within the bounds do reach.
# V is the exact flow of the smooth controls of target_controls.tsv; N = 1000 intervals, t_f = 50, |u_i| ≤ 1; the start is
# initial_guess with seed 1 unless another seed is given.
using quOC, LinearAlgebra, Serialization, SHA
using quOC: quProblem, GateFunctional, StateTransfer, solve_problem
import quOC.Benchmarks as B
include("target_controls.jl")

const N, TF = 1000, 50.0

# the model of a case, its name in the dataset and its size p (nothing for B2(c))
function case_model(case)
    case == "B2c" && return B.b2c(), "B2(c)", nothing
    m = match(r"^(B4|B5a|B5b|B2b)_p(\d+)$", case)
    m === nothing && error("unknown case $case: B4_p<p>, B5a_p<p>, B5b_p<p>, B2b_p<p> or B2c")
    p = parse(Int, m[2])
    f, name = Dict("B4" => (B.b4, "B4"), "B5a" => (B.b5a, "B5(a)"), "B5b" => (B.b5b, "B5(b)"), "B2b" => (B.b2b, "B2(b)"))[m[1]]
    return f(p), name, p
end

# The target. Computed again on another machine or with another number of threads, it moves by 1e-12 to 1e-10, and the
# path of the solver moves with it. To repeat a stored run exactly, set QUOC_TARGETS to the folder of the stored targets
# (<case>/V.jls, checked against targets.sha256); otherwise the target is computed. Returns V and where it comes from.
function target(case, prob)
    store = get(ENV, "QUOC_TARGETS", "")
    isempty(store) && return quOC.propagate_exact(prob, target_controls(prob.model.m, N), Float64[]).qN, "computed"
    sums = Dict(reverse.(split.(readlines(joinpath(@__DIR__, "targets.sha256")))))
    key = "$case/V.jls"
    haskey(sums, key) || error("$case has no stored target (targets.sha256): unset QUOC_TARGETS to compute it")
    file = joinpath(store, key)
    bytes2hex(open(sha256, file)) == sums[key] || error("$file is not the stored target (targets.sha256)")
    return deserialize(file).V, "stored"
end

function load_case(case)
    model, name, p = case_model(case)
    box = (; ulo = fill(-1.0, model.m), uup = fill(1.0, model.m))
    prob0 = quProblem(model; N, tf = TF, g = (v, Q) -> 0.0, box...)
    V, origin = target(case, prob0)
    return (; model, name, p, n = quOC.dimension(model), box, prob0, V, origin)
end

# the infidelity of the controls U by the exact flow: every result is checked with it
function exact_infidelity(c, U, problem = "gate")
    Q = quOC.propagate_exact(c.prob0, U, Float64[]).qN
    return problem == "gate" ? 1 - abs2(dot(c.V, Q)) / c.n^2 : 1 - abs2(dot(c.V[:, 1], Q[:, 1]))
end
