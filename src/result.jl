# The verification and the result.

using LinearAlgebra

"""
    verification(prob, u, v; substeps, exact = false, notes = nothing, kwargs...) -> NamedTuple

The verification at `(u, v)`, with the split propagator of `substeps`
substeps (the other keywords go to `Propagator`) against a reference:

- by default (`reference = :refinement`), the same controls with `2s` substeps on the propagator of the model (on the
  device with `device = :gpu`; on the CPU if its tables do not fit there, which a line in `notes` says), and the states extrapolated from `s` and `2s` at the order `p` of the composition
  (Richardson): `q = q_{2s} + (q_{2s} - q_s)/(2^p - 1)`, brought back to orthonormal columns by Newton-Schulz steps (one when the two are close).
  The reference values are those of `q`. The states are extrapolated, not the values: a solve brings the cost of the
  model to its minimum, where the error of the cost is not of order `p` (for an infidelity near 0 it is quadratic in the
  error of the state), and extrapolated values then underestimate `Δ`. It is an estimate, not a bound, good down to the
  rounding errors (a `Δ` of about `1e-11`);
- with `exact = true` (`reference = :dense`), the exact propagator (`propagate_exact`), dense on the CPU: slow for a
  large `n`.

The report:

- `δ`: the propagator error `min_φ ‖q_N^split - e^{iφ} q_N^ref‖_F / √ncol`, at
  `φ = arg Tr((q_N^ref)' q_N^split)`;
- `g_exact` and `d_exact` (one vector per point constraint), the values of the
  reference, and `g_model`, `d_model` under the split propagator;
- `Δ = max(|Δg|, max_i ‖Δd_i‖_∞)`, the discrepancy between model and reference values;
- `violation`: the largest violation of the bounds of the point constraints
  under the reference (`0` when all hold);
- `reference` (`:refinement` or `:dense`), `reference_substeps` (`2s` for
  `:refinement`, `0` for `:dense`) and `time`, the wall time of the verification in
  seconds.
"""
function verification(prob::quProblem, u, v; substeps::Integer, exact::Bool = false, notes = nothing, kwargs...)
    P = Propagator(prob; substeps, kwargs...)
    return verification(P, u, v; exact, notes)
end

function verification(P::Propagator, u, v; exact::Bool = false, notes = nothing)
    t0 = time()
    prob = P.prob
    rs = propagate!(P, u, v)
    qs = _to_host(rs.qN)                               # device = :gpu: q_N comes down once per pass
    gs = prob.g(v, qs)
    if exact
        reference, s2 = :dense, 0
        re = propagate_exact(prob, u, v)
        qe = re.qN
        ds = _point_values(prob, v, i -> _to_host(rs.qj[i]))
        de = _point_values(prob, v, i -> re.qj[i])
    else
        # s against 2s on the propagator of the model, extrapolated at order p
        reference, s2 = :refinement, 2 * P.layout.s
        k = 2.0^composition_order(P.layout.composition)
        r2 = try
            propagate!(with_substeps(P, s2), u, v)
        catch e
            _out_of_device_memory(e) || rethrow()
            notes === nothing || push!(notes, "the check of the substeps does not fit on the GPU and was run on the CPU, where it " *
                                              "takes longer: $(first(sprint(showerror, e), 400))")
            propagate!(with_substeps(P, s2; device = :cpu), u, v)
        end
        qe = _extrapolated(qs, _to_host(r2.qN), k)
        ds = _point_values(prob, v, i -> _to_host(rs.qj[i]))
        de = _point_values(prob, v, i -> _extrapolated(_to_host(rs.qj[i]), _to_host(r2.qj[i]), k))
    end
    ge = prob.g(v, qe)
    φ = angle(tr(qe' * qs))
    δ = norm(qs - cis(φ) * qe) / sqrt(size(qs, 2))
    return (δ = δ, g_model = gs, g_exact = ge, d_model = ds, d_exact = de, Δ = _discrepancy(gs, ge, ds, de),
            violation = _violation(prob, de), reference = reference, reference_substeps = s2, time = time() - t0)
end

# the states of s and 2s substeps extrapolated, then Newton-Schulz steps to columns as orthonormal as the initial ones: one
# when the two states are close; more when s is too small for the extrapolation to mean much. They converge, since the
# singular values are at most 1 + 2/(k - 1) ≤ 5/3 < √3 and at least 1 - 2/(k - 1) > 0 (k ≥ 4)
function _extrapolated(q1, q2, k)
    q = q2 .+ (q2 .- q1) ./ (k - 1)
    for _ in 1:30
        E = q' * q - I
        q = q * (2I - E) ./ 2
        norm(E) <= 1e-8 && break                       # the step leaves the square of it
    end
    return q
end
# the values of the point constraints, for the states `q(i)`; their largest violation; the discrepancy Δ
_point_values(prob, v, q) = [collect(Float64, point_values(pt.d, v, q(i))) for (i, pt) in enumerate(prob.points)]
_violation(prob, d) = maximum((max(pt.lo[k] - x, x - pt.up[k], 0.0) for (pt, di) in zip(prob.points, d) for (k, x) in enumerate(di)); init = 0.0)
_discrepancy(g, ge, d, de) = max(abs(g - ge), maximum((abs(x - y) for (a, b) in zip(d, de) for (x, y) in zip(a, b)); init = 0.0))

# the option exact_check: the values of the result `r` against those of the exact propagation of its controls
function _exact_report(prob::quProblem, r)
    t0 = time()
    re = propagate_exact(prob, r.u, r.v)
    ge, de = prob.g(r.v, re.qN), _point_values(prob, r.v, i -> re.qj[i])
    return (g_model = r.g, g_exact = ge, d_model = r.d, d_exact = de, Δ = _discrepancy(r.g, ge, r.d, de),
            violation = _violation(prob, de), time = time() - t0)
end

"""
    ResolvedOptions

The options of a solve as resolved, with the rule behind each choice: the value of `autotune`, and
`infos(sol)[:options]` after a solve. Read it as a `NamedTuple` (`a.barrier`, `a[:barrier]`, `keys(a)`, `pairs(a)`, `a.rules.barrier`;
`NamedTuple(a)` converts). It is displayed as a table: the options chosen by a rule and those that differ from their
default. The options of the device that is not used are left out.
"""
struct ResolvedOptions
    values::NamedTuple
end
Base.NamedTuple(a::ResolvedOptions) = getfield(a, :values)
Base.getproperty(a::ResolvedOptions, k::Symbol) = getproperty(NamedTuple(a), k)
Base.propertynames(a::ResolvedOptions) = keys(a)
for f in (:keys, :values, :pairs, :length, :iterate)
    @eval Base.$f(a::ResolvedOptions) = $f(NamedTuple(a))
end
Base.iterate(a::ResolvedOptions, state) = iterate(NamedTuple(a), state)
Base.merge(a::ResolvedOptions, b::NamedTuple...) = merge(NamedTuple(a), b...)
Base.merge(a::NamedTuple, b::ResolvedOptions) = merge(a, NamedTuple(b))          # also f(; a...)
Base.getindex(a::ResolvedOptions, k) = NamedTuple(a)[k]
Base.haskey(a::ResolvedOptions, k) = haskey(NamedTuple(a), k)
Base.get(a::ResolvedOptions, k, default) = get(NamedTuple(a), k, default)
Base.:(==)(a::ResolvedOptions, b::ResolvedOptions) = NamedTuple(a) == NamedTuple(b)
Base.hash(a::ResolvedOptions, h::UInt) = hash(NamedTuple(a), hash(:ResolvedOptions, h))

Base.show(io::IO, a::ResolvedOptions) = print(io, "ResolvedOptions(", length(OPTION_SPECS), " options)")
function Base.show(io::IO, ::MIME"text/plain", a::ResolvedOptions)
    gpu = a.device === :gpu
    print(io, "CTQuantum options: n = ", a.n, ", ", a.ncol, a.ncol == 1 ? " column" : " columns", ", device ", repr(a.device),
          gpu ? "" : ", $(a.column_blocks) block(s) of columns")
    rows = NTuple{3,String}[]
    for s in OPTION_SPECS
        x, rule = a[s.name], get(a.rules, s.name, nothing)
        default = s.name === :functional_backend ? sprint(show, s.default) : s.default
        rule === nothing && isequal(x, default) && continue
        s.name === :device || (s.group == "device/kernels" && (gpu ? s.name === :threaded : s.name !== :threaded)) && continue
        str = x isa NamedTuple ? join(("$k = $v" for (k, v) in pairs(x)), ", ") : repr(x)
        push!(rows, (string(s.name), str, something(rule, "given")))
    end
    # the forward kernel is not an option: the kernel that ran, and its rule
    gpu && push!(rows, ("forward_kernel", repr(a.forward_kernel), a.rules.forward_kernel))
    w = [maximum(r -> textwidth(r[i]), rows) for i in 1:2]
    for r in rows
        print(io, "\n  ", rpad(r[1], w[1]), "  ", rpad(r[2], w[2]), "  ", r[3])
    end
    print(io, "\nThe other options have their default value; option_table() describes them all.")
end

"""
    SolveResult

The result of `solve_problem`, internal: `solve` gives a `Solution` of OptimalControlModels built from it (solution.jl).

- `t`: the `N + 1` instants of the grid, in the time of the model, also with a free final time;
- `u` (`m × N`), `v`: the solution; `u[:, j]` is the control on `[t[j], t[j+1]]`;
- `g`: the cost, with the sign of the model, also when it is maximised;
- `constraints`: the values of the constraints, by label: a matrix with `N` columns for a constraint on the control at
  all times, a vector otherwise. The bounds on `u` and `v` are not in it;
- `c` (`n_c × N`), `d` (one vector per constraint on the state), `h`: the same values in the order of the model: the
  constraints on the control, on the state at an instant, on the variable. All are computed with the split propagator
  and the final `substeps`;
- `verification`: the report at the solution (`nothing` with `verify =
  false`); `exact_check`: that of the exact propagation (`nothing` without the option `exact_check`);
- `substeps`: the number of substeps of the last solve; `history`: one entry per
  solve of the `:auto` loop (`substeps`, `status`, `iterations`, `Δ`, `retried`, `lbfgs_resets`: the number of
  effective resets of MadNLP's L-BFGS diagonal by `lbfgs_reset`, `nothing` with Ipopt or `lbfgs_reset = :none`),
  after one entry per probe of `multistart` (`probe`, `status`, `iterations`, `g`); when the retry ran, the first entry
  says which attempt was kept (`retry`, `kept`, `g`, `status`);
- `status`: `:converged` when the solver met `tol` (MadNLP `SOLVE_SUCCEEDED`,
  Ipopt `:first_order`), else what it reported (`:max_iter`, `:acceptable`,
  ...); `converged` is `status === :converged`, unless `substeps = :auto` ends with `Δ > refine_tol` (see `refined`);
  it says nothing of the value of `g` (a local minimum converges too); `solver_status` is the solver's own status. With `g_target`:
  `:target` when the target is reached, by `verification.g_exact` (by `g` with `verify = false`), and `converged`
  is then `true` (unless `substeps = :auto` ends with `Δ > refine_tol`, see `refined`); `:target_missed` when the solver converged above the target, or only the model is at
  the target;
- `iterations` (of the last solve, and `total_iterations`), `optimality` (the dual
  infeasibility reported by the solver), `primal_infeasibility`;
- `multipliers`: `(y, zL, zU)`, the multipliers of the rows and of the bounds, as
  the solver returns them: for the scaled variables `x = (u/κ_u, v/κ_v)`, so
  a bound multiplier of `u_i` is `zL/κ_u` in the units of `u`. For a cost to maximise, they are those of the
  minimisation of its opposite;
- `active_path`: the number of rows of `c` at their upper or lower bound (within
  `1e-6`);
- `timings`, in seconds, summed over the stages and the attempts: `layers` (the analysis of the layers and the
  construction of the propagators), `optimisation` (the solver, its passes included), `check` (the verification, which
  decides on the refinement and on the stop) and `total`, the sum of the three: the time of the solve. Apart from this sum, `forward` and
  `backward`, the passes, a part of `optimisation`, and `exact_check`, with that option only;
- `counters`: the NLPModels counters of the last model, and `passes`, the passes
  over the loop;
- `refined`: `Δ ≤ refine_tol` at the end (`nothing` without `verify`). With
  `substeps = :auto`, a loop that stops at `max_doublings` with `Δ > refine_tol`
  warns and has `refined = false` and `converged = false`, whatever the solver
  reports; its solver status stays in `status` and `solver_status`.
  With a fixed integer `substeps`, `Δ > refine_tol` warns and gives `refined =
  false`, and `converged` follows the solver;
- `drift`: the largest `‖Q - E‖_F` and `‖Q - q_{j_i}‖_F` over the backward
  passes of the solve;
- `analysis`: the layer analysis of the last propagator, and `layout`,
  a description of the selected layout;
- `options`: the options as resolved, a `ResolvedOptions` (read as a `NamedTuple`) with one entry per option of
  `SolveOptions`, every `:auto` replaced by what was chosen (the final `substeps`, the layout `(candidate, L,
  family)`, `threaded`, the backward kernel that ran, MadNLP's linear solver, barrier, `mu_init` and
  `init_value` of the stage returned, the GPU threads launched, `retry` where it applies), then `n`, `ncol`,
  `column_blocks`, `forward_kernel` (the one that ran), `forward_rows`, `backward_shape`, `gpu_device`, `gpu_internal` (on a
  GPU, the settings of the kernels that are not options, else `nothing`), and `rules`, the rule behind each choice (`"given"` for an option the caller set). The same as `autotune` gives
  before the solve, for its first stage.
"""
struct SolveResult
    t::Vector{Float64}
    u::Matrix{Float64}
    v::Vector{Float64}
    g::Float64
    constraints::Dict{Symbol,Array{Float64}}
    c::Matrix{Float64}
    d::Vector{Vector{Float64}}
    h::Vector{Float64}
    verification::Any
    exact_check::Any
    substeps::Int
    history::Vector{NamedTuple}
    status::Symbol
    converged::Bool
    solver_status::Any
    iterations::Int
    total_iterations::Int
    optimality::Float64
    primal_infeasibility::Float64
    multipliers::NamedTuple
    active_path::Int
    timings::Dict{Symbol,Float64}
    counters::Any
    passes::Dict{Symbol,Int}
    refined::Union{Bool,Nothing}
    drift::Float64
    analysis::Any
    layout::String
    options::ResolvedOptions
end

function Base.show(io::IO, ::MIME"text/plain", r::SolveResult)
    println(io, "CTQuantum result: status ", r.status, " (", r.solver_status, "), ", r.iterations, " iterations, s = ", r.substeps)
    println(io, "  objective g = ", r.g, ", optimality ", r.optimality, ", primal infeasibility ", r.primal_infeasibility)
    r.verification === nothing ||
        println(io, "  verification (", r.verification.reference, "): δ = ", r.verification.δ, ", Δ = ", r.verification.Δ,
                ", violation ", r.verification.violation, ", ", round(r.verification.time; digits = 2), " s")
    r.exact_check === nothing ||
        println(io, "  exact check: g = ", r.exact_check.g_exact, ", Δ = ", r.exact_check.Δ, ", violation ", r.exact_check.violation,
                ", ", round(r.exact_check.time; digits = 2), " s")
    r.refined === false && println(io, "  refinement: Δ above refine_tol (not refined)")
    println(io, "  layout: ", r.layout, ", drift ", r.drift)
    haskey(r.options, :forward_kernel) &&
        println(io, "  kernels: forward ", r.options.forward_kernel, ", backward ", r.options.backward_kernel,
                ", threaded ", r.options.threaded, " (SolveResult.options)")
    print(io, "  passes ", r.passes, ", time ", round(r.timings[:total]; digits = 2), " s")
end
