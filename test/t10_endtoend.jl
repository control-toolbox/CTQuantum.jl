# T10 and T11 (d), slow group: end-to-end solves with MadNLP
# and Ipopt on the problems of the tuning study: B0 and B1 problem (a) with disks (a gate
# on B0, a state transfer and the full gate on B1) and B0 problem (b) (minimum time), with
# the default layout and with the best layout with L ≥ 2 forced.
# Criteria: both solvers converge at tol = 1e-8 (the converged status, not `acceptable`,
# T11 (d)); the objectives agree (relative 1e-6, absolute 1e-6 when they vanish); disk
# violations ≤ 1e-8; the verification discrepancy Δ ≤ refine_tol; the violation of the
# point constraints under the exact model ≤ tol + Δ. Iteration counts depend on rounding
# and are reported, not asserted.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, PointCondition, GateFunctional, StateTransfer, solve_problem, analyze_layers
import Main.TestModels as B

const Ω_T10 = 1.0
disk_T10 = (u, v) -> [u[1]^2 + u[2]^2]

function reachable_T10(model, N, tf; seed = 3)
    Ustar = (Ω_T10 / 2) .* (2 .* rand(Xoshiro(seed), model.m, N) .- 1)
    return propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Ustar, Float64[]).qN
end

function t10_problem(name)
    N, tf = 20, 10.0
    box = (; c = disk_T10, clo = [-Inf], cup = [Ω_T10^2], ulo = [-Ω_T10, -Ω_T10], uup = [Ω_T10, Ω_T10])
    if name == "B0 gate"
        m = B.b0()
        return quProblem(m; N, tf, g = GateFunctional(reachable_T10(m, N, tf)), box...)
    elseif name == "B1 transfer"
        m = B.b1()
        return quProblem(m; N, tf, g = StateTransfer(reachable_T10(m, N, tf)[:, [1]]), columns = [1], box...)
    elseif name == "B1 gate"
        m = B.b1()
        return quProblem(m; N, tf, g = GateFunctional(reachable_T10(m, N, tf)), box...)
    elseif name == "B0 minimum time"
        F = GateFunctional(reachable_T10(B.b0(), N, 8.0))
        return quProblem(B.time_scaled(B.b0()); N, tf = 1.0, g = (v, Q) -> v[1],
                        points = [PointCondition(1.0, F, [0.0], [1e-3])], box..., vlo = [0.5], vup = [20.0])
    end
    error(name)
end

@testset "T10 ($name, $label)" for name in ("B0 gate", "B1 transfer", "B1 gate", "B0 minimum time"),
        (label, layout) in (("default layout", :auto), ("best L ≥ 2", :L2))
    prob = t10_problem(name)
    lay = layout === :L2 ? best_L2(analyze_layers(prob.model; ncol = size(CTQuantum.initial_states(prob), 2))) : :auto
    rs = Dict(solver => solve_problem(prob; solver, layout = lay, threaded = false) for solver in (:madnlp, :ipopt))
    for (solver, r) in rs
        # every case converges, Ipopt on minimum time with L >= 2 included
        @test r.converged && r.status === :converged                 # T11 (d): not `acceptable`
        @test maximum(r.c) <= Ω_T10^2 + 1e-8                         # disks
        @test r.verification.Δ <= 1e-8                               # verify
        # the split solution meets the bounds of the point constraints to tol, the exact model differs by Δ
        @test r.verification.violation <= 1e-8 + r.verification.Δ + 1e-12
        @info "T10 $name, $label, $solver" status = r.status iterations = r.iterations total = r.total_iterations g = r.g substeps = r.substeps Δ = r.verification.Δ passes = r.passes time = round(r.timings[:optimisation]; digits = 1)
    end
    gm, gi = rs[:madnlp].g, rs[:ipopt].g
    @test abs(gm - gi) <= 1e-6 * max(1.0, abs(gm))
end

# "same objective" on a problem whose optimum is not zero. A target of B0
# reached by controls of amplitude 0.5, out of reach of the box |u_i| ≤ 0.02: both solvers
# converge to the same positive infidelity (relative 1e-6; g = 0.076). Both converged at
# tol = 1e-8 still differ by about 5e-8 in g (absolute, measured with the box 0.1 and 0.02,
# on the exact dense layout), so the relative criterion of T10 is meaningful for g of a few
# percent and more. A random unitary target gives g near 0.97 on a flat
# landscape, where Ipopt does not converge in 3000 iterations.
@testset "T10, a nonzero optimum (B0, unreachable target)" begin
    m = B.b0()
    prob = quProblem(m; N = 10, tf = 5.0, g = GateFunctional(reachable_T10(m, 10, 5.0; seed = 401)), ulo = [-0.02, -0.02], uup = [0.02, 0.02])
    rs = Dict(solver => solve_problem(prob; solver, threaded = false) for solver in (:madnlp, :ipopt))
    for (solver, r) in rs
        @test r.converged && r.refined === true
        @info "T10 nonzero optimum, $solver" g = r.g iterations = r.iterations substeps = r.substeps
    end
    gm, gi = rs[:madnlp].g, rs[:ipopt].g
    @test gm > 1e-2
    @test abs(gm - gi) <= 1e-6 * gm
end

# B3 end to end, with variables (the detuning v_1 in a drift term, the free
# phase v_2 of the target in a user cost), `vscale` and a constraint h on v
@testset "T10, B3 (c) end to end (variables, vscale, h)" begin
    m = B.b3(:c)
    N, tf = 20, 10.0
    Ustar = (Ω_T10 / 2) .* (2 .* rand(Xoshiro(402), m.m, N) .- 1)
    V0 = propagate_exact(quProblem(m; N, tf, g = (v, Q) -> 0.0, vlo = [-1.0, -1.0], vup = [1.0, 1.0]), Ustar, [0.05, 0.0]).qN * cis(0.3)
    n = size(V0, 1)
    g = (v, Q) -> 1 - real(cis(v[2]) * dot(V0, Q)) / n
    prob = quProblem(m; N, tf, g, c = disk_T10, clo = [-Inf], cup = [Ω_T10^2], ulo = [-Ω_T10, -Ω_T10], uup = [Ω_T10, Ω_T10],
                    vlo = [-0.2, -π], vup = [0.2, π], h = v -> [v[1]^2], hlo = [0.0], hup = [0.04])
    rs = Dict(solver => solve_problem(prob; solver, vscale = [0.1, 1.0], threaded = false) for solver in (:madnlp, :ipopt))
    for (solver, r) in rs
        @test r.converged && r.refined === true
        @test r.g <= 1e-6 && maximum(r.c) <= Ω_T10^2 + 1e-8 && r.h[1] <= 0.04 + 1e-8
        @info "T10 B3 (c), $solver" g = r.g v = r.v iterations = r.iterations substeps = r.substeps
    end
    @test abs(rs[:madnlp].g - rs[:ipopt].g) <= 1e-6
end
