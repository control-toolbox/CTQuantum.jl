# The verification and the stall rule of stall_window, against planted
# errors that the rest of the suite did not detect: δ without the minimisation over the
# global phase, no Richardson extrapolation of the reference by refinement, and the floor
# 1e-6 of the stall rule removed.

using Test, LinearAlgebra, Random
using CTQuantum: quProblem, Propagator, GateFunctional, analyze_layers, propagate_exact
import Main.TestModels as B

# δ = min_φ ‖q_split - e^{iφ} q_exact‖_F / sqrt(n_col). A propagator whose initial
# states are those of the problem times a global phase e^{iθ} (its field E; the exact
# reference starts from the problem's own): q_split = e^{iθ} q_exact up to the splitting
# error, so the minimum over φ gives the δ of the unshifted propagator (at rounding level
# on the dense layout of B0), while ‖q_split - q_exact‖ is of order 1.
@testset "δ is minimised over the global phase" begin
    m = B.b0()
    N, tf, θ = 4, 2.0, 0.9
    prob = quProblem(m; N, tf, g = (v, Q) -> 0.0)
    U = 0.3 .* randn(Xoshiro(151), m.m, N)
    P0 = Propagator(prob; substeps = 1, layout = :dense)
    P = Propagator(prob; substeps = 1, layout = :dense)                # its own buffers
    P.E .= cis(θ) .* P.E
    qs = CTQuantum.propagate!(P, U, Float64[]).qN
    qe = propagate_exact(prob, U, Float64[]).qN
    @test qs ≈ cis(θ) * qe rtol = 1e-13                                # the split state carries the phase
    @test norm(qs - qe) / sqrt(size(qs, 2)) > 0.5
    r = CTQuantum.verification(P, U, Float64[]; exact = true)
    @test r.reference === :dense
    @test r.δ <= 1e-13
    @test r.δ ≈ CTQuantum.verification(P0, U, Float64[]; exact = true).δ atol = 1e-14
end

# Refinement: the reference value is that of the states extrapolated from s and 2s substeps at the order p of
# the composition, q_2 + (q_2 - q_s)/(2^p - 1).
# On B0 with the best L ≥ 2 layout at s = 1 (BM4, p = 4), in the asymptotic regime (the
# error of g falls by 16.1 from s = 1 to 2), against the dense exact value: the error of the
# extrapolated value is below 5 percent of that of g_2 alone (measured: 0.5 percent), and
# the discrepancy Δ agrees with the dense one to 1 percent (g_2 alone: 6 percent off).
@testset "the reference by refinement is extrapolated" begin
    m = B.b0()
    N, tf = 20, 4.0
    rng = Xoshiro(152)
    V = propagate_exact(quProblem(m; N, tf, g = (v, Q) -> 0.0), 0.5 .* randn(rng, m.m, N), Float64[]).qN
    prob = quProblem(m; N, tf, g = GateFunctional(V))
    U = randn(rng, m.m, N)
    lay = best_L2(analyze_layers(m))
    rd = CTQuantum.verification(prob, U, Float64[]; substeps = 1, layout = lay, exact = true)
    rr = CTQuantum.verification(prob, U, Float64[]; substeps = 1, layout = lay)
    @test rd.reference === :dense && rr.reference === :refinement && rr.reference_substeps == 2
    @test rr.g_model == rd.g_model
    P2 = Propagator(prob; substeps = 2, layout = lay)
    g2 = prob.g(Float64[], CTQuantum.propagate!(P2, U, Float64[]).qN)
    e2 = abs(g2 - rd.g_exact)                                          # error of the unextrapolated value
    @test e2 > 1e-10                                                   # the splitting error is resolved (measured 2.7e-9)
    @test abs(rr.g_exact - rd.g_exact) <= 0.05 * e2                    # measured 0.005 e2; without extrapolation e2
    @test isapprox(rr.Δ, rd.Δ; rtol = 2e-2)                            # measured within 1 percent; without, 6 percent off
    @info "refinement" Δ_dense = rd.Δ Δ_refinement = rr.Δ error_g2 = e2 error_extrapolated = abs(rr.g_exact - rd.g_exact)
end

# At the end of a solve the cost of the model is close to 0 (an infidelity), and its error is quadratic in that of the
# state: the cost extrapolated from s and 2s gives only (1 - 2^-p) Δ, or less. The states are extrapolated instead. The target
# is that of the split flow of the controls: the exact cost is then Δ itself. With a constraint on the state, too.
@testset "the check at a solution, where the cost of the model is zero ($comp)" for comp in (:strang, :bm4)
    m = B.b1()
    N, tf = 10, 5.0
    U = rand_controls(Xoshiro(153), m.m, N)
    lay = best_L2(analyze_layers(m))
    P = Propagator(quProblem(m; N, tf, g = (v, Q) -> 0.0); substeps = 1, layout = lay, composition = comp)
    V = CTQuantum.propagate!(P, U, Float64[]).qN
    population(v, Q) = [abs2(Q[1, 1]), abs2(Q[2, 1])]
    prob = quProblem(m; N, tf, g = GateFunctional(V), points = [CTQuantum.PointCondition(tf / 2, population, [0.0, 0.0], [0.1, 0.1])])
    rd, rr = (CTQuantum.verification(prob, U, Float64[]; substeps = 1, layout = lay, composition = comp, exact) for exact in (true, false))
    @info "check at a solution, $comp" rd.Δ rr.Δ rd.g_exact rr.g_exact
    @test rd.g_model <= 1e-13 && rd.g_exact > 1e-11
    @test isapprox(rr.g_exact, rd.g_exact; rtol = comp === :strang ? 0.1 : 0.03)
    @test isapprox(rr.Δ, rd.Δ; rtol = comp === :strang ? 0.1 : 0.03)
    @test isapprox(rr.violation, rd.violation; atol = 0.1 * rd.Δ + 1e-13) && rd.violation > 0
end

# Two states far apart (steps too long): the extrapolated state still has orthonormal columns. Near: one step is enough.
@testset "the extrapolated state has orthonormal columns" begin
    Q = Matrix(qr(randn(Xoshiro(154), ComplexF64, 6, 6)).Q)
    R = Matrix(qr(randn(Xoshiro(155), ComplexF64, 6, 6)).Q)
    for k in (4.0, 16.0), (q1, q2) in ((-Q, Q), (R, Q), (-Q[:, 1:2], Q[:, 1:2]), (Q * cis(1e-5), Q), (Q, Q))
        q = CTQuantum._extrapolated(q1, q2, k)
        @test size(q) == size(q2) && norm(q' * q - I) <= 1e-13
    end
end

# The check on the host in place of the device (with_substeps, device = :cpu) is tested on a GPU (test/gpu).
# The stall rule: stop once the objective has not fallen below half its value
# `window` iterations earlier, unless it is at most 1e-6 (an objective at the floor is
# converging, not stalled). The callback, on a stand-in for the solver that only gives
# the objective.
struct StallMock
    f::Float64
end
MadNLP.get_obj_val(s::StallMock) = s.f
@testset "stall rule: the floor 1e-6" begin
    st = MadNLP.UserCallbackRegular()
    run(cb, fs) = [cb(StallMock(f), st) for f in fs]
    w = 5
    cb = MadNLPExt._StallStop(w)                                             # above the floor: stops
    go = run(cb, fill(1e-3, w + 2))
    @test all(go[1:w]) && !go[w+1] && cb.stalled[]
    cb = MadNLPExt._StallStop(w)                                             # falling by half per window: goes on
    @test all(run(cb, [1e-3 * 0.8^k for k in 0:4w])) && !cb.stalled[]
    cb = MadNLPExt._StallStop(w)                                             # stalled below the floor: goes on
    @test all(run(cb, fill(5e-7, 4w))) && !cb.stalled[]
    cb = MadNLPExt._StallStop(w)                                             # a descent from above the floor, then flat below it
    @test all(run(cb, [max(4e-6 * 0.8^k, 5e-7) for k in 0:4w])) && !cb.stalled[]
end
