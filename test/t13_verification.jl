# The verification and the stall rule of stall_window, against planted
# errors that the rest of the suite did not detect: δ without the minimisation over the
# global phase, no Richardson extrapolation of the reference by refinement, and the floor
# 1e-6 of the stall rule removed.

using Test, LinearAlgebra, Random
using quOC: quProblem, Propagator, GateInfidelity, analyze_layers, propagate_exact
import quOC.Benchmarks as B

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
    qs = quOC.propagate!(P, U, Float64[]).qN
    qe = propagate_exact(prob, U, Float64[]).qN
    @test qs ≈ cis(θ) * qe rtol = 1e-13                                # the split state carries the phase
    @test norm(qs - qe) / sqrt(size(qs, 2)) > 0.5
    r = quOC.verification(P, U, Float64[])
    @test r.reference === :dense
    @test r.δ <= 1e-13
    @test r.δ ≈ quOC.verification(P0, U, Float64[]).δ atol = 1e-14
end

# Refinement (above dense_max_verify): the reference value is
# that of 2s substeps extrapolated at the order p of the composition, g_2 + (g_2 - g_s)/(2^p - 1).
# On B0 with the best L ≥ 2 layout at s = 1 (BM4, p = 4), in the asymptotic regime (the
# error of g falls by 16.1 from s = 1 to 2), against the dense exact value: the error of the
# extrapolated value is below 5 percent of that of g_2 alone (measured: 0.5 percent), and
# the discrepancy Δ agrees with the dense one to 1 percent (g_2 alone: 6 percent off).
@testset "the reference by refinement is extrapolated" begin
    m = B.b0()
    N, tf = 20, 4.0
    rng = Xoshiro(152)
    V = propagate_exact(quProblem(m; N, tf, g = (v, Q) -> 0.0), 0.5 .* randn(rng, m.m, N), Float64[]).qN
    prob = quProblem(m; N, tf, g = GateInfidelity(V))
    U = randn(rng, m.m, N)
    lay = best_L2(analyze_layers(m))
    rd = quOC.verification(prob, U, Float64[]; substeps = 1, layout = lay)
    rr = quOC.verification(prob, U, Float64[]; substeps = 1, layout = lay, dense_max_verify = 2)
    @test rd.reference === :dense && rr.reference === :refinement && rr.reference_substeps == 2
    @test rr.g_model == rd.g_model
    P2 = Propagator(prob; substeps = 2, layout = lay)
    g2 = prob.g(Float64[], quOC.propagate!(P2, U, Float64[]).qN)
    e2 = abs(g2 - rd.g_exact)                                          # error of the unextrapolated value
    @test e2 > 1e-10                                                   # the splitting error is resolved (measured 2.7e-9)
    @test abs(rr.g_exact - rd.g_exact) <= 0.05 * e2                    # measured 0.005 e2; without extrapolation e2
    @test isapprox(rr.Δ, rd.Δ; rtol = 2e-2)                            # measured within 1 percent; without, 6 percent off
    @info "refinement" Δ_dense = rd.Δ Δ_refinement = rr.Δ error_g2 = e2 error_extrapolated = abs(rr.g_exact - rd.g_exact)
end

# The stall rule: stop once the objective has not fallen below half its value
# `window` iterations earlier, unless it is at most 1e-6 (an objective at the floor is
# converging, not stalled). The callback, on a stand-in for the solver that only gives
# the objective.
struct StallMock
    f::Float64
end
quOC.MadNLP.get_obj_val(s::StallMock) = s.f
@testset "stall rule: the floor 1e-6" begin
    st = quOC.MadNLP.UserCallbackRegular()
    run(cb, fs) = [cb(StallMock(f), st) for f in fs]
    w = 5
    cb = quOC._StallStop(w)                                             # above the floor: stops
    go = run(cb, fill(1e-3, w + 2))
    @test all(go[1:w]) && !go[w+1] && cb.stalled[]
    cb = quOC._StallStop(w)                                             # falling by half per window: goes on
    @test all(run(cb, [1e-3 * 0.8^k for k in 0:4w])) && !cb.stalled[]
    cb = quOC._StallStop(w)                                             # stalled below the floor: goes on
    @test all(run(cb, fill(5e-7, 4w))) && !cb.stalled[]
    cb = quOC._StallStop(w)                                             # a descent from above the floor, then flat below it
    @test all(run(cb, [max(4e-6 * 0.8^k, 5e-7) for k in 0:4w])) && !cb.stalled[]
end
