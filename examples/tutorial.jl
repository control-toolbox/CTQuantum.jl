# A tour of the package: a first gate, checking a result, constraints, minimum time, a larger chain, the options.
# Run from the repository root; the figures go to the directory given, a temporary one by default:
#
#     julia --startup-file=no --project -t 16 examples/tutorial.jl [figures]
#
# The GPU part of section 4 runs only in an environment with CUDA and on a machine with an NVIDIA GPU, for example
# with --project=test/gpu; it is skipped otherwise.

using Printf
include(joinpath(@__DIR__, "plots.jl"))      # svg_plot
figures = isempty(ARGS) ? mktempdir(; cleanup = false) : mkpath(ARGS[1])
section(title) = (flush(stderr); println("\n== ", title); flush(stdout))
println("figures in ", figures)
println("Julia $VERSION, $(Sys.cpu_info()[1].model), $(Threads.nthreads()) threads")

section("1. A first gate")

using quOC, LinearAlgebra

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
J, Ω = 1.0, 1.0                             # coupling, bound on the controls

cnot(; tf = 10.0) = @def begin
    t ∈ [0, tf], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators    # Pauli matrices / 2
    U̇(t) == -im * (J*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * U(t)
    -Ω*ones(4) ≤ u(t) ≤ Ω*ones(4)
    gate_infidelity(U(tf), CNOT) → min
end

r = solve(cnot(); N = 50)
display(r)

@show r.converged r.g size(r.u)

stairs(r) = [("u$i", r.t, r.u[i, :], true) for i in axes(r.u, 1)]
svg_plot(joinpath(figures, "cnot.svg"), stairs(r);
         title = "CNOT, controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))

section("2. Checking the result")

coarse = solve(cnot(); N = 5, substeps = 1)
@show coarse.converged coarse.refined coarse.g coarse.verification.g_exact

for s in (2, 4, 8)
    local r = solve(cnot(); N = 5, substeps = s)
    @printf("s = %d   model %9.1e   exact %9.1e\n", s, r.g, r.verification.g_exact)
end

auto = solve(cnot(); N = 5)
@show auto.substeps auto.refined auto.verification.g_exact

section("3. Constraints")

with_amplitudes(qu) = @update qu [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ Ω^2*ones(2), amplitudes

limited = solve(with_amplitudes(cnot()); N = 50)
@show limited.converged limited.g maximum(limited.constraints[:amplitudes])

section("3. Minimum time")

start = solve(with_amplitudes(cnot(; tf = 8.0)); N = 50, u0 = limited.u, g_target = 1e-8)
@show start.converged start.g maximum(start.constraints[:amplitudes])

fastest = @def begin
    tf ∈ R, variable
    t ∈ [0, tf], time
    U ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    U̇(t) == -im * (J*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * U(t)
    -Ω*ones(4) ≤ u(t) ≤ Ω*ones(4)
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ Ω^2*ones(2), amplitudes
    gate_infidelity(U(tf), CNOT) ≤ 1e-3, target
    1 ≤ tf ≤ 12
    tf → min
end

quick = [solve(fastest; N = 50, solver, u0 = start.u, v0 = 8.0) for solver in (:madnlp, :ipopt)]
for r in quick
    @printf("%-6s  %s   T = %.3f   infidelity %.2e\n", r.options.solver, r.status, r.t[end], only(r.constraints[:target]))
end

best = argmin(r -> r.v[1], filter(r -> r.converged, quick))
@show maximum(best.constraints[:amplitudes]) best.active_path
svg_plot(joinpath(figures, "minimum-time.svg"), stairs(best);
         title = "CNOT in minimum time, controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))

section("4. A larger chain")

function chain(p; tf = 20.0)
    bit(k, a) = (k >> (p - a)) & 1                  # the state of qubit a in the basis state k (qubit 1 first)
    signs = [(-1)^sum(bit(k, a) * bit(k, a + 1) for a in 1:p-1) for k in 0:2^p-1]
    V = Diagonal(signs)                             # a controlled-Z on every bond
    return @def begin
        t ∈ [0, tf], time
        U ∈ L(C^fill(2, p)), state
        u ∈ R^(2p), control
        (X, Y, Z) = spin_matrices, operators
        U̇(t) == -im * (∑(J*Z[a]*Z[a+1] for a in 1:p-1) + ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * U(t)
        -Ω*ones(2p) ≤ u(t) ≤ Ω*ones(2p)
        gate_infidelity(U(tf), V) → min
    end
end

report(r) = @printf("%s  infidelity %.1e   %d iterations   %.1f s\n",
                    r.status, r.verification.g_exact, r.total_iterations, r.timings[:solver])

solve(chain(4); N = 100, seed = 2, g_target = 1e-8)                  # compiles: not timed
for p in (4, 6, 8)
    print("p = $p  ")
    report(solve(chain(p); N = 100, seed = 2, g_target = 1e-8))
end

if Base.find_package("CUDA") !== nothing
    using CUDA
end

if gpu_available()
    println(CUDA.name(CUDA.device()))
    solve(chain(4); N = 100, device = :gpu, seed = 2, g_target = 1e-8)
    for p in (4, 6, 8)
        print("p = $p  ")
        report(solve(chain(p); N = 100, device = :gpu, seed = 2, g_target = 1e-8))
    end
else
    println("no GPU: the GPU part is skipped")
end

section("5. Options")

a = autotune(chain(8); N = 100)
display(a)
println()

section("5. When a solve does not converge")

trapped = solve(chain(3; tf = 10.0); N = 50, retry = :none)
@show trapped.status trapped.g

rescued = solve(chain(3; tf = 10.0); N = 50, g_target = 1e-8)
@show rescued.status rescued.g
for h in rescued.history
    println(h)
end

durations = 4.0:0.5:8.0
least = [solve(cnot(; tf); N = 50).verification.g_exact for tf in durations]
for (tf, g) in zip(durations, least)
    @printf("tf = %.1f   infidelity %.1e\n", tf, g)
end
svg_plot(joinpath(figures, "durations.svg"), [("CNOT", collect(durations), least, false)]; marks = true, logy = true,
         ylims = (1e-16, 1.0), title = "Infidelity reached against the duration", xlabel = "tf", ylabel = "infidelity")
