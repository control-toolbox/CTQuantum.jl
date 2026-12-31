# A tour of the package: a first gate, checking a result, constraints, minimum time, a larger chain, the options.
# Run from the repository root; the figures go to the directory given, a temporary one by default:
#
#     julia --startup-file=no --project=examples -t 16 examples/tutorial.jl [figures]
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

using CTQuantum, MadNLP, Mooncake, NLPModelsIpopt, LinearAlgebra

CNOT = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
J, Ω = 1.0, 1.0                             # coupling, bound on the controls

cnot(; tf = 10.0) = @def begin
    t ∈ [0, tf], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators    # Pauli matrices / 2
    q̇(t) == -im * (J*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -Ω*ones(4) ≤ u(t) ≤ Ω*ones(4)
    gate_infidelity(q(tf), CNOT) → min
end

sol = solve(cnot(); N = 50, display = false)
display(sol)

@show successful(sol) objective(sol) size(values(control(sol)))

stairs(sol) = [("u$i", time_grid(sol), values(control(sol))[i, :], true) for i in 1:4]
svg_plot(joinpath(figures, "cnot.svg"), stairs(sol);
         title = "CNOT, controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))

section("2. Checking the result")

coarse = solve(cnot(); N = 5, substeps = 1, display = false)
exact(sol) = infos(sol)[:verification].g_exact
@show successful(coarse) infos(coarse)[:refined] objective(coarse) exact(coarse)

for s in (2, 4, 8)
    local sol = solve(cnot(); N = 5, substeps = s, display = false)
    @printf("s = %d   model %9.1e   exact %9.1e\n", s, objective(sol), exact(sol))
end

auto = solve(cnot(); N = 5, display = false)
@show infos(auto)[:substeps] infos(auto)[:refined] exact(auto)

section("3. Constraints")

with_amplitudes(qu) = @update qu [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ Ω^2*ones(2), amplitudes

limited = solve(with_amplitudes(cnot()); N = 50, display = false)
amplitudes(sol) = maximum(infos(sol)[:constraints][:amplitudes])
@show successful(limited) objective(limited) amplitudes(limited)

section("3. Minimum time")

start = solve(with_amplitudes(cnot(; tf = 8.0)); N = 50, u0 = values(control(limited)), g_target = 1e-8, display = false)
@show successful(start) objective(start) amplitudes(start)

fastest = @def begin
    tf ∈ R, variable
    t ∈ [0, tf], time
    q ∈ L(C² ⊗ C²), state
    u ∈ R⁴, control
    (X, Y, Z) = spin_matrices, operators
    q̇(t) == -im * (J*Z₁*Z₂ + u₁(t)*X₁ + u₂(t)*Y₁ + u₃(t)*X₂ + u₄(t)*Y₂) * q(t)
    -Ω*ones(4) ≤ u(t) ≤ Ω*ones(4)
    [u₁(t)^2 + u₂(t)^2, u₃(t)^2 + u₄(t)^2] ≤ Ω^2*ones(2), amplitudes
    gate_infidelity(q(tf), CNOT) ≤ 1e-3, target
    1 ≤ tf ≤ 12
    tf → min
end

quick = [solve(fastest; N = 50, solver, u0 = values(control(start)), v0 = 8.0, display = false) for solver in (:madnlp, :ipopt)]
for sol in quick
    @printf("%-6s  %s   T = %.3f   infidelity %.2e\n", infos(sol)[:options].solver, status(sol), final_time(sol),
            only(infos(sol)[:constraints][:target]))
end

best = argmin(variable, filter(successful, quick))
@show amplitudes(best) infos(best)[:active_path]
svg_plot(joinpath(figures, "minimum-time.svg"), stairs(best);
         title = "CNOT in minimum time, controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))

section("4. A larger chain")

function chain(p; tf = 20.0)
    bit(k, a) = (k >> (p - a)) & 1                  # the state of qubit a in the basis state k (qubit 1 first)
    signs = [(-1)^sum(bit(k, a) * bit(k, a + 1) for a in 1:p-1) for k in 0:2^p-1]
    V = Diagonal(signs)                             # a controlled-Z on every bond
    return @def begin
        t ∈ [0, tf], time
        q ∈ L(C^fill(2, p)), state
        u ∈ R^(2p), control
        (X, Y, Z) = spin_matrices, operators
        q̇(t) == -im * (∑(J*Z[a]*Z[a+1] for a in 1:p-1) + ∑(u[2a-1](t)*X[a] + u[2a](t)*Y[a] for a in 1:p)) * q(t)
        -Ω*ones(2p) ≤ u(t) ≤ Ω*ones(2p)
        gate_infidelity(q(tf), V) → min
    end
end

report(sol) = @printf("%s  infidelity %.1e   %d iterations   %.1f s\n",
                    status(sol), exact(sol), iterations(sol), infos(sol)[:timings][:total])

solve(chain(4); N = 100, seed = 2, g_target = 1e-8, display = false)                  # compiles: not timed
for p in (4, 6, 8)
    print("p = $p  ")
    report(solve(chain(p); N = 100, seed = 2, g_target = 1e-8, display = false))
end

if Base.find_package("CUDA") !== nothing
    using CUDA
end

if gpu_available()
    println(CUDA.name(CUDA.device()))
    solve(chain(4); N = 100, device = :gpu, seed = 2, g_target = 1e-8, display = false)
    for p in (4, 6, 8)
        print("p = $p  ")
        report(solve(chain(p); N = 100, device = :gpu, seed = 2, g_target = 1e-8, display = false))
    end
else
    println("no GPU: the GPU part is skipped")
end

section("5. Options")

a = autotune(chain(8); N = 100)
display(a)
println()

section("5. When a solve does not converge")

trapped = solve(chain(3; tf = 10.0); N = 50, retry = :none, display = false)
@show status(trapped) objective(trapped)

rescued = solve(chain(3; tf = 10.0); N = 50, g_target = 1e-8, display = false)
@show status(rescued) objective(rescued)
for h in infos(rescued)[:history]
    println(h)
end

durations = 4.0:0.5:8.0
least = [exact(solve(cnot(; tf); N = 50, display = false)) for tf in durations]
for (tf, g) in zip(durations, least)
    @printf("tf = %.1f   infidelity %.1e\n", tf, g)
end
svg_plot(joinpath(figures, "durations.svg"), [("CNOT", collect(durations), least, false)]; marks = true, logy = true,
         ylims = (1e-16, 1.0), title = "Infidelity reached against the duration", xlabel = "tf", ylabel = "infidelity")
