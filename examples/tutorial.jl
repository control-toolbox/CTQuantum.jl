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

X, Y, Z = spin_ops(2)                       # spin operators, i.e. Pauli matrices / 2
J, Ω = 1.0, 1.0                             # coupling, bound on the controls

# H(u) = J Z₁Z₂ + u₁ X₁ + u₂ Y₁ + u₃ X₂ + u₄ Y₂
terms = [Term([1, 2], kron(Z, Z), true),    # true: the drift, not controlled
         Term([1], X, false), Term([1], Y, false),
         Term([2], X, false), Term([2], Y, false)]
model = quHamiltonian([2, 2], terms, (u, v) -> [J, u[1], u[2], u[3], u[4]]; m = 4, q = 0)

CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
box = (ulo = fill(-Ω, 4), uup = fill(Ω, 4))

cnot(; N = 50, tf = 10.0, kwargs...) = quProblem(model; N, tf, g = GateInfidelity(CNOT), box..., kwargs...)

r = solve(cnot())
display(r)

@show r.converged r.g size(r.u)

stairs(u, tf) = [("u$i", range(0, tf; length = size(u, 2) + 1), u[i, :], true) for i in axes(u, 1)]
svg_plot(joinpath(figures, "cnot.svg"), stairs(r.u, 10.0);
         title = "CNOT, controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))

section("2. Checking the result")

coarse = solve(cnot(N = 5); substeps = 1)
@show coarse.converged coarse.refined coarse.g coarse.verification.g_exact

for s in (2, 4, 8)
    local r = solve(cnot(N = 5); substeps = s)
    @printf("s = %d   model %9.1e   exact %9.1e\n", s, r.g, r.verification.g_exact)
end

auto = solve(cnot(N = 5))
@show auto.substeps auto.refined auto.verification.g_exact

section("3. Constraints")

amplitude = (c = (u, v) -> [u[1]^2 + u[2]^2, u[3]^2 + u[4]^2], clo = [-Inf, -Inf], cup = [Ω^2, Ω^2])

limited = solve(cnot(; amplitude...))
@show limited.converged limited.g maximum(limited.c)

section("3. Minimum time")

start = solve(cnot(; tf = 8.0, amplitude...); u0 = limited.u)
@show start.converged start.g maximum(start.c)

scaled = quHamiltonian([2, 2], terms, (u, v) -> v[1] .* [J, u[1], u[2], u[3], u[4]]; m = 4, q = 1)
fastest = quProblem(scaled; N = 50, tf = 1.0, g = (v, Q) -> v[1], box..., amplitude...,
    points = [PointConstraint(1.0, GateInfidelity(CNOT), [-Inf], [1e-3])],
    vlo = [1.0], vup = [12.0])

quick = [solve(fastest; solver, u0 = start.u, v0 = [8.0]) for solver in (:madnlp, :ipopt)]
for r in quick
    @printf("%-6s  %s   T = %.3f   infidelity %.2e\n", r.options.solver, r.status, r.v[1], r.verification.d_exact[1][1])
end

best = argmin(r -> r.v[1], filter(r -> r.converged, quick))
@show maximum(best.c) best.active_path
svg_plot(joinpath(figures, "minimum-time.svg"), stairs(best.u, best.v[1]);
         title = "CNOT in minimum time, controls", xlabel = "t", ylabel = "u", ylims = (-1.2, 1.2))

section("4. A larger chain")

function chain(p; N = 100, tf = 20.0)
    bonds = [Term([a, a + 1], kron(Z, Z), true) for a in 1:p-1]
    drives = [Term([a], P, false) for a in 1:p for P in (X, Y)]
    model = quHamiltonian(fill(2, p), [bonds; drives], (u, v) -> [fill(J, p - 1); u]; m = 2p, q = 0)
    bit(k, a) = (k >> (p - a)) & 1                  # the state of qubit a in the basis state k (qubit 1 first)
    signs = [(-1)^sum(bit(k, a) * bit(k, a + 1) for a in 1:p-1) for k in 0:2^p-1]
    V = Matrix{ComplexF64}(Diagonal(signs))         # a controlled-Z on every bond
    return quProblem(model; N, tf, g = GateInfidelity(V), ulo = fill(-Ω, 2p), uup = fill(Ω, 2p))
end

report(r) = @printf("%s  infidelity %.1e   %d iterations   %.1f s\n",
                    r.status, r.verification.g_exact, r.total_iterations, r.timings[:solver])

solve(chain(4); seed = 2, g_target = 1e-8)                  # compiles: not timed
for p in (4, 6, 8)
    print("p = $p  ")
    report(solve(chain(p); seed = 2, g_target = 1e-8))
end

if Base.find_package("CUDA") !== nothing
    using CUDA
end

if gpu_available()
    println(CUDA.name(CUDA.device()))
    solve(chain(4); device = :gpu, seed = 2, g_target = 1e-8)
    for p in (4, 6, 8)
        print("p = $p  ")
        report(solve(chain(p); device = :gpu, seed = 2, g_target = 1e-8))
    end
else
    println("no GPU: the GPU part is skipped")
end

section("5. Options")

a = autotune(chain(8))
display(a)
println()

section("5. When a solve does not converge")

trapped = solve(chain(3; N = 50, tf = 10.0); retry = :none)
@show trapped.status trapped.g

rescued = solve(chain(3; N = 50, tf = 10.0); g_target = 1e-8)
@show rescued.status rescued.g
for h in rescued.history
    println(h)
end

durations = 4.0:0.5:8.0
least = [solve(cnot(; tf)).verification.g_exact for tf in durations]
for (tf, g) in zip(durations, least)
    @printf("tf = %.1f   infidelity %.1e\n", tf, g)
end
svg_plot(joinpath(figures, "durations.svg"), [("CNOT", collect(durations), least, false)]; marks = true, logy = true,
         ylims = (1e-16, 1.0), title = "Infidelity reached against the duration", xlabel = "tf", ylabel = "infidelity")
