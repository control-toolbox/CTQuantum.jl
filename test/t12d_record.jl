# The run record of solve: the option and its checks, one JSON file per solve in the
# directory asked for, its sections and the caller's tag, and the arrays of the side file, read back to the bit.
using quOC, Test, Random
using quOC: solve_options, quProblem, GateFunctional, propagate_exact, solve_problem
import quOC.Benchmarks as B

@testset "run record" begin
    @test solve_options().record === false && solve_options().record_tag === nothing
    @test_throws ArgumentError solve_options(; record = 1)
    model = B.b0()
    N, tf = 2100, 5.0                                              # u has 4200 entries: the side file
    Us = 0.4 .* (2 .* rand(Xoshiro(121), model.m, N) .- 1)
    V = propagate_exact(quProblem(model; N, tf, g = (v, Q) -> 0.0), Us, Float64[]).qN
    prob = quProblem(model; N, tf, g = GateFunctional(V), ulo = [-1.0, -1.0], uup = [1.0, 1.0])
    d = mktempdir()
    kw = (; threaded = false, substeps = 1, verify = false, max_iter = 2)
    r0 = solve_problem(prob; kw...)
    r = solve_problem(prob; kw..., record = d, record_tag = (; benchmark = "B0", note = "test"))
    @test r.u == r0.u                                              # recording does not change the solve
    files = readdir(d)
    js = filter(endswith(".json"), files)
    @test length(js) == 1 && startswith(js[1], "quoc-run-") && length(filter(endswith(".bin"), files)) == 1
    s = read(joinpath(d, js[1]), String)
    for key in ("\"format\":3", "\"tag\":{\"benchmark\":\"B0\",\"note\":\"test\"}", "\"versions\"", "\"machine\"",
                "\"options\"", "\"problem\"", "\"start\"", "\"outcome\"", "\"GateInfidelity\"", "\"from_seed\":true")
        @test occursin(key, s)
    end
    # the final u from the side file, to the bit
    m = match(r"\"u\":\{\"file\":\"([^\"]+)\",\"offset\":(\d+),\"eltype\":\"Float64\",\"dims\":\[2,2100\]", s)
    @test m !== nothing
    if m !== nothing
        bytes = read(joinpath(d, m.captures[1]))
        off = parse(Int, m.captures[2])
        u = reshape(reinterpret(Float64, bytes[off+1:off+8*2*N]), 2, N)
        @test u == r.u
    end
    # two solves, two records; the inner solves of retry and multistart are not recorded
    solve_problem(prob; kw..., record = d, multistart = 2, multistart_iter = 1)
    @test length(filter(endswith(".json"), readdir(d))) == 2
end
