# The table of the benchmark runs, bench/dataset/dataset.tsv, is the one its records give. After adding a record:
#     julia --project=bench/dataset bench/dataset/build.jl
using Test, quOC, Random

module Dataset
include("../bench/dataset/build.jl")
end

@testset "dataset of the benchmark runs" begin
    dir = joinpath(@__DIR__, "..", "bench", "dataset")
    @test read(joinpath(dir, "dataset.tsv"), String) == Dataset.build()
    # a record written by this version can be read, with the tag of bench/run.jl
    model = quOC.Benchmarks.b0()
    V = propagate_exact(quProblem(model; N = 10, tf = 5.0, g = (v, Q) -> 0.0), 0.4 .* randn(Xoshiro(1), model.m, 10), Float64[]).qN
    prob = quProblem(model; N = 10, tf = 5.0, g = GateFunctional(V), ulo = fill(-1.0, model.m), uup = fill(1.0, model.m))
    d = mktempdir()
    r = solve_problem(prob; seed = 3, max_iter = 5, verify = false, substeps = 1, record = d,
              record_tag = (; benchmark = "B0", p = "", problem = "gate", options = "seed=3"))
    x = Dict(zip(Dataset.COLUMNS, split(Dataset.row(only(filter(endswith(".json"), readdir(d; join = true)))), '\t')))
    @test x["benchmark"] == "B0" && x["n"] == "4" && x["N"] == "10" && x["options"] == "seed=3" && x["start"] == "3"
    @test x["status"] == string(r.status) && parse(Float64, x["g"]) == r.g && x["iterations"] == string(r.total_iterations)
    @test x["linear_solver"] == "ldl" && x["retry"] == "not run"
end
