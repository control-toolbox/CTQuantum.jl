# The controls that define the target gates of the examples, examples/target_controls.jl, must never change.
using Test, CTQuantum

module Targets
include("../examples/target_controls.jl")
end

@testset "controls of the targets" begin
    U = Targets.target_controls(20, 1000)
    @test size(U) == (20, 1000) && all(i -> maximum(abs, U[i, :]) ≈ 1 / 3, 1:20)
    @test U[[1, 2, 20], [1, 500, 1000]] ≈ [-0.2603876326661267 -0.07050858217555048 -0.2603449835508536;
                                          -0.04170797632840728 0.20363813227975852 -0.04328265142402345;
                                          -0.2818608348296007 0.17607440632549476 -0.28163541133973635] rtol = 1e-13
    # every coefficient, also those that no stored run uses
    file = joinpath(@__DIR__, "..", "examples", "target_controls.tsv")
    @test CTQuantum._fnv1a(Vector{UInt8}(join(readlines(file), "\n"))) == "decb203ca2c7a0a9"
    @test Targets.target_controls(2, 1000) == U[1:2, :]          # the same controls for every case
    @test_throws ErrorException Targets.target_controls(41, 1000)
    # the recorded runs used the seed 11, whose numbers are those of these versions of Julia
    if VERSION < v"1.14-"
        for model in (TestModels.b4(3), TestModels.b5a(10))
            prob = quProblem(model; N = 1000, tf = 50.0, g = (v, Q) -> 0.0, ulo = fill(-1.0, model.m), uup = fill(1.0, model.m), check = false)
            @test Targets.target_controls(model.m, 1000) == CTQuantum.initial_guess(prob; seed = 11)[1]
        end
    end
end
