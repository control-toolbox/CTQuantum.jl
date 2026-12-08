# Threaded passes over blocks of columns against the serial
# passes, in the fast group. A work buffer shared by the tasks of the blocks
# is a data race, invisible on one thread (the tasks then run one after the other), and
# the fast group runs on one thread by default (Pkg.test). So with one thread the check
# of threads_check.jl runs in a subprocess `julia -t 4` on the active project; with
# several, in process.

using Test

include("threads_check.jl")

@testset "threaded passes against the serial ones" begin
    if Threads.nthreads() > 1
        threads_check()
    else
        script = joinpath(@__DIR__, "threads_check.jl")
        cmd = `$(Base.julia_cmd()) -t 4 --startup-file=no --project=$(something(Base.active_project(), dirname(@__DIR__))) $script`
        out = IOBuffer()
        ok = success(pipeline(cmd; stdout = out, stderr = out))
        ok || print(String(take!(out)))
        @test ok
    end
end
