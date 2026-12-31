# `plot(sol)` with Makie, in an environment of its own since Makie is long to compile. From the root of the repository:
#
#     julia --startup-file=no --project=test/makie -e 'using Pkg; Pkg.instantiate()'
#     julia --startup-file=no --project=test/makie test/makie/runtests_makie.jl
#
# What is drawn is tested in t21_plotting.jl, without a backend.
using CTQuantum, Test, CairoMakie
import Aqua
include("../plotting_models.jl")
using .PlottingModels: transfer, gate, solution

const Axis = CairoMakie.Axis
axes_of(f) = [a for a in f.content if a isa Axis]

@testset "Makie" begin
    sol, sol2 = solution(transfer()), solution(gate())
    f = CairoMakie.plot(sol; size = (500, 400))
    @test f isa Figure && length(axes_of(f)) == 3
    n = sum(a -> length(a.scene.plots), axes_of(f))
    @test CairoMakie.plot!(f, sol; color = :red) === f && sum(a -> length(a.scene.plots), axes_of(f)) > n
    @test_throws "3 cell(s)" CairoMakie.plot!(f, sol; layout = :group)
    g = CairoMakie.plot(sol, :state, :costate, :control, :path, :dual)
    @test length(axes_of(g)) == 15
    @test isempty(axes_of(CairoMakie.plot(sol, :path; layout = :group)))
    f = Figure()
    CairoMakie.plot!(f, sol2; layout = :group)
    @test length(axes_of(f)) == 1
    @test CairoMakie.plot!(sol2) isa Figure
    file = tempname() * ".png"
    save(file, g)
    @test filesize(file) > 1000
    ext = Base.get_extension(CTQuantum, :CTQuantumMakieExt)
    Aqua.test_piracies(ext; treat_as_own = [CTQuantum.PropagatedTrajectory])
    @test isempty(detect_ambiguities(ext))
end
