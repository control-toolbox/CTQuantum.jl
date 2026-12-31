# `plot(sol)` (src/plotting.jl): what is drawn, from the figure of CTBase, without a backend; that only the state and the
# costate start a propagation; then the methods for Plots.

isdefined(Main, :PlottingModels) || include("plotting_models.jl")

module PlottingTests

using CTQuantum, Test, LinearAlgebra
import Aqua, Plots
import OptimalControlModels as OCM
using CTBase: Plotting, Exceptions
using CTQuantum: build_figure, QuantumSolution
using ..PlottingModels: transfer, gate, register, solution

const sol, sol2, sol4 = solution(transfer()), solution(gate()), solution(register())
cells(args...; kw...) = [l.axes for l in Plotting.leaves(build_figure(args...; kw...).root)]
levels(a) = sort([d.value for d in a.decorations if d isa Plotting.HLine])
instants(a) = [d.value for d in a.decorations if d isa Plotting.VLine]
unread(s) = OCM.state(s).last.Q === nothing && OCM.costate(s).start.p0 === nothing
refused(f) = try; f(); ""; catch e; e isa Exceptions.IncorrectArgument ? sprint(showerror, e) : rethrow(); end

@testset "the default figure: the controls, no propagation" begin
    # dispatch is on the type of the state: a parameter of `Solution`, that OptimalControlModels may change
    @test all(s -> s isa QuantumSolution, (sol, sol2, sol4))
    @test unread(sol)
    c = cells(sol)
    @test [a.ylabel for a in c] == ["u₁", "u₂", "u₃"]
    @test c[1].title == "control" && c[3].xlabel == "t"
    T, u = time_grid(sol), values(control(sol))
    for i in 1:3
        s = only(c[i].series)
        @test s.x == T && s.y == [u[i, :]; u[i, end]] && s.defaults.seriestype === :steppost
    end
    # the finite bounds only, and the two ends
    @test levels.(c) == [[-1, 1], [0.7], []]
    @test all(a -> instants(a) == [1, 3], c)
    for kw in ((; control = :all), (; layout = :group), (; time = :normalize), (; control_style = (; color = :red)))
        build_figure(sol; kw...)
    end
    build_figure(sol, :control, :path, :dual)
    @test isempty(refused(() -> build_figure(sol4)))
    @test unread(sol) && unread(sol4)
end

@testset "controls" begin
    u = values(control(sol))
    n = [norm(x) for x in eachcol(u)]
    a = only(cells(sol; control = :norm))
    @test a.ylabel == "‖u‖" && only(a.series).y ≈ [n; n[end]] && isempty(levels(a))
    @test [a.ylabel for a in cells(sol; control = :all)] == ["u₁", "u₂", "u₃", "‖u‖"]
    a = only(cells(sol; layout = :group))
    @test [s.label for s in a.series] == ["u₁", "u₂", "u₃"] && isempty(levels(a))        # bounds that differ
    @test levels(only(cells(sol4; layout = :group))) == [-1, 1]                          # the same for all
    @test [a.title for a in cells(sol4; layout = :group, control = :all)] == ["control", "control norm"]
    a = cells(sol; time = :normalize)
    @test extrema(only(a[1].series).x) == (0, 1) && instants(a[1]) == [0, 1] && a[3].xlabel == "t (normalized)"
    # one control, a free final time
    a = only(cells(sol2))
    @test a.ylabel == "w" && levels(a) == [-2, 2] && instants(a) == [0, final_time(sol2)]
    # styles
    @test build_figure(sol; control_style = :none) === nothing
    @test all(isempty ∘ levels, cells(sol; control_bounds_style = :none))
    @test all(isempty ∘ instants, cells(sol; time_style = :none))
    @test only(cells(sol; control_style = (; color = :red))[1].series).style.color === :red
end

@testset "populations" begin
    a = only(cells(sol, :state))
    @test a.title == "state" && [s.label for s in a.series] == ["|00⟩", "|01⟩", "|02⟩", "|10⟩", "|11⟩", "|12⟩"]
    P = reduce(hcat, [s.y for s in a.series])
    @test P ≈ permutedims(abs2.(state(sol)(time_grid(sol))))
    @test all(≈(1), sum(P; dims = 2))
    a = cells(sol2, :states)
    @test [x.title for x in a] == ["state, from |0⟩", "state, from |1⟩"]
    @test a[2].series[1].y ≈ [abs2(state(sol2)(t)[1, 2]) for t in time_grid(sol2)]
    a = only(cells(sol2, :costate; levels = 2, columns = [1]))
    @test a.title == "costate, from |0⟩" && only(a.series).label == "|1⟩"
    @test only(a.series).y ≈ [abs2(costate(sol2)(t)[2, 1]) for t in time_grid(sol2)]
    @test length(cells(sol2, :state, :costate, :control)) == 5
    # too many: refused before the propagation
    @test occursin("levels = 1:8", refused(() -> build_figure(sol4, :state)))
    @test occursin("columns = 1:4", refused(() -> build_figure(sol4, :state; levels = 1:3)))
    for kw in ((; levels = 0), (; levels = 17), (; levels = [1, 1]), (; levels = Int[]), (; levels = "a"))
        @test occursin("invalid levels", refused(() -> build_figure(sol4, :state; columns = 1, kw...)))
    end
    @test unread(sol4)
    @test length(only(cells(sol4, :state; levels = :, columns = 16)).series) == 16
end

@testset "constraints and multipliers" begin
    a = cells(sol, :path)
    @test [x.ylabel for x in a] == ["disk", "path 2", "path 3"]
    u = values(control(sol))
    @test only(a[1].series).y[1:end-1] ≈ u[1, :] .^ 2 .+ u[2, :] .^ 2
    @test levels.(a) == [[1.2], [1.5], [1.5]] && a[1].title == "constraints" && a[3].xlabel == "t"
    a = cells(sol, :dual)
    @test [x.ylabel for x in a] == ["dual disk", "dual path 2", "dual path 3", "dual u₁ (box)", "dual box u₂"]
    @test only(a[4].series).y ≈ vec(multiplier(sol, :box)(time_grid(sol)))
    a = cells(sol, :path, :dual)
    @test length(a) == 10 && "u₁ (box)" in [x.ylabel for x in a]
    @test build_figure(sol, :path; layout = :group) === nothing
    @test build_figure(sol2, :path) === nothing                 # no such constraint
end

@testset "refusals" begin
    @test occursin("layout", refused(() -> build_figure(sol; layout = :rows)))
    @test occursin("control", refused(() -> build_figure(sol; control = :u)))
    @test occursin("time", refused(() -> build_figure(sol; time = :s)))
    @test occursin("state_style", refused(() -> build_figure(sol; state_style = :red)))
    @test occursin(":populations", refused(() -> build_figure(sol, :populations)))
end

@testset "Plots" begin
    # without a current plot
    Plots.closeall()
    Plots.CURRENT_PLOT.nullableplot = nothing
    @test length(Plots.plot!(sol).subplots) == 3
    p = Plots.plot(sol; size = (500, 400), color = :red)
    @test p isa Plots.Plot && length(p.subplots) == 3 && p.attr[:size] == (500, 400)
    n = length(p.series_list)
    @test Plots.plot!(p, sol) === p && length(p.series_list) > n
    # a figure with other cells is refused, and left as it is
    n = length(p.series_list)
    @test occursin("3 cell(s)", refused(() -> Plots.plot!(p, sol; layout = :group))) && length(p.series_list) == n
    @test Plots.plot!(Plots.plot(; size = (700, 300)), sol).attr[:size] == (700, 300)
    @test Plots.plot!(Plots.plot(; size = (700, 300)), sol; size = (300, 200)).attr[:size] == (300, 200)
    @test length(Plots.plot(sol, :state, :costate, :control, :path, :dual).subplots) == 15
    @test length(Plots.plot(sol, :path; layout = :group).series_list) == 0
    p = Plots.plot()
    @test Plots.plot!(sol2) === p && length(p.subplots) == 1
    file = tempname() * ".svg"
    Plots.savefig(p, file)
    @test filesize(file) > 1000
    ext = Base.get_extension(CTQuantum, :CTQuantumPlotsExt)
    Aqua.test_piracies(ext; treat_as_own = [CTQuantum.PropagatedTrajectory])
    @test isempty(detect_ambiguities(ext))
end

end
