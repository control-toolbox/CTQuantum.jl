# The AD backends used to check the hand-written derivatives (T5 to T7):
# ForwardDiff (forward mode) and Mooncake (reverse mode) through
# DifferentiationInterface. Enzyme is not used: it cannot share an environment
# with the latest KernelAbstractions.

using Test
import ForwardDiff, Mooncake
import DifferentiationInterface as DI
import KernelAbstractions

@testset "environment" begin
    f(x) = sin(x[1]) * x[2]^2
    x = [0.4, 1.3]
    g = [cos(0.4) * 1.3^2, 2 * sin(0.4) * 1.3]
    @test DI.gradient(f, DI.AutoForwardDiff(), x) ≈ g rtol = 1e-14
    @test DI.gradient(f, DI.AutoMooncake(; config = nothing), x) ≈ g rtol = 1e-14
    @test pkgversion(KernelAbstractions) >= v"0.10.7"
end
