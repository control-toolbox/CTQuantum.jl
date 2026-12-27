# The gpu test group, run with
#     julia --project=test/gpu test/gpu/runtests_gpu.jl
# on a machine with a GPU. The environment test/gpu/ is committed whole (Manifest.toml,
# and LocalPreferences.toml pinning the CUDA 13.0 runtime and compiler).
#
# First the device and the toolchain: CUDA functional at the pinned runtime, the CUDA
# extension of CTQuantum loaded, and one KernelAbstractions kernel on a CuArray against the same
# kernel on the CPU backend. Then T9, the kernels against the CPU path, with the compile-time
# checks, and T11 (c), the effect of the atomics. The smoke test of
# the array path on CuArrays is in smoke_cuarray.jl; T9 forward for the
# (2a) kernels is test/t09_ka2a_forward.jl, included here on CUDABackend() with (2b) off;
# T9 for the (2b) forward kernel is t09_2b_forward.jl.

using Test, CUDA, KernelAbstractions, CTQuantum, Random, LinearAlgebra
include("../internals.jl")

@kernel function axpy_kernel!(y, a, @Const(x))
    i = @index(Global)
    @inbounds y[i] += a * x[i]
end

function axpy_ka!(backend, y, a, x)
    axpy_kernel!(backend)(y, a, x; ndrange = length(y))
    KernelAbstractions.synchronize(backend)
    return y
end

@testset "CTQuantum (gpu)" begin
    @testset "device and toolchain" begin
        @test CUDA.functional()
        CUDA.versioninfo()
        @test CUDA.runtime_version() >= v"13.0" && CUDA.runtime_version() < v"13.1"   # pinned (LocalPreferences.toml)
        @test pkgversion(KernelAbstractions) >= v"0.10.7"
        @test Base.get_extension(CTQuantum, :CTQuantumCUDAExt) !== nothing                      # weak dependency loads
        dev = CUDA.device()
        @info "device" name = CUDA.name(dev) capability = CUDA.capability(dev) visible = get(ENV, "CUDA_VISIBLE_DEVICES", "")
        @test CUDA.capability(dev) >= v"8.0"                                         # sm_80 or sm_90
    end

    @testset "KernelAbstractions kernel on a CuArray against the CPU backend" begin
        n = 4096
        x = randn(ComplexF64, n); y = randn(ComplexF64, n); a = 0.3 - 1.7im
        ycpu = axpy_ka!(CPU(), copy(y), a, x)
        @test ycpu ≈ y .+ a .* x
        ygpu = axpy_ka!(CUDABackend(), CuArray(y), a, CuArray(x))
        @test ygpu isa CuArray
        @test Array(ygpu) ≈ ycpu rtol = 1e-14
    end

    include("smoke_cuarray.jl")

    @testset "device = :gpu on a usable GPU" begin
        @test CTQuantum.gpu_available()                                     # the extension is loaded and CUDA is functional
        m = TestModels.b4(5); n = CTQuantum.dimension(m)
        gate = CTQuantum.quProblem(m; N = 4, tf = 2.0, g = CTQuantum.GateFunctional(Matrix{ComplexF64}(CTQuantum.LinearAlgebra.I, n, n)),
                            ulo = fill(-1.0, m.m), uup = fill(1.0, m.m))
        d = mktempdir()
        CTQuantum.solve_problem(gate; device = :gpu, max_iter = 3, substeps = 1, verify = false, record = d)
        s = read(joinpath(d, only(filter(endswith(".json"), readdir(d)))), String)
        @test occursin("\"device\":\"gpu\"", s) && occursin("\"gpu\":{\"name\":", s)   # the record names the GPU
    end

    @testset "T9, compile-time checks of the (2a) gate kernel (no local memory, fused arithmetic)" begin
        # the gate code must be inlined; without it the operands go to
        # local memory and the complex products are not fused
        for D in (2, 3, 4, 6, 8), phase in (false, true)
            n, k = 2 * D, 2
            Q = CUDA.zeros(ComplexF64, n, k)
            G = CUDA.zeros(ComplexF64, D, D, 1)
            bases = CuArray(Int32.(collect(0:D:n-1))); offs = CuArray(Int32.(collect(0:D-1)))
            kern = CTQuantum._ka_gate_kernel!(CUDABackend(), 256)
            io = IOBuffer()
            CUDA.@device_code_ptx io = io kern(Q, G, 1, bases, offs, length(bases), Val(D), CUDA.zeros(ComplexF64, n), Val(phase); ndrange = length(bases) * k)
            ptx = String(take!(io))
            nfma = count(_ -> true, eachmatch(r"fma\.rn\.f64", ptx))
            nlocal = count(_ -> true, eachmatch(r"(ld|st)\.local", ptx))
            @info "PTX of the (2a) gate kernel" D phase fma = nfma local_accesses = nlocal
            @test nlocal == 0
            @test nfma >= 4 * D^2 - 4D          # 4 real fma per complex multiply-add, the first term of each row a multiply
            @test !occursin(r"(div|rem)\.(s|u)64", ptx)   # 32-bit index arithmetic
        end
    end

    @testset "T9 forward, (2a) kernels on the device" begin
        include(joinpath(@__DIR__, "..", "oracles.jl"))
        include(joinpath(@__DIR__, "..", "helpers.jl"))
        @eval const T9_BACKEND = CUDABackend()
        # (2a) on its own (the (2b) forward would otherwise take the cases where the column fits)
        CTQuantum.FORWARD_2B_ON[] = false
        include(joinpath(@__DIR__, "..", "t09_ka2a_forward.jl"))
        CTQuantum.FORWARD_2B_ON[] = true
        include(joinpath(@__DIR__, "t09_2b_forward.jl"))
        # from here on the device forward is (2b) wherever it applies: backward, atomics and solve run on it
        # (2a) backward on its own (the (2b) backward would otherwise take D ≤ 4 with many columns)
        X = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)
        nmin = X.K2B_BWD_NCOL_MIN[]
        X.K2B_BWD_NCOL_MIN[] = typemax(Int)
        include(joinpath(@__DIR__, "..", "t09_ka2a_backward.jl"))
        X.K2B_BWD_NCOL_MIN[] = nmin
        include(joinpath(@__DIR__, "t09_2b_backward.jl"))
        include(joinpath(@__DIR__, "t09_2a_bwd_warp.jl"))
        include(joinpath(@__DIR__, "t09_skip_drift_sums.jl"))
        include(joinpath(@__DIR__, "t09_variables.jl"))     # every backward path with variables
        include(joinpath(@__DIR__, "t09_dense_forward.jl"))
        include(joinpath(@__DIR__, "t09_long_pass.jl"))
        # from here on backward_kernel = :auto selects (2b) where the rule says so: atomics and solve run on it
        include(joinpath(@__DIR__, "t11c_atomics.jl"))
        @testset "solve with device = :gpu" begin
            # the same problem solved on the host and on the device: same status, objective to 1e-8,
            # iterations within a few (atomics change the rounding)
            m = TestModels.b1()
            N, tf = 20, 10.0
            Us = 0.5 .* (2 .* rand(Random.Xoshiro(3), m.m, N) .- 1)
            V = CTQuantum.propagate_exact(CTQuantum.quProblem(m; N, tf, g = (v, Q) -> 0.0), Us, Float64[]).qN
            prob = CTQuantum.quProblem(m; N, tf, g = CTQuantum.StateTransfer(V[:, [1]]), columns = [1], ulo = [-1.0, -1.0], uup = [1.0, 1.0],
                                c = (u, v) -> [u[1]^2 + u[2]^2], clo = [-Inf], cup = [1.0])
            rc = CTQuantum.solve_problem(prob; threaded = false)
            rg = CTQuantum.solve_problem(prob; device = :gpu)
            @info "solve on the host and on the device" host = (rc.status, rc.iterations, rc.g, rc.substeps) device = (rg.status, rg.iterations, rg.g, rg.substeps)
            @test rg.converged && rg.status === rc.status && rg.substeps == rc.substeps
            @test abs(rg.g - rc.g) <= 1e-8 && rg.verification.Δ <= 1e-8
        end
        include(joinpath(@__DIR__, "t09_options.jl"))       # the GPU options of solve
        include(joinpath(@__DIR__, "t18_solution_gpu.jl"))  # the state and the costate of a solution
        @testset "refinement check on the device" begin
            # the verification: s against 2s on the device propagator, the same report as on the host, and
            # close to the exact one
            m = TestModels.b5a(4)
            N, tf = 10, 5.0
            n = CTQuantum.dimension(m)
            prob = CTQuantum.quProblem(m; N, tf, g = CTQuantum.GateFunctional(Matrix{ComplexF64}(LinearAlgebra.I, n, n)))
            U = 2 .* rand(Random.Xoshiro(5), m.m, N) .- 1
            # the same layout on both sides, that of the device: the selection of :auto depends on the device
            # (dense_max = 0: a split layout, whose error is not at rounding level)
            Pg = CTQuantum.Propagator(prob; substeps = 1, device = :gpu, dense_max = 0)
            Pc = CTQuantum.Propagator(prob; substeps = 1, threaded = false, dense_max = 0, layout = Pg.analysis.selected)
            rc = CTQuantum.verification(Pc, U, Float64[])
            rg = CTQuantum.verification(Pg, U, Float64[])
            rd = CTQuantum.verification(Pc, U, Float64[]; exact = true)
            @info "refinement check on the device" rc.Δ rg.Δ rd.Δ rg.time rd.time
            @test rg.reference === :refinement && rg.reference_substeps == 2
            @test rd.δ > 1e-6 && rd.Δ > 1e-8
            @test isapprox(rg.Δ, rc.Δ; atol = 1e-13) && isapprox(rg.δ, rc.δ; atol = 1e-12)
            @test isapprox(rg.δ, rd.δ; rtol = 0.05) && isapprox(rg.Δ, rd.Δ; rtol = 0.05)
        end
        @testset "device = :gpu through the extension (no backend keyword)" begin
            m = TestModels.b0()
            prob = CTQuantum.quProblem(m; N = 4, tf = 2.0, g = (v, Q) -> 0.0)
            # the same layout on both sides, that of the device: the selection of :auto depends on the device
            Pg = CTQuantum.Propagator(prob; substeps = 1, device = :gpu)
            Pc = CTQuantum.Propagator(prob; substeps = 1, threaded = false, layout = Pg.analysis.selected)
            U = 2 .* rand(m.m, 4) .- 1
            rg = CTQuantum.propagate!(Pg, U, Float64[])
            @test rg.qN isa CuArray
            @test Array(rg.qN) ≈ CTQuantum.propagate!(Pc, U, Float64[]).qN rtol = 1e-13
        end
    end
end
