# T9 for the warp-reduced (2a) backward gate kernel of the CUDA extension:
# with backward_kernel = :k2a, the gradients, accumulators and drifts
# against the array path at ≤ 1e-12 (atomics), with the warp kernel and with the
# KernelAbstractions kernel on CUDA; B4 p = 6 (D = 3, 6), B5(a) p = 8 (D = 2, 4), the T1 model
# (D = 9); three adjoints, one at an internal point; and the compile-time checks at
# D = 2, 3, 4, 6. Included by runtests_gpu.jl after t09_2b_backward.jl (t9b2_check, t9_mixed_model).

using Test, CUDA, LinearAlgebra, Random
import Main.TestModels as B

const X2AW = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)

@testset "T9 (2a) backward, warp reduction against the KernelAbstractions kernel on CUDA ($name)" for (name, model) in
        (("B4 p=6", B.b4(6)), ("B5(a) p=8", B.b5a(8)), ("T1 mixed", t9_mixed_model()))
    # skip = false: the sums of the drift-only blocks formed too (the skip off), so that the warp kernel's D = 4, 6
    # reductions are still compared (with the skip those blocks run the apply-only kernel on both sides)
    for on in (true, false), skip in (true, false)
        CTQuantum.BWD_GATE_GPU_ON[] = on
        CTQuantum.SKIP_DRIFT_SUMS[] = skip
        before = X2AW.K2A_BWD_WARP_CALLS[]
        r = try
            t9b2_check(model; layout = :auto, backward_kernel = :k2a)
        finally
            CTQuantum.SKIP_DRIFT_SUMS[] = true
        end
        @test !r.ran                                                    # not the (2b) backward
        @test (X2AW.K2A_BWD_WARP_CALLS[] > before) == on                # the warp kernel ran iff on
        @info "T9 (2a) backward $name, warp = $on, skip = $skip" errors = (r.eg, r.ea, r.ed)
    end
    CTQuantum.BWD_GATE_GPU_ON[] = true
end

@testset "T9 (2a) backward, warp reduction: compile-time checks (D = $D)" for D in (2, 3, 4, 6)
    n, k = 2D, 2
    Q = CUDA.zeros(ComplexF64, n, k, 1); Λ = CUDA.zeros(ComplexF64, n, k, 1)
    Tacc = CUDA.zeros(Float64, D, D, 2, 1, 1); G = CUDA.zeros(ComplexF64, D, D, 1)
    bases = CuArray(Int32.(collect(0:D:n-1))); offs = CuArray(Int32.(collect(0:D-1))); aslot = CuArray(Int32[1])
    NW = 4
    args = (Q, Λ, Tacc, G, 1, bases, offs, Int32(2), Int32(k), Int32(1), Int32(1), aslot, Int32(4), Val(D), Val(NW))
    kern = @cuda launch = false always_inline = true X2AW.k2a_bwd_warp_kernel!(args...)
    tt = Tuple{map(a -> typeof(cudaconvert(a)), args)...}
    ptx = sprint(io -> CUDA.code_ptx(io, X2AW.k2a_bwd_warp_kernel!, tt; kernel = true, always_inline = true))
    cnt(r) = count(_ -> true, eachmatch(r, ptx))
    nlocal = cnt(r"(ld|st)\.local") + cnt(r"__local_depot") + cnt(r"cvta\.local") + cnt(r"throw_|report_exception")
    nfma = cnt(r"fma\.rn\.f64")
    regs = CUDA.registers(kern)
    @info "T9 (2a) backward warp kernel, compile-time, D = $D" fma = nfma local_accesses = nlocal local_bytes = CUDA.memory(kern).local registers = regs
    @test nlocal == 0
    @test CUDA.memory(kern).local == 0
    @test nfma >= 3 * (4 * D^2 - 4D)
    @test regs <= 255 && regs * 32NW <= 65536
    @test !occursin(r"(div|rem)\.(s|u)64", ptx)
end
