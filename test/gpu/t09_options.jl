# The GPU options of solve (the threads of the (2b) passes, k2a_skip_max_D) and the internal settings (forward_kernel, the
# thresholds of the (2b) paths, the (2a) backward kernels; keyword gpu_knobs) change the configuration launched (read back with
# gpu_resolved of the extension) and leave the gradient unchanged (to rounding: the accumulators use atomics); an
# option given overrides the process-wide Ref, left to its default it leaves the choice to the Ref; and autotune
# gives the choices of solve on the device. Included by runtests_gpu.jl.

using Test, CUDA, LinearAlgebra, Random
using CTQuantum: quProblem, GateFunctional
import Main.TestModels as B

const XO = Base.get_extension(CTQuantum, :CTQuantumCUDAExt)

_gate_problem(m; N = 4) = (n = CTQuantum.dimension(m);
    quProblem(m; N, tf = 2.0, g = GateFunctional(Matrix{ComplexF64}(I, n, n)), ulo = fill(-1.0, m.m), uup = fill(1.0, m.m)))

# the gradient at the start and the GPU configuration launched, for the GPU settings `knobs` (the others left to the Refs)
function _grad_cfg(prob; backward_kernel = :auto, layout = :auto, knobs...)
    nlp = CTQuantum.quNLPModel(prob; substeps = 1, device = :gpu, backward_kernel, layout, gpu_knobs = (; knobs...))
    e = CTQuantum._backward!(nlp, nlp.meta.x0)
    return copy(e.g), XO.gpu_resolved(nlp.P)
end

_rel(a, b) = norm(a - b) / norm(b)

@testset "GPU options: the configuration launched, the gradient unchanged" begin
    # B4 p = 6 (D = 3, 6): (2b) forward, (2b) backward with the shared slab for D = 6
    p4 = _gate_problem(B.b4(6))
    g0, c0 = _grad_cfg(p4)
    @test c0.forward.kernel === :k2b && c0.backward.kernel === :k2b && c0.backward.DMIN == 5 && c0.backward.VS == 72
    @test c0.backward_shared_min_D == 5 && c0.backward_owner_min_D == 7
    for (label, kw, check) in (
            ("forward threads 128", (; gpu_threads_forward = 128), c -> c.forward.threads == 128),
            ("backward threads 128", (; gpu_threads_backward = 128), c -> c.backward.kernel === :k2b && c.backward.threads == 128),
            ("backward threads 32", (; gpu_threads_backward = 32), c -> c.backward.threads == 32),
            ("forward (2a)", (; forward_kernel = :k2a), c -> c.forward.kernel === :k2a && c.backward.kernel === :k2b),
            ("no slab: (2a) backward", (; backward_shared_min_D = typemax(Int)), c -> c.backward.kernel === :k2a),
            ("owner from D = 5", (; backward_owner_min_D = 5), c -> c.backward.kernel === :k2b && c.backward.DOWN == 5 && c.backward.VS == 0),
            ("owner from D = 5, 128 threads", (; backward_owner_min_D = 5, gpu_threads_backward = 128),
             c -> c.backward.DOWN == 5 && c.backward.threads == 128))
        g, c = _grad_cfg(p4; kw...)
        @test check(c)
        @test _rel(g, g0) <= 1e-12
        @info "GPU option $label" c.forward c.backward rel = _rel(g, g0)
    end
    # the (2a) backward: the warp kernel with its threads and columns, or the KernelAbstractions kernel
    before = XO.K2A_BWD_WARP_CALLS[]
    g, c = _grad_cfg(p4; backward_kernel = :k2a, k2a_warp_threads = 64, k2a_warp_cols = 2)
    @test c.backward.kernel === :k2a && c.k2a_warp_threads == 64 && all(x -> x.cols == 2, c.k2a_warp_cols)
    @test XO.K2A_BWD_WARP_CALLS[] > before && _rel(g, g0) <= 1e-12
    before = XO.K2A_BWD_WARP_CALLS[]
    g, c = _grad_cfg(p4; backward_kernel = :k2a, k2a_warp_kernel = false, k2a_workgroup = 32, k2a_cols_per_item = 4)
    @test XO.K2A_BWD_WARP_CALLS[] == before && _rel(g, g0) <= 1e-12
    @test all(x -> x.workgroup == min(32, CTQuantum._bwd_wg(x.D)), c.k2a_workgroup)
    # k2a_skip_max_D: the D = 6 drift-only block of B4 skipped (default 12) or kept by the warp kernel
    # and cleared (0), or skipped at every size (typemax): the same gradient
    for d in (0, 6, typemax(Int))
        g, _ = _grad_cfg(p4; backward_kernel = :k2a, k2a_skip_max_D = d)
        @test _rel(g, g0) <= 1e-12
    end
    # :k2b refused without the slab (as backward_kernel = :k2b), forward_kernel = :k2b refused where (2b) cannot run
    @test_throws ArgumentError _grad_cfg(p4; backward_kernel = :k2b, backward_shared_min_D = typemax(Int))
    p5 = _gate_problem(B.b5a(6))                                   # n = 64: the dense layout (D = 64 > 16)
    @test_throws ArgumentError _grad_cfg(p5; layout = :dense, forward_kernel = :k2b)
    @test _grad_cfg(p5; layout = :dense)[2].forward.kernel === :k2a

    # B2(b) p = 4 (D = 9): the rows of the forward from forward_rows_min_D; none with typemax(Int)
    p2 = _gate_problem(B.b2b(4))
    g0, c0 = _grad_cfg(p2)
    @test c0.forward.kernel === :k2b && c0.forward.rows == (9,) && c0.forward_rows_min_D == 9
    g, c = _grad_cfg(p2; forward_rows_min_D = typemax(Int))
    @test c.forward.rows == () && _rel(g, g0) <= 1e-12
    g, c = _grad_cfg(p2; forward_rows_min_D = 0, gpu_threads_forward = 256)
    @test c.forward.threads == 256 && 9 in c.forward.rows && _rel(g, g0) <= 1e-12

    # B5(b) p = 3 (D = 16): the owner variant; without it (2a)
    p6 = _gate_problem(B.b5b(3))
    g0, c0 = _grad_cfg(p6)
    @test c0.backward.kernel === :k2b && c0.backward.DOWN == 7
    g, c = _grad_cfg(p6; backward_owner_min_D = typemax(Int))
    @test c.backward.kernel === :k2a && _rel(g, g0) <= 1e-12
end

@testset "GPU options: an option given overrides the Ref, the Ref is the default" begin
    p4 = _gate_problem(B.b4(6))
    try
        XO.K2B_BWD_THREADS[] = 32
        @test _grad_cfg(p4)[2].backward.threads == 32                        # the Ref decides by default
        @test _grad_cfg(p4; gpu_threads_backward = 128)[2].backward.threads == 128   # the option overrides it
        CTQuantum.FORWARD_2B_ON[] = false
        @test _grad_cfg(p4)[2].forward.kernel === :k2a
        @test _grad_cfg(p4; forward_kernel = :auto)[2].forward.kernel === :k2b
        # through solve: the options given are explicit, the others follow the Refs
        r = CTQuantum.solve_problem(p4; device = :gpu, substeps = 1, max_iter = 2, verify = false)
        @test r.options.forward_kernel === :k2a && r.options.gpu_threads_backward == 32
        @test occursin("FORWARD_2B_ON", r.options.rules.forward_kernel)
        r = CTQuantum.solve_problem(p4; device = :gpu, substeps = 1, max_iter = 2, verify = false, gpu_threads_backward = 64)
        @test r.options.forward_kernel === :k2a && r.options.gpu_threads_backward == 64
    finally
        XO.K2B_BWD_THREADS[] = 0
        CTQuantum.FORWARD_2B_ON[] = true
    end
end

@testset "autotune gives the choices of solve on the device ($label)" for (label, kw) in (
        ("defaults", (;)), ("threads", (; gpu_threads_backward = 128, gpu_threads_forward = 128)),
        ("(2a) backward", (; backward_kernel = :k2a, k2a_skip_max_D = 0)))
    p4 = _gate_problem(B.b4(6))
    o = (; substeps = 1, max_iter = 5, verify = false, kw...)
    a = CTQuantum.autotune(p4; device = :gpu, o...)
    r = CTQuantum.solve_problem(p4; device = :gpu, o...)
    @test keys(a) == keys(r.options)
    for k in keys(a)
        k === :lbfgs_init_value && continue                       # from a gradient with atomics: to rounding
        a[k] == r.options[k] || @info "autotune and solve differ on the device" k a[k] r.options[k]
        @test a[k] == r.options[k]
    end
    @test isapprox(a.lbfgs_init_value, r.options.lbfgs_init_value; rtol = 1e-10)
    @test a.forward_kernel in (:k2a, :k2b) && a.gpu_device isa String && a.gpu_internal.forward_rows_min_D == 9
    @test occursin(r"\n  forward_kernel +:k2", sprint(show, MIME"text/plain"(), a))
    @info "autotune on the device ($label)" a.forward_kernel a.backward_kernel a.gpu_threads_forward a.gpu_threads_backward a.forward_rows a.backward_shape
end

# a stage that starts at g_target runs no solver: its options are still those of a solve, and the result is verified
@testset "g_target on the device" begin
    p4 = _gate_problem(B.b4(6))
    r0 = CTQuantum.solve_problem(p4; device = :gpu, substeps = 1, max_iter = 20, retry = :none)
    r = CTQuantum.solve_problem(p4; device = :gpu, substeps = 1, u0 = r0.u, g_target = 1.0001 * r0.g)
    @test r.status === :target && r.converged && r.iterations == 0 && r.verification.g_exact <= 1.0001 * r0.g
    @test r.options.backward_kernel === r0.options.backward_kernel && r.options.gpu_threads_backward == r0.options.gpu_threads_backward
    s = CTQuantum.solve_problem(p4; device = :gpu, substeps = 1, g_target = 1.0001 * r0.g, retry = :none)
    @test s.status === :target && 0 < s.iterations <= 20
end
