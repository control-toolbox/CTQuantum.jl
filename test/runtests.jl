# Test entry point. Groups, chosen with the environment variable QUOC_TEST_GROUP:
#   fast (default): every push and pull request (CI);
#   slow: on demand, before merges that change the passes;
#   gpu: its own environment and entry point, test/gpu/runtests_gpu.jl,
#        on a machine with a GPU;
#   all: fast and slow.
# Makie has its own environment and entry point too, test/makie/runtests_makie.jl.

using CTQuantum, Test
include("internals.jl")

const GROUP = lowercase(get(ENV, "QUOC_TEST_GROUP", "fast"))
GROUP in ("fast", "slow", "gpu", "all") ||
    error("QUOC_TEST_GROUP = \"$GROUP\": expected fast, slow, gpu or all")
# the gpu group is not run by Pkg.test: an error rather than an empty, passing run
GROUP == "gpu" &&
    error("QUOC_TEST_GROUP = gpu: the gpu group has its own environment and entry point, " *
          "julia --project=test/gpu test/gpu/runtests_gpu.jl")

include("oracles.jl")
include("helpers.jl")

const FAST = String["t00_environment.jl", "t00_oracles.jl", "t00_model.jl", "t01_gates.jl", "t02_layers.jl", "t04_problem.jl", "t11b_cost.jl",
                      "t02_selection.jl", "t03_order.jl", "t04_unitarity.jl", "t04_drift.jl", "t05a_coefgrid.jl", "t05_gradient.jl", "t05b_oracle.jl", "t05c_skip_drift_sums.jl", "t07_seeds.jl", "t06_adcheck.jl", "t08_nlpmodel.jl", "t11_auto.jl", "t12_lbfgs_init.jl", "t12j_lbfgs_reset.jl", "t12b_bound_mult.jl", "t12c_multistart.jl", "t12d_record.jl", "t12e_linear_solver.jl", "t12f_options.jl", "t12g_options_page.jl", "t12h_no_solver.jl", "t12i_target.jl", "t13_verification.jl", "t15_targets.jl", "t16_ocm.jl", "t17_interface.jl", "t17b_routing.jl", "t17c_display.jl", "t17d_explicit.jl", "t18_solution.jl", "t19_trajectory.jl", "t20_device_memory.jl", "t21_plotting.jl", "t04_threads.jl"]
const SLOW = String["t02_selection_slow.jl", "t03_order_slow.jl", "t04_unitarity_slow.jl", "t04_drift_slow.jl", "t05_gradient_slow.jl", "t06_adcheck_slow.jl", "t10_endtoend.jl", "t09_ka2a_forward.jl", "t09_ka2a_backward.jl"]

@testset "CTQuantum ($GROUP)" begin
    @test CTQuantum isa Module
    if GROUP in ("fast", "all")
        for f in FAST
            include(f)
        end
    end
    if GROUP in ("slow", "all")
        for f in SLOW
            include(f)
        end
    end
end
