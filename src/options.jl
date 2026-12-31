# The options of `solve`, with their defaults and checks.
#
# One source of truth: `OPTION_SPECS` lists every option with its default, the values
# allowed, its group and its documentation. The docstring of `SolveOptions` and `option_table()` are generated
# from it; the struct below holds the same defaults (a test checks the names and the defaults against the specs),
# and `solve_options` the checks.

# the keys that CTQuantum sets itself in the options of MadNLP and of Ipopt, and the CTQuantum option that sets each (an
# entry of `madnlp_options` or `ipopt_options` with one of these keys is an error that names the CTQuantum option)
const MADNLP_SET_BY_QUOC = Dict{Symbol,String}(
    :hessian_approximation => "nothing: quOC fixes it (CompactLBFGS, the quasi-Newton approximation)",
    :kkt_system => "nothing: quOC fixes it (SparseKKTSystem)",
    :linear_solver => "linear_solver",
    :tol => "tol", :acceptable_tol => "tol (quOC sets acceptable_tol = tol)",
    :acceptable_iter => "tol (the acceptable stop is off)",
    :max_iter => "max_iter", :max_wall_time => "max_time",
    :quasi_newton_options => "lbfgs_history, lbfgs_init and lbfgs_init_value",
    :barrier => "barrier and mu_init",
    :dual_initialized => "nothing: quOC sets it for the warm start of a refinement stage (substeps = :auto)",
    # CTQuantum's rules assume MadNLP's defaults of these: lbfgs_init_value = :auto inverts the objective scale
    # (nlp_scaling_max_gradient = 100), the barriers use barrier_tol_factor = 10
    :nlp_scaling => "nothing: lbfgs_init_value = :auto assumes MadNLP's objective scaling",
    :nlp_scaling_max_gradient => "nothing: lbfgs_init_value = :auto assumes MadNLP's objective scaling",
    :barrier_tol_factor => "nothing: the barrier updates of quOC assume MadNLP's barrier_tol_factor = 10",
    :print_level => "print_level", :intermediate_callback => "callback (and stall_window, lbfgs_reset)",
    :bound_mult_init_val => "bound_mult_init",
    # an option of MadNLP 0.12: a set of options (the refinement, the scaling, ...) that the check of the keys does not see
    :preset => "nothing: quOC keeps MadNLP's default preset; pass the options of the preset one by one")
const IPOPT_SET_BY_QUOC = Dict{Symbol,String}(
    :hessian_approximation => "nothing: quOC fixes it (limited-memory)",
    :limited_memory_max_history => "lbfgs_history", :limited_memory_initialization => "lbfgs_init",
    :tol => "tol", :acceptable_tol => "tol (quOC sets acceptable_tol = tol)",
    :acceptable_iter => "tol (the acceptable stop is off)", :max_iter => "max_iter", :max_wall_time => "max_time",
    :mu_init => "mu_init", :bound_mult_init_val => "bound_mult_init", :print_level => "print_level",
    :callback => "callback", :x0 => "u0 and v0",
    :y0 => "nothing: quOC sets it for the warm start of a refinement stage (substeps = :auto)",
    :zL0 => "nothing: quOC sets it for the warm start of a refinement stage (substeps = :auto)",
    :zU0 => "nothing: quOC sets it for the warm start of a refinement stage (substeps = :auto)")

const OPTION_GROUPS = ("discretisation", "device/kernels", "NLP solver", "robustness", "start", "output")

_spec(name, default, allowed, group, doc) = (; name, default, allowed, group, doc)

"""
    OPTION_SPECS

The options of `solve`: one `NamedTuple` `(name, default, allowed, group,
doc)` per option, in the order of `SolveOptions`. `allowed` is a tuple of the values allowed, where a string
describes a range or a type. The docstring of `SolveOptions` and `option_table()` are generated from it.
"""
const OPTION_SPECS = [
    _spec(:solver, :madnlp, (:madnlp, :ipopt), "NLP solver",
          "The NLP solver: MadNLP (`CompactLBFGS`, `SparseKKTSystem`) or Ipopt (limited memory). " *
          "When to change: Ipopt as a second opinion where MadNLP stalls (both are run in robustness studies); " *
          "with quOC's default settings neither is uniformly better (same order of iterations and time per " *
          "iteration); MadNLP converges on the B4 gates where Ipopt stalls (`p = 3` to 5), and on the B5(a) chains " *
          "Ipopt was 1.4 to 15 times faster, with MUMPS in MadNLP (not measured again with `LDLSolver`). `barrier`, " *
          "`linear_solver`, `lbfgs_init_value`, `lbfgs_reset` and `stall_window` are MadNLP only."),
    _spec(:substeps, :auto, (:auto, "an integer ≥ 1"), "discretisation",
          "The substeps `s` per interval. `:auto`: solve with `s = 1`, verify, and while `Δ > refine_tol` and fewer " *
          "than `max_doublings` doublings, double `s` and solve again warm-started. " *
          "When to change: a fixed integer for short probes and timings (no verification loop, one stage); keep " *
          "`:auto` for a final solve. Resolved: the final `s`."),
    _spec(:composition, :bm4, (:bm4, :bm6, :yoshida, :strang), "discretisation",
          "The splitting composition: Blanes-Moan order 4, order 6, Yoshida, Strang. Default BM4: geometric " *
          "mean of the solver time 0.61 of Yoshida's against 0.82 for BM6; in the benchmark of the compositions " *
          "(CPU, H100, A100) BM6 takes 1.1 to 1.3 times the time of BM4 in geometric mean, and from 0.26 to 3.2 " *
          "times case by case, through its iteration counts. When to change: `:bm6` only as an accuracy check on a demanding case; " *
          "`:strang` and `:yoshida` for comparisons."),
    _spec(:dense_max, 64, ("an integer ≥ 0",), "discretisation",
          "The largest `n` for which the dense candidate (one block, `D = n`) is considered by the layout selection; " *
          "`0`: never. When to change: `0` to force a split layout on a small problem (tests, studies); no " *
          "measurement calls for a larger value."),
    _spec(:layout_intervals, 10, ("an integer ≥ 1",), "discretisation",
          "The intervals of the measured-error tie-break between near-minimum layout candidates. When to " *
          "change: rarely; no measurement."),
    _spec(:dense_max_verify, 1024, ("an integer ≥ 0",), "discretisation",
          "Up to this `n` a tie between layout candidates is decided by their errors, measured against the dense " *
          "propagator on a few intervals; above it, by an estimate from the commutators. It has no effect on the check of " *
          "the result (`verify`, `exact_check`). When to change: rarely; no measurement."),
    _spec(:verify, true, (true, false), "discretisation",
          "Check the solution: the controls are propagated with `s` and `2s` substeps, the states are extrapolated, and " *
          "the cost and the constraints on the state are compared with those of the model (`Δ`). `substeps = :auto` needs it. " *
          "It costs about three propagations: on an H100, 0.6 s at `n = 768` and 2 s at `n = 1024` (gates, 1000 intervals). " *
          "It is an estimate of the error, not a bound. When to change: `false` for probes and timings with a fixed `substeps`."),
    _spec(:exact_check, false, (true, false), "discretisation",
          "Compare the result returned, once, with the exact propagation of its controls (exponentials of the full matrix, on " *
          "the CPU): `infos(sol)[:exact_check]`. Its time is not in the time of the solve; it is in " *
          "`infos(sol)[:timings][:exact_check]`. If it finds `Δ > refine_tol` or a missed `g_target`, a warning says so, and " *
          "`successful(sol)` is `false` (with a fixed `substeps`, only for the target). When to change: `true` for a final " *
          "result, when the time allows it: with 1000 intervals, about 2 s at `n = 96`, 70 s at `n = 384`, 7 min at " *
          "`n = 768` and 15 min at `n = 1024`."),
    _spec(:refine_tol, 1e-8, ("a number > 0",), "discretisation",
          "The discrepancy `Δ` below which the solution counts as refined. When to change: looser when the " *
          "target accuracy of `g` is looser; no measurement."),
    _spec(:max_doublings, 4, ("an integer ≥ 0",), "discretisation",
          "The most doublings of `s` in the `:auto` loop. When to change: `0` stops after the first stage; no " *
          "measurement."),
    _spec(:device, :cpu, (:cpu, :gpu), "device/kernels",
          "Where the passes run, the user's choice: `:gpu` needs a usable GPU (`using CUDA` loaded and " *
          "`CUDA.functional()`, `gpu_available()`), else an error. The NLP solver always runs on the CPU. When to " *
          "change (measured on B4 and B5(a), seconds per iteration): for gates (all `n` columns) the GPU wins from " *
          "`n = 48`, by 2.7 to 45 times from `n = 96`; below `n = 48` the CPU is as fast or faster (B5(a) `p = 4`, " *
          "`n = 16`: 0.03 s against 0.68 s on an H100); for transfers (one column, one start per case, an H100 " *
          "against 16 cores of an AMD EPYC 9124) the GPU is 1.2 times faster at `n = 256` and 2.5 to 3 times from " *
          "`n = 384` to `n = 1024`."),
    _spec(:backward_kernel, :auto, (:auto, :k2a, :k2b), "device/kernels",
          "The backward kernel on the GPU. `:auto`: (2b) when every block has `D ≤ 16` (register path " *
          "`D ≤ 4`; shared accumulators for `D = 5, 6`; the owner variant from `D = 7`), the columns and accumulators fit in shared memory and the device rule " *
          "`k2b_bwd_select` picks it, else (2a); no column threshold. `:k2a`; `:k2b`, an error when it does not " *
          "apply. " *
          "When to change: for a problem without variables (`q = 0`, the sums of the drift-only blocks and of the drift diagonal terms are skipped) (2b) " *
          "is faster on every case measured (H100: B4 `p = 9` 0.35 s against 0.69 s, B5(b) `p = 5` 1.3 s against 11.2 s; " *
          "A100: B4 `p = 9` 0.87 s against 1.10 s); with variables all the sums are computed, and on an A100 `:k2a` is " *
          "then faster on B4 `p = 9` (1.32 s against 1.73 s), not on the other cases measured nor on an H100. Ignored " *
          "on the CPU. Resolved: the kernel that ran (`:cpu` on the CPU)."),
    _spec(:gpu_threads_forward, 0, (0, "a multiple of 32 in 32:1024"), "device/kernels",
          "Threads per block of the (2b) forward; `0`: the built-in rule `k2b_threads(n, Dmax)`. When to change: a " *
          "short sweep over 32, 64, 128, 256 can gain up to 10 %. Measured on an H100 against the rule: 7 to 9 % " *
          "faster on B5(b) `p = 5` (32 threads, the rule gives 64), B5(b) `p = 4` (128, the rule gives 64) and B2(b) " *
          "`p = 5` (256, the rule gives 128), little or nothing on the other cases; on an A100, 10 % on B5(a) `p = 10` " *
          "(128, the rule gives 64). Ignored with (2a) and on the CPU. Resolved: the threads launched by the forward " *
          "that ran ((2a): its workgroup size, 256)."),
    _spec(:gpu_threads_backward, 0, (0, "a multiple of 32 in 32:1024"), "device/kernels",
          "Threads per block of the (2b) backward; `0`: the built-in rules (register path 32 below `n = 256`, 64 " *
          "from it; shared accumulators 64, 128 when one block fits per SM; owner variant 128 below " *
          "`n = 256` from compute capability 9 (H100), else 64). When to change: 64 is the best or within 10 % on 9 of 10 H100 rows of B4, but B4 " *
          "`p = 7` with ¹⁴N (`n = 576`) is 1.46 times faster at 32. " *
          "Ignored with (2a) and on the CPU. Resolved: the threads launched, `nothing` when (2a) ran."),
    _spec(:k2a_skip_max_D, 12, ("an integer ≥ 0", "typemax(Int)"), "device/kernels",
          "On the (2a) backward with the warp kernel, the sums of a drift-only block of a problem without " *
          "variables are skipped (an apply-only kernel) up to this block size `D`; above it the warp kernel keeps " *
          "the sums, which are then cleared. `0`: never skipped there; `typemax(Int)`: skipped at every " *
          "size. When to change: `6` on an A100 that runs (2a) on `D = 9` blocks (B2(b) `p = 5`: the apply-only " *
          "kernel takes 2.305 s against 1.131 s with the sums; the H100 gains 1.30 times, hence the default); at " *
          "`D = 16` the apply-only kernel is slower on the H100 (23.98 against 11.18 s, B5(b) `p = 5`). The (2b) " *
          "paths, the KernelAbstractions (2a) kernel and the CPU always skip."),
    _spec(:tol, 1e-8, ("a number in (0, 1e-6]",), "NLP solver",
          "The optimality tolerance of the solver (`acceptable_tol = tol`, the acceptable stop off); never " *
          "above `1e-6`. When to change: looser (up to the `1e-6` cap) for probes; a solve stops on the KKT " *
          "conditions, not on `g`: to stop at a value of `g`, use `g_target`."),
    _spec(:g_target, nothing, (nothing, "a number (≥ 0 for an infidelity)"), "NLP solver",
          "The value of the cost that is good enough: the solve stops at the first iterate with `g ≤ g_target` and the " *
          "constraints met to `tol`, then verifies it and, with `substeps = :auto`, doubles the substeps while " *
          "`Δ > refine_tol` or the reference value `g_exact` is above the target. `successful(sol)` then says whether the " *
          "target is reached (status `:target`, else `:target_missed` where the solver converged above it; as without a " *
          "target, it is also `false` when the doublings end with `Δ > refine_tol`), and " *
          "`retry`, where it applies, runs whenever the target is missed, also after a solve that converged to a poor " *
          "local minimum. `nothing`: the solve stops on `tol` only. When to change: whenever the infidelity needed is " *
          "known; on larger problems the solver can spend most of its iterations below it. A negative target for an " *
          "infidelity, which is never negative, is an error."),
    _spec(:max_iter, 3000, ("an integer ≥ 1",), "NLP solver",
          "The most iterations of one solver run (each refinement stage, attempt or probe is one run). When to " *
          "change: a few to a few hundred for probes; below `retry_after` (500 by default) it also disables `retry`."),
    _spec(:max_time, Inf, ("a number > 0", Inf), "NLP solver",
          "Wall-clock seconds for the whole `solve`: each solver run gets the time left (MadNLP and Ipopt " *
          "`max_wall_time`), and no new stage (refinement, multistart probe or continuation, " *
          "retry) starts once it is spent; the result is then the best so far, with status `:max_time`; its verification comes after the limit. " *
          "When to change: set it for every probe and for runs under a job time limit."),
    _spec(:lbfgs_history, 100, ("an integer ≥ 1",), "NLP solver",
          "The limited-memory history. When to change: keep 100; not below 60. Measured (B0 and " *
          "B1, 40 to 320 unknowns): history 20 fails on the B1 gate and the B0 minimum time; 40 sufficed with MadNLP " *
          "and 60 with Ipopt. Gates of spin chains reached `tol` only with a history of about twice the unknowns " *
          "(300 on B5(a) `p = 4`, `N = 20`): a longer history is worth a try there. With MadNLP and MUMPS the solver's own time grows with it, " *
          "`linear_solver = :ldl` removes most of that cost."),
    _spec(:lbfgs_init, :scalar2, (:scalar1, :scalar2, :scalar3, :scalar4), "NLP solver",
          "The initial scaling of the limited-memory matrix. When to change: rarely; `:scalar1` (the " *
          "solvers' default) rejects most trial points (B0 gate, MadNLP: 7173 forward passes for 1138 iterations " *
          "against 208 for 198 with `:scalar2`), `:scalar4` fails on B0 and B1. With constraints (CPU, `n <= 64`, 8 " *
          "problems), `:scalar1` was often faster, but converged from 2 of 5 starts of the tutorial's minimum time (5 " *
          "of 5 with `:scalar2`) and ended at a longer time on a three-spin one (4.35 against 2.98)."),
    _spec(:lbfgs_init_value, :auto, (:auto, "a number > 0"), "NLP solver",
          "`:auto`: MadNLP's first matrix is the identity of its scaled problem, as Ipopt's; a positive number is " *
          "passed to MadNLP as `init_value` (MadNLP only; madsuite-org/MadNLP.jl#751). `:auto` mirrors " *
          "MadNLP 0.11.0 and 0.12.0 and throws on another MadNLP version. It sets the first matrix only: a " *
          "diagonal left too large by a later update is the matter of `lbfgs_reset`. When to change: rarely; `1` gives " *
          "MadNLP's own first matrix, which stalls on the reproducer of that issue unless `lbfgs_reset = :auto` " *
          "resets it. Ignored with Ipopt. Resolved: the value passed (`nothing` with Ipopt)."),
    _spec(:lbfgs_reset, :auto, (:auto, :none), "NLP solver",
          "`:auto`: when MadNLP's limited-memory matrix has lost its memory (two updates skipped in a row, for want of " *
          "curvature) and has stayed so for 10 iterations in a row, its diagonal is set to the identity of the scaled " *
          "problem, as at the start; MadNLP keeps the last diagonal, and if every later update is skipped the solve goes " *
          "on with that fixed, often tiny, step until `max_iter` (madsuite-org/MadNLP.jl#751). A shorter spell ends with " *
          "the next accepted update, and is left alone. Measured: a one-qubit gate with bounded controls, two " *
          "variables and equality and nonlinear constraints converges for 14 of 14 numbers of steps from 6 to 40 " *
          "(10 of 14 with `:none`, which stops at `max_iter` for 20 to 26 steps); the constrained examples of OptimalControlModels and the benchmark cases B4 (3 to 6 " *
          "sites) and B5(a) (4 to 6 sites) on CPU give the same result and iterations as `:none`, in the same time; " *
          "B4 (8 sites, gate) on GPU converges in 372 iterations (377 with `:none`). Mirrors MadNLP 0.11.0 and 0.12.0 " *
          "and throws on another version. When to change: `:none` gives MadNLP's own behaviour. Ignored with Ipopt. " *
          "Resolved: `nothing` with Ipopt; the number of resets (a diagonal different from 1 set, and kept by the next " *
          "iteration) is in `lbfgs_resets` of the history of the result."),
    _spec(:barrier, :auto, (:auto, :quality_function, :monotone, :loqo), "NLP solver",
          "MadNLP's barrier update: `:monotone` (MadNLP's default), the adaptive quality function, `:loqo`. `:auto` " *
          "takes `:monotone` for a minimum time (a free final time) or a constraint at the final time, and for a gate " *
          "(an infidelity on every column of the propagator, whether written as a gate or a transfer) with bounds only and `n <= 192`, and the quality function otherwise. In minimum " *
          "time (CPU, 8 problems with constraints, both versions of Julia), `:monotone` converged 16 of 16 times on one " *
          "qubit from random starts in a median of 94 iterations, the quality function 8 of 16 (MUMPS) and 13 of 16 (LDL) in " *
          "890 to 1410; from a given start the quality function failed 3 of 16 times, `:monotone` never. With a fixed time " *
          "and constraints (CPU, 4 problems, `n <= 64`) both converged about as often, in similar numbers of iterations: the quality " *
          "function is the default there, not a measured choice. On a one-qubit gate with constraints it stopped at " *
          "`max_iter` for 4 of 14 numbers of steps, and `:monotone` for none; the cause was the L-BFGS diagonal of " *
          "MadNLP, not the update, and with `lbfgs_reset = :auto` the quality function converges for all 14. On gates (H100, `N = 1000`, bounds only, 11 starts per case, without the " *
          "start whose controls define the targets), where both converged `:monotone` took 1.1 to 3.2 times less time " *
          "up to `n = 192` (B4 `p = 6`, `n = 96`: mean 48 s against 143 s) and the same time at `n = 384`, hence the " *
          "limit. It converged more often on B4 `p = 4` (`n = 24`, 11 of 11 against 4 of 11) and B5(a) `p = 4` (9 " *
          "against 8), as often on B2(c) and B4 `p = 6` to 8, and less often on B4 `p = 3` and `p = 5` (`n = 12` " *
          "and 48: 6 and 8 of 11 against 11 of 11), where the probes of `retry` under the quality function led to a " *
          "solution and those under `:monotone` mostly did not. On 8 further starts of each, both converged from all 8 on B4 " *
          "`p = 5`, `:monotone` 1.9 times faster, but on B4 `p = 3` `:monotone` converged from 3 only (the 5 others ended at " *
          "an infidelity of 3.6e-4), the quality function from all 8 and in less time. B4 `p = 3` (9 of 19 starts in " *
          "all, against 19 of 19) is a known exception to the rule, which no limit on `n` describes, since `p = 4` goes " *
          "the other way: there, take `:quality_function`. " *
          "A warm-started refinement stage and the continuation of a multistart use `:monotone` from " *
          "`mu_init = 1e-6`, except under `:loqo`, which keeps its own update from the same `mu_init`: on 77 refined " *
          "solves (CPU, `n <= 64`) the quality function took 1.22 times the iterations of `:monotone` in the warm " *
          "stages (1.57 in minimum time), for the same costs. When to change (where the " *
          "update chosen stalls): the other one. Away from gates, on the transfers of B4 and B5 with `n >= 96`, the quality " *
          "function converged on 6 problems of 9, `:monotone` on 1 of 5. " *
          "With `linear_solver = :ldl`, `:monotone` was faster on B5(a) `p = 4` (CPU, 34 s " *
          "against 228 s) and slower on B5(b) `p = 4` and B2(b) `p = 5` (A100, 1294 against 635 s, 2994 against " *
          "1612 s). MadNLP only (Ipopt: its `mu_strategy`, through `ipopt_options`). Resolved: the update of the " *
          "stage returned."),
    _spec(:linear_solver, :auto, (:auto, :ldl, :mumps), "NLP solver",
          "MadNLP's linear solver. `:auto`: `LDLSolver`, also with constraints (a departure from MadNLP's default, " *
          "MUMPS), and MUMPS when `madnlp_options` sets options of MUMPS only. When to change: `:mumps` only for comparisons. With constraints (CPU, 8 problems), `LDLSolver` took " *
          "the same iterations as MUMPS with a fixed time, in 2 to 4 times less time, and converged as often or more " *
          "often in minimum time, except the tutorial's with `:monotone` (8 against 10 of 10). `LDLSolver` costs 14 to 18 times less per iteration outside the passes (B5(a) `p = 4`, " *
          "CPU: about 230 s against 3400 to 5100 s with the quality function); on the A100, B5(b) `p = 4` 635 s " *
          "against 3476 s and B2(b) `p = 5` 1612 s against 4663 s (the later runs also have faster GPU kernels); " *
          "where the passes dominate it gains nothing (B5(b) `p = 5` CPU, monotone, 106738 s against 104765 s). " *
          "The second solve after a false `infeasible_problem_detected` (see `mu_init`) uses `LDLSolver` whatever this " *
          "option, without the options of MUMPS of `madnlp_options`: from 14 such points in minimum time (CPU, " *
          "`n <= 8`), a second solve with MUMPS stopped there again 3 times, and a third one with MUMPS once more " *
          "on 1 of the 3, while `LDLSolver` converged from all of them. " *
          "MadNLP only (Ipopt: MUMPS, its default, unless `ipopt_options` sets `linear_solver`). Resolved: the " *
          "solver of the first solve; the rule says when the second solve, with `LDLSolver`, is the one returned."),
    _spec(:mu_init, 0.1, ("a number > 0",), "NLP solver",
          "The initial barrier parameter (MadNLP's barrier update; Ipopt's `mu_init`); `1e-6` for a warm-started " *
          "refinement stage with MadNLP, and, when it is `0.1` (the default), for a first solve with MadNLP and `barrier = :auto` " *
          "in minimum time (or with a constraint at the final time) from a `u0` that satisfies the constraints: a warm " *
          "start. From such a start (one qubit, 16 runs) it converged in 25 iterations against 85 for `:monotone` from " *
          "`0.1`, and never ended above its start; on a three-spin minimum time (`n = 8`) it took 909 iterations " *
          "against 434, and once stopped at a false infeasibility. Also `1e-6`, with `:monotone` (`:loqo` when given), for a second solve " *
          "when MadNLP stops with `infeasible_problem_detected` at a point that meets the constraints (to 1e-6 relative): " *
          "from 14 such points in minimum time (CPU, `n <= 8`), the second solve converged 14 times, to a time 0.3 to " *
          "1.5 % shorter, and at a true infeasibility it is not run; it uses `LDLSolver` (see `linear_solver`). " *
          "When to change: small values (`1e-5` or less) from a start close to a solution. Not a remedy for a " *
          "plateau: on the B4 gates with the box, `1e-5` with `:monotone` converged on `p = 7` (493 iterations) " *
          "where the default did not, and stalled on `p = 8` as the default did."),
    _spec(:bound_mult_init, 1.0, ("a number > 0",), "NLP solver",
          "The initial value of the bound multipliers `zL`, `zU` (Ipopt's `bound_mult_init_val`; for MadNLP, which " *
          "has this option since 0.12, set after its initialisation with 0.11). When to change: `1e-4` from a " *
          "start near a solution (warm starts, homotopy stages): with the quality function the default can throw " *
          "the iterate back to `g ≈ 1`; `1e-4` converged from every B5(a) `p = 6` mix where the default did not, " *
          "but lost convergences on B4 gates, hence not the default."),
    _spec(:madnlp_options, nothing, (nothing, "a NamedTuple or a Dict"), "NLP solver",
          "Further options passed to MadNLP as they are (with `solver = :madnlp` only, else an error), e.g. " *
          "`madnlp_options = (; bound_push = 1e-3)`. A key that quOC sets is an error naming the quOC option to use " *
          "instead; the reserved keys are `solver_reserved_options(:madnlp)`. MadNLP ignores an unknown " *
          "key silently at `print_level = 0`, so quOC checks each key against the options of MadNLP (its own, those of the " *
          "linear solver in use and of the iterative refinement): an unknown key is an error that lists the options " *
          "at most two edits away or sharing a prefix of at least 4 characters. The feasibility fallback of MadNLP 0.12 " *
          "(`feasibility_fallback`) is off unless set here: `max_iter` does not bound its iterations."),
    _spec(:ipopt_options, nothing, (nothing, "a NamedTuple or a Dict"), "NLP solver",
          "Further options passed to Ipopt as they are (with `solver = :ipopt` only, else an error), e.g. " *
          "`ipopt_options = (; mu_strategy = \"adaptive\")`. A key that quOC sets is an error naming the quOC option; " *
          "the reserved keys are `solver_reserved_options(:ipopt)`. The MadNLP-only options have Ipopt " *
          "counterparts here where Ipopt has one: `barrier` ~ `mu_strategy`, `linear_solver` ~ `linear_solver` " *
          "(the Julia build ships MUMPS only). quOC sets Ipopt's `sb = \"yes\"` (no banner) unless given here. Each key and " *
          "value is checked by Ipopt before the solve: an unknown key, or a value Ipopt refuses, is an error; a value must be an " *
          "integer, a real or a string (other reals are converted to `Float64`, other strings to `String`; a Symbol, " *
          "which Ipopt would drop, is an error)."),
    _spec(:multistart, 1, ("an integer ≥ 1",), "robustness",
          "`1` (off); `K > 1`: probe the starts of seeds `seed`, ..., `seed + K - 1` for `multistart_iter` " *
          "iterations each (the variable drawn between its bounds after the first probe, unless `v0` is given), stop probing at " *
          "the first feasible probe with `g < multistart_tol`, and continue the best " *
          "probe (feasible by the lower `g`, converged or not, then infeasible by the lower primal infeasibility) " *
          "with a small barrier (MadNLP `:monotone`, or `:loqo` when given, `mu_init = 1e-6`) under the other options; the iterations " *
          "and times count the probes. Not with `u0`. When to change: where the start decides the basin " *
          "(it solves B4 `p = 4` and lowers the B5(a) `p = 10` transfer 4.6 times); about 1.6 times the cost where " *
          "the default converges, no gain where every start is trapped."),
    _spec(:multistart_iter, 200, ("an integer ≥ 1",), "robustness",
          "The iterations of a multistart probe."),
    _spec(:multistart_tol, 1e-6, ("a number > 0",), "robustness",
          "The objective below which a feasible probe ends the probing. Used for a minimised `gate_infidelity` or " *
          "`transfer_infidelity` only; for any other cost (an energy can be below it at any probe), only `g_target` " *
          "ends the probing."),
    _spec(:retry, :multistart, (:multistart, :none), "robustness",
          "`:multistart` (the default): only for a cost that is a minimised `gate_infidelity` or " *
          "`transfer_infidelity` with no constraint other than bounds; when the solve ends unconverged with " *
          "`g > retry_tol`, or converges at the cost of its start (a stationary start) above it (with `g_target`: when it misses the target, converged or not) and `max_iter ≥ retry_after` (a shorter `max_iter` is a deliberate cap, never retried, nor " *
          "is a solve with `multistart > 1`), solve again with `multistart = retry_multistart` from the seeded starts " *
          "and keep the one with the lower `g`, converged or not; the iterations and times count both. When " *
          "to change: `:none` when a failed solve should fail fast; it costs nothing where the solve converges, 2 " *
          "to 2.7 times a failed solve on a trapped case (B5(a) `p = 6` gate), and turns B4 `p = 4` into a " *
          "converged solve. Resolved: `:multistart` where it applies, else `:none`."),
    _spec(:retry_multistart, 8, ("an integer ≥ 2",), "robustness", "The starts of the retry."),
    _spec(:retry_tol, 1e-4, ("a number > 0",), "robustness",
          "The objective above which an unconverged solve is retried; not used with `g_target`."),
    _spec(:retry_after, 500, ("an integer ≥ 1",), "robustness",
          "The first solve of `retry` stops on a stall over `retry_after` iterations (MadNLP), or `stall_window` when " *
          "it is positive, so the retry starts early; a `max_iter` below it disables the retry."),
    _spec(:stall_window, 0, (0, "an integer ≥ 1"), "robustness",
          "`k > 0` (MadNLP): stop the solve with status `:stalled` once the objective has not fallen below half its " *
          "value `k` iterations earlier and is above `1e-6`. When to " *
          "change: to cut a stalled run short (a few hundred iterations); with Ipopt use `callback`. A positive " *
          "value holds for every solve of `retry`, the first one included. Only where `retry` applies (a cost that goes to zero; " *
          "a minimum time, for instance, would stop at the first check), else an error. Resolved: `retry_after` on the first solve of a retry with MadNLP when `0`."),
    _spec(:vscale, 1.0, ("a number > 0", "a vector of length q of numbers > 0"), "NLP solver",
          "The scale of the variables `v`. When to change: to bring the variables to order 1; no measurement."),
    _spec(:u0, nothing, (nothing, "an m × N matrix or a vector, finite and inside the bounds"), "start",
          "The initial controls; `nothing`: the smooth random guess. A value outside the bounds of the controls, beyond " *
          "a relative 1e-6, is an error. When to change: a warm start from a " *
          "previous solve (then consider `bound_mult_init = 1e-4` and a small `mu_init`). Not with `multistart > 1`."),
    _spec(:v0, nothing, (nothing, "a vector of length q, finite and inside the bounds"), "start",
          "The initial variables; `nothing`: the reference point of their bounds. A value outside the bounds of the " *
          "variables, beyond a relative 1e-6, is an error."),
    _spec(:seed, 1, ("an integer ≥ 0",), "start",
          "The seed of the guess (and the first seed of a multistart). When to change: a few seeds are the " *
          "cheapest test of whether the start matters (see `multistart`)."),
    _spec(:functional_backend, DEFAULT_FUNCTIONAL_BACKEND, ("an ADTypes backend",), "NLP solver",
          "The AD backend of the costs and constraints on the state that are written by the user. `gate_infidelity`, " *
          "`transfer_infidelity` and `expectation` have derivatives written by hand, and do not use it. The default needs " *
          "`using Mooncake`; the final time as a cost (`tf → min`) and an infidelity to maximise need it too."),
    _spec(:layout, :auto, (:auto, :standard, :dense, "a candidate index"), "discretisation",
          "The layer layout: `:auto`, the cheapest candidate by the cost model, with the " *
          "measured-error tie-break between near-minimum candidates; `:standard`; `:dense`; a candidate index " *
          "(from `analyze_layers`). When to change: for comparisons of layouts. Resolved: `(candidate, L, family)` " *
          "of the selected candidate."),
    _spec(:class_order, nothing, (nothing, "a permutation of 1:L"), "discretisation",
          "The order of the classes of the selected candidate; `nothing`: the order of the candidate."),
    _spec(:grouping, :support, (:support, :drift), "discretisation",
          "How the terms are grouped into blocks: by support, or by support and drift flag. " *
          "When to change: for studies; the drift-only blocks of `:support` are those whose sums the backward skips (`k2a_skip_max_D`)."),
    _spec(:checks, false, (true, false), "robustness",
          "Check `‖q_N' q_N - I‖` after each pass: a warning above `1e-12` (or `ε` times the number of gate applications, if larger), an error above `1e-10`. When to " *
          "change: `true` when debugging a model; it costs one product per pass."),
    _spec(:threaded, :auto, (:auto, true, false), "device/kernels",
          "Blocks of columns per CPU pass, one task each: `:auto`, `min(nthreads, ncol ÷ 2)` blocks when there are " *
          "several threads, at least four columns and `n ncol ≥ 128`; `true`, `min(nthreads, ncol)` " *
          "blocks; `false`, one block. When to change: rarely; measured: B1 (`n ncol = 144`) gains 2.5 times on 32 threads, B0 (16) " *
          "loses. Ignored on the GPU. Resolved: `true` when more than one block runs (the count in " *
          "`column_blocks`)."),
    _spec(:display, true, (true, false), "output",
          "`true`: `solve` prints its configuration, with the main choices of `:auto`, then the log of the solver, and one line for " *
          "each start tried by `multistart` or by the retry. `false`: nothing but the warnings. `show_trace` is another name, as in " *
          "OptimalControl.jl. When to change: `false` in a program that solves many problems, and to measure times."),
    _spec(:print_level, 1, ("an integer ≥ 0",), "output",
          "With `display = true`: `0`, the configuration only; above, the log of the solver as well (MadNLP at its level `INFO`, " *
          "Ipopt at its level 5). A level of MadNLP is accepted: `MadNLP.INFO` and below print the log, `MadNLP.ERROR` does not."),
    _spec(:record, false, (false, true, "a directory"), "output",
          "`true` (the current directory) or a directory: write the run record of the solve there, a JSON file " *
          "`quoc-run-<date>T<time>-<pid>-<k>.json` (and a `.bin` beside it for large arrays) with the versions, the " *
          "machine, every option, the resolved options, the problem, the start and the outcome. " *
          "When to change: `true` for every run worth keeping or comparing."),
    _spec(:record_tag, nothing, (nothing, "a string, a NamedTuple or a Dict"), "output",
          "Any metadata of the caller, copied into the run record as `tag` (for instance the benchmark problem or " *
          "the hypothesis a probe tests)."),
    _spec(:callback, nothing, (nothing, "a function"), "output",
          "A function called once per solver iteration with `(; iteration, objective, inf_pr, inf_du, mu, time)` " *
          "(`time`: seconds since the start of `solve`; the infeasibilities as the solver reports them); returning " *
          "`true` stops the solve with status `:user_stop`, and no further stage starts, so the result is verified but " *
          "not refined (MadNLP and Ipopt: their intermediate callback). When to change: to log a probe, or to stop on " *
          "a rule of your own; to stop at a value of `g`, use `g_target`."),
]

"""
    option_table() -> Vector{NamedTuple}

Every option of `solve`, one `NamedTuple` `(name, default, allowed, group, doc)` each:
`allowed` is a tuple of the values allowed, where a string describes a range or a type; `group` is one of
discretisation, device/kernels, NLP solver, robustness, start, output. The same source as the docstring of
`SolveOptions`; `solve_options` checks the values.
"""
option_table() = collect(OPTION_SPECS)

"""
    solver_reserved_options(solver::Symbol) -> Dict{Symbol,String}

The keys of `madnlp_options` (`solver = :madnlp`) or `ipopt_options` (`solver = :ipopt`) that quOC sets itself, each
with the quOC option to use instead (a string starting with `"nothing: "` when no quOC option sets it and it cannot be
passed). Passing one of these keys is an error; every other key of the solver is passed
as it is.
"""
function solver_reserved_options(solver::Symbol)
    solver === :madnlp && return copy(MADNLP_SET_BY_QUOC)
    solver === :ipopt && return copy(IPOPT_SET_BY_QUOC)
    throw(ArgumentError("solver must be :madnlp or :ipopt, got :$solver"))
end

_fmt_allowed(a) = join((x isa AbstractString ? x : x === nothing ? "`nothing`" : "`" * repr(x) * "`" for x in a), ", ")
_fmt_default(x) = x === DEFAULT_FUNCTIONAL_BACKEND ? "`AutoMooncake()`" : x === nothing ? "`nothing`" : "`" * repr(x) * "`"
function _options_doc()
    io = IOBuffer()
    print(io, """
        SolveOptions

    The options of `solve`, $(length(OPTION_SPECS)) of them, checked at construction (`solve_options(; kwargs...)`)
    and grouped by purpose. The same list, as data, is `option_table()`; the options `solve` would use for a problem
    on this host and device, every `:auto` resolved, are `autotune(qu; device, ...)`, and those a solve used are in
    `infos(sol)[:options]`. The GPU options are ignored with `device = :cpu`. A GPU
    option left to its default leaves the choice to the process-wide default of the extension (its `Ref`, set by
    benches and tests); an option given explicitly overrides it. The cases (B0 to B5) are
    the models of `test/models.jl`; "When to change" gives the measured
    evidence where there is some (case, device, times), else says so. The keys that `madnlp_options` and `ipopt_options` cannot take are
    `solver_reserved_options(solver)`.
    """)
    for g in OPTION_GROUPS
        print(io, "\n", uppercasefirst(g), ":\n\n| option | default | allowed | description |\n| --- | --- | --- | --- |\n")
        for s in OPTION_SPECS
            s.group == g || continue
            print(io, "| `", s.name, "` | ", _fmt_default(s.default), " | ", _fmt_allowed(s.allowed), " | ", s.doc, " |\n")
        end
    end
    return String(take!(io))
end

# the options as a page of the documentation: a table to find an option, then one section per group
const _GROUP_IDS = Dict("discretisation" => "discretisation", "device/kernels" => "device", "NLP solver" => "solver",
                        "robustness" => "robustness", "start" => "start", "output" => "output")
function _options_page()
    io = IOBuffer()
    print(io, """
    # [Options](@id quoc-solve-options)

    The $(length(OPTION_SPECS)) options of `solve`, besides the number of intervals `N`. All are keywords, also accepted by
    `autotune`. None is needed for a first call. This page is made from `option_table()`, which gives the same list as data.

    An unknown name or a value that is not allowed is an error that says what is allowed. `:auto` means that `solve` chooses;
    after `o = infos(sol)[:options]`, `o` has the choice made, and `o.rules` its reason.

    ## The options to know first

    | Option | When |
    | --- | --- |
    | `g_target` | The infidelity needed is known: the solve stops there, and `successful(sol)` means that it is reached |
    | `max_time` | Always, when trying things: a limit in seconds |
    | `device` | `:gpu` for a gate from a dimension of about 50, after `using CUDA` |
    | `seed`, `multistart` | The cost stays too high: other starts |
    | `u0`, `v0` | Controls and variable to start from |
    | `solver`, `barrier` | Another path to the solution: `:ipopt`, or the barrier update `:auto` did not take (`autotune` names it) |
    | `record` | Keep a file with the model, the options and the outcome |

    ## Tuning

    1. `autotune(qu; N, device)` shows what would be used, without solving.
    2. For a short trial: `substeps = 1, verify = false`, a small `max_iter` (below `retry_after` it also disables `retry`) and a `max_time`.
    3. Change one option at a time, and compare `infos(sol)[:options]`, `iterations(sol)` and `infos(sol)[:timings]`.

    ## [The options of the solver](@id quoc-solve-options-passthrough)

    A keyword that is not an option of this page is an option of the solver, checked with it before the solve:

    ```julia
    solve(qu, :ipopt; mu_strategy = "adaptive")
    solve(qu; solver = :ipopt, ipopt_options = (; mu_strategy = "adaptive"))    # the same
    ```

    A solver and its options also make an object, which several solves can share:

    ```julia
    s = quOC.Ipopt(mu_strategy = "adaptive", max_iter = 500)
    solve(qu; solver = s)
    ```

    `quOC.MadNLP` and `quOC.Ipopt` keep the defaults of quOC. They are not exported, since the packages of the solvers have the same names.
    The options of the group [NLP solver](@ref quoc-solve-options-solver) can be given there too.

    `solver_reserved_options(:madnlp)` lists the options of MadNLP that quOC sets itself, with the option to use instead.
    Two names are options of both. `callback` is that of quOC: MadNLP's own goes through `madnlp_options`, or
    `callback = route_to(madnlp = ...)`. With Ipopt, `linear_solver` is that of Ipopt when it is a string (`"mumps"`).
    `route_to(ipopt = value)` can be written for any option of the solver, as in OptimalControl.jl; `bypass(value)` is
    accepted too, but skips no check.

    ## Other names

    `grid_size` is `N`, and `show_trace` is `display`. `init`, or `initial_guess`, gives the start: `(u = ..., v = ...)`, which are `u0` and `v0`, or a solution,
    whose controls are put on the new grid (the mean on each interval).

    The descriptions give measurements on the models of `test/models.jl`, from records kept outside the
    repository: B0 and B1 are NV centres of dimension 4 and
    12, B2 transmons, B4 an NV centre with `p - 1` nuclear spins (dimension `3 * 2^(p-1)`), B5(a) a Heisenberg chain of `p`
    qubits, B5(b) a chain of `p` sites with four levels.
    """)
    for g in OPTION_GROUPS
        specs = filter(s -> s.group == g, OPTION_SPECS)
        title = g == "device/kernels" ? "Device and kernels" : uppercasefirst(g)
        print(io, "\n## [", title, "](@id quoc-solve-options-", _GROUP_IDS[g], ")\n\n| Option | Default | Allowed |\n| --- | --- | --- |\n")
        for s in specs
            print(io, "| `", s.name, "` | ", _fmt_default(s.default), " | ", _fmt_allowed(s.allowed), " |\n")
        end
        for s in specs
            print(io, "\n### `", s.name, "`\n\n", replace(s.doc, r"When to change( \(.*?\))?:" => m -> "\n\n*$m*", "Resolved:" => "\n\n*In `infos(sol)[:options]`:*"), "\n")
        end
    end
    return String(take!(io))
end

Base.@kwdef struct SolveOptions
    solver::Symbol = :madnlp
    substeps::Any = :auto
    composition::Symbol = :bm4
    dense_max::Int = 64
    layout_intervals::Int = 10
    dense_max_verify::Int = 1024
    verify::Bool = true
    exact_check::Bool = false
    refine_tol::Float64 = 1e-8
    max_doublings::Int = 4
    device::Symbol = :cpu
    backward_kernel::Symbol = :auto
    gpu_threads_forward::Int = 0
    gpu_threads_backward::Int = 0
    k2a_skip_max_D::Int = 12
    tol::Float64 = 1e-8
    g_target::Any = nothing
    max_iter::Int = 3000
    max_time::Float64 = Inf
    lbfgs_history::Int = 100
    lbfgs_init::Symbol = :scalar2
    lbfgs_init_value::Any = :auto
    lbfgs_reset::Symbol = :auto
    barrier::Symbol = :auto
    linear_solver::Symbol = :auto
    mu_init::Float64 = 0.1
    bound_mult_init::Float64 = 1.0
    madnlp_options::Any = nothing
    ipopt_options::Any = nothing
    multistart::Int = 1
    multistart_iter::Int = 200
    multistart_tol::Float64 = 1e-6
    retry::Symbol = :multistart
    retry_multistart::Int = 8
    retry_tol::Float64 = 1e-4
    retry_after::Int = 500
    stall_window::Int = 0
    vscale::Any = 1.0
    u0::Any = nothing
    v0::Any = nothing
    seed::Int = 1
    functional_backend::Any = DEFAULT_FUNCTIONAL_BACKEND
    layout::Any = :auto
    class_order::Any = nothing
    grouping::Symbol = :support
    checks::Bool = false
    threaded::Union{Bool,Symbol} = :auto
    display::Bool = true
    print_level::Int = 1
    record::Any = false
    record_tag::Any = nothing
    callback::Any = nothing
end

@doc _options_doc() SolveOptions

# the passthrough options as a Dict of Symbol keys; an error for a key that CTQuantum sets
function _passthrough(x, name::Symbol, set::Dict{Symbol,String})
    x === nothing && return Dict{Symbol,Any}()
    x isa NamedTuple || x isa AbstractDict ||
        throw(ArgumentError("$name must be nothing, a NamedTuple or a Dict, got $(typeof(x))"))
    d = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(x))
    for k in sort!(collect(keys(d)))
        haskey(set, k) || continue
        what = set[k]
        throw(ArgumentError(startswith(what, "nothing: ") ?
            "$name: `$k` is set by quOC and cannot be passed ($(chopprefix(what, "nothing: ")))" :
            "$name: `$k` is set by quOC from its option(s) $what; use solve(qu; $(first(split(what, r"[ ,]"))) = ...) instead"))
    end
    return d
end

_gpu_threads_ok(t) = t == 0 || (t % 32 == 0 && 32 <= t <= 1024)

"""
    solve_options(; kwargs...) -> SolveOptions

The options of `solve` with their checks: an unknown option is an error;
`tol` above `1e-6` is rejected (the tolerance policy); `substeps` is an
integer or `:auto`; the values allowed are those of `option_table()`.
"""
function solve_options(; kwargs...)
    names = fieldnames(SolveOptions)
    for k in keys(kwargs)
        k in names || throw(ArgumentError("unknown option `$k`; the options are $(join(names, ", ")) (option_table() describes them)"))
    end
    # a value of a wrong type, such as a string in place of a symbol: the same kind of error as for a wrong value
    # (a Bool is an Integer in Julia: `true` is refused where it is not one of the values allowed)
    for (k, x) in pairs(kwargs)
        allowed = only(s for s in OPTION_SPECS if s.name === k).allowed
        ok = try convert(fieldtype(SolveOptions, k), x); true catch; false end
        ok && x isa Bool && !any(a -> a === x, allowed) && (ok = false)
        ok || throw(ArgumentError("$k = $(repr(x)): not a value of this option; allowed: $(_fmt_allowed(allowed))"))
    end
    o = SolveOptions(; kwargs...)
    o.solver in (:madnlp, :ipopt) || throw(ArgumentError("solver must be :madnlp or :ipopt, got :$(o.solver)"))
    (o.substeps === :auto || (o.substeps isa Integer && o.substeps >= 1)) ||
        throw(ArgumentError("substeps must be a positive integer or :auto, got $(o.substeps)"))
    o.composition in COMPOSITIONS || throw(ArgumentError("composition must be one of $(join(COMPOSITIONS, ", "))"))
    0 < o.tol <= 1e-6 ||
        throw(ArgumentError("tol = $(o.tol): the optimality tolerance must be positive and never above 1e-6"))
    o.g_target === nothing || (o.g_target isa Real && isfinite(o.g_target)) ||
        throw(ArgumentError("g_target must be nothing or a finite number, got $(repr(o.g_target))"))
    o.refine_tol > 0 || throw(ArgumentError("refine_tol must be positive"))
    o.substeps === :auto && !o.verify &&
        throw(ArgumentError("substeps = :auto needs verify = true (the loop refines on the discrepancy Δ of verify); " *
                            "give an integer substeps to solve without verification"))
    o.dense_max >= 0 && o.layout_intervals >= 1 && o.dense_max_verify >= 0 ||
        throw(ArgumentError("dense_max and dense_max_verify must be ≥ 0 (0: no dense candidate, no measured " *
                            "error), layout_intervals positive"))
    o.max_doublings >= 0 || throw(ArgumentError("max_doublings must be nonnegative"))
    o.max_iter >= 1 && o.lbfgs_history >= 1 || throw(ArgumentError("max_iter and lbfgs_history must be positive"))
    o.max_time > 0 || throw(ArgumentError("max_time must be positive (seconds; Inf for no limit), got $(o.max_time)"))
    o.lbfgs_init in (:scalar1, :scalar2, :scalar3, :scalar4) ||
        throw(ArgumentError("lbfgs_init must be :scalar1, :scalar2, :scalar3 or :scalar4 (CONSTANT is not offered: it throws in MadNLP 0.11.0, madsuite-org/MadNLP.jl#740, fixed in 0.12.0 but not measured)"))
    (o.lbfgs_init_value === :auto || (o.lbfgs_init_value isa Real && isfinite(o.lbfgs_init_value) && o.lbfgs_init_value > 0)) ||
        throw(ArgumentError("lbfgs_init_value must be :auto or a positive number, got $(o.lbfgs_init_value)"))
    o.lbfgs_reset in (:auto, :none) || throw(ArgumentError("lbfgs_reset must be :auto or :none, got :$(o.lbfgs_reset)"))
    o.linear_solver in (:auto, :ldl, :mumps) ||
        throw(ArgumentError("linear_solver must be :auto, :ldl or :mumps, got :$(o.linear_solver)"))
    o.barrier in (:auto, :monotone, :quality_function, :loqo) ||
        throw(ArgumentError("barrier must be :auto, :monotone, :quality_function or :loqo, got :$(o.barrier)"))
    isfinite(o.mu_init) && o.mu_init > 0 || throw(ArgumentError("mu_init must be positive, got $(o.mu_init)"))
    isfinite(o.bound_mult_init) && o.bound_mult_init > 0 ||
        throw(ArgumentError("bound_mult_init must be positive, got $(o.bound_mult_init)"))
    o.madnlp_options === nothing || o.solver === :madnlp ||
        throw(ArgumentError("madnlp_options is for solver = :madnlp (got solver = :$(o.solver); use ipopt_options)"))
    o.ipopt_options === nothing || o.solver === :ipopt ||
        throw(ArgumentError("ipopt_options is for solver = :ipopt (got solver = :$(o.solver); use madnlp_options)"))
    _check_solver_keys(Val(:madnlp), _passthrough(o.madnlp_options, :madnlp_options, MADNLP_SET_BY_QUOC))   # solve.jl
    _check_solver_keys(Val(:ipopt), _check_ipopt_values(_passthrough(o.ipopt_options, :ipopt_options, IPOPT_SET_BY_QUOC)))   # solve.jl
    o.callback === nothing || hasmethod(o.callback, Tuple{NamedTuple}) ||
        throw(ArgumentError("callback must be nothing or a function of one argument (a NamedTuple), got $(typeof(o.callback))"))
    o.multistart >= 1 && o.multistart_iter >= 1 || throw(ArgumentError("multistart and multistart_iter must be positive"))
    isfinite(o.multistart_tol) && o.multistart_tol > 0 || throw(ArgumentError("multistart_tol must be positive"))
    o.multistart > 1 && o.u0 !== nothing &&
        throw(ArgumentError("multistart probes the seeded starts: give either u0 or multistart > 1"))
    o.record === false || o.record === true || o.record isa AbstractString ||
        throw(ArgumentError("record must be false, true (the current directory) or a directory path"))
    o.retry in (:none, :multistart) || throw(ArgumentError("retry must be :none or :multistart, got :$(o.retry)"))
    o.retry_multistart >= 2 || throw(ArgumentError("retry_multistart must be at least 2, got $(o.retry_multistart)"))
    o.retry_after >= 1 || throw(ArgumentError("retry_after must be positive, got $(o.retry_after)"))
    o.stall_window >= 0 || throw(ArgumentError("stall_window must be 0 (off) or positive, got $(o.stall_window)"))
    o.stall_window > 0 && o.solver !== :madnlp &&
        throw(ArgumentError("stall_window is for MadNLP (its callback stops the solve)"))
    isfinite(o.retry_tol) && o.retry_tol > 0 || throw(ArgumentError("retry_tol must be positive, got $(o.retry_tol)"))
    o.print_level >= 0 || throw(ArgumentError("print_level must be nonnegative"))
    o.threaded in (true, false, :auto) || throw(ArgumentError("threaded must be true, false or :auto"))
    o.device in (:cpu, :gpu) || throw(ArgumentError("device must be :cpu or :gpu, got :$(o.device)"))
    o.backward_kernel in (:auto, :k2a, :k2b) || throw(ArgumentError("backward_kernel must be :auto, :k2a or :k2b"))
    for k in (:gpu_threads_forward, :gpu_threads_backward)
        _gpu_threads_ok(getfield(o, k)) ||
            throw(ArgumentError("$k must be 0 (the built-in rule) or a multiple of 32 in 32:1024, got $(getfield(o, k))"))
    end
    o.k2a_skip_max_D >= 0 || throw(ArgumentError("k2a_skip_max_D must be nonnegative, got $(o.k2a_skip_max_D)"))
    o.seed >= 0 || throw(ArgumentError("seed must be an integer ≥ 0, got $(o.seed)"))
    o.functional_backend isa AbstractADType ||
        throw(ArgumentError("functional_backend must be an ADTypes backend, as AutoMooncake() or AutoForwardDiff(), got $(repr(o.functional_backend))"))
    o.class_order === nothing || (o.class_order isa Union{AbstractVector,Tuple} && all(i -> i isa Integer && !(i isa Bool) && i >= 1, o.class_order) &&
                                  allunique(o.class_order)) ||
        throw(ArgumentError("class_order must be nothing or distinct positive integers, a permutation of 1:L (L, the number " *
                            "of classes of the selected candidate, checked with the layout), got $(repr(o.class_order))"))
    _positive(x) = x isa Real && !(x isa Bool) && isfinite(x) && x > 0
    (_positive(o.vscale) || (o.vscale isa AbstractVector && !isempty(o.vscale) && all(_positive, o.vscale))) ||
        throw(ArgumentError("vscale must be a positive number or a vector of positive numbers, got $(repr(o.vscale))"))
    _finite(x) = x isa Real && !(x isa Bool) && isfinite(x)
    o.u0 === nothing || (o.u0 isa AbstractVecOrMat && all(_finite, o.u0)) ||
        throw(ArgumentError("u0 must be nothing or an m × N matrix (or a vector) of finite numbers" *
                            (o.u0 isa AbstractVecOrMat && any(x -> x isa Real && isnan(x), o.u0) ? ": it has a NaN" : "")))
    o.v0 === nothing || _finite(o.v0) || (o.v0 isa AbstractVector && all(_finite, o.v0)) ||
        throw(ArgumentError("v0 must be nothing or a vector of finite numbers, got $(repr(o.v0))"))
    return o
end

# The GPU options of one solve, for the device tables of its propagators: an option given explicitly overrides the
# process-wide default of its Ref (K2B_FWD_THREADS, K2B_BWD_THREADS, K2A_SKIP_MAX_D); an option left to its default is
# passed as `nothing`, so that the Ref decides (benches and tests set the Refs). The other GPU settings (the choice of the
# forward kernel, the thresholds of the (2b) paths, the (2a) backward kernels) are internal: their rules, or their Refs, or
# the keyword `gpu_knobs` of `Propagator` and `quNLPModel` (`_knob` in kernels/ka2a.jl)
const GPU_OPTIONS = (:gpu_threads_forward, :gpu_threads_backward, :k2a_skip_max_D)
_gpu_knobs(o::SolveOptions, explicit) = NamedTuple{GPU_OPTIONS}(Tuple(k in explicit ? getfield(o, k) : nothing for k in GPU_OPTIONS))

# The checks of the keyword `gpu_knobs` of `Propagator`, by name: the admissible values in words, and a test
# (`nothing`: the Ref decides). An unknown name or a bad value is an error, since the kernels do not check them
const _GPU_THREADS_VALUES = ("0 (the built-in rule) or a multiple of 32 in 32:1024", x -> x isa Int && _gpu_threads_ok(x))
const GPU_KNOB_CHECKS = (;
    forward_kernel = (":auto, :k2a or :k2b", x -> x in (:auto, :k2a, :k2b)),
    gpu_threads_forward = _GPU_THREADS_VALUES,
    gpu_threads_backward = _GPU_THREADS_VALUES,
    forward_rows_min_D = ("an integer ≥ 0 (typemax(Int): never by rows)", x -> x isa Int && x >= 0),
    backward_shared_min_D = ("an integer ≥ 5 (the blocks D ≤ 4 take the register path; typemax(Int): no slab)", x -> x isa Int && x >= 5),
    backward_owner_min_D = ("an integer ≥ 5 (the blocks D ≤ 4 take the register path; typemax(Int): no owner variant)", x -> x isa Int && x >= 5),
    k2a_workgroup = ("0 (the rule) or a power of 2 up to 256", x -> x isa Int && (x == 0 || (ispow2(x) && x <= 256))),
    k2a_cols_per_item = ("an integer ≥ 1", x -> x isa Int && x >= 1),
    k2a_warp_kernel = ("true or false", x -> x isa Bool),
    k2a_warp_threads = _GPU_THREADS_VALUES,
    k2a_warp_cols = ("0 (the rule) or a positive integer", x -> x isa Int && x >= 0),
    k2a_skip_max_D = ("an integer ≥ 0", x -> x isa Int && x >= 0))
function _check_gpu_knobs(knobs::NamedTuple)
    for (k, x) in pairs(knobs)
        haskey(GPU_KNOB_CHECKS, k) ||
            throw(ArgumentError("gpu_knobs: unknown setting `$k`; the settings are $(join(keys(GPU_KNOB_CHECKS), ", "))"))
        values, ok = GPU_KNOB_CHECKS[k]
        x === nothing || ok(x) || throw(ArgumentError("gpu_knobs: $k must be $values, got $(repr(x))"))
    end
    return nothing
end
