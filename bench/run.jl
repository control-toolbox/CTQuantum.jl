# One benchmark solve with quOC, recorded for the dataset:
#
#     julia --startup-file=no --project -t 16 bench/run.jl <case> <gate|transfer> <cpu|gpu> [option=value ...]
#
# for example `bench/run.jl B4_p6 gate cpu barrier=monotone seed=2`. The cases are in cases.jl; the options are those of
# `solve` (option_table()), and tol = 1e-8, max_iter = 3000 unless given. On a GPU, use --project=test/gpu.
# The record goes to bench/dataset/runs, or to the folder QUOC_RECORD_DIR; then rebuild the table (dataset/build.jl).
using Printf
include("cases.jl")

length(ARGS) >= 3 || error("usage: bench/run.jl <case> <gate|transfer> <cpu|gpu> [option=value ...]")
const CASE, PROBLEM, DEVICE = ARGS[1], ARGS[2], Symbol(ARGS[3])
PROBLEM in ("gate", "transfer") || error("the problem is gate or transfer, not $PROBLEM")
DEVICE in (:cpu, :gpu) || error("the device is cpu or gpu, not $DEVICE")
DEVICE === :gpu && @eval using CUDA

# an integer, a real, true or false, otherwise a symbol
function value(s)
    s in ("true", "false") && return s == "true"
    for T in (Int, Float64)
        x = tryparse(T, s)
        x === nothing || return x
    end
    return Symbol(s)
end
all(contains('='), ARGS[4:end]) || error("the options are given as option=value")
const GIVEN = sort(ARGS[4:end])
const OPTIONS = (; tol = 1e-8, max_iter = 3000, (Symbol(k) => value(v) for (k, v) in split.(GIVEN, "="; limit = 2))...)
any(in((:device, :record, :record_tag)), keys(OPTIONS)) && error("device, record and record_tag are set by this script")
quOC.solve_options(; OPTIONS..., device = DEVICE)          # a wrong option stops here, before the target is computed

c = load_case(CASE)
prob = PROBLEM == "gate" ? quProblem(c.model; N, tf = TF, g = GateFunctional(c.V), c.box...) :
       quProblem(c.model; N, tf = TF, g = StateTransfer(c.V[:, 1:1]), columns = [1], c.box...)
tag = (; benchmark = c.name, p = something(c.p, ""), problem = PROBLEM, target = c.origin, options = join(GIVEN, " "),
       script = "bench/run.jl", args = join(ARGS, " "), job = get(ENV, "SLURM_JOB_ID", ""))

# a short solve first, so that the times do not include the compilation
solve_problem(prob; OPTIONS..., device = DEVICE, max_iter = 2, multistart_iter = 2, substeps = 1, verify = false)
r = solve_problem(prob; OPTIONS..., device = DEVICE, record_tag = tag,
          record = get(ENV, "QUOC_RECORD_DIR", joinpath(@__DIR__, "dataset", "runs")))
@printf("%s %s, n = %d, %s, target %s: %s, infidelity %.4e (exact flow %.4e), %d iterations, %.1f s\n", CASE, PROBLEM, c.n,
        DEVICE, c.origin, r.status, r.g, exact_infidelity(c, r.u, PROBLEM), r.total_iterations,
        r.timings[:preprocessing] + r.timings[:solver])
