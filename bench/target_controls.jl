# The controls that reach the target gates of the benchmarks, m × N: each is a sum of three sines and three cosines, scaled
# to a maximum of 1/3. The coefficients are those of `initial_guess` with the seed 11, stored in target_controls.tsv because
# a seed need not give the same numbers in every version of Julia. They define the benchmarks, with the formula below:
# neither must change.
#
# Rule: the seeds that make targets and the seeds that make starts must differ. A run whose starts (its seed, the starts
# of a multistart and those of the retry, which are consecutive seeds) include TARGET_SEED would start from the very
# controls of the target; bench/run.jl refuses it.
const TARGET_SEED = 11
function target_controls(m, N)
    rows = [parse.(Float64, split(l, '\t')[2:end]) for l in readlines(joinpath(@__DIR__, "target_controls.tsv"))[2:end]]
    m <= length(rows) || error("$m controls, but target_controls.tsv has the coefficients of $(length(rows))")
    t = ((1:N) .- 0.5) ./ N
    U = zeros(m, N)
    for i in 1:m
        a, b = rows[i][1:3], rows[i][4:6]
        w = [sum(a[k] * sinpi(2k * tj) + b[k] * cospi(2k * tj) for k in 1:3) for tj in t]
        U[i, :] .= (1 / 3) .* w ./ maximum(abs, w)
    end
    return U
end
