# Layer analysis on the models B0, B1, B4 and B5(a) of the tests
# (test/models.jl), under the default composition, BM4, with all columns,
# and with one column for B1 and B5(a) at p = 4 (where the dense candidate then
# loses). Run from the repository root:
#
#     julia --startup-file=no --project examples/layers.jl
#
# For each case the script prints the analysis under the default grouping, :support. The
# cost c per substep of the dense candidate (L = 1) is not comparable with that of the
# split layouts (L >= 2): compare the costs per interval.

using CTQuantum: analyze_layers
include(joinpath(@__DIR__, "..", "test", "models.jl"))
import .TestModels as B

cases = [
    ("B0", B.b0(), nothing),
    ("B1", B.b1(), nothing),
    ("B1, one column", B.b1(), 1),
    ("B4, p = 6", B.b4(6), nothing),
    ("B4, p = 9", B.b4(9), nothing),
    ("B5(a), p = 4", B.b5a(4), nothing),
    ("B5(a), p = 4, one column", B.b5a(4), 1),
    ("B5(a), p = 6", B.b5a(6), nothing),
    ("B5(a), p = 8", B.b5a(8), nothing),
    ("B5(a), p = 10", B.b5a(10), nothing),
]

for (name, model, ncol) in cases
    println("="^100)
    println(name)
    an = ncol === nothing ? analyze_layers(model) : analyze_layers(model; ncol)
    show(stdout, MIME"text/plain"(), an)
end
