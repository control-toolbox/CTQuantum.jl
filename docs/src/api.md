```@meta
CurrentModule = CTQuantum
```

# [API](@id quoc-api)

The names below are those of quOC. `using OptimalControl.quOC` also exports the names of OptimalControlModels.jl, documented there.

```@docs
CTQuantum
solve(::quModel, ::Symbol...)
autotune
propagate
propagate_exact
ResolvedOptions
option_table
solver_reserved_options
MadNLP
gpu_available
```

`plot` is that of Plots or of Makie, whichever is loaded:

```@meta
CurrentModule = Base.get_extension(CTQuantum, :CTQuantumPlotsExt)
```

```@docs
Plots.plot(::QuantumSolution, ::Symbol...)
```
