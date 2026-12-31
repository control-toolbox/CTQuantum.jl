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
