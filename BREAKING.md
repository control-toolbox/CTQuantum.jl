# Breaking Changes

This file lists the breaking changes of CTQuantum.jl, with the code to change. The other changes are in [CHANGELOG.md](CHANGELOG.md).

## Non-breaking note (Unreleased)

- **NLPModelsIpopt 0.12 is accepted, and its residuals are absolute.** With Ipopt, `infos(sol)[:optimality]` and
  `infos(sol)[:primal_infeasibility]` are then in the units of the problem, and no longer relative. A multistart compares
  the second with `tol`, so its result can differ slightly on a problem with constraints. **No breaking change**: with
  NLPModelsIpopt 0.11, or with MadNLP, nothing changes.

## Non-breaking note (0.1.1)

- **`solve` prints its configuration and the log of the solver by default.** The result is the same. **No breaking change**: every call of v0.1.0 stays valid. `display = false` prints nothing but the warnings, as in v0.1.0.
- **`print_level` is now 1 by default, instead of 0**, for the same reason. `print_level = 0` prints the configuration only.
- **`route_to` and `bypass` are exported**; they are those of OptimalControl.jl.

## Non-breaking note (0.1.0)

First version: there is no code to change.
