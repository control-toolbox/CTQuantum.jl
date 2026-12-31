# Breaking Changes

This file lists the breaking changes of CTQuantum.jl, with the code to change. The other changes are in [CHANGELOG.md](CHANGELOG.md).

## Non-breaking note (0.1.1)

- **`solve` prints its configuration and the log of the solver by default.** The result is the same. **No breaking change**: every call of v0.1.0 stays valid. `display = false` prints nothing but the warnings, as in v0.1.0.
- **`print_level` is now 1 by default, instead of 0**, for the same reason. `print_level = 0` prints the configuration only.
- **`route_to` and `bypass` are exported**; they are those of OptimalControl.jl.

## Non-breaking note (0.1.0)

First version: there is no code to change.
