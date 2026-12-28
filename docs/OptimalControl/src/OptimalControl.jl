"""A stand-in for OptimalControl.jl, for the build of the documentation only: its submodule quOC and nothing else, so that the
programs of the pages run as they are shown, with `using OptimalControl.quOC`. To be removed, with its entry in the sources of
docs/Project.toml, once a version of OptimalControl.jl has quOC."""
module OptimalControl

using CTQuantum: CTQuantum, quOC
export quOC

end
