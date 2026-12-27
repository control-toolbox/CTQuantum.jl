# Conversion of a quantum model of OptimalControlModels (OCM) to a quProblem. All the calls
# to OCM are in this file, in interface.jl, in trajectory.jl and in solution.jl. Nothing here is exported.

"""
    convert_problem(qu; N, warn = true, notes = String[]) -> quProblem

The quantum model `qu` of OptimalControlModels (a `quModel`) on a uniform grid of `N` intervals.

- The terms keep their order, and the drift flags are those of `is_drift` (`check_drift_flags`).
- `GateInfidelity`, `TransferInfidelity` and `Expectation` become the functionals of CTQuantum, with their
  hand-written derivatives, as the cost and in `:point` constraints. Other functions are differentiated
  automatically. The matrix of an `Expectation` is formed, also for a local operator.
- A criterion `:max` becomes the minimisation of the opposite of the cost, differentiated automatically unless
  it is an `Expectation`.
- A `:point` constraint is imposed at the nearest instant of the grid, with a warning when its own is not on it.
- Times are counted from the initial time `t0`. With a free final time, the component `i` of `v`, the horizon
  is 1 and the coefficients are multiplied by `v[i] - t0`, which does not change the drift terms; `v` keeps its
  meaning, with `v[i] ≥ t0` added to its bounds. `shooting_grid` gives the instants in the time of the model.

A model outside the scope of CTQuantum is refused by an `ArgumentError` that lists the reasons. `warn = false` silences the
warnings, not the errors. The warnings about the instants of the constraints are added to `notes`, for the message of the
solution.
"""
function convert_problem(qu::OCMQuantum.quModel; N::Integer, warn::Bool = true, notes = String[])
    N >= 1 || throw(ArgumentError("N = $N: at least one interval"))
    reasons = refusals(qu)
    isempty(reasons) || throw(ArgumentError("CTQuantum cannot solve this model:" * join("\n  - " .* reasons)))
    # what is left: members that a later version of OCM, or an extension, may add
    OCM.check_supported(qu; kinds = (:control, :variable, :input, :static, :point), terms = (OCM.MayerTerm,),
                        dynamics = (OCMQuantum.SchrodingerDynamics,))

    m, q = OCM.control_dimension(qu), OCM.variable_dimension(qu)
    t0 = Float64(OCM.initial_time(qu))
    free = OCM.has_free_final_time(qu)
    tf = free ? 1.0 : Float64(OCM.final_time(qu)) - t0
    U, V = _Argument(m), _Argument(q)

    ulo, uup = _box(OCM.control_constraints_box(qu), m)
    vlo, vup = _box(OCM.variable_constraints_box(qu), q)
    free && (i = OCM.final_time_index(qu); vlo[i] = max(vlo[i], t0))

    terms = OCMQuantum.hamiltonian_terms(qu)
    a! = OCMQuantum.hamiltonian_coefficients(qu)
    coef = _Coefficients(a!, length(terms), t0, U, V, nothing)
    check_drift_flags(terms, coef, ulo, uup, vlo, vup; warn)
    # with a free final time, up to its finite upper bound (else its reference point)
    horizon() = (i = OCM.final_time_index(qu); h = (isfinite(vup[i]) ? vup[i] : _reference_point(vlo, vup)[i]) - t0;
                 h > 0 ? h : 1.0)
    check_time_independence(terms, a!, t0, free ? horizon() : tf, U, V, ulo, uup, vlo, vup)
    free && (coef = _Coefficients(a!, length(terms), t0, U, V, OCM.final_time_index(qu)))
    model = quHamiltonian(OCMQuantum.site_dimensions(qu),
                          [Term(h.sites, h.matrix, OCMQuantum.is_drift(h)) for h in terms], coef, m, q;
                          check = false)         # its random controls ignore the bounds; check_problem is called below

    S = _State(OCMQuantum.state_shape(qu) === :state)
    points = map(_point_labels(qu)) do l
        d = OCM.constraint(qu, l)
        tau = d.time == "tf" ? tf : Float64(OCM.time_value(OCM.time_point(qu, d.time), nothing)) - t0
        j = point_index(tau, N, tf)
        if abs(tau - j * tf / N) > 1e-8 * tf / N
            push!(notes, "the constraint :$l is at the time $(t0 + tau), which is not on the grid of $N intervals: " *
                         "it is imposed at $(t0 + j * tf / N)")
            warn && @warn last(notes)
        end
        lo, up = OCM.constraint_bounds(qu, l)
        f! = OCM.block_function(OCM.constraint_block(qu, :point), l)
        return PointCondition(tau, something(_functional(d.f), _PointFunction(f!, length(lo), S, V)), lo, up)
    end
    c, clo, cup = _block(qu, :input, (f!, n) -> _InputFunction(f!, n, t0, U, V))
    h, hlo, hup = _block(qu, :static, (f!, n) -> _StaticFunction(f!, n, V))
    prob = quProblem(model; N, tf, g = _cost(qu, S, V), points, c, clo, cup, h, hlo, hup, ulo, uup, vlo, vup,
                     columns = _initial_columns(OCMQuantum.initial_state(qu)),
                     maximised = OCM.criterion(qu) === :max, check = false)
    # the functions are checked at a final time after t0, also when its only bound is t0
    v = _reference_point(vlo, vup)
    free && (i = OCM.final_time_index(qu); v[i] > t0 || (v[i] = t0 + 1))
    check_problem(prob; v0 = v, warn)
    return prob
end

"""
    shooting_grid(qu, v, N) -> Vector{Float64}

The `N + 1` instants of the uniform grid, in the time of the model `qu`, for the value `v` (a vector) of its
variable. A final time that is not after the initial time is refused.
"""
function shooting_grid(qu::OCMQuantum.quModel, v::AbstractVector, N::Integer)
    length(v) == OCM.variable_dimension(qu) ||
        throw(DimensionMismatch("v has length $(length(v)), expected $(OCM.variable_dimension(qu))"))
    t0, tf = Float64(OCM.initial_time(qu, v)), Float64(OCM.final_time(qu, v))
    isfinite(tf) && tf > t0 || throw(ArgumentError("the final time $tf is not after the initial time $t0"))
    return collect(range(t0, tf; length = N + 1))
end

"""
    labelled_constraints(qu, c, d, h, u, v) -> Dict

The values of the constraints of the model by label, from those of the converted problem: `c` has one column per
interval, `d` one vector per `:point` constraint, `h` the values on the variable. The value of a line of bounds is that of
the components it bounds: rows of the controls `u` (one column per interval), or entries of the variable `v`.
"""
function labelled_constraints(qu::OCMQuantum.quModel, c, d, h, u, v)
    out = Dict{Symbol,Array{Float64}}()
    for (kind, x) in ((:control, u), (:variable, v))
        b = kind === :control ? OCM.control_constraints_box(qu) : OCM.variable_constraints_box(qu)
        b === nothing && continue
        for l in _constraint_labels(qu, kind)
            i = OCM.component_indices(b)[OCM.rows(b, l)]
            out[l] = kind === :control ? x[i, :] : x[i]
        end
    end
    for l in _constraint_labels(qu, :input)
        out[l] = c[OCM.rows(OCM.constraint_block(qu, :input), l), :]
    end
    for l in _constraint_labels(qu, :static)
        out[l] = h[OCM.rows(OCM.constraint_block(qu, :static), l)]
    end
    for (l, x) in zip(_point_labels(qu), d)
        out[l] = copy(x)
    end
    return out
end

"""
    model_record(qu) -> NamedTuple

What a run record keeps of the model `qu` (section `model`).
"""
function model_record(qu::OCMQuantum.quModel)
    ex = OCM.expression(qu)
    text = ex === nothing ? nothing : string(Base.remove_linenums!(ex))
    # an array interpolated in a statement can be large; those of the problem are in the section `problem`
    text !== nothing && length(text) > 20_000 && (text = first(text, 20_000) * " … (cut)")
    free = OCM.has_free_final_time(qu)
    return (; definition = text, criterion = OCM.criterion(qu),
            terms = [h.label for h in OCMQuantum.hamiltonian_terms(qu)],
            constraints = (; input = _constraint_labels(qu, :input), point = _point_labels(qu), static = _constraint_labels(qu, :static)),
            initial_time = OCM.initial_time(qu), final_time = free ? nothing : OCM.final_time(qu),
            final_time_index = free ? OCM.final_time_index(qu) : nothing)
end

# ---------------------------------------------------------------------------------
# What is refused

_labels(ls) = join((":$l" for l in ls), ", ")
# with their sites, since the labels are automatic in a model written with `@def`
_labels(hs::Vector{<:OCMQuantum.HamiltonianTerm}) =
    join((":$(h.label) on site$(length(h.sites) == 1 ? "" : "s") $(join(h.sites, ", "))" for h in hs), "; ")
_constraint_labels(qu, kind) =
    [l for l in OCM.constraint_labels(qu) if OCM.kind_symbol(OCM.declaration_kind(OCM.constraint(qu, l))) === kind]
_point_labels(qu) = _constraint_labels(qu, :point)

"""
    refusals(qu) -> Vector{String}

Why CTQuantum cannot solve the model `qu`, one sentence per reason; empty when it can.
"""
function refusals(qu::OCMQuantum.quModel)
    out = String[]
    no(reason) = push!(out, reason)
    terms = OCMQuantum.hamiltonian_terms(qu)
    ext = keys(OCM.extension_arguments(qu))
    isempty(ext) || no("it has arguments other than the time, the state, the control and the variable: $(_labels(ext))")
    large = [h for h in terms if length(h.sites) > 2]
    isempty(large) || no("terms of the Hamiltonian act on more than two sites: $(_labels(large))")
    if !OCM.is_autonomous(qu)
        timed = [h for h in terms if :time in h.uses]
        no("it depends explicitly on the time" * (isempty(timed) ? "" : " (terms $(_labels(timed)) of the Hamiltonian)") *
           "; CTQuantum solves autonomous models only. With `@def`, the time can appear only as the argument of the state " *
           "and of the control, as in `u(t)`; with functions such as `hamiltonian_term!`, a model whose functions do not " *
           "depend on the time is declared with `time_dependence!(pre; autonomous = true)`")
    end
    OCMQuantum.has_input_cost(qu) && no("its cost has an integral of the control; only a final cost is accepted")
    OCM.has_lagrange_cost(qu) && no("its cost has an integral of the state; only a final cost is accepted")
    path, boundary = _constraint_labels(qu, :path), _constraint_labels(qu, :boundary)
    isempty(path) || no("constraints bear on the state at all times: $(_labels(path)); the state can be constrained at given instants only")
    isempty(boundary) || no("constraints bear on the initial and final states together: $(_labels(boundary)); " *
                            "write them on the final state, since the initial one is known")

    free = OCM.has_free_final_time(qu)
    if OCM.has_free_initial_time(qu)
        no("its initial time is free; only the final time can be")
    elseif free
        t0, i = OCM.initial_time(qu), OCM.final_time_index(qu)
        up = _box(OCM.variable_constraints_box(qu), OCM.variable_dimension(qu))[2][i]
        up > t0 || no("the upper bound $up of its final time is not after the initial time $t0")
    end                              # OCM checks the order of two fixed times
    interior = [l for l in _point_labels(qu) if OCM.constraint(qu, l).time != "tf"]
    moving = [l for l in interior if OCM.is_free(OCM.time_point(qu, OCM.constraint(qu, l).time))]
    isempty(moving) || no("constraints are at a free instant other than the final time: $(_labels(moving))")
    fixed = setdiff(interior, moving)
    free && !isempty(fixed) && no("the final time is free, and constraints are at a fixed instant: $(_labels(fixed))")

    E = _initial_columns(OCMQuantum.initial_state(qu))
    E isa Matrix && opnorm(E' * E - I) > 1e-12 && no("its initial states are not orthonormal (to 1e-12)")
    return out
end

"""
    check_drift_flags(terms, coef, ulo, uup, vlo, vup; warn = true)

Compares the drift flags of the `terms` of OCM with the values of their coefficients at random controls, for a
few random values of the variable, inside the bounds. A term flagged as drift whose coefficient changes is an
error, since the result would be wrong. A term not flagged whose coefficient never changes gives a warning only:
the result is right, the computation may be slower, and equal values at a few points are not a proof. Draws
outside the domain of the coefficients are skipped.
"""
function check_drift_flags(terms, coef, ulo, uup, vlo, vup; warn::Bool = true)
    isempty(ulo) && return nothing
    changes = _changing(coef, length(terms), ulo, uup, vlo, vup)
    changes === nothing && return nothing
    wrong = [h for (h, x) in zip(terms, changes) if OCMQuantum.is_drift(h) && x]
    isempty(wrong) || throw(ArgumentError("terms of the Hamiltonian are declared without `:control` in `uses`, " *
                                          "and their coefficients depend on the control: $(_labels(wrong))"))
    warn || return nothing
    all(OCMQuantum.is_drift(h) || x for (h, x) in zip(terms, changes)) && return nothing
    # a component with equal bounds never changes: it is released before a term is reported
    released(lo, up) = (ifelse.(lo .== up, -Inf, lo), ifelse.(lo .== up, Inf, up))
    changes = _changing(coef, length(terms), released(ulo, uup)..., released(vlo, vup)...)
    changes === nothing && return nothing
    slow = [h for (h, x) in zip(terms, changes) if !OCMQuantum.is_drift(h) && !x]
    isempty(slow) || @warn "the coefficients of these terms of the Hamiltonian do not seem to depend on the control: " *
                           "$(_labels(slow)). If so, say it with the keyword `uses` of `hamiltonian_term!` " *
                           "(for example `uses = :variable`): the computation can be faster."
    return nothing
end

"""
    check_time_independence(terms, a!, t0, T, U, V, ulo, uup, vlo, vup)

For a model declared autonomous, compares the coefficients `a!(a, t, u, v)` of the `terms` at the initial time `t0`
and at later times (within `T` of it), with the same control and variable, at a few random points inside the bounds.
A coefficient that changes is an error: CTQuantum evaluates the coefficients at `t0` only, and the result would be that of
another model. Draws outside the domain of the coefficients are skipped.
"""
function check_time_independence(terms, a!, t0, T, U, V, ulo, uup, vlo, vup)
    K = length(terms)
    at(t) = _Coefficients(a!, K, Float64(t), U, V, nothing)
    times = t0 .+ T .* (0.318, 0.5, 0.731, 1.0)
    rng = Xoshiro(0x54)
    changes = falses(K)
    for _ in 1:3
        u, v = _random_point(rng, ulo, uup), _random_point(rng, vlo, vup)
        a0 = _try_coefficients(at(t0), u, v)
        a0 === nothing && continue
        for t in times
            a = _try_coefficients(at(t), u, v)
            a === nothing && continue
            changes .|= abs.(a .- a0) .> 1e-12 .* max.(abs.(a), abs.(a0))
        end
    end
    timed = [h for (h, x) in zip(terms, changes) if x]
    isempty(timed) || throw(ArgumentError("the model is declared autonomous, and the coefficients of terms of the " *
                                          "Hamiltonian depend on the time: $(_labels(timed)). CTQuantum solves autonomous " *
                                          "models only: their coefficients depend on the control and the variable"))
    return nothing
end

# for each of the K coefficients, whether it changes with the control; `nothing` when no two values can be compared
function _changing(coef, K, ulo, uup, vlo, vup)
    rng = Xoshiro(0x53)
    changes, compared = falses(K), false
    for _ in 1:3
        v = _random_point(rng, vlo, vup)
        values = filter(!isnothing, [_try_coefficients(coef, _random_point(rng, ulo, uup), v) for _ in 1:4])
        for a in Iterators.drop(values, 1)
            compared = true
            changes .|= abs.(a .- values[1]) .> 1e-14 .* max.(abs.(a), abs.(values[1]))
        end
    end
    return compared ? changes : nothing
end

function _try_coefficients(coef, u, v)
    a = try
        coef(u, v)
    catch e
        e isa DomainError || rethrow()
        return nothing
    end
    return all(isfinite, a) ? a : nothing
end

# ---------------------------------------------------------------------------------
# Functions of OCM as functions of CTQuantum. Those of OCM write in place; a control or a variable is a number in
# dimension 1 and `nothing` in dimension 0, and a state with the shape of a vector is a vector. The arguments are
# written one by one, never splatted: on Julia 1.10, Mooncake can otherwise return wrong gradients without an
# error (chalk-lab/Mooncake.jl#1504).

# the argument of dimension D, where 2 stands for 2 and more
struct _Argument{D} end
_Argument(d::Integer) = _Argument{min(Int(d), 2)}()
(::_Argument{0})(x) = nothing
(::_Argument{1})(x) = x[1]
(::_Argument{2})(x) = x

# the state, a vector or a matrix
struct _State{Vec} end
_State(vector::Bool) = _State{vector}()
(::_State{true})(Q) = vec(Q)
(::_State{false})(Q) = Q

# coef(u, v), times v[index] - t0 for a free final time (`index` is `nothing` for a fixed one)
struct _Coefficients{F,U<:_Argument,V<:_Argument,I<:Union{Nothing,Int}}
    a!::F
    K::Int
    t0::Float64
    u::U
    v::V
    index::I
end
function (f::_Coefficients)(u, v)
    a = Vector{promote_type(Float64, eltype(u), eltype(v))}(undef, f.K)
    f.a!(a, f.t0, f.u(u), f.v(v))
    f.index === nothing || (a .*= v[f.index] - f.t0)
    return a
end

# c(u, v)
struct _InputFunction{F,U<:_Argument,V<:_Argument}
    f!::F
    n::Int
    t0::Float64
    u::U
    v::V
end
function (f::_InputFunction)(u, v)
    r = Vector{promote_type(Float64, eltype(u), eltype(v))}(undef, f.n)
    f.f!(r, f.t0, f.u(u), f.v(v))
    return r
end

# h(v)
struct _StaticFunction{F,V<:_Argument}
    f!::F
    n::Int
    v::V
end
function (f::_StaticFunction)(v)
    r = Vector{promote_type(Float64, eltype(v))}(undef, f.n)
    f.f!(r, f.v(v))
    return r
end

# d(v, Q)
struct _PointFunction{F,S<:_State,V<:_Argument}
    f!::F
    n::Int
    q::S
    v::V
end
function (f::_PointFunction)(v, Q)
    r = Vector{promote_type(Float64, real(eltype(Q)), eltype(v))}(undef, f.n)
    f.f!(r, f.q(Q), f.v(v))
    return r
end

# g(v, Q), with the initial state E and the sign of the criterion
struct _FinalCost{F,E<:AbstractArray,S<:_State,V<:_Argument}
    g::F
    E::E
    sign::Int
    q::S
    v::V
end
(f::_FinalCost)(v, Q) = f.sign * f.g(f.E, f.q(Q), f.v(v))

# ---------------------------------------------------------------------------------
# Parts of the problem

_matrix(q::AbstractVecOrMat) = Matrix{ComplexF64}(reshape(q, size(q, 1), :))

# the functional of CTQuantum, or `nothing` for any other function
_functional(f) = nothing
_functional(F::OCMQuantum.GateInfidelity) = GateFunctional(_matrix(F.target); phase = F.phase)
_functional(F::OCMQuantum.TransferInfidelity) = StateTransfer(_matrix(F.target))
_functional(F::OCMQuantum.Expectation) = Population(convert(Matrix{ComplexF64}, Matrix(F.operator)))

function _cost(qu, S, V)
    g, maximise = OCM.mayer(qu), OCM.criterion(qu) === :max
    if maximise
        # the opposite of an expectation is that of the opposite operator
        g isa OCMQuantum.Expectation && return Population(-_functional(g).P)
    else
        F = _functional(g)
        F === nothing || return F
    end
    return _FinalCost(g, OCMQuantum.initial_state(qu), maximise ? -1 : 1, S, V)
end

# the function of a whole block and its bounds, or `nothing` three times
function _block(qu, kind, wrap)
    OCM.has_constraints(qu, kind) || return nothing, nothing, nothing
    b = OCM.constraint_block(qu, kind)
    lo, up = OCM.lower_bounds(b), OCM.upper_bounds(b)
    return wrap(OCM.block_function(b), length(lo)), lo, up
end

# the bounds of the d components, infinite when not given
function _box(b, d::Integer)
    lo, up = fill(-Inf, d), fill(Inf, d)
    if b !== nothing
        lo[OCM.component_indices(b)] = OCM.lower_bounds(b)
        up[OCM.component_indices(b)] = OCM.upper_bounds(b)
    end
    return lo, up
end

# the option `columns` of quProblem: indices when the initial states are columns of the identity
function _initial_columns(E0)
    E = _matrix(E0)
    all(c -> count(!iszero, c) == 1 && any(isone, c), eachcol(E)) || return E
    idx = [findfirst(isone, c)::Int for c in eachcol(E)]
    allunique(idx) || return E           # not orthonormal
    return idx == axes(E, 1) ? :all : idx
end
