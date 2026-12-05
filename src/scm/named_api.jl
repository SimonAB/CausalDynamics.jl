# SPDX-License-Identifier: MIT
# Name-first GraphSCM surface aligned with `@scm` authoring.

"""
    Do(variable::Symbol)
    Do(variable::Symbol => value)

Named `do(·)` token for teaching APIs. Julia reserves `do` as a keyword, so the
constructor is capitalised `Do`. Use the same object for simulation and plots:

```julia
scm_do = intervene(scm, Do(:H => 2.0))
dagfigure_do_comparison(scm, Do(:H))          # display-only surgery
cf = compute_counterfactual(scm, Do(:H => 2.0), U)
```

`Do(:H)` (no value) is for graph-surgery figures; executable helpers require a value.
"""
struct Do
    variable::Symbol
    value::Any
end

Do(variable::Symbol) = Do(variable, nothing)
Do(pair::Pair{Symbol}) = Do(first(pair), last(pair))

Base.show(io::IO, d::Do) = print(
    io,
    d.value === nothing ? "Do(:$(d.variable))" : "Do(:$(d.variable) => $(repr(d.value)))",
)

function _require_do_value(d::Do)
    d.value === nothing && throw(ArgumentError(
        "Executable interventions need a value, e.g. Do(:$(d.variable) => 2.0); " *
        "Do(:$(d.variable)) is for display-only plots such as dagfigure_do_comparison.",
    ))
    return d
end

function _do_intervention(d::Do)
    _require_do_value(d)
    return do_intervention(d.variable, d.value)
end

"""
    _resolve_node(scm::GraphSCM, name) -> Int

Resolve a variable name (`Symbol`) or integer index to a node index.
"""
function _resolve_node(scm::GraphSCM, name::Symbol)
    return variable_index(scm, name)
end

function _resolve_node(scm::GraphSCM, name::Integer)
    idx = Int(name)
    1 <= idx <= Graphs.nv(scm.graph) ||
        throw(ArgumentError("Node index $idx out of range 1:$(Graphs.nv(scm.graph))."))
    return idx
end

function _resolve_nodes(scm::GraphSCM, names)
    if names isa Symbol || names isa Integer
        return Set{Int}([_resolve_node(scm, names)])
    elseif names === nothing || (names isa Tuple && isempty(names)) ||
           (names isa AbstractVector && isempty(names))
        return Set{Int}()
    else
        return Set{Int}(_resolve_node(scm, name) for name in names)
    end
end

function _name_set(scm::GraphSCM, indices::Set{<:Integer})
    return Set{Symbol}(scm.names[i] for i in indices)
end

function _name_set(::GraphSCM, ::Nothing)
    return nothing
end

function _as_named_dict(scm::GraphSCM, values::Dict{Int})
    return Dict{Symbol, Any}(scm.names[i] => values[i] for i in keys(values))
end

function _exogenous_by_index(scm::GraphSCM, U::Dict{Symbol})
    return Dict{Int, Any}(variable_index(scm, name) => value for (name, value) in U)
end

function _exogenous_by_index(scm::GraphSCM, U::NamedTuple)
    return Dict{Int, Any}(variable_index(scm, name) => getfield(U, name) for name in keys(U))
end

"""
    d_separated(scm::GraphSCM, X, Y, Z=())

Named d-separation on a [`GraphSCM`](@ref). `X`, `Y`, and `Z` may be `Symbol`s
or collections of `Symbol`s (empty `Z` means no conditioning).
"""
function d_separated(scm::GraphSCM, X, Y, Z = ())
    return d_separated(
        scm.graph,
        _resolve_nodes(scm, X),
        _resolve_nodes(scm, Y),
        _resolve_nodes(scm, Z),
    )
end

"""
    backdoor_adjustment_set(scm::GraphSCM, X::Symbol, Y::Symbol) -> Union{Set{Symbol}, Nothing}

Minimal backdoor adjustment set with named variables.
"""
function backdoor_adjustment_set(scm::GraphSCM, X::Symbol, Y::Symbol)
    adj = backdoor_adjustment_set(scm.graph, variable_index(scm, X), variable_index(scm, Y))
    return _name_set(scm, adj)
end

"""
    is_backdoor_adjustable(scm::GraphSCM, X::Symbol, Y::Symbol) -> Bool
"""
function is_backdoor_adjustable(scm::GraphSCM, X::Symbol, Y::Symbol)
    return is_backdoor_adjustable(scm.graph, variable_index(scm, X), variable_index(scm, Y))
end

"""
    find_backdoor_paths(scm::GraphSCM, X::Symbol, Y::Symbol; kwargs...)

Backdoor paths for named treatment and outcome (path nodes remain integer indices).
"""
function find_backdoor_paths(scm::GraphSCM, X::Symbol, Y::Symbol; kwargs...)
    return find_backdoor_paths(
        scm.graph,
        variable_index(scm, X),
        variable_index(scm, Y);
        kwargs...,
    )
end

"""
    intervene(scm::GraphSCM, d::Do)
    intervene(scm::GraphSCM, ds::Do...)
    intervene(scm::GraphSCM, pair::Pair{Symbol, <:Any})

Apply one or more named [`Do`](@ref) interventions. Prefer `Do(...)` for a
consistent token with plots and counterfactuals; a `Pair` is sugar for `Do(pair)`.

```julia
scm_do = intervene(scm, Do(:H => 2.0))
```
"""
function intervene(scm::GraphSCM, d::Do)
    return apply_intervention(scm, _do_intervention(d))
end

function intervene(scm::GraphSCM, ds::Do...)
    isempty(ds) && return scm
    interventions = [_do_intervention(d) for d in ds]
    return apply_intervention(scm, interventions)
end

function intervene(scm::GraphSCM, pair::Pair{Symbol, <:Any})
    return intervene(scm, Do(pair))
end

function intervene(scm::GraphSCM, pairs::Pair{Symbol, <:Any}...)
    return intervene(scm, (Do(pair) for pair in pairs)...)
end

"""
    simulate_scm(scm::GraphSCM, n::Integer; rng=Random.default_rng())

Draw `n` i.i.d. samples with standard normal private noise for each variable.
Returns `Vector{Dict{Symbol,Any}}`. With DataFrames loaded, prefer
`rand(scm, n; rng)` for a `DataFrame`.
"""
function simulate_scm(scm::GraphSCM, n::Integer; rng::AbstractRNG = Random.default_rng())
    n >= 0 || throw(ArgumentError("n must be non-negative, got $n."))
    return [
        simulate_scm(scm, Dict{Symbol, Any}(name => randn(rng) for name in scm.names))
        for _ in 1:n
    ]
end

"""
    compute_counterfactual(scm, d::Do, U)
    compute_counterfactual(scm, pair::Pair{Symbol,<:Any}, U)

Named counterfactual under exogenous draws `U` (`Dict{Symbol}` or `NamedTuple`).
Prefer [`Do`](@ref); a `Pair` is sugar for `Do(pair)`. Returns
`(factual=Dict{Symbol}, counterfactual=Dict{Symbol})`.
"""
function compute_counterfactual(
    scm::GraphSCM,
    d::Do,
    U::Union{Dict{Symbol}, NamedTuple},
)
    by_index = _exogenous_by_index(scm, U)
    result = compute_counterfactual(scm, _do_intervention(d), by_index)
    return (
        factual = _as_named_dict(scm, result.factual),
        counterfactual = _as_named_dict(scm, result.counterfactual),
    )
end

function compute_counterfactual(
    scm::GraphSCM,
    pair::Pair{Symbol, <:Any},
    U::Union{Dict{Symbol}, NamedTuple},
)
    return compute_counterfactual(scm, Do(pair), U)
end

function compute_counterfactual(
    scm::GraphSCM,
    intervention::DoIntervention,
    U::Union{Dict{Symbol}, NamedTuple},
)
    by_index = _exogenous_by_index(scm, U)
    result = compute_counterfactual(scm, intervention, by_index)
    return (
        factual = _as_named_dict(scm, result.factual),
        counterfactual = _as_named_dict(scm, result.counterfactual),
    )
end

export Do, intervene
