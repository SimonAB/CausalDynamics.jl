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

function _name_set(scm::GraphSCM, indices::Set{<:Integer})
    return Set{Symbol}(scm.names[i] for i in indices)
end

function _name_set(::GraphSCM, ::Nothing)
    return nothing
end

function _as_named_dict(scm::GraphSCM, values::AbstractDict{Int})
    return Dict{Symbol, Any}(scm.names[i] => values[i] for i in keys(values))
end

function _exogenous_by_index(scm::GraphSCM, U::AbstractDict{Symbol})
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

const _SCMInterventionArg = Union{Do, Pair{Symbol}, DoIntervention, AbstractTypedIntervention}

_as_scm_intervention(d::Do) = _do_intervention(d)
_as_scm_intervention(pair::Pair{Symbol}) = _do_intervention(Do(pair))
_as_scm_intervention(intervention::Union{DoIntervention, AbstractTypedIntervention}) = intervention

"""
    intervene(scm::GraphSCM, interventions...)

Apply one or more interventions (`Do(...)`, `Symbol => value` pairs, `DoIntervention`,
or `AbstractTypedIntervention`) to a [`GraphSCM`](@ref), copying the underlying graph
and equations once. Prefer `Do(...)` for a consistent token with plots and counterfactuals.

```julia
scm_do = intervene(scm, Do(:H => 2.0))
```
"""
function intervene(scm::GraphSCM, interventions::_SCMInterventionArg...)
    isempty(interventions) && return scm
    new_graph = copy(scm.graph)
    new_equations = copy(scm.equations)
    for item in interventions
        _apply_intervention!(new_graph, new_equations, scm, _as_scm_intervention(item))
    end
    return GraphSCM(new_graph, new_equations, scm.exogenous, scm.names)
end

"""
    simulate_scm(scm::GraphSCM, n::Integer; rng=Random.default_rng())

Draw `n` i.i.d. samples with standard normal private noise for each variable.
Returns `Vector{Dict{Symbol,Any}}`. With DataFrames loaded, prefer
`rand(scm, n; rng)` for a `DataFrame`.
"""
function simulate_scm(scm::GraphSCM, n::Integer; rng::AbstractRNG = Random.default_rng())
    n >= 0 || throw(ArgumentError("n must be non-negative, got $n."))
    plan = _prepare_simulation_plan(scm)
    n_nodes = plan.n_nodes
    names = scm.names
    workspace = Vector{Any}(undef, n_nodes)
    noise = Vector{Float64}(undef, n_nodes)
    draws = Vector{Dict{Symbol, Any}}(undef, n)

    for row in 1:n
        for i in 1:n_nodes
            noise[i] = randn(rng)
        end
        _simulate_into!(workspace, plan, noise)
        draw = Dict{Symbol, Any}()
        sizehint!(draw, n_nodes)
        for i in 1:n_nodes
            draw[names[i]] = workspace[i]
        end
        draws[row] = draw
    end
    return draws
end

function _widen_column(col::AbstractVector, row::Int, n::Int, val)
    widened = Vector{Any}(undef, n)
    copyto!(widened, 1, col, 1, row - 1)
    widened[row] = val
    return widened
end

function _simulate_scm_columns(
    scm::GraphSCM,
    n::Integer;
    rng::AbstractRNG = Random.default_rng(),
)
    n >= 0 || throw(ArgumentError("n must be non-negative, got $n."))
    plan = _prepare_simulation_plan(scm)
    n_nodes = plan.n_nodes
    n == 0 && return AbstractVector[Float64[] for _ in 1:n_nodes]

    n_int = Int(n)
    workspace = Vector{Any}(undef, n_nodes)
    noise = Vector{Float64}(undef, n_nodes)

    for i in 1:n_nodes
        noise[i] = randn(rng)
    end
    _simulate_into!(workspace, plan, noise)

    cols = Vector{AbstractVector}(undef, n_nodes)
    for i in 1:n_nodes
        val = workspace[i]
        col = Vector{typeof(val)}(undef, n_int)
        col[1] = val
        cols[i] = col
    end

    for row in 2:n_int
        for i in 1:n_nodes
            noise[i] = randn(rng)
        end
        _simulate_into!(workspace, plan, noise)
        for i in 1:n_nodes
            val = workspace[i]
            col = cols[i]
            if val isa eltype(col)
                col[row] = val
            else
                cols[i] = _widen_column(col, row, n_int, val)
            end
        end
    end

    return cols
end

"""
    compute_counterfactual(scm, d::Do, U)
    compute_counterfactual(scm, pair::Pair{Symbol,<:Any}, U)

Named counterfactual under exogenous draws `U` (`AbstractDict{Symbol}` or `NamedTuple`).
Prefer [`Do`](@ref); a `Pair` is sugar for `Do(pair)`. Returns
`(factual=Dict{Symbol}, counterfactual=Dict{Symbol})`.
"""
function compute_counterfactual(
    scm::GraphSCM,
    d::Do,
    U::Union{AbstractDict{Symbol}, NamedTuple},
)
    return compute_counterfactual(scm, _do_intervention(d), U)
end

function compute_counterfactual(
    scm::GraphSCM,
    pair::Pair{Symbol},
    U::Union{AbstractDict{Symbol}, NamedTuple},
)
    return compute_counterfactual(scm, Do(pair), U)
end

function compute_counterfactual(
    scm::GraphSCM,
    intervention::DoIntervention,
    U::Union{AbstractDict{Symbol}, NamedTuple},
)
    by_index = _exogenous_by_index(scm, U)
    result = compute_counterfactual(scm, intervention, by_index)
    return (
        factual = _as_named_dict(scm, result.factual),
        counterfactual = _as_named_dict(scm, result.counterfactual),
    )
end

export Do, intervene
