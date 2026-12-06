"""
    DoIntervention

Represents a `do(·)` intervention on a single variable, fixing it to a definite value
(the mechanism is imposed, not merely observed).

For static [`GraphSCM`](@ref) this replaces the structural assignment. For continuous
CDMs it is accepted as a hard pin (prefer [`DoPin`](@ref) / [`do_pin`](@ref)).

# Fields
- `variable::Union{Int, Symbol}`: Variable to intervene on (node index or symbol)
- `value::Any`: Value to set the variable to

# Notes
- Prefer the teaching token [`Do`](@ref) with [`intervene`](@ref) /
  [`compute_counterfactual`](@ref). `DoIntervention` remains the low-level type.
- For `GraphSCM`, `variable` may be an integer index or a `Symbol` name from `@scm`.
"""
struct DoIntervention <: AbstractCausalIntervention
    variable::Union{Int, Symbol}
    value::Any
end

"""
    do_intervention(variable, value)

Convenience function to create a `DoIntervention` object.

# Arguments
- `variable::Union{Int, Symbol}`: Variable to intervene on
- `value::Any`: Value to set the variable to

# Returns
- `DoIntervention`: Intervention object representing `do(variable = value)`

# Examples

```julia
using CausalDynamics

# Intervene on variable :x, setting it to 1.0
intervention = do_intervention(:x, 1.0)

# Intervene on node 2, setting it to 0
intervention2 = do_intervention(2, 0)
```

# See Also
- `DoIntervention`: Type representing interventions
- `apply_intervention`: Apply intervention to an SCM
"""
function do_intervention(variable, value)
    return DoIntervention(variable, value)
end

"""
    apply_intervention(scm::GraphSCM, intervention::DoIntervention)

Apply a `do(·)` intervention to a GraphSCM, returning a new SCM.

An intervention `do(X = x)` replaces the structural equation for variable X
with a constant assignment `X := x`, removing its dependence on parents
(modularity principle). All other equations remain unchanged.

# Arguments
- `scm::GraphSCM`: Structural Causal Model
- `intervention::DoIntervention`: Intervention to apply

# Returns
- `GraphSCM`: New SCM with the intervention applied (mutilated model)

# Examples

```julia
using CausalDynamics

scm = @scm begin
    Z := u
    X := Z + u
    Y := 2X + u
end

# Prefer the shared Do token:
scm_do = intervene(scm, Do(:X => 5.0))

# Low-level equivalent:
# scm_do = apply_intervention(scm, do_intervention(:X, 5.0))
```

# Notes
- **Modularity principle**: Only the intervened variable's equation is changed
- Incoming edges to the intervened node are removed (parents no longer prehend into it)
- The intervened variable's equation becomes `(args...) -> value`

# References
- Pearl, J. (2009). *Causality*, Chapter 1.3 and Chapter 3.2
"""
function _apply_do!(
    graph::Graphs.DiGraph,
    equations::Dict{Int, Function},
    scm::GraphSCM,
    var,
    val,
)
    node = _resolve_node(scm, var)
    for parent in collect(Graphs.inneighbors(graph, node))
        Graphs.rem_edge!(graph, parent, node)
    end
    equations[node] = (args...) -> val
    return nothing
end

function _apply_intervention!(
    graph::Graphs.DiGraph,
    equations::Dict{Int, Function},
    scm::GraphSCM,
    intervention::DoIntervention,
)
    return _apply_do!(graph, equations, scm, intervention.variable, intervention.value)
end

function _apply_intervention!(
    graph::Graphs.DiGraph,
    equations::Dict{Int, Function},
    scm::GraphSCM,
    intervention::SetState,
)
    intervention.interval === :all ||
        throw(ArgumentError("GraphSCM state surgery requires interval=:all"))
    return _apply_do!(graph, equations, scm, intervention.target, intervention.value)
end

function _apply_intervention!(
    graph::Graphs.DiGraph,
    equations::Dict{Int, Function},
    scm::GraphSCM,
    intervention::Union{Simultaneous, Sequential},
)
    for child in intervention.interventions
        _apply_intervention!(graph, equations, scm, child)
    end
    return nothing
end

function _apply_intervention!(
    ::Graphs.DiGraph,
    ::Dict{Int, Function},
    ::GraphSCM,
    intervention::AbstractTypedIntervention,
)
    throw(ArgumentError("$(intervention_kind(intervention)) interventions are not implemented for GraphSCM"))
end

function apply_intervention(scm::GraphSCM, intervention::DoIntervention)
    new_graph = copy(scm.graph)
    new_equations = copy(scm.equations)
    _apply_intervention!(new_graph, new_equations, scm, intervention)
    return GraphSCM(new_graph, new_equations, scm.exogenous, scm.names)
end

"""
    apply_intervention(scm::GraphSCM, interventions::Vector{DoIntervention})

Apply multiple simultaneous interventions to a GraphSCM.

# Arguments
- `scm::GraphSCM`: Structural Causal Model
- `interventions::Vector{DoIntervention}`: Vector of interventions to apply

# Returns
- `GraphSCM`: New SCM with all interventions applied
"""
function apply_intervention(scm::GraphSCM, interventions::AbstractVector{DoIntervention})
    new_graph = copy(scm.graph)
    new_equations = copy(scm.equations)
    for intervention in interventions
        _apply_intervention!(new_graph, new_equations, scm, intervention)
    end
    return GraphSCM(new_graph, new_equations, scm.exogenous, scm.names)
end

"""Apply a typed intervention (`SetState`, `Simultaneous`, `Sequential`, …) to a `GraphSCM`."""
function apply_intervention(scm::GraphSCM, intervention::AbstractTypedIntervention)
    new_graph = copy(scm.graph)
    new_equations = copy(scm.equations)
    _apply_intervention!(new_graph, new_equations, scm, intervention)
    return GraphSCM(new_graph, new_equations, scm.exogenous, scm.names)
end

@inline function _eval_node(eq, vals, parents::AbstractVector{Int}, u)
    k = length(parents)
    if k == 0
        return eq(u)
    elseif k == 1
        return eq(vals[parents[1]], u)
    elseif k == 2
        return eq(vals[parents[1]], vals[parents[2]], u)
    elseif k == 3
        return eq(vals[parents[1]], vals[parents[2]], vals[parents[3]], u)
    else
        args = Vector{Any}(undef, k + 1)
        @inbounds for i in 1:k
            args[i] = vals[parents[i]]
        end
        args[k + 1] = u
        return eq(args...)
    end
end

function _sorted_inneighbors(g::Graphs.DiGraph, node::Int)
    nbrs = Graphs.inneighbors(g, node)
    return issorted(nbrs) ? nbrs : sort(nbrs)
end

function _prepare_simulation_plan(scm::GraphSCM)
    g = scm.graph
    n_nodes = Graphs.nv(g)
    topo_order = Graphs.topological_sort(g)
    parent_lists = Vector{Vector{Int}}(undef, n_nodes)
    eqs = Vector{Union{Nothing, Function}}(undef, n_nodes)
    for node in 1:n_nodes
        nbrs = Graphs.inneighbors(g, node)
        parent_lists[node] = issorted(nbrs) ? copy(nbrs) : sort(nbrs)
        eqs[node] = get(scm.equations, node, nothing)
    end
    return (; n_nodes, topo_order, parent_lists, eqs)
end

function _simulate_into!(
    workspace::Vector{Any},
    plan,
    noise::AbstractVector,
)
    for node in plan.topo_order
        eq = plan.eqs[node]
        u = noise[node]
        workspace[node] = eq === nothing ? u :
            _eval_node(eq, workspace, plan.parent_lists[node], u)
    end
    return workspace
end

"""
    simulate_scm(scm::GraphSCM, exogenous_values::AbstractDict{Int})

Simulate an SCM forward given exogenous noise values, producing endogenous
variable values in topological order.

# Arguments
- `scm::GraphSCM`: Structural Causal Model
- `exogenous_values::AbstractDict{Int}`: Dictionary mapping node indices to exogenous noise values

# Returns
- `Dict{Int, Any}`: Dictionary mapping each node to its computed value

# Examples

```julia
using CausalDynamics, Graphs

g = DiGraph(3)
add_edge!(g, 1, 2)  # X → Y
add_edge!(g, 2, 3)  # Y → Z

equations = Dict{Int, Function}(
    1 => (u) -> u,
    2 => (x, u) -> x + u,
    3 => (y, u) -> 2y + u
)

scm = GraphSCM(g, equations, Set{Int}())

# Simulate with exogenous values
U = Dict(1 => 1.0, 2 => 0.5, 3 => -0.3)
values = simulate_scm(scm, U)
# values[1] = 1.0, values[2] = 1.5, values[3] = 2.7
```

# Notes
- Computes values in topological order so parent values are available
- Parent values are passed in **sorted `inneighbors` order**, then the exogenous draw
- Each equation receives those parent values followed by the exogenous value
- `exogenous_values` fixes exogenous noise `U` for this unit (creative advance held constant)
- Returned endogenous values are the settled outcomes each node contributes to its descendants
"""
function simulate_scm(scm::GraphSCM, exogenous_values::AbstractDict{Int})
    g = scm.graph
    topo_order = Graphs.topological_sort(g)
    values = Dict{Int, Any}()
    sizehint!(values, Graphs.nv(g))

    for node in topo_order
        parents = _sorted_inneighbors(g, node)
        u = get(exogenous_values, node, 0.0)
        eq = get(scm.equations, node, nothing)
        values[node] = eq === nothing ? u : _eval_node(eq, values, parents, u)
    end

    return values
end

"""
    simulate_scm(scm::GraphSCM, exogenous_values::AbstractDict{Symbol})

Simulate using named exogenous draws keyed by [`GraphSCM`](@ref).`names`
(as produced by [`@scm`](@ref)). Returns `Dict{Symbol, Any}`.
"""
function simulate_scm(scm::GraphSCM, exogenous_values::AbstractDict{Symbol})
    g = scm.graph
    n_nodes = Graphs.nv(g)
    noise = Vector{Any}(undef, n_nodes)
    fill!(noise, 0.0)
    for (name, value) in exogenous_values
        noise[variable_index(scm, name)] = value
    end
    workspace = Vector{Any}(undef, n_nodes)
    for node in Graphs.topological_sort(g)
        eq = get(scm.equations, node, nothing)
        u = noise[node]
        workspace[node] = eq === nothing ? u :
            _eval_node(eq, workspace, _sorted_inneighbors(g, node), u)
    end
    out = Dict{Symbol, Any}()
    sizehint!(out, n_nodes)
    for i in 1:n_nodes
        out[scm.names[i]] = workspace[i]
    end
    return out
end

export DoIntervention, apply_intervention, do_intervention, simulate_scm