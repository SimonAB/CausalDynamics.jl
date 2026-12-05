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
function apply_intervention(scm::GraphSCM, intervention::DoIntervention)
    var = intervention.variable
    val = intervention.value

    # Resolve variable to node index (integer or Symbol name from `@scm` / `names`)
    node = if var isa Int
        var
    elseif var isa Symbol
        variable_index(scm, var)
    else
        throw(ArgumentError(
            "GraphSCM interventions require an Int index or a Symbol variable name, got $(typeof(var))."
        ))
    end

    if node < 1 || node > nv(scm.graph)
        throw(ArgumentError("Intervention node $node is out of range [1, $(nv(scm.graph))]."))
    end

    # Create mutilated graph: remove all incoming edges to the intervened node
    new_graph = copy(scm.graph)
    parents_to_remove = collect(Graphs.inneighbors(new_graph, node))
    for parent in parents_to_remove
        Graphs.rem_edge!(new_graph, parent, node)
    end

    # Create new equations: replace the intervened variable's equation with a constant
    new_equations = copy(scm.equations)
    new_equations[node] = (args...) -> val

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
function apply_intervention(scm::GraphSCM, interventions::Vector{DoIntervention})
    result = scm
    for intervention in interventions
        result = apply_intervention(result, intervention)
    end
    return result
end

"""Apply a typed state intervention through the canonical model-surgery entry point."""
function apply_intervention(scm::GraphSCM, intervention::SetState)
    intervention.interval === :all || throw(ArgumentError("GraphSCM state surgery requires interval=:all"))
    return apply_intervention(scm, DoIntervention(intervention.target, intervention.value))
end

"""Apply a simultaneous typed intervention to a GraphSCM."""
function apply_intervention(scm::GraphSCM, intervention::Simultaneous)
    result = scm
    for child in intervention.interventions
        result = apply_intervention(result, child)
    end
    return result
end

"""Apply a sequential typed intervention to a GraphSCM, in declared order."""
function apply_intervention(scm::GraphSCM, intervention::Sequential)
    result = scm
    for child in intervention.interventions
        result = apply_intervention(result, child)
    end
    return result
end

function apply_intervention(::GraphSCM, intervention::AbstractTypedIntervention)
    throw(ArgumentError("$(intervention_kind(intervention)) interventions are not implemented for GraphSCM"))
end

"""
    simulate_scm(scm::GraphSCM, exogenous_values::Dict{Int, <:Any})

Simulate an SCM forward given exogenous noise values, producing endogenous
variable values in topological order.

# Arguments
- `scm::GraphSCM`: Structural Causal Model
- `exogenous_values::Dict{Int, <:Any}`: Dictionary mapping node indices to exogenous noise values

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
function simulate_scm(scm::GraphSCM, exogenous_values::Dict{Int, T}) where T
    g = scm.graph

    # Topological sort for evaluation order
    topo_order = Graphs.topological_sort(g)

    values = Dict{Int, Any}()

    for node in topo_order
        parents = sort(collect(Graphs.inneighbors(g, node)))
        parent_vals = [values[p] for p in parents]
        u = get(exogenous_values, node, 0.0)

        if haskey(scm.equations, node)
            eq = scm.equations[node]
            # Parent values then exogenous draw. `invokelatest` allows equations
            # compiled by `@scm` (via `Core.eval`) to run in the same world age.
            args = vcat(parent_vals, [u])
            values[node] = Base.invokelatest(eq, args...)
        else
            # No equation defined — use exogenous value directly
            values[node] = u
        end
    end

    return values
end

"""
    simulate_scm(scm::GraphSCM, exogenous_values::Dict{Symbol, <:Any})

Simulate using named exogenous draws keyed by [`GraphSCM`](@ref).`names`
(as produced by [`@scm`](@ref)). Returns `Dict{Symbol, Any}`.
"""
function simulate_scm(scm::GraphSCM, exogenous_values::Dict{Symbol, T}) where T
    by_index = Dict{Int, Any}(
        variable_index(scm, name) => value for (name, value) in exogenous_values
    )
    values = simulate_scm(scm, by_index)
    return Dict{Symbol, Any}(scm.names[i] => values[i] for i in keys(values))
end

export DoIntervention, apply_intervention, do_intervention, simulate_scm