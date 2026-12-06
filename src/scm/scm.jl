"""
    AbstractSCM

Abstract type for Structural Causal Models (SCMs).

An SCM consists of:

- A causal graph (DAG)
- Structural equations: each variable from its parents and exogenous noise
- Exogenous variables (`U`): unmodelled unit-level factors

# Subtypes
- `GraphSCM`: SCM with graph and function-based equations (supported)
- `SymbolicSCM`: **Experimental** placeholder for ModelingToolkit-backed equations

# References
- Pearl, J. (2009). *Causality*, Chapter 1
"""
abstract type AbstractSCM end

"""
    GraphSCM

A Structural Causal Model represented as a graph and structural equations.

Each variable `X` is defined by a function `X = f_X(Pa(X), U_X)`, where `Pa(X)` are
parents and `U_X` is exogenous noise.

# Fields
- `graph::DiGraph`: Directed acyclic graph representing causal structure
- `equations::Dict{Int, Function}`: Dictionary mapping node indices to functions
  - Function signature: `(parents..., exogenous) -> value`
- `exogenous::Set{Int}`: Set of nodes marked exogenous at construction (informational)
- `names::Vector{Symbol}`: Variable names aligned with vertex indices (defaults to
  `:v1, :v2, …` when omitted)

# Examples

```julia
using CausalDynamics, Graphs

# Create graph: X → Y, with U_X and U_Y exogenous
g = DiGraph(4)
add_edge!(g, 1, 3)  # X → Y
# Nodes: 1=X, 2=U_X, 3=Y, 4=U_Y

equations = Dict(
    1 => (pa, ex) -> ex[2],  # X = U_X
    3 => (pa, ex) -> pa[1] + ex[4]  # Y = X + U_Y
)

scm = GraphSCM(g, equations, Set([2, 4]))
```

Prefer Pearl-style assignments when teaching or authoring mechanisms:

```julia
scm = @scm begin
    Z := u
    X := Z + u
    Y := Z + u
end
```

# Notes
- Functions should be deterministic given parents and exogenous noise
- Exogenous nodes must have no parents in the graph
- One `simulate_scm` call settles all endogenous values for a fixed realisation of `U`
- **Parent argument order:** [`simulate_scm`](@ref) passes **sorted** graph parents
  (`sort(collect(inneighbors(g, node)))`), then the exogenous draw `U`. For
  ``Z \\to X``, ``Z \\to Y``, ``X \\to Y`` with nodes `(1=Z, 2=X, 3=Y)`, write
  `3 => (z, x, u) -> 2x + z + u`, not `(x, z, u)`.
- [`@scm`](@ref) builds the graph and these index-ordered functions from named
  assignments so callers need not manage declaration order by hand.
"""
struct GraphSCM <: AbstractSCM
    graph::Graphs.DiGraph
    equations::Dict{Int, Function}
    exogenous::Set{Int}
    names::Vector{Symbol}

    function GraphSCM(
        graph::Graphs.DiGraph,
        equations::AbstractDict{<:Integer, <:Function},
        exogenous::Set{<:Integer},
        names::Union{Nothing, AbstractVector{Symbol}} = nothing,
    )
        n = Graphs.nv(graph)
        resolved = names === nothing ? Symbol[Symbol(:v, i) for i in 1:n] : collect(Symbol, names)
        length(resolved) == n ||
            throw(ArgumentError("Expected $n variable names for a graph with $n nodes, got $(length(resolved))."))
        allunique(resolved) || throw(ArgumentError("GraphSCM variable names must be unique."))
        eqs = Dict{Int, Function}(Int(k) => v for (k, v) in equations)
        exo = Set{Int}(Int(i) for i in exogenous)
        return new(graph, eqs, exo, resolved)
    end
end

"""
    variable_index(scm::GraphSCM, name::Symbol) -> Int

Return the vertex index for a named variable in `scm`.
"""
function variable_index(scm::GraphSCM, name::Symbol)
    idx = findfirst(==(name), scm.names)
    idx === nothing && throw(ArgumentError("Unknown SCM variable $(repr(name)). Known names: $(scm.names)."))
    return idx
end

"""
    _resolve_node(scm::GraphSCM, name) -> Int

Resolve a variable name (`Symbol`) or integer index to a node index.
"""
_resolve_node(scm::GraphSCM, name::Symbol) = variable_index(scm, name)

function _resolve_node(scm::GraphSCM, node::Integer)
    idx = Int(node)
    1 <= idx <= Graphs.nv(scm.graph) ||
        throw(ArgumentError("Node index $idx out of range 1:$(Graphs.nv(scm.graph))."))
    return idx
end

function _resolve_node(::GraphSCM, other)
    throw(ArgumentError(
        "GraphSCM nodes require an Int index or a Symbol variable name, got $(typeof(other)).",
    ))
end

_resolve_nodes(scm::GraphSCM, name::Symbol) = Set{Int}((_resolve_node(scm, name),))
_resolve_nodes(scm::GraphSCM, node::Integer) = Set{Int}((_resolve_node(scm, node),))
_resolve_nodes(::GraphSCM, ::Nothing) = Set{Int}()
function _resolve_nodes(scm::GraphSCM, names)
    out = Set{Int}()
    for name in names
        push!(out, _resolve_node(scm, name))
    end
    return out
end

"""
    SymbolicSCM

**Experimental.** Placeholder Structural Causal Model for future ModelingToolkit.jl
integration. Not part of the supported `identify` / `simulate_scm` path; use
`GraphSCM` for executable models. The `system` field is typed as `Any` until a
concrete MTK backend lands.

# Fields
- `graph::DiGraph`: Directed acyclic graph representing causal structure
- `system::Any`: Intended ModelingToolkit system (placeholder)
- `exogenous::Set{Symbol}`: Set of exogenous variable names (symbols)

# See Also
- `GraphSCM`: Function-based SCM (supported implementation)
"""
struct SymbolicSCM <: AbstractSCM
    graph::Graphs.DiGraph
    system::Any  # ModelingToolkit.AbstractSystem placeholder (Any until MTK integration)
    exogenous::Set{Symbol}
end

export AbstractSCM, GraphSCM, SymbolicSCM, variable_index
