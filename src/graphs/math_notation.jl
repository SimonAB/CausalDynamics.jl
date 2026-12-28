"""
    math_notation.jl

Optional mathematical-notation sugar for constructing causal graphs and testing
conditional independence closely matching Pearl / Dawid notation while keeping
all ASCII APIs canonical:

- `:W → :A` (`\\to`): directed edge specification (`DirectedEdgeSpec`)
- `:A ↔ :Y` (`\\leftrightarrow`): bidirected confounding edge (`BidirectedEdgeSpec`)
- `CausalGraph([:W, :A, :Y], [:W → :A, :W → :Y, :A → :Y, :A ↔ :Y])`
- `⫫(g, x, y, z)` (`\\upvDash`): m-separation on mixed causal graphs, d-separation on DAGs
- `((:Y ⫫ :S) | [:A, :Z])(cg)`: callable conditional-independence predicate
"""

"""Abstract supertype for symbolic edge specifications (`→` and `↔`)."""
abstract type AbstractCausalEdgeSpec end

"""Directed edge specification `src → dst` between named graph nodes."""
struct DirectedEdgeSpec <: AbstractCausalEdgeSpec
    src::Symbol
    dst::Symbol
end

"""Bidirected edge specification `u ↔ v` representing latent confounding."""
struct BidirectedEdgeSpec <: AbstractCausalEdgeSpec
    u::Symbol
    v::Symbol
end

"""Construct a [`DirectedEdgeSpec`](@ref) via `:src → :dst` (`\\to`)."""
→(src::Symbol, dst::Symbol) = DirectedEdgeSpec(src, dst)

"""Construct a [`BidirectedEdgeSpec`](@ref) via `:u ↔ :v` (`\\leftrightarrow`)."""
↔(u::Symbol, v::Symbol) = BidirectedEdgeSpec(u, v)

Base.show(io::IO, e::DirectedEdgeSpec) = print(io, ":", e.src, " → :", e.dst)
Base.show(io::IO, e::BidirectedEdgeSpec) = print(io, ":", e.u, " ↔ :", e.v)

"""
    CausalGraph(nodes::AbstractVector{Symbol}, edges::AbstractVector{<:AbstractCausalEdgeSpec}; data=nothing, kwargs...)

Construct a named [`CausalGraph`](@ref) from `Symbol` node names and Unicode
edge specifications `:u → :v` (directed) and `:u ↔ :v` (bidirected). Node names
are stored as `:name` node properties so `identify(cg, :A, :Y)` and `⫫` resolve
symbols automatically.
"""
function CausalGraph(
    nodes::AbstractVector{Symbol},
    edge_specs::AbstractVector{<:AbstractCausalEdgeSpec};
    data = nothing,
    kwargs...,
)
    allunique(nodes) || throw(ArgumentError("Node names must be unique; got $nodes"))
    n = length(nodes)
    idx = Dict{Symbol, Int}(name => i for (i, name) in enumerate(nodes))
    cg = CausalGraph(n)
    for (i, name) in enumerate(nodes)
        set_node_prop!(cg, i, :name, name)
    end
    for spec in edge_specs
        if spec isa DirectedEdgeSpec
            haskey(idx, spec.src) || throw(ArgumentError("Unknown source node :$(spec.src)"))
            haskey(idx, spec.dst) || throw(ArgumentError("Unknown target node :$(spec.dst)"))
            Graphs.add_edge!(cg, idx[spec.src], idx[spec.dst])
        else
            haskey(idx, spec.u) || throw(ArgumentError("Unknown node :$(spec.u)"))
            haskey(idx, spec.v) || throw(ArgumentError("Unknown node :$(spec.v)"))
            add_bidirected_edge!(cg, idx[spec.u], idx[spec.v])
        end
    end
    if data !== nothing
        attach_data!(cg, data)
    end
    for (k, v) in kwargs
        set_graph_prop!(cg, k, v)
    end
    return cg
end

"""
    IndependenceStatement(x, y, z)

Dawid-style conditional independence statement `x ⫫ y | z`, constructible via
`(:X ⫫ :Y)` and conditioned via `(:X ⫫ :Y) | :Z` or `(:X ⫫ :Y) | [:Z1, :Z2]`.
Callable on a `CausalGraph` to evaluate m-separation (including bidirected
latent-confounding edges), or on a directed graph to evaluate d-separation.
"""
struct IndependenceStatement
    x::Symbol
    y::Symbol
    z::Vector{Symbol}
end

"""Construct an unconditional [`IndependenceStatement`](@ref) `:X ⫫ :Y` (`\\upvDash`)."""
⫫(x::Symbol, y::Symbol) = IndependenceStatement(x, y, Symbol[])

"""Condition an [`IndependenceStatement`](@ref) on a node or vector of nodes via `|`."""
Base.:|(stmt::IndependenceStatement, z::Symbol) =
    IndependenceStatement(stmt.x, stmt.y, vcat(stmt.z, [z]))

Base.:|(stmt::IndependenceStatement, z::AbstractVector{Symbol}) =
    IndependenceStatement(stmt.x, stmt.y, vcat(stmt.z, collect(Symbol, z)))

function Base.show(io::IO, s::IndependenceStatement)
    print(io, ":", s.x, " ⫫ :", s.y)
    if !isempty(s.z)
        print(io, " | [", join(string.(":", s.z), ", "), "]")
    end
end

function _cg_symbol_to_int(cg::CausalGraph)
    m = Dict{Symbol, Int}()
    for v in 1:Graphs.nv(cg)
        nm = get_node_prop(cg, v, :name, nothing)
        nm isa Symbol && (m[nm] = v)
    end
    return m
end

"""Evaluate m-separation on a named `CausalGraph` using `Symbol` node names."""
function ⫫(cg::CausalGraph, x::Symbol, y::Symbol, z::AbstractVector{Symbol} = Symbol[])
    m = _cg_symbol_to_int(cg)
    haskey(m, x) || throw(ArgumentError("Unknown node :$x in CausalGraph"))
    haskey(m, y) || throw(ArgumentError("Unknown node :$y in CausalGraph"))
    z_idx = Int[
        haskey(m, zi) ? m[zi] : throw(ArgumentError("Unknown node :$zi in CausalGraph"))
        for zi in z
    ]
    return m_separated(cg.graph, bidirected_edges(cg), m[x], m[y], z_idx)
end

⫫(cg::CausalGraph, x::Symbol, y::Symbol, z::Symbol) = ⫫(cg, x, y, Symbol[z])

"""Use [`m_separated`](@ref) for indexed nodes of a mixed causal graph."""
⫫(cg::CausalGraph, x, y, z = Int[]) = m_separated(cg.graph, bidirected_edges(cg), x, y, z)

"""Use [`d_separated`](@ref) for ordinary directed graphs and SCMs."""
⫫(g, x, y, z = Int[]; kwargs...) = d_separated(g, x, y, z; kwargs...)

(stmt::IndependenceStatement)(cg::CausalGraph) = ⫫(cg, stmt.x, stmt.y, stmt.z)
(stmt::IndependenceStatement)(g; kwargs...) = d_separated(g, stmt.x, stmt.y, stmt.z; kwargs...)

export DirectedEdgeSpec, BidirectedEdgeSpec, IndependenceStatement
export →, ↔, ⫫
