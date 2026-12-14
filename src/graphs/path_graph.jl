public PathGraph
public path_graph

"""
    PathGraph(directed, bidirected, labels; kind=:process, nodes=nothing, semantics=nothing)

Snapshot of a directed mixed graph with distinct symbolic vertex labels for a
process, time-split, marginal or sampled view in the sense of
[Boeken & Mooij, Definitions 10–11](https://arxiv.org/html/2406.01161v4#S5)
(see also [Boeken & Mooij 2026, §§5–7](https://arxiv.org/html/2607.12140v3)).
Opposing directed edges encode reciprocal dependence. A bidirected pair denotes
possible shared exogenous influence. Self-dependence of a path is implicit.
Pass a stable `semantics` identifier to distinguish different mechanisms with
identical edges. The fingerprint includes the labels, metadata, declaration and
current edge sets.
"""
struct PathGraph
    directed::SimpleDiGraph{Int}
    bidirected::Vector{Tuple{Int,Int}}
    labels::Vector{Symbol}
    nodes::Vector{TemporalNodeSpec}
    kind::Symbol
    semantic_hash::UInt64
    function PathGraph(directed::Graphs.AbstractGraph, bidirected, labels;
                       kind::Symbol=:process, nodes=nothing, semantics=nothing)
        is_directed(directed) || throw(ArgumentError("expected a directed graph"))
        n = nv(directed)
        names = Symbol[labels...]
        n == length(names) && allunique(names) ||
            throw(ArgumentError("supply one distinct label per vertex"))
        g = SimpleDiGraph{Int}(n)
        for e in edges(directed)
            src(e) == dst(e) || add_edge!(g, src(e), dst(e))
        end
        pairs = Tuple{Int,Int}[]
        for pair in bidirected
            length(pair) == 2 || throw(ArgumentError("invalid bidirected pair"))
            i,j = pair
            i isa Integer && j isa Integer && 1 ≤ i ≤ n && 1 ≤ j ≤ n && i != j ||
                throw(ArgumentError("bidirected endpoints must be distinct vertices"))
            push!(pairs, minmax(i,j))
        end
        metadata = isnothing(nodes) ?
            [TemporalNodeSpec(x; value_representation=:trajectory) for x in names] :
            TemporalNodeSpec[nodes...]
        length(metadata) == n || throw(DimensionMismatch("one descriptor per vertex required"))
        new(g, sort!(unique!(pairs)), names, metadata, kind, stable_hash64(semantics))
    end
end

function Base.getproperty(g::PathGraph, k::Symbol)
    k === :fingerprint || return getfield(g, k)
    return stable_hash64((g.kind, g.semantic_hash, g.labels, g.nodes, nv(g.directed),
        [(src(e),dst(e)) for e in edges(g.directed)], sort(g.bidirected)))
end
Base.propertynames(::PathGraph, private::Bool=false) = (fieldnames(PathGraph)..., :fingerprint)

"""
    path_graph(model)
    path_graph(graph, rule_check)
    path_graph(graph, acyclification)

Return a `PathGraph` for a dynamic model or one of its transformations.
Pass a checked rule or an acyclification alongside its original graph to
draw the transformed vertices with their labels. Augmented and acyclified
views are for inspection only. Dependency declarations are structural assumptions. Projected and sampled
graphs retain possible routes, including ones whose numerical effects cancel.
"""
path_graph(g::PathGraph) = g

# Reach the first retained vertices along directed routes with hidden interiors.
function _retained_frontier(g, start, retained)
    seen = falses(nv(g))
    todo = collect(start)
    found = Int[]
    while !isempty(todo)
        i = pop!(todo)
        seen[i] && continue
        seen[i] = true
        if haskey(retained, i)
            push!(found, retained[i])
        else
            append!(todo, outneighbors(g, i))
        end
    end
    return found
end

# Each hidden vertex can originate a fork. A shared exogenous parent can
# reach retained endpoints along hidden directed paths from either child.
function _path_projection(pg::PathGraph, keep; kind=:marginal)
    ids = Dict(i => j for (j,i) in enumerate(keep))
    g = SimpleDiGraph(length(keep))
    pairs = Set{Tuple{Int,Int}}()
    function share!(vs)
        for a in vs, b in vs
            a < b && push!(pairs, (a,b))
        end
    end
    for i in vertices(pg.directed)
        next = _retained_frontier(pg.directed, outneighbors(pg.directed, i), ids)
        if haskey(ids, i)
            for j in next
                j == ids[i] || add_edge!(g, ids[i], j)
            end
        else
            share!(next)
        end
    end
    for pair in pg.bidirected
        share!(_retained_frontier(pg.directed, pair, ids))
    end
    PathGraph(g, pairs, pg.labels[keep]; nodes=pg.nodes[keep], kind,
              semantics=(pg.fingerprint,keep))
end
