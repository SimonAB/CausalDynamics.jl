"""One traversed edge with its marks at the two ends in walk order."""
struct SigmaEdge
    from::Int
    to::Int
    from_head::Bool
    to_head::Bool
end

"""An explanation of the middle vertex of two consecutive walk edges."""
struct SigmaTriple
    vertices::NTuple{3,Int}
    collider::Bool
    open::Bool
    reason::Symbol
end

"""Result of a graphical σ-separation check, with an open walk if one exists."""
struct SigmaSeparationReport
    separated::Bool
    walk::Vector{Int}
    edges::Vector{SigmaEdge}
    triples::Vector{SigmaTriple}
    blocked_triples::Vector{SigmaTriple}
    components::Vector{Vector{Int}}
    certificate::PathCertificate
end

function _sigma_nodes(g, nodes)
    selected = nodes === nothing ? Int[] : nodes isa Integer ? [Int(nodes)] : collect(Int, nodes)
    foreach(v -> check_node_index!(g, v), selected)
    return sort!(unique!(selected))
end

function _sigma_bidirected(g, bidirected)
    pairs = Tuple{Int,Int}[]
    for (u, v) in bidirected
        foreach(w -> check_node_index!(g, w), (u, v))
        u == v && throw(ArgumentError("Bidirected edges need distinct endpoints"))
        push!(pairs, minmax(u, v))
    end
    return sort!(unique!(pairs))
end

function _sigma_components(g)
    groups = sort!(sort!.(Graphs.strongly_connected_components(g)); by = first)
    component = zeros(Int, nv(g))
    for (i, group) in enumerate(groups), j in group
        component[j] = i
    end
    return groups, component
end

function _sigma_triple(a::SigmaEdge, b::SigmaEdge, conditioned, ancestors, component)
    p, q, r = a.from, a.to, b.to
    collider = a.to_head && b.from_head
    reason = if collider
        q in ancestors ? :collider_ancestor : :collider_without_conditioned_descendant
    elseif q ∉ conditioned
        :unconditioned_noncollider
    elseif (!a.to_head && component[p] != component[q]) ||
           (!b.from_head && component[r] != component[q])
        :conditioned_tail_leaves_component
    else
        :conditioned_tails_within_component
    end
    open = reason ∉ (:collider_without_conditioned_descendant, :conditioned_tail_leaves_component)
    return SigmaTriple((p, q, r), collider, open, reason)
end

function _sigma_adjacencies(g, bidirected)
    adjacency = [SigmaEdge[] for _ in vertices(g)]
    for edge in edges(g)
        u, v = src(edge), dst(edge)
        u == v && continue
        push!(adjacency[u], SigmaEdge(u, v, false, true))
        push!(adjacency[v], SigmaEdge(v, u, true, false))
    end
    for (u, v) in bidirected
        push!(adjacency[u], SigmaEdge(u, v, true, true))
        push!(adjacency[v], SigmaEdge(v, u, true, true))
    end
    foreach(a -> sort!(a; by = e -> (e.to, e.from_head, e.to_head)), adjacency)
    return adjacency
end

"""
    sigma_separation_report(g, [bidirected,] X, Y, Z)

Check σ-separation in a directed mixed graph, including directed cycles
([Forré & Mooij 2020](https://proceedings.mlr.press/v115/forre20a.html);
path-law Markov properties under the hypotheses of
[Boeken & Mooij 2026, §§5–6](https://arxiv.org/html/2607.12140v3)).
Report a shortest open witness walk if the sets are connected. Edge marks
distinguish traversals when both directed and bidirected edges join a pair.
The certificate concerns the graph. A Markov statement about a path law
requires the hypotheses of a separate theorem.
"""
function sigma_separation_report(g::AbstractGraph, bidirected, X, Y, Z)
    Graphs.is_directed(g) || throw(ArgumentError("σ-separation requires a directed graph"))
    sources, goals, conditioned = (_sigma_nodes(g, nodes) for nodes in (X, Y, Z))
    bidirected = _sigma_bidirected(g, bidirected)
    components, component = _sigma_components(g)
    ancestors = union(get_ancestors(g, conditioned), conditioned)
    adjacency = _sigma_adjacencies(g, bidirected)
    starts = setdiff(sources, conditioned)
    targets = Set(setdiff(goals, conditioned))
    overlap = intersect(starts, targets)
    walk = Int[]
    witness = SigmaEdge[]
    blocked = SigmaTriple[]
    if !isempty(overlap)
        push!(walk, first(overlap))
    elseif !isempty(targets)
        queue = SigmaEdge[e for v in starts for e in adjacency[v]]
        predecessor = Dict{SigmaEdge,Union{Nothing,SigmaEdge}}(e => nothing for e in queue)
        for edge in queue
            if edge.to in targets
                current = edge
                while current !== nothing
                    push!(witness, current)
                    current = predecessor[current]
                end
                reverse!(witness)
                walk = [first(witness).from; [e.to for e in witness]]
                break
            end
            for next in adjacency[edge.to]
                triple = _sigma_triple(edge, next, conditioned, ancestors, component)
                if !triple.open
                    push!(blocked, triple)
                elseif !haskey(predecessor, next)
                    predecessor[next] = edge
                    push!(queue, next)
                end
            end
        end
    end
    triples = [_sigma_triple(witness[i-1], witness[i], conditioned, ancestors, component)
               for i in 2:length(witness)]
    context = (; graph_hash = graph_fingerprint(g), bidirected = Tuple(bidirected),
                X = Tuple(sources), Y = Tuple(goals), Z = Tuple(conditioned))
    certificate = PathCertificate(:separation; context, evidence = (; separated = isempty(walk)))
    return SigmaSeparationReport(isempty(walk), walk, witness, triples, unique!(blocked),
                                 components, certificate)
end

sigma_separation_report(g::AbstractGraph, X, Y, Z) = sigma_separation_report(g, (), X, Y, Z)

"""
    sigma_separated(g, [bidirected,] X, Y, Z; method=:direct)

Return the graphical separation result. Set `method=:acyclification` for an
independent check using m-separation of the acyclified graph.
"""
function sigma_separated(g::AbstractGraph, bidirected, X, Y, Z; method::Symbol = :direct)
    method === :direct && return sigma_separation_report(g, bidirected, X, Y, Z).separated
    method === :acyclification || throw(ArgumentError("Unknown σ-separation method $method"))
    acyclic = acyclify(g, bidirected)
    x, y, z = (_sigma_nodes(g, nodes) for nodes in (X, Y, Z))
    x, y = setdiff(x, z), setdiff(y, z)
    isdisjoint(x, y) || return false
    return m_separated(acyclic.directed, acyclic.bidirected, x, y, z)
end

sigma_separated(g::AbstractGraph, X, Y, Z; kwargs...) = sigma_separated(g, (), X, Y, Z; kwargs...)

"""A separation surrogate with original vertex indices and edge provenance."""
struct SigmaAcyclification
    directed::SimpleDiGraph{Int}
    bidirected::Vector{Tuple{Int,Int}}
    components::Vector{Vector{Int}}
    directed_origins::Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}
    bidirected_origins::Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}
end

"""
    acyclify(g, bidirected=())

Construct the acyclification of Mooij and Claassen (2020), Definition 3.
Replace each SCC by a bidirected clique, spread incoming directed edges
over the target SCC, and spread bidirected edges over both SCCs.
This surrogate is for graphical separation only.
"""
function acyclify(g::AbstractGraph, bidirected = ())
    Graphs.is_directed(g) || throw(ArgumentError("Acyclification requires a directed graph"))
    groups, component = _sigma_components(g)
    directed = SimpleDiGraph(nv(g))
    original_bidir = _sigma_bidirected(g, bidirected)
    dir_origins = Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}()
    bidir_origins = empty(dir_origins)
    for edge in edges(g)
        u, v = src(edge), dst(edge)
        component[u] == component[v] && continue
        for w in groups[component[v]]
            add_edge!(directed, u, w)
            push!(get!(() -> Tuple{Int,Int}[], dir_origins, (u, w)), (u, v))
        end
    end
    for group in groups, (i, u) in enumerate(group), v in group[i+1:end]
        bidir_origins[(u, v)] = Tuple{Int,Int}[]
    end
    for (u, v) in original_bidir, a in groups[component[u]], b in groups[component[v]]
        a == b && continue
        origins = get!(() -> Tuple{Int,Int}[], bidir_origins, minmax(a, b))
        (u, v) in origins || push!(origins, (u, v))
    end
    return SigmaAcyclification(directed, sort!(collect(keys(bidir_origins))), groups,
                               dir_origins, bidir_origins)
end

export SigmaEdge, SigmaTriple, SigmaSeparationReport, SigmaAcyclification
export sigma_separated, sigma_separation_report, acyclify

"""
    replay_sigma_witness(g, [bidirected,] report)

Verify the edge marks, endpoints and triple explanations of an open walk
against the supplied graph. For a separation report, independently check
the conclusion by acyclification and m-separation.
"""
function replay_sigma_witness(g::AbstractGraph, bidirected, report::SigmaSeparationReport)
    pairs = _sigma_bidirected(g, bidirected)
    context = report.certificate.context
    graph_fingerprint(g) == context.graph_hash && Tuple(pairs) == context.bidirected ||
        return false
    x, y, z = context.X, context.Y, context.Z
    if report.separated
        return isempty(report.walk) && isempty(report.edges) && isempty(report.triples) &&
            sigma_separated(g, pairs, x, y, z; method = :acyclification)
    end
    isempty(report.walk) && return false
    first(report.walk) in x && last(report.walk) in y || return false
    first(report.walk) ∉ z && last(report.walk) ∉ z || return false
    length(report.walk) == length(report.edges) + 1 || return false
    length(report.triples) == max(0, length(report.edges) - 1) || return false
    adjacency = _sigma_adjacencies(g, pairs)
    _, component = _sigma_components(g)
    ancestors = union(get_ancestors(g, z), z)
    for (i, edge) in enumerate(report.edges)
        edge.from == report.walk[i] && edge.to == report.walk[i+1] || return false
        1 <= edge.from <= length(adjacency) && edge in adjacency[edge.from] || return false
        if i > 1
            triple = _sigma_triple(report.edges[i-1], edge, z, ancestors, component)
            triple.open && triple == report.triples[i-1] || return false
        end
    end
    return true
end

replay_sigma_witness(g::AbstractGraph, report::SigmaSeparationReport) =
    replay_sigma_witness(g, (), report)

export replay_sigma_witness
