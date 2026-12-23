# Unmeasured variables in authored `DAGState` graphs: bidirected (`↔`) arcs and the
# `latent` role. Included by `CausalDynamicsDAGMakieExt`.

"""
    _reject_undirected(state::DAGState)

Throw when `state` has undirected edges, which `derive_graph` would silently drop.
"""
function _reject_undirected(state::DAGState)
    any(edge -> edge.edge_type == DAGMakie.Undirected, state.semantics.edges) || return nothing
    throw(ArgumentError(
        "Named DAGState methods need oriented edges; this state has undirected edges.",
    ))
end

"""
    _state_bidirected(state, id_to_idx) -> Vector{Tuple{Int,Int}}

Vertex pairs joined by a bidirected (`↔`) arc.
"""
function _state_bidirected(state::DAGState, id_to_idx)
    return Tuple{Int, Int}[
        minmax(id_to_idx[edge.src], id_to_idx[edge.dst])
        for edge in state.semantics.edges if edge.edge_type == DAGMakie.Bidirected
    ]
end

"""
    _is_latent(state, id) -> Bool

Whether a node carries the `latent` query role or the `Latent` node type.
"""
function _is_latent(state::DAGState, id::NodeID)
    return id in state.query.latent || state.semantics.nodes[id].node_type === DAGMakie.Latent
end

"""
    _state_latent(state, id_to_idx) -> Set{Int}

Vertices of the latent nodes.
"""
function _state_latent(state::DAGState, id_to_idx)
    return Set{Int}(id_to_idx[id] for id in state.semantics.order if _is_latent(state, id))
end

"""
    _has_unmeasured(state) -> Bool

Whether `state` declares any bidirected arc or latent node.
"""
function _has_unmeasured(state::DAGState)
    return any(id -> _is_latent(state, id), state.semantics.order) ||
           any(edge -> edge.edge_type == DAGMakie.Bidirected, state.semantics.edges)
end

"""
    _expanded_graph(graph, bidirected)

Copy `graph`, adding one latent common parent per bidirected pair. Original vertex
indices are preserved.
"""
function _expanded_graph(graph, bidirected)
    expanded = copy(graph)
    for (a, b) in bidirected
        add_vertex!(expanded)
        add_edge!(expanded, nv(expanded), a)
        add_edge!(expanded, nv(expanded), b)
    end
    return expanded
end

"""
    _identification_inputs(state)

Graph and names used to check identification claims on `state`. Unmeasured variables
are vertices of `graph` that are absent from `names`, so they cannot be adjusted for.
"""
function _identification_inputs(state::DAGState)
    graph, labels, id_to_idx = _state_bundle(state)
    bidirected = _state_bidirected(state, id_to_idx)
    latent = _state_latent(state, id_to_idx)
    names = _state_node_names(labels)
    foreach(i -> delete!(names, i), latent)
    return (;
        graph = _expanded_graph(graph, bidirected),
        directed = graph, labels, id_to_idx, bidirected, latent, names,
    )
end

"""
    _require_observed(state, nodes, role)

Throw when any of `nodes` (names or indices of `state`) carries the `latent` role.
"""
function _require_observed(state::DAGState, nodes, role::AbstractString)
    nodes === nothing && return nothing
    _graph, labels, id_to_idx = _state_bundle(state)
    latent = _state_latent(state, id_to_idx)
    items = nodes isa Union{AbstractVector, AbstractSet, Tuple} ? nodes : (nodes,)
    for node in items
        index = node isa Integer ? Int(node) : _resolve_state_node(id_to_idx, Symbol(node))
        index in latent && throw(ArgumentError(
            "$role $(labels[index]) is latent and cannot be measured.",
        ))
    end
    return nothing
end

"""
    _reject_unmeasured(state, operation)

Refuse `operation` on a state with bidirected arcs or latent nodes.
"""
function _reject_unmeasured(state::DAGState, operation::AbstractString)
    _has_unmeasured(state) || return nothing
    throw(ArgumentError(
        "$operation does not support DAGState models with `↔` arcs or `latent` nodes.",
    ))
end

"""
    _reject_bidirected(state, operation)

Refuse `operation` when its output could not represent the state's `↔` arcs.
"""
function _reject_bidirected(state::DAGState, operation::AbstractString)
    any(edge -> edge.edge_type == DAGMakie.Bidirected, state.semantics.edges) || return nothing
    throw(ArgumentError("$operation cannot represent the `↔` arcs in this DAGState."))
end

"""
    _observed_adjustment(state, x, y) -> Union{Nothing, Vector{Symbol}}

A backdoor adjustment set for `(x, y)` made of measured variables only, or `nothing`
when none exists.
"""
function _observed_adjustment(state::DAGState, x::Symbol, y::Symbol)
    _require_observed(state, x, "Treatment")
    _require_observed(state, y, "Outcome")
    inputs = _identification_inputs(state)
    foreach(node -> _resolve_state_node(inputs.id_to_idx, node), (x, y))
    return CausalDynamics.find_selection_adjustment(inputs.graph, inputs.names, x, y, Symbol[])
end

"""
    _query_label(inputs, node) -> Symbol

Label of a query node given as a name or a vertex index.
"""
function _query_label(inputs, node)
    index = node isa Integer ? Int(node) : _resolve_state_node(inputs.id_to_idx, Symbol(node))
    return Symbol(inputs.labels[index])
end

"""
    _state_graph_hash(inputs) -> UInt64

Fingerprint covering directed edges, `↔` arcs and latent roles.
"""
function _state_graph_hash(inputs)
    return CausalDynamics.stable_hash64((
        CausalDynamics.graph_fingerprint(inputs.directed),
        sort(inputs.bidirected),
        sort!(collect(inputs.latent)),
    ))
end

"""
    _with_graph_hash(result, graph_hash) -> IdentificationResult

Copy `result`, recording `graph_hash`.
"""
function _with_graph_hash(result::IdentificationResult, graph_hash::UInt64)
    fields = (name => getfield(result, name) for name in fieldnames(IdentificationResult))
    return IdentificationResult(; fields..., graph_hash = graph_hash)
end

"""
    _state_missingness(inputs, missingness, x, y)

Missingness certificate checked on the graph that keeps unmeasured parents.
"""
function _state_missingness(inputs, missingness, x::Symbol, y::Symbol)
    return CausalDynamics._missingness_cert(
        missingness;
        graph = inputs.graph, node_names = inputs.names, treatment = x, outcome = y,
    )
end

"""
    _latent_projection(inputs)

Acyclic directed mixed graph over the measured variables, with its vertex names.
"""
function _latent_projection(inputs)
    placeholders = [Symbol(:v, i) for i in 1:nv(inputs.directed)]
    path = CausalDynamics.PathGraph(inputs.directed, inputs.bidirected, placeholders)
    keep = [i for i in 1:nv(inputs.directed) if !(i in inputs.latent)]
    projected = CausalDynamics._path_projection(path, keep)
    names = Dict(new => inputs.names[old] for (new, old) in enumerate(keep))
    return projected.directed, projected.bidirected, names
end

"""
    _identify_unmeasured(state, query; missingness)

Identify `query` on a state with unmeasured variables, or throw when the query type
has no route that respects them.
"""
function _identify_unmeasured(state::DAGState, query::CausalQuery; missingness)
    throw(ArgumentError(
        "identify does not support $(nameof(typeof(query))) on DAGState models with " *
        "`↔` arcs or `latent` nodes.",
    ))
end

"""
Total effects: adjust for measured variables when possible; otherwise apply the
Shpitser–Pearl ID algorithm to the latent projection.
"""
function _identify_unmeasured(state::DAGState, query::TotalEffectQuery; missingness)
    inputs = _identification_inputs(state)
    x, y = _query_label(inputs, query.treatment), _query_label(inputs, query.outcome)
    adjustment = _observed_adjustment(state, x, y)
    certificate = _state_missingness(inputs, missingness, x, y)
    if adjustment === nothing
        directed, bidirected, names = _latent_projection(inputs)
        result = CausalDynamics.identify(directed, bidirected, TotalEffectQuery(x, y); node_names = names)
        return IdentificationResult(;
            query = query,
            graph_hash = _state_graph_hash(inputs),
            adjustment = result.adjustment,
            strategy = result.strategy,
            identifiable = result.identifiable,
            assumptions = result.assumptions,
            missingness = certificate,
            identification_status = result.identification_status,
        )
    end
    return IdentificationResult(;
        query = query,
        graph_hash = _state_graph_hash(inputs),
        adjustment = adjustment,
        strategy = :backdoor,
        identifiable = true,
        assumptions = [:semimarkovian_admg, :positivity, :correct_graph],
        missingness = certificate,
    )
end

"""
Policy contrasts: identified only through a measured backdoor adjustment set.
"""
function _identify_unmeasured(state::DAGState, query::InterventionalPolicyQuery; missingness)
    inputs = _identification_inputs(state)
    x, y = _query_label(inputs, query.treatment), _query_label(inputs, query.outcome)
    adjustment = _observed_adjustment(state, x, y)
    return IdentificationResult(;
        query = query,
        graph_hash = _state_graph_hash(inputs),
        adjustment = adjustment === nothing ? Symbol[] : adjustment,
        strategy = :interventional_policy,
        identifiable = adjustment !== nothing,
        assumptions = [:semimarkovian_admg, :positivity, :correct_graph],
        missingness = _state_missingness(inputs, missingness, x, y),
    )
end

"""
    _identify_on_expanded(state, query; missingness)

Check a query whose nodes are all named on the graph that keeps unmeasured parents.
"""
function _identify_on_expanded(state::DAGState, query::CausalQuery; missingness)
    inputs = _identification_inputs(state)
    result = CausalDynamics.identify(
        inputs.graph, query; node_names = inputs.names, missingness = missingness,
    )
    return _with_graph_hash(result, _state_graph_hash(inputs))
end

"""
Front-door queries need the measured mediators to be named.
"""
function _identify_unmeasured(state::DAGState, query::FrontdoorQuery; missingness)
    query.mediators === nothing && throw(ArgumentError(
        "With `↔` arcs or `latent` nodes, name the measured `mediators` in FrontdoorQuery.",
    ))
    _require_observed(state, query.mediators, "Mediator")
    return _identify_on_expanded(state, query; missingness)
end

"""
Instrumental-variable queries need the measured instrument to be named.
"""
function _identify_unmeasured(state::DAGState, query::InstrumentalVariableQuery; missingness)
    query.instrument === nothing && throw(ArgumentError(
        "With `↔` arcs or `latent` nodes, name the measured `instrument` in InstrumentalVariableQuery.",
    ))
    _require_observed(state, query.instrument, "Instrument")
    _require_observed(state, query.conditioning, "Conditioning variable")
    return _identify_on_expanded(state, query; missingness)
end

"""
Proximal queries take latent nodes explicitly: every `latent` node must be listed in
the query, and `↔` arcs are refused.
"""
function _identify_unmeasured(state::DAGState, query::ProximalQuery; missingness)
    _reject_bidirected(state, "ProximalQuery identification")
    graph, labels, id_to_idx = _state_bundle(state)
    declared = Set{Int}(
        node isa Integer ? Int(node) : _resolve_state_node(id_to_idx, Symbol(node))
        for node in query.latent
    )
    _state_latent(state, id_to_idx) ⊆ declared || throw(ArgumentError(
        "List every `latent` node of the DAGState in ProximalQuery(…; latent = …).",
    ))
    result = CausalDynamics.identify(
        graph, query; node_names = _state_node_names(labels), missingness = missingness,
    )
    return _with_graph_hash(result, _state_graph_hash(_identification_inputs(state)))
end
