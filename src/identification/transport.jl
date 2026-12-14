"""Transport / domain-shift identification (see [`TransportQuery`](@ref)).

Follows the selection-diagram / transportability programme of
[Bareinboim & Pearl (2016)](https://doi.org/10.1073/pnas.1510507113).
This entry point implements a backdoor-plus-domain adjustment heuristic, not the
full transport formula search.
"""

"""
    identify(g, query::TransportQuery; node_names=nothing) -> IdentificationResult

Identify the total effect while unioning domain variables into the adjustment
set. Strategy `:transport_backdoor`; assumptions include `:transportability`.
"""
function identify(
    g::AbstractGraph,
    query::TransportQuery;
    node_names = nothing,
    missingness = nothing,
)
    names = _resolve_node_names(g, node_names)
    te = identify(
        g, TotalEffectQuery(query.treatment, query.outcome);
        node_names = names, missingness = missingness,
    )
    T = eltype(te.adjustment)
    domain_idx = Set{Int}()
    for d in query.domain
        push!(domain_idx, d isa Int ? _node_index(g, d) : _node_index(g, d, names))
    end
    domain_lab = _labels_from_indices(domain_idx, names)
    domain_lab = T[convert(T, x) for x in domain_lab]
    adj = unique(vcat(te.adjustment, domain_lab))
    assumptions = unique(vcat(te.assumptions, [:transportability, :domain_exchangeability]))
    return IdentificationResult{T}(
        query,
        te.graph_hash,
        adj,
        te.mediators,
        te.moc,
        :transport_backdoor,
        te.identifiable,
        assumptions,
        te.temporal_nodes,
        te.missingness,
    )
end
