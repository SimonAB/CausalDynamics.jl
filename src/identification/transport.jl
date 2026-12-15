"""Transport / domain-shift identification (see [`TransportQuery`](@ref) and [`certify_transport`](@ref)).

Supports:
- `criterion = :backdoor` (default): backward-compatible union of domain context
  variables into the backdoor adjustment set (`:transport_backdoor`).
- `criterion = :s_admissible`: Bareinboim & Pearl (2013, *AAAI*; 2016, *PNAS*,
  [doi:10.1073/pnas.1510507113](https://doi.org/10.1073/pnas.1510507113))
  ``S``-admissibility transportability check in ``G_{\\overline{A}}``.
"""

const _TRANSPORT_CRITERIA = (:backdoor, :s_admissible)

function _resolve_transport_indices(g::AbstractGraph, query::TransportQuery, names)
    A_idx = query.treatment isa Int ? _node_index(g, query.treatment) : _node_index(g, query.treatment, names)
    Y_idx = query.outcome isa Int ? _node_index(g, query.outcome) : _node_index(g, query.outcome, names)
    S_idx = Int[d isa Int ? _node_index(g, d) : _node_index(g, d, names) for d in query.domain]
    return A_idx, Y_idx, unique!(S_idx)
end

function _transport_result(
    query::TransportQuery,
    graph_hash::UInt64,
    adjustment::Vector{T},
    strategy::Symbol,
    identifiable::Bool,
    assumptions::Vector{Symbol},
    missingness::Union{Nothing, MissingnessCertificate},
    identification_status::Symbol,
) where {T}
    empty_vec = _empty_like(adjustment)
    return IdentificationResult(
        query = query,
        graph_hash = graph_hash,
        adjustment = adjustment,
        mediators = empty_vec,
        moc = empty_vec,
        strategy = strategy,
        identifiable = identifiable,
        assumptions = assumptions,
        temporal_nodes = Tuple{T, Union{Nothing, Int}}[],
        missingness = missingness,
        identification_status = identification_status,
    )
end

function _identify_transport_s_admissible(
    g::AbstractGraph,
    query::TransportQuery,
    names,
    missingness,
)
    validate_causal_graph(g)
    A_idx, Y_idx, S_idx = _resolve_transport_indices(g, query, names)
    te = identify(
        g, TotalEffectQuery(query.treatment, query.outcome);
        node_names = names, missingness = missingness,
    )
    T = eltype(te.adjustment)
    empty_vec = _empty_like(te.adjustment)
    S_set = Set{Int}(S_idx)

    if A_idx == Y_idx
        return _transport_result(
            query, te.graph_hash, empty_vec, :transport_s_admissible, false,
            Symbol[:transportability, :s_admissibility, :treatment_equals_outcome],
            te.missingness, :not_identified_by_procedure,
        )
    end
    if Y_idx in S_set
        return _transport_result(
            query, te.graph_hash, empty_vec, :transport_s_admissible, false,
            Symbol[:transportability, :s_admissibility, :direct_selection_to_outcome],
            te.missingness, :not_identified_by_procedure,
        )
    end

    desc_A = get_descendants(g, A_idx)
    candidates = Int[
        v for v in 1:Graphs.nv(g)
        if (names === nothing || haskey(names, v)) &&
           v != A_idx && v != Y_idx &&
           !(v in S_set) &&
           !(v in desc_A)
    ]

    mg = _mutilate_incoming(g, A_idx)
    S_check = Int[s for s in S_idx if s != A_idx]

    # Case 1: Trivial transportability — Y ⊥ S | A in G_{\overline{A}}
    if isempty(S_check) || d_separated(mg, Y_idx, Set(S_check), Set([A_idx]))
        g_bd = _mutilate_outgoing(g, A_idx)
        z_src = if is_valid_adjustment_set(g, A_idx, Y_idx, Set{Int}())
            Int[]
        else
            _find_minimal_moral_separator(g_bd, [A_idx], [Y_idx], candidates, Set{Int}())
        end
        if z_src === nothing
            return _transport_result(
                query, te.graph_hash, empty_vec, :transport_trivial, false,
                unique(vcat(te.assumptions, [:transportability, :trivial_transportability, :source_not_backdoor_identifiable])),
                te.missingness, :not_identified_by_procedure,
            )
        end
        adj = T[convert(T, x) for x in _labels_from_indices(Set{Int}(z_src), names)]
        return _transport_result(
            query, te.graph_hash, adj, :transport_trivial, true,
            unique(vcat(te.assumptions, [:transportability, :trivial_transportability])),
            te.missingness, :identified,
        )
    end

    # Immediate Case 3: direct edge S → Y cannot be blocked by any covariate set
    if any(s -> Graphs.has_edge(mg, s, Y_idx), S_check)
        return _transport_result(
            query, te.graph_hash, empty_vec, :transport_s_admissible, false,
            Symbol[:transportability, :s_admissibility, :direct_selection_to_outcome],
            te.missingness, :not_identified_by_procedure,
        )
    end

    # Case 2: S-admissible reweighting set Z (valid backdoor in G and Y ⊥ S | (A, Z) in G_{\overline{A}})
    z_found = _find_selection_adjustment_indices(g, A_idx, Y_idx, S_idx, candidates)
    if z_found !== nothing
        adj = T[convert(T, x) for x in _labels_from_indices(Set{Int}(z_found), names)]
        return _transport_result(
            query, te.graph_hash, adj, :transport_s_admissible, true,
            unique(vcat(te.assumptions, [:transportability, :s_admissibility])),
            te.missingness, :identified,
        )
    end

    # Case 3: Not S-admissible — diagnose whether failure is source backdoor, post-treatment mediator, or unblocked path
    g_bd = _mutilate_outgoing(g, A_idx)
    bd_ok = is_valid_adjustment_set(g, A_idx, Y_idx, Set{Int}()) ||
            _find_minimal_moral_separator(g_bd, [A_idx], [Y_idx], candidates, Set{Int}()) !== nothing
    desc_cand = Int[
        v for v in 1:Graphs.nv(g)
        if (names === nothing || haskey(names, v)) &&
           v != A_idx && v != Y_idx &&
           !(v in S_set)
    ]
    sel_with_desc = _find_minimal_moral_separator(
        mg, [Y_idx], S_check, desc_cand, Set([A_idx]),
    ) !== nothing

    diag = Symbol[:transportability, :s_admissibility]
    bd_ok || push!(diag, :source_not_backdoor_identifiable)
    sel_with_desc && push!(diag, :post_treatment_selection_mediator)
    push!(diag, :unblocked_selection_path)

    return _transport_result(
        query, te.graph_hash, empty_vec, :transport_s_admissible, false,
        unique!(diag), te.missingness, :not_identified_by_procedure,
    )
end

"""
    identify(g, query::TransportQuery; node_names=nothing, missingness=nothing, criterion=:backdoor) -> IdentificationResult

Identify the transported total effect of `query.treatment` on `query.outcome`
across domains marked by `query.domain`.

- `criterion = :backdoor` (default): unions domain variables into the backdoor
  adjustment set (`strategy = :transport_backdoor`).
- `criterion = :s_admissible`: runs Bareinboim & Pearl (2013, 2016)
  ``S``-admissibility in the mutilated graph ``G_{\\overline{A}}``, returning:
  - `strategy = :transport_trivial` when ``Y \\perp\\!\\!\\!\\perp S \\mid A`` in
    ``G_{\\overline{A}}`` (still checking source backdoor adjustment for ``A \\to Y``);
  - `strategy = :transport_s_admissible` with `identification_status = :identified`
    and minimal non-descendant adjustment/reweighting set ``Z`` when
    ``Y \\perp\\!\\!\\!\\perp S \\mid (A, Z)`` in ``G_{\\overline{A}}`` and ``Z`` is a
    valid backdoor set in ``G``;
  - `strategy = :transport_s_admissible` with `identifiable = false` and
    `identification_status = :not_identified_by_procedure` when no
    ``S``-admissible non-descendant set exists (with diagnostic tags such as
    `:direct_selection_to_outcome` or `:post_treatment_selection_mediator` in
    `assumptions`).
"""
function identify(
    g::AbstractGraph,
    query::TransportQuery;
    node_names = nothing,
    missingness = nothing,
    criterion::Symbol = :backdoor,
)
    criterion in _TRANSPORT_CRITERIA || throw(ArgumentError(
        "criterion must be one of $(_TRANSPORT_CRITERIA); got :$criterion",
    ))
    names = _resolve_node_names(g, node_names)
    if criterion === :s_admissible
        return _identify_transport_s_admissible(g, query, names, missingness)
    end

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

"""
    certify_transport(g, query::TransportQuery; node_names=nothing, missingness=nothing) -> IdentificationResult

Convenience entry point for Bareinboim & Pearl (2013, 2016) ``S``-admissibility
transportability checking; equivalent to
`identify(g, query; node_names = node_names, missingness = missingness, criterion = :s_admissible)`.
"""
certify_transport(
    g::AbstractGraph,
    query::TransportQuery;
    node_names = nothing,
    missingness = nothing,
) = identify(g, query; node_names = node_names, missingness = missingness, criterion = :s_admissible)

export certify_transport
