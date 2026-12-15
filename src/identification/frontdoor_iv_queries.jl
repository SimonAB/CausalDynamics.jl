"""Frontdoor and instrumental-variable causal queries and `identify` methods."""

"""
    FrontdoorQuery(treatment, outcome; mediators=nothing)

Frontdoor-identifiable causal effect of `treatment` on `outcome` via observed
mediators `mediators` (Pearl 1995). When `mediators === nothing`, `identify`
searches for a minimal frontdoor adjustment set.
"""
struct FrontdoorQuery{T, M} <: CausalQuery
    treatment::T
    outcome::T
    mediators::M
end

FrontdoorQuery(treatment, outcome; mediators = nothing) =
    FrontdoorQuery(treatment, outcome, mediators)

"""
    InstrumentalVariableQuery(treatment, outcome; instrument=nothing, conditioning=nothing)

Instrumental-variable identification query for the causal effect of `treatment`
on `outcome`, optionally specifying `instrument` and conditioning covariates
`conditioning`. When `instrument === nothing`, `identify` searches for a valid
instrument via [`find_instruments`](@ref).
"""
struct InstrumentalVariableQuery{T, I, C} <: CausalQuery
    treatment::T
    outcome::T
    instrument::I
    conditioning::C
end

InstrumentalVariableQuery(treatment, outcome; instrument = nothing, conditioning = nothing) =
    InstrumentalVariableQuery(treatment, outcome, instrument, conditioning)

function _resolve_query_node(g::AbstractGraph, node, names)
    if node isa Integer
        return _node_index(g, Int(node))
    elseif node isa Symbol
        return _node_index(g, node, names)
    elseif node isa AbstractString
        return _node_index(g, Symbol(node), names)
    else
        throw(ArgumentError(
            "node label must be an Integer, Symbol, or AbstractString; got $(typeof(node))",
        ))
    end
end

function _resolve_query_node_set(g::AbstractGraph, spec, names)::Set{Int}
    spec === nothing && return Set{Int}()
    if spec isa Union{AbstractVector, AbstractSet, Tuple}
        return Set{Int}(_resolve_query_node(g, item, names) for item in spec)
    end
    return Set{Int}([_resolve_query_node(g, spec, names)])
end

"""
    identify(g, query::FrontdoorQuery; node_names=nothing, missingness=nothing) -> IdentificationResult

Verify or discover a frontdoor adjustment set for `query` in DAG `g`. Returns an
[`IdentificationResult`](@ref) with `strategy = :frontdoor`, storing the verified
frontdoor mediator set in `mediators`.
"""
function identify(
    g::AbstractGraph,
    query::FrontdoorQuery;
    node_names = nothing,
    missingness = nothing,
)
    validate_causal_graph(g)
    names = _resolve_node_names(g, node_names)
    X = _resolve_query_node(g, query.treatment, names)
    Y = _resolve_query_node(g, query.outcome, names)

    fd_set = if query.mediators === nothing
        cand = find_min_frontdoor_adjustment_set(g, X, Y)
        (cand !== nothing && !isempty(cand)) ? cand : nothing
    else
        med_set = _resolve_query_node_set(g, query.mediators, names)
        (!isempty(med_set) && frontdoor_adjustment_set(g, X, Y, med_set)) ? med_set : nothing
    end

    identifiable = fd_set !== nothing
    med_vec = if identifiable
        _labels_from_indices(fd_set, names)
    else
        names === nothing ? Int[] : Symbol[]
    end
    T = eltype(med_vec)
    t_sym = names === nothing ? nothing : get(names, X, nothing)
    y_sym = names === nothing ? nothing : get(names, Y, nothing)
    miss = _missingness_cert(
        missingness;
        graph = g, node_names = names, treatment = t_sym, outcome = y_sym,
    )

    return IdentificationResult(;
        query = query,
        graph_hash = graph_fingerprint(g),
        adjustment = Vector{T}(),
        mediators = med_vec,
        moc = Vector{T}(),
        strategy = :frontdoor,
        identifiable = identifiable,
        assumptions = [
            :frontdoor_exhaustiveness,
            :no_direct_effect,
            :no_unblocked_confounding_XM,
            :no_unblocked_confounding_MY_given_X,
            :correct_graph,
            :positivity,
        ],
        temporal_nodes = Tuple{T, Union{Nothing, Int}}[],
        missingness = miss,
    )
end

"""
    identify(g, query::InstrumentalVariableQuery; node_names=nothing, missingness=nothing) -> IdentificationResult

Verify the supplied `query.instrument` (or search via [`find_instruments`](@ref)
when `query.instrument === nothing`), optionally conditional on
`query.conditioning`. Returns an [`IdentificationResult`](@ref) with
`strategy = :instrumental_variable`.
"""
function identify(
    g::AbstractGraph,
    query::InstrumentalVariableQuery;
    node_names = nothing,
    missingness = nothing,
)
    validate_causal_graph(g)
    names = _resolve_node_names(g, node_names)
    X = _resolve_query_node(g, query.treatment, names)
    Y = _resolve_query_node(g, query.outcome, names)
    cond_set = _resolve_query_node_set(g, query.conditioning, names)

    identifiable = if query.instrument !== nothing
        Z = _resolve_query_node(g, query.instrument, names)
        is_valid_instrument(g, Z, X, Y; conditioning = cond_set)
    else
        !isempty(find_instruments(g, X, Y; conditioning = cond_set))
    end

    adj_vec = if identifiable
        _labels_from_indices(cond_set, names)
    else
        names === nothing ? Int[] : Symbol[]
    end
    T = eltype(adj_vec)
    t_sym = names === nothing ? nothing : get(names, X, nothing)
    y_sym = names === nothing ? nothing : get(names, Y, nothing)
    miss = _missingness_cert(
        missingness;
        graph = g, node_names = names, treatment = t_sym, outcome = y_sym,
    )

    return IdentificationResult(;
        query = query,
        graph_hash = graph_fingerprint(g),
        adjustment = adj_vec,
        mediators = Vector{T}(),
        moc = Vector{T}(),
        strategy = :instrumental_variable,
        identifiable = identifiable,
        assumptions = [
            :iv_relevance,
            :iv_exclusion,
            :iv_independence,
            :correct_graph,
        ],
        temporal_nodes = Tuple{T, Union{Nothing, Int}}[],
        missingness = miss,
    )
end

export FrontdoorQuery, InstrumentalVariableQuery
