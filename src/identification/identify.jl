"""Unified identification API: `identify(graph, query)`."""

"""
    IdentificationError <: Exception

Thrown when a mediation (or other) query is not identified under the stated
effect kind and graph structure.
"""
struct IdentificationError <: Exception
    msg::String
end

Base.showerror(io::IO, e::IdentificationError) = print(io, "IdentificationError: ", e.msg)

"""
    _normalize_node_names(node_names, n) -> Union{Nothing, Dict{Int, Symbol}}

Normalise `node_names` to `Dict{Int, Symbol}` (or `nothing`).

Accepts:

- `nothing`
- `Dict{Int, Symbol}` (or integer → name maps convertible to symbols)
- a vector of names of length `n`, where index `i` names node `i`
"""
function _normalize_node_names(node_names::Nothing, n::Integer)
    return nothing
end

function _normalize_node_names(node_names::AbstractDict{Int, Symbol}, n::Integer)
    return Dict{Int, Symbol}(node_names)
end

function _normalize_node_names(node_names::AbstractDict{<:Integer}, n::Integer)
    return Dict{Int, Symbol}(Int(k) => Symbol(v) for (k, v) in node_names)
end

function _normalize_node_names(node_names::AbstractVector, n::Integer)
    length(node_names) == n || throw(ArgumentError(
        "node_names vector length $(length(node_names)) must equal number of nodes $n",
    ))
    return Dict{Int, Symbol}(i => Symbol(node_names[i]) for i in eachindex(node_names))
end

function _normalize_node_names(node_names, n::Integer)
    throw(ArgumentError(
        "node_names must be nothing, a Dict{<:Integer,<:Any}, or a Vector of names; " *
        "got $(typeof(node_names))",
    ))
end

"""
    _resolve_node_names(g::AbstractGraph, node_names) -> Union{Nothing, Dict{Int, Symbol}}

Resolve node names for `g`: when `node_names === nothing` and `g` is a
[`CausalGraph`](@ref) whose vertices `1:nv(g)` all carry `:name` properties,
auto-extract `get_node_names(g)`; otherwise normalise `node_names` with
[`_normalize_node_names`](@ref).
"""
function _resolve_node_names(g::AbstractGraph, node_names)
    if node_names === nothing && g isa CausalGraph
        gn = get_node_names(g)
        if !isempty(gn) && all(i -> haskey(gn, i), 1:nv(g))
            return gn
        end
        return nothing
    end
    return _normalize_node_names(node_names, nv(g))
end

"""
    _node_index(g, x::Int) -> Int
    _node_index(g, x::Symbol, node_names) -> Int
"""
function _node_index(g::AbstractGraph, x::Int)
    1 <= x <= nv(g) || throw(ArgumentError("node index $x out of range 1:$(nv(g))"))
    return x
end

function _node_index(g::AbstractGraph, x::Symbol, node_names::Dict{Int, Symbol})
    for (i, n) in node_names
        n == x && return _node_index(g, i)
    end
    throw(ArgumentError("symbol :$x not found in node_names"))
end

function _node_index(::AbstractGraph, x::Symbol, ::Nothing)
    throw(ArgumentError("node_names must be provided to resolve symbolic node :$x"))
end

"""
    _labels_from_indices(indices, node_names)

Map integer node ids in `indices` to labels: if `node_names === nothing`, return sorted `Vector{Int}`;
otherwise return `Symbol` names in sorted index order (skipping ids missing from `node_names`).
"""
function _labels_from_indices(indices::Set{Int}, node_names::Union{Nothing, Dict{Int, Symbol}})
    sorted = sort(collect(indices))
    if node_names === nothing
        return sorted
    end
    return [node_names[i] for i in sorted if haskey(node_names, i)]
end

"""
    _empty_like(adjustment)

Zero-length collection of the same type as `adjustment` (e.g. empty `Vector{Symbol}` when adjustment is symbolic),
used for unused result slots in [`IdentificationResult`](@ref).
"""
function _empty_like(adjustment)
    return similar(adjustment, 0)
end

"""
    _recanting_witness_nodes(g, A, Y, mediator_idx) -> Vector{Int}

Nodes Z on a recanting structure: descendants of A, ancestors of Y, and
ancestors of at least one mediator (intermediate confounding / recanting twin).

Reachability sets are precomputed from `A`, `Y`, and the mediators rather than
re-running reachability for every candidate node.
"""
function _recanting_witness_nodes(g::AbstractGraph, A::Int, Y::Int, mediator_idx::Vector{Int})
    forbidden = Set{Int}(vcat(A, Y, mediator_idx))
    from_A = get_descendants(g, A)
    to_Y = get_ancestors(g, Y)
    to_mediator = isempty(mediator_idx) ? Set{Int}() : get_ancestors(g, mediator_idx)
    witnesses = Int[]
    for z in 1:nv(g)
        z in forbidden && continue
        z in from_A || continue
        z in to_Y || continue
        z in to_mediator || continue
        push!(witnesses, z)
    end
    return witnesses
end

"""
    _missingness_cert(missingness; kwargs...) -> Union{Nothing, MissingnessCertificate}

- `nothing` → `nothing`
- `MissingnessSpec` → `certify_missingness(...; kwargs...)`
- any other type → `ArgumentError`
"""
function _missingness_cert(missingness::Nothing; kwargs...)
    return nothing
end

function _missingness_cert(missingness::MissingnessSpec; kwargs...)
    return certify_missingness(missingness; kwargs...)
end

function _missingness_cert(missingness; kwargs...)
    throw(ArgumentError(
        "missingness must be nothing or MissingnessSpec; got $(typeof(missingness))",
    ))
end

"""
    identify(g, query::TotalEffectQuery; node_names=nothing, missingness=nothing) -> IdentificationResult

Optional `missingness::MissingnessSpec` attaches a [`MissingnessCertificate`](@ref)
on `result.missingness` (MAR/MNAR claims). Causal backdoor `identifiable` is
unchanged by the missingness claim; check both fields before estimation.
"""
function _identify_backdoor(
    g::AbstractGraph,
    query::TotalEffectQuery;
    node_names = nothing,
    missingness = nothing,
)
    names = _resolve_node_names(g, node_names)
    X = query.treatment isa Int ?
        _node_index(g, query.treatment) :
        _node_index(g, query.treatment, names)
    Y = query.outcome isa Int ?
        _node_index(g, query.outcome) :
        _node_index(g, query.outcome, names)

    adj_set = backdoor_adjustment_set(g, X, Y)
    identifiable = adj_set !== nothing
    adjustment = if identifiable
        _labels_from_indices(adj_set, names)
    else
        names === nothing ? Int[] : Symbol[]
    end
    t_sym = names === nothing ? nothing : get(names, X, nothing)
    y_sym = names === nothing ? nothing : get(names, Y, nothing)
    miss = _missingness_cert(
        missingness;
        graph = g, node_names = names, treatment = t_sym, outcome = y_sym,
    )

    return IdentificationResult{eltype(adjustment)}(
        query,
        graph_fingerprint(g),
        adjustment,
        _empty_like(adjustment),
        _empty_like(adjustment),
        :backdoor,
        identifiable,
        [:no_unmeasured_confounding, :correct_graph],
        Tuple{eltype(adjustment), Int}[],
        miss,
    )
end

function identify(
    g::AbstractGraph,
    query::TotalEffectQuery;
    node_names = nothing,
    missingness = nothing,
)
    return _identify_backdoor(g, query; node_names = node_names, missingness = missingness)
end

"""
    identify(g, query::MediationQuery; node_names=nothing) -> IdentificationResult

Identification for mediation queries:

- `:natural` — refuses when `moc` is nonempty or the graph has a recanting
  witness (treatment → Z → mediator and Z → outcome).
- `:interventional` / `:organic` / `:recanting_twin` — allow intermediate
  confounders; return adjustment, mediators, and moc in the certificate.
"""
function identify(
    g::AbstractGraph,
    query::MediationQuery;
    node_names = nothing,
    missingness = nothing,
)
    names = _resolve_node_names(g, node_names)
    te = identify(
        g, TotalEffectQuery(query.treatment, query.outcome);
        node_names = names, missingness = missingness,
    )
    T = eltype(te.adjustment)

    A = query.treatment isa Int ?
        _node_index(g, query.treatment) :
        _node_index(g, query.treatment, names)
    Y = query.outcome isa Int ?
        _node_index(g, query.outcome) :
        _node_index(g, query.outcome, names)

    med_idx = Int[
        m isa Int ? _node_index(g, m) : _node_index(g, Symbol(m), names)
        for m in query.mediators
    ]
    moc_user_idx = Int[
        z isa Int ? _node_index(g, z) : _node_index(g, Symbol(z), names)
        for z in query.moc
    ]

    witnesses = _recanting_witness_nodes(g, A, Y, med_idx)
    moc_idx = isempty(moc_user_idx) ? witnesses : moc_user_idx

    med_vec = _labels_from_indices(Set(med_idx), names)
    moc_vec = _labels_from_indices(Set(moc_idx), names)
    # Match adjustment eltype when Int-labelled graphs
    if T === Int || eltype(te.adjustment) === Int
        med_vec = sort(unique(med_idx))
        moc_vec = sort(unique(moc_idx))
    end

    ek = query.effect_kind
    if ek === :natural
        if !isempty(query.moc) || !isempty(witnesses)
            throw(IdentificationError(
                "Natural mediation effects are not identified under intermediate confounding " *
                "(moc=$(query.moc), graph witnesses=$(witnesses)). " *
                "Use effect_kind=:interventional or :recanting_twin.",
            ))
        end
        strategy = :mediation_natural
        assumptions = vcat(te.assumptions, :no_interference, :no_intermediate_confounding)
    elseif ek === :recanting_twin
        strategy = :mediation_recanting_twin
        assumptions = vcat(te.assumptions, :no_interference, :recanting_twin)
    elseif ek === :organic
        strategy = :mediation_organic
        assumptions = vcat(te.assumptions, :no_interference, :organic_effect)
    else
        strategy = :mediation_interventional
        assumptions = vcat(te.assumptions, :no_interference, :interventional_mediator_law)
    end

    return IdentificationResult{T}(
        query,
        te.graph_hash,
        te.adjustment,
        convert(Vector{T}, med_vec),
        convert(Vector{T}, moc_vec),
        strategy,
        te.identifiable,
        assumptions,
        te.temporal_nodes,
        te.missingness,
    )
end

"""
    identify(g, query::InterventionalPolicyQuery; node_names=nothing) -> IdentificationResult

Policy contrasts reduce to total-effect identification on the same `(treatment, outcome)` pair.
"""
function identify(
    g::AbstractGraph,
    query::InterventionalPolicyQuery;
    node_names = nothing,
    missingness = nothing,
)
    te = identify(
        g, TotalEffectQuery(query.treatment, query.outcome);
        node_names = node_names, missingness = missingness,
    )
    return IdentificationResult{eltype(te.adjustment)}(
        query,
        te.graph_hash,
        te.adjustment,
        te.mediators,
        te.moc,
        :interventional_policy,
        te.identifiable,
        te.assumptions,
        te.temporal_nodes,
        te.missingness,
    )
end

"""
    identify(unrolling::TemporalUnrolling, query::TemporalEffectQuery; missingness=nothing) -> IdentificationResult
"""
function identify(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery;
    missingness = nothing,
)
    unrolling.spec.graph_kind isa TimeUnrolledGraph || return IdentificationResult(
        query = query,
        graph_hash = graph_fingerprint(unrolling.graph),
        adjustment = Symbol[],
        strategy = :unsupported_model_class,
        identifiable = false,
        assumptions = [:requires_time_unrolled_graph],
        identification_status = :unsupported_model_class,
        semantic_fingerprint = semantic_fingerprint(
            unrolling.spec.graph_kind, query.treatment, query.outcome,
            query.t_treat, query.t_outcome,
        ),
    )
    X = temporal_node(unrolling, query.treatment, query.t_treat)
    Y = temporal_node(unrolling, query.outcome, query.t_outcome)
    proj = causal_projection(unrolling)
    g = proj.graph
    adj_set = backdoor_adjustment_set(g, X, Y)
    identifiable = adj_set !== nothing
    temporal_nodes = if identifiable
        Set(unrolling.index_node[index] for index in adj_set)
    else
        nothing
    end
    miss = _missingness_cert(missingness; graph = g, node_names = nothing)
    return _temporal_result(unrolling.spec, query, temporal_nodes, graph_fingerprint(g),
        proj.constraints, miss)
end

function _temporal_result(spec, query, nodes, hash, constraints, miss)
    identifiable = nodes !== nothing
    temporal_nodes = Tuple{Symbol, Union{Nothing, Int}}[]
    identifiable && append!(temporal_nodes, nodes)
    adj_syms = sort!(unique(Symbol[var for (var, _) in temporal_nodes]))
    fingerprint = semantic_fingerprint(
        [(n.name, n.temporal_support, n.value_representation, n.referent_id) for n in spec.nodes],
        [(e.parent, e.child, e.lag, e.relation_kind) for e in spec.edges],
        query.treatment, query.outcome, query.t_treat, query.t_outcome,
        constraints,
    )
    return IdentificationResult(
        query = query,
        graph_hash = hash,
        adjustment = adj_syms,
        mediators = Symbol[],
        moc = Symbol[],
        strategy = :temporal_backdoor,
        identifiable = identifiable,
        assumptions = [:no_unmeasured_confounding, :correct_lag_structure],
        temporal_nodes = temporal_nodes,
        missingness = miss,
        semantic_fingerprint = fingerprint,
        identification_status = identifiable ? :identified : :not_identified_by_procedure,
    )
end

"""
    identify(g, query::CausalQuery; kwargs...) -> IdentificationResult
"""
identify(g::AbstractGraph, query::CausalQuery; kwargs...) =
    error("identify not implemented for $(typeof(query)) on $(typeof(g))")

export identify, IdentificationError
