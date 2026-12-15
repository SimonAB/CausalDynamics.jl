"""Proximal causal inference queries and graphical proxy identification.

Implements the graphical conditions of Miao, Geng & Tchetgen Tchetgen (2018,
*Biometrika*, doi:10.1093/biomet/asy038) and Tchetgen Tchetgen, Ying, Cui, Shi
& Miao (2024, *Statistical Science*, doi:10.1214/23-STS911) for identifying
causal effects in the presence of unmeasured confounding ``U`` using a
negative-control exposure ``Z`` (`nce`) and negative-control outcome ``W``
(`nco`).
"""

"""
    ProximalQuery(treatment, outcome, nce, nco; covariates=nothing, latent=nothing) <: CausalQuery

Proximal causal inference query for the causal effect of `treatment` (``A``) on
`outcome` (``Y``) in the presence of declared unmeasured confounders `latent`
(``U``), observed baseline covariates `covariates` (``X``), a negative-control
exposure `nce` (``Z``), and a negative-control outcome `nco` (``W``).

`covariates` and `latent` accept `nothing`, a single node label, or an
`AbstractVector` of node labels matching the type of `treatment`/`outcome`.
"""
struct ProximalQuery{T} <: CausalQuery
    treatment::T
    outcome::T
    nce::T
    nco::T
    covariates::Vector{T}
    latent::Vector{T}
end

function _normalize_proximal_nodes(::Type{T}, ::Nothing) where {T}
    return T[]
end

function _normalize_proximal_nodes(::Type{T}, nodes::AbstractVector) where {T}
    return T[convert(T, x) for x in nodes]
end

function _normalize_proximal_nodes(::Type{T}, node) where {T}
    return T[convert(T, node)]
end

function ProximalQuery(
    treatment,
    outcome,
    nce,
    nco;
    covariates = nothing,
    latent = nothing,
)
    T = promote_type(typeof(treatment), typeof(outcome), typeof(nce), typeof(nco))
    (T === Symbol || T <: Integer) || throw(ArgumentError(
        "ProximalQuery node labels must be Symbols or Integers; got $T",
    ))
    cov_vec = _normalize_proximal_nodes(T, covariates)
    lat_vec = _normalize_proximal_nodes(T, latent)
    return ProximalQuery{T}(
        convert(T, treatment),
        convert(T, outcome),
        convert(T, nce),
        convert(T, nco),
        cov_vec,
        lat_vec,
    )
end

function _resolve_proximal_node(
    g::AbstractGraph,
    x::Integer,
    names::Union{Nothing, Dict{Int, Symbol}},
)
    return _node_index(g, Int(x))
end

function _resolve_proximal_node(
    g::AbstractGraph,
    x::Symbol,
    names::Union{Nothing, Dict{Int, Symbol}},
)
    return _node_index(g, x, names)
end

"""
    proximal_condition_status(g, query::ProximalQuery; node_names=nothing) -> NamedTuple

Evaluate each graphical proximal identification criterion on `g` for `query`:

1. `nco_independence`: ``W \\perp\\!\\!\\!\\perp (A, Z) \\mid (U, X)``
2. `nce_independence`: ``Z \\perp\\!\\!\\!\\perp Y \\mid (U, A, X)``
3. `nco_relevance`: ``U`` is not d-separated from ``W`` given ``X``
4. `nce_relevance`: ``U`` is not d-separated from ``Z`` given ``(A, X)``

Returns a `NamedTuple` with boolean flags, `failures::Vector{Symbol}`, and
`explanation::String`.
"""
function proximal_condition_status(
    g::AbstractGraph,
    query::ProximalQuery;
    node_names = nothing,
)
    validate_causal_graph(g)
    names = _resolve_node_names(g, node_names)

    A = _resolve_proximal_node(g, query.treatment, names)
    Y = _resolve_proximal_node(g, query.outcome, names)
    Z = _resolve_proximal_node(g, query.nce, names)
    W = _resolve_proximal_node(g, query.nco, names)
    X_idx = Int[_resolve_proximal_node(g, x, names) for x in query.covariates]
    U_idx = Int[_resolve_proximal_node(g, u, names) for u in query.latent]

    core = (A, Y, Z, W)
    length(Set(core)) == 4 || throw(ArgumentError(
        "treatment, outcome, nce, and nco must be four distinct graph nodes",
    ))
    core_set = Set(core)
    X_set = Set(X_idx)
    U_set = Set(U_idx)
    isdisjoint(X_set, core_set) || throw(ArgumentError(
        "covariates must be disjoint from treatment, outcome, nce, and nco",
    ))
    isdisjoint(U_set, core_set) || throw(ArgumentError(
        "latent confounders must be disjoint from treatment, outcome, nce, and nco",
    ))
    isdisjoint(X_set, U_set) || throw(ArgumentError(
        "latent confounders and observed covariates must be disjoint",
    ))

    ux = vcat(U_idx, X_idx)
    uax = vcat(U_idx, [A], X_idx)
    ax = vcat([A], X_idx)

    nco_independence = d_separated(g, W, [A, Z], ux)
    nce_independence = d_separated(g, Z, Y, uax)
    has_latent = !isempty(U_idx)
    nco_relevance = has_latent && !d_separated(g, U_idx, W, X_idx)
    nce_relevance = has_latent && !d_separated(g, U_idx, Z, ax)

    failures = Symbol[]
    reasons = String[]
    if !nco_independence
        push!(failures, :failed_nco_independence)
        push!(reasons, "NCO independence W ⟂ (A, Z) | (U, X) does not hold")
    end
    if !nce_independence
        push!(failures, :failed_nce_independence)
        push!(reasons, "NCE independence Z ⟂ Y | (U, A, X) does not hold")
    end
    if !has_latent
        push!(failures, :missing_latent_confounders)
        push!(reasons, "no latent confounders U were declared for proxy relevance checks")
    else
        if !nco_relevance
            push!(failures, :failed_nco_relevance)
            push!(reasons, "NCO relevance U ⫫̸ W | X does not hold (U is d-separated from W given X)")
        end
        if !nce_relevance
            push!(failures, :failed_nce_relevance)
            push!(reasons, "NCE relevance U ⫫̸ Z | (A, X) does not hold (U is d-separated from Z given (A, X))")
        end
    end

    identifiable = isempty(failures)
    explanation = identifiable ?
        "All proximal proxy independence and relevance conditions hold." :
        join(reasons, "; ")

    return (
        identifiable = identifiable,
        nco_independence = nco_independence,
        nce_independence = nce_independence,
        nco_relevance = nco_relevance,
        nce_relevance = nce_relevance,
        has_latent = has_latent,
        failures = failures,
        explanation = explanation,
        covariate_indices = X_idx,
        latent_indices = U_idx,
        treatment_index = A,
        outcome_index = Y,
        names = names,
    )
end

"""
    identify(g, query::ProximalQuery; node_names=nothing, missingness=nothing) -> IdentificationResult

Check graphical proximal causal identification on DAG `g` following
Miao, Geng & Tchetgen Tchetgen (2018, *Biometrika*,
[doi:10.1093/biomet/asy038](https://doi.org/10.1093/biomet/asy038)) and
Tchetgen Tchetgen et al. (2024, *Statistical Science*,
[doi:10.1214/23-STS911](https://doi.org/10.1214/23-STS911)).

Checks:
1. ``W \\perp\\!\\!\\!\\perp (A, Z) \\mid (U, X)``
2. ``Z \\perp\\!\\!\\!\\perp Y \\mid (U, A, X)``
3. Proxy relevance: ``U`` is not d-separated from ``W`` given ``X``, and
   ``U`` is not d-separated from ``Z`` given ``(A, X)``.

When all conditions hold, returns an [`IdentificationResult`](@ref) with
`identifiable = true`, `identification_status = :identified`,
`strategy = :proximal_bridge`, and resolved `covariates` in `adjustment`.
When any condition fails, returns `identifiable = false`,
`identification_status = :not_identified_by_procedure`, and records the failing
condition symbols in `assumptions` (for example `:failed_nco_independence`,
`:failed_nce_independence`, `:failed_nco_relevance`, `:failed_nce_relevance`,
or `:missing_latent_confounders`).
"""
function identify(
    g::AbstractGraph,
    query::ProximalQuery;
    node_names = nothing,
    missingness = nothing,
)
    status = proximal_condition_status(g, query; node_names = node_names)
    names = status.names

    adjustment = if status.identifiable
        _labels_from_indices(Set(status.covariate_indices), names)
    else
        names === nothing ? Int[] : Symbol[]
    end
    T_adj = eltype(adjustment)

    t_sym = names === nothing ? nothing : get(names, status.treatment_index, nothing)
    y_sym = names === nothing ? nothing : get(names, status.outcome_index, nothing)
    miss = _missingness_cert(
        missingness;
        graph = g,
        node_names = names,
        treatment = t_sym,
        outcome = y_sym,
    )

    assumptions = if status.identifiable
        Symbol[
            :proximal_nco_independence,
            :proximal_nce_independence,
            :proximal_nco_relevance,
            :proximal_nce_relevance,
            :bridge_completeness,
            :correct_graph,
        ]
    else
        copy(status.failures)
    end

    return IdentificationResult(
        query = query,
        graph_hash = graph_fingerprint(g),
        adjustment = adjustment,
        mediators = T_adj[],
        moc = T_adj[],
        strategy = :proximal_bridge,
        identifiable = status.identifiable,
        assumptions = assumptions,
        temporal_nodes = Tuple{T_adj, Union{Nothing, Int}}[],
        missingness = miss,
        identification_status = status.identifiable ? :identified : :not_identified_by_procedure,
    )
end

export ProximalQuery, proximal_condition_status
