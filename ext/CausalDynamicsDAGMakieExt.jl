"""
CausalDynamics extension for DAGMakie plotting.

Activated by `using DAGMakie`.
"""
module CausalDynamicsDAGMakieExt

using CausalDynamics: CausalDynamics,
    AbstractGraph,
    CausalGraph,
    GraphSCM,
    Do,
    get_node_names,
    bidirected_edges,
    latent_project,
    contract_groups,
    query_keep_set,
    find_backdoor_paths,
    backdoor_adjustment_set,
    d_separated,
    is_backdoor_adjustable,
    _resolve_node,
    _resolve_nodes,
    IdentificationResult,
    CausalQuery,
    TotalEffectQuery,
    MediationQuery,
    TemporalEffectQuery,
    InterventionalPolicyQuery,
    TransportQuery,
    FrontdoorQuery,
    InstrumentalVariableQuery,
    ProximalQuery,
    find_instruments,
    SelectionSpec,
    MissingnessSpec,
    TemporalUnrolling,
    temporal_node_label,
    HierarchicalUnrolling,
    hierarchical_node_names,
    PointwiseSupport,
    PointSupport,
    IntervalSupport,
    FromOnsetSupport,
    GlobalSupport
using DAGMakie
using Graphs: add_edge!, add_vertex!, nv
using DAGMakie: DAGState, NodeID, derive_graph, node_state, Intervention, intervention_label
using Graphs: nv, has_edge

"""
    dagplot(scm::GraphSCM; labels=nothing, kwargs...)

Plot a named [`GraphSCM`](@ref) with its stored variable names as labels.
Teaching-friendly defaults use inner labels sized to the text; pass explicit
kwargs to override. Prefer [`dagfigure`](@ref) in Quarto chunks.

```julia
scm = @scm begin
    Z := u
    X := Z + u
    Y := Z + u
end
dagfigure(scm)
```
"""
function DAGMakie.dagplot(
    scm::GraphSCM;
    labels = nothing,
    label_position::Symbol = :inner,
    fit_node_size_to_labels::Bool = true,
    figure_size::Tuple{Int, Int} = (480, 220),
    kwargs...,
)
    resolved_labels = labels === nothing ? String.(scm.names) : labels
    return dagplot(
        scm.graph;
        labels = resolved_labels,
        label_position = label_position,
        fit_node_size_to_labels = fit_node_size_to_labels,
        figure_size = figure_size,
        kwargs...,
    )
end

"""
    plot_causal_graph(g; node_labels, highlight_nodes, highlight_edges, kwargs...)
"""
function plot_causal_graph(g::AbstractGraph;
    node_labels = nothing,
    highlight_nodes = Set{Int}(),
    highlight_edges = Tuple{Int, Int}[],
    kwargs...
)
    labels = if node_labels === nothing
        [string(i) for i in 1:nv(g)]
    else
        node_labels
    end

    if isempty(highlight_nodes) && isempty(highlight_edges)
        fig, _ax, _p = dagplot(g; nlabels = labels, kwargs...)
        return fig
    end

    nodes = collect(highlight_nodes)
    highlight = HighlightSpec(
        nodes = nodes,
        node_colors = fill(:indianred, length(nodes)),
        edges = collect(highlight_edges),
        edge_colors = fill(:indianred, length(highlight_edges)),
        labels = String[],
    )
    fig, _ax, _p = dagplot_highlighted(g, highlight; nlabels = labels, kwargs...)
    return fig
end

"""
    plot_with_adjustment_set(g, X, Y, Z; node_labels, kwargs...)
"""
function plot_with_adjustment_set(g::AbstractGraph, X::Int, Y::Int, Z::Vector{Int};
    node_labels = nothing,
    kwargs...
)
    labels = if node_labels === nothing
        [string(i) for i in 1:nv(g)]
    else
        node_labels
    end
    fig, _ax, _p = dagplot_backdoor(g, X, Y; adjustment = Set(Z), nlabels = labels, kwargs...)
    return fig
end

"""
    plot_backdoor_paths(g, X, Y; node_labels, kwargs...)
"""
function plot_backdoor_paths(g::AbstractGraph, X::Int, Y::Int;
    node_labels = nothing,
    kwargs...
)
    labels = if node_labels === nothing
        [string(i) for i in 1:nv(g)]
    else
        node_labels
    end

    adj = backdoor_adjustment_set(g, X, Y)
    adjustment = adj === nothing ? Set{Int}() : Set{Int}(adj)

    # Convert CD path vectors to DAGMakie CausalPath when possible
    raw_paths = find_backdoor_paths(g, X, Y)
    paths = CausalPath[]
    for path in raw_paths
        if path isa CausalPath
            push!(paths, path)
        elseif path isa AbstractVector
            # CD returns node index vectors; treat as undirected for edges via consecutive pairs
            nodes = collect(Int, path)
            dirs = Symbol[]
            for i in 1:(length(nodes) - 1)
                if has_edge(g, nodes[i], nodes[i + 1])
                    push!(dirs, :forward)
                else
                    push!(dirs, :backward)
                end
            end
            # Positional constructor works on DAGMakie 0.1.0+; keyword form needs 0.1.1+
            push!(paths, CausalPath(nodes, dirs))
        end
    end

    fig, _ax, _p = dagplot_backdoor(g, X, Y;
        adjustment = adjustment,
        paths = paths,
        nlabels = labels,
        kwargs...,
    )
    return fig
end

const _ID_COLOR_TREATMENT = "#2b6cb0"
const _ID_COLOR_OUTCOME = "#c53030"
const _ID_COLOR_ADJUSTMENT = "#2f855a"
const _ID_COLOR_MEDIATOR = "#d69e2e"
const _ID_COLOR_MOC = "#805ad5"
const _ID_COLOR_AUX_ORANGE = "#dd6b20"
const _ID_COLOR_AUX_TEAL = "#319795"
const _ID_COLOR_NEUTRAL = "#cbd5e0"

function _id_resolve_node(node, sym_to_idx::Dict{Symbol, Int}, n_vertices::Int)
    if node isa Integer
        return 1 <= node <= n_vertices ? Int(node) : nothing
    elseif node isa Symbol
        return get(sym_to_idx, node, nothing)
    elseif node isa AbstractString
        return get(sym_to_idx, Symbol(node), nothing)
    end
    return nothing
end

function _id_resolve_nodes(nodes, sym_to_idx::Dict{Symbol, Int}, n_vertices::Int)
    nodes === nothing && return Int[]
    out = Int[]
    if nodes isa Union{AbstractVector, AbstractSet, Tuple}
        for item in nodes
            idx = _id_resolve_node(item, sym_to_idx, n_vertices)
            idx === nothing || push!(out, idx)
        end
    else
        idx = _id_resolve_node(nodes, sym_to_idx, n_vertices)
        idx === nothing || push!(out, idx)
    end
    return out
end

function _id_resolve_temporal_node(
    var,
    t::Union{Nothing, Int},
    sym_to_idx::Dict{Symbol, Int},
    n_vertices::Int,
)
    var isa Integer && return _id_resolve_node(var, sym_to_idx, n_vertices)
    sym = var isa Symbol ? var : Symbol(var)
    t === nothing && return get(sym_to_idx, sym, nothing)
    for cand in (
        Symbol(sym, "[", t, "]"),
        Symbol(sym, "_t", t),
        Symbol(sym, "_", t),
        sym,
    )
        haskey(sym_to_idx, cand) && return sym_to_idx[cand]
    end
    return nothing
end

"""
    plot_identification_result(g, result; node_names=nothing, kwargs...) -> Figure

Highlight treatment, outcome, adjustment set, mediators, intermediate confounders
(`moc`), instruments, negative-control proxies (`nce` / `nco`), latent confounders,
and domain/selection nodes with distinct role-coded colours from an
[`IdentificationResult`](@ref).
"""
function plot_identification_result(
    g::AbstractGraph,
    result::IdentificationResult;
    node_names::Union{Nothing, AbstractDict{Int, Symbol}} = nothing,
    kwargs...,
)
    n_vertices = nv(g)
    labels = if node_names === nothing
        [string(i) for i in 1:n_vertices]
    else
        [string(get(node_names, i, i)) for i in 1:n_vertices]
    end

    sym_to_idx = Dict{Symbol, Int}()
    if node_names !== nothing
        for (i, s) in node_names
            sym_to_idx[s] = i
        end
    end

    query = result.query
    treat_idx = Int[]
    outcome_idx = Int[]
    adj_idx = _id_resolve_nodes(result.adjustment, sym_to_idx, n_vertices)
    med_idx = _id_resolve_nodes(result.mediators, sym_to_idx, n_vertices)
    moc_idx = _id_resolve_nodes(result.moc, sym_to_idx, n_vertices)
    inst_idx = Int[]
    nce_idx = Int[]
    nco_idx = Int[]
    latent_idx = Int[]
    domain_idx = Int[]

    if query isa TotalEffectQuery || query isa InterventionalPolicyQuery
        treat_idx = _id_resolve_nodes(query.treatment, sym_to_idx, n_vertices)
        outcome_idx = _id_resolve_nodes(query.outcome, sym_to_idx, n_vertices)
    elseif query isa MediationQuery
        treat_idx = _id_resolve_nodes(query.treatment, sym_to_idx, n_vertices)
        outcome_idx = _id_resolve_nodes(query.outcome, sym_to_idx, n_vertices)
        if isempty(med_idx)
            med_idx = _id_resolve_nodes(query.mediators, sym_to_idx, n_vertices)
        end
        if isempty(moc_idx)
            moc_idx = _id_resolve_nodes(query.moc, sym_to_idx, n_vertices)
        end
    elseif query isa TemporalEffectQuery
        ti = _id_resolve_temporal_node(query.treatment, query.t_treat, sym_to_idx, n_vertices)
        yi = _id_resolve_temporal_node(query.outcome, query.t_outcome, sym_to_idx, n_vertices)
        ti === nothing || push!(treat_idx, ti)
        yi === nothing || push!(outcome_idx, yi)
        # Adjustment in an unrolled graph refers to specific occurrences.
        # A bare variable label can denote a different vertex in a custom plot.
        empty!(adj_idx)
        for (var, t) in result.temporal_nodes
            idx = _id_resolve_temporal_node(var, t, sym_to_idx, n_vertices)
            idx === nothing || push!(adj_idx, idx)
        end
    elseif query isa TransportQuery
        treat_idx = _id_resolve_nodes(query.treatment, sym_to_idx, n_vertices)
        outcome_idx = _id_resolve_nodes(query.outcome, sym_to_idx, n_vertices)
        domain_idx = _id_resolve_nodes(query.domain, sym_to_idx, n_vertices)
    elseif query isa FrontdoorQuery
        treat_idx = _id_resolve_nodes(query.treatment, sym_to_idx, n_vertices)
        outcome_idx = _id_resolve_nodes(query.outcome, sym_to_idx, n_vertices)
        if isempty(med_idx) && query.mediators !== nothing
            med_idx = _id_resolve_nodes(query.mediators, sym_to_idx, n_vertices)
        end
    elseif query isa InstrumentalVariableQuery
        treat_idx = _id_resolve_nodes(query.treatment, sym_to_idx, n_vertices)
        outcome_idx = _id_resolve_nodes(query.outcome, sym_to_idx, n_vertices)
        if isempty(adj_idx) && query.conditioning !== nothing
            adj_idx = _id_resolve_nodes(query.conditioning, sym_to_idx, n_vertices)
        end
        if query.instrument !== nothing
            inst_idx = _id_resolve_nodes(query.instrument, sym_to_idx, n_vertices)
        elseif result.identifiable && length(treat_idx) == 1 && length(outcome_idx) == 1
            inst_idx = find_instruments(
                g,
                treat_idx[1],
                outcome_idx[1];
                conditioning = Set(adj_idx),
            )
        end
    elseif query isa ProximalQuery
        treat_idx = _id_resolve_nodes(query.treatment, sym_to_idx, n_vertices)
        outcome_idx = _id_resolve_nodes(query.outcome, sym_to_idx, n_vertices)
        nce_idx = _id_resolve_nodes(query.nce, sym_to_idx, n_vertices)
        nco_idx = _id_resolve_nodes(query.nco, sym_to_idx, n_vertices)
        latent_idx = _id_resolve_nodes(query.latent, sym_to_idx, n_vertices)
        if isempty(adj_idx) && !isempty(query.covariates)
            adj_idx = _id_resolve_nodes(query.covariates, sym_to_idx, n_vertices)
        end
    end

    node_colors = fill(_ID_COLOR_NEUTRAL, n_vertices)
    for i in adj_idx
        node_colors[i] = _ID_COLOR_ADJUSTMENT
    end
    for i in latent_idx
        node_colors[i] = _ID_COLOR_MOC
    end
    for i in moc_idx
        node_colors[i] = _ID_COLOR_MOC
    end
    for i in med_idx
        node_colors[i] = _ID_COLOR_MEDIATOR
    end
    for i in domain_idx
        node_colors[i] = _ID_COLOR_AUX_TEAL
    end
    for i in nco_idx
        node_colors[i] = _ID_COLOR_AUX_TEAL
    end
    for i in nce_idx
        node_colors[i] = _ID_COLOR_AUX_ORANGE
    end
    for i in inst_idx
        node_colors[i] = _ID_COLOR_AUX_ORANGE
    end
    for i in outcome_idx
        node_colors[i] = _ID_COLOR_OUTCOME
    end
    for i in treat_idx
        node_colors[i] = _ID_COLOR_TREATMENT
    end

    default_labels = haskey(kwargs, :labels) || haskey(kwargs, :nlabels) ? (;) : (; nlabels = labels)
    fig, _ax, _p = dagplot(
        g; default_labels..., node_color = node_colors, color_by = false,
        title = "$(result.strategy) ($(result.identification_status))", kwargs...,
    )
    return fig
end

# Earlier compatible DAGMakie versions have no hierarchical generic to extend.
@static if isdefined(DAGMakie, :dagplot_hierarchical)
"""
    DAGMakie.dagplot_hierarchical(unrolling::HierarchicalUnrolling; by=:unit, kwargs...)

Plot a [`HierarchicalUnrolling`](@ref) with unit (or cluster) plates and shared
cluster nodes above the plates.
"""
function DAGMakie.dagplot_hierarchical(
    unrolling::HierarchicalUnrolling;
    by::Symbol = :unit,
    labels = nothing,
    group_labels = nothing,
    kwargs...,
)
    by in (:unit, :cluster) || throw(ArgumentError("by must be :unit or :cluster; got :$by"))
    groups = Union{Nothing, Int}[]
    sizehint!(groups, length(unrolling.index_node))
    for key in unrolling.index_node
        if key[1] === :cluster
            push!(groups, by === :cluster ? key[2] : nothing)
        elseif key[1] === :unit
            push!(groups, by === :unit ? key[2] : unrolling.cluster_of_unit[key[2]])
        else
            push!(groups, nothing)
        end
    end
    resolved_labels = if labels === nothing
        names = hierarchical_node_names(unrolling)
        [string(names[i]) for i in 1:nv(unrolling.graph)]
    else
        labels
    end
    resolved_group_labels = if group_labels === nothing
        if by === :unit
            Dict(i => "Unit $i (c$(unrolling.cluster_of_unit[i]))" for i in 1:unrolling.n_units)
        else
            Dict(j => "Cluster $j" for j in 1:unrolling.n_clusters)
        end
    else
        group_labels
    end
    return DAGMakie.dagplot_hierarchical(
        unrolling.graph,
        groups;
        labels = resolved_labels,
        group_labels = resolved_group_labels,
        kwargs...,
    )
end
end

"""
    dagplot_temporal(unrolling; dx=2.0, dy=1.5, kwargs...)

Plot a [`TemporalUnrolling`](@ref) with time left→right and variables as rows.

Labels use [`temporal_node_label`](@ref). Pointwise nodes sit at their time
index and single-node keys at their onset; markers follow each node's
`value_representation` (rounded rectangle only for `:interval_summary`).
This method extends [`DAGMakie.dagplot_temporal`](@ref).
"""
function DAGMakie.dagplot_temporal(
    unrolling::TemporalUnrolling;
    dx::Real = 2.0,
    dy::Real = 1.5,
    kwargs...,
)
    labels = [temporal_node_label(unrolling, i) for i in 1:nv(unrolling.graph)]
    supports = [
        begin
            descriptor = first(
                node for node in unrolling.spec.nodes if node.name == variable
            )
            support = descriptor.temporal_support
            if support isa PointwiseSupport
                :pointwise
            elseif support isa PointSupport
                :point
            elseif support isa IntervalSupport
                :interval
            elseif support isa FromOnsetSupport
                :from_onset
            elseif support isa GlobalSupport
                :global
            else
                :unspecified
            end
        end
        for (variable, _time) in unrolling.index_node
    ]
    representations = [
        first(node for node in unrolling.spec.nodes if node.name == variable).value_representation
        for (variable, _time) in unrolling.index_node
    ]
    onsets = [
        time === nothing ? first(node.onset_time for node in unrolling.spec.nodes if node.name == variable) : time
        for (variable, time) in unrolling.index_node
    ]
    return DAGMakie.dagplot_temporal(
        unrolling.graph,
        unrolling.index_node;
        nlabels = labels,
        onset_times = onsets,
        temporal_supports = supports,
        value_representations = representations,
        graph_kind = unrolling.spec.graph_kind,
        dx = dx,
        dy = dy,
        kwargs...,
    )
end

# =============================================================================
# Name-first GraphSCM / DAGState plotting and identification helpers
# =============================================================================

function _scm_labels(scm::GraphSCM)
    return String.(scm.names)
end

function _state_bundle(state::DAGState)
    _reject_undirected(state)
    (; graph, id_to_idx) = derive_graph(state)
    labels = [node_state(state, id).label for id in state.semantics.order]
    return graph, labels, id_to_idx
end

function _state_node_names(labels)
    return Dict{Int, Symbol}(i => Symbol(lbl) for (i, lbl) in enumerate(labels))
end

function _resolve_state_treatment_outcome(
    state::DAGState,
    labels,
    id_to_idx,
    treatment::Union{Nothing, Symbol},
    outcome::Union{Nothing, Symbol};
    require::Bool = true,
)
    t = treatment
    y = outcome
    if t === nothing && length(state.query.exposure) == 1
        t = Symbol(labels[id_to_idx[state.query.exposure[1]]])
    end
    if y === nothing && length(state.query.outcome) == 1
        y = Symbol(labels[id_to_idx[state.query.outcome[1]]])
    end
    if require && (t === nothing || y === nothing)
        xi, yi = _query_exposure_outcome(state, id_to_idx)
        t === nothing && (t = Symbol(labels[xi]))
        y === nothing && (y = Symbol(labels[yi]))
    end
    return t, y
end

function _resolve_state_node(id_to_idx, name::Symbol)
    id = NodeID(String(name))
    haskey(id_to_idx, id) || throw(ArgumentError("Unknown node $(repr(name)) in DAGState."))
    return id_to_idx[id]
end

_resolve_state_set(id_to_idx, name::Symbol) = Set{Int}((_resolve_state_node(id_to_idx, name),))
_resolve_state_set(::Any, ::Nothing) = Set{Int}()
function _resolve_state_set(id_to_idx, names)
    out = Set{Int}()
    for name in names
        push!(out, _resolve_state_node(id_to_idx, name))
    end
    return out
end

function _state_name_set(labels, indices::Set{<:Integer})
    return Set{Symbol}(Symbol(labels[i]) for i in indices)
end

function _state_name_set(labels, ::Nothing)
    return nothing
end

function _query_exposure_outcome(state::DAGState, id_to_idx)
    isempty(state.query.exposure) && throw(ArgumentError(
        "DAGState has no exposure role; pass X and Y explicitly or set `exposure = …` in `@dag`.",
    ))
    isempty(state.query.outcome) && throw(ArgumentError(
        "DAGState has no outcome role; pass X and Y explicitly or set `outcome = …` in `@dag`.",
    ))
    length(state.query.exposure) == 1 && length(state.query.outcome) == 1 || throw(ArgumentError(
        "Named helpers currently support a single exposure and a single outcome.",
    ))
    return id_to_idx[state.query.exposure[1]], id_to_idx[state.query.outcome[1]]
end

"""
    DAGMakie.dagplot_dsep(scm::GraphSCM, x::Symbol, y::Symbol, z=(); kwargs...)

Named d-separation plot for a [`GraphSCM`](@ref).
"""
function DAGMakie.dagplot_dsep(
    scm::GraphSCM,
    x::Symbol,
    y::Symbol,
    z = ();
    kwargs...,
)
    xi, yi = _resolve_node(scm, x), _resolve_node(scm, y)
    zset = _resolve_nodes(scm, z)
    return dagplot_dsep(
        scm.graph, xi, yi, zset;
        separated = d_separated(scm.graph, Set{Int}((xi,)), Set{Int}((yi,)), zset),
        labels = _scm_labels(scm),
        kwargs...,
    )
end

"""
    DAGMakie.dagplot_backdoor(scm::GraphSCM, x::Symbol, y::Symbol; kwargs...)

Named backdoor plot; adjustment set is computed automatically when omitted.
"""
function DAGMakie.dagplot_backdoor(
    scm::GraphSCM,
    x::Symbol,
    y::Symbol;
    adjustment = nothing,
    kwargs...,
)
    xi, yi = _resolve_node(scm, x), _resolve_node(scm, y)
    adj_idx = if adjustment === nothing
        adj = backdoor_adjustment_set(scm.graph, xi, yi)
        adj === nothing ? Set{Int}() : Set{Int}(adj)
    else
        _resolve_nodes(scm, adjustment)
    end
    return dagplot_backdoor(
        scm.graph, xi, yi;
        adjustment = adj_idx,
        labels = _scm_labels(scm),
        kwargs...,
    )
end

"""
    DAGMakie.dagplot_do_comparison(g, d::Do; labels, kwargs...)
    DAGMakie.dagplot_do_comparison(scm::GraphSCM, d::Do; kwargs...)

Use CausalDynamics [`Do`](@ref) for a consistent intervention token with
`intervene` / `compute_counterfactual`. `Do(:X)` is display-only surgery;
`Do(:H => 2.0)` also sets the panel label.
"""
function DAGMakie.dagplot_do_comparison(
    g::AbstractGraph,
    d::Do;
    labels = nothing,
    nlabels = nothing,
    kwargs...,
)
    resolved = DAGMakie.resolve_nlabels(; labels = labels, nlabels = nlabels)
    resolved === nothing && throw(ArgumentError(
        "Do(:$(d.variable)) requires labels= (or a named GraphSCM) to resolve the variable.",
    ))
    idx = findfirst(
        lab -> Symbol(lab) === d.variable || lab == String(d.variable),
        resolved,
    )
    idx === nothing && throw(ArgumentError(
        "Variable :$(d.variable) not found in labels $(resolved).",
    ))
    var_name = resolved[idx]
    value_str = d.value === nothing ? "" : string(d.value)
    int = Intervention(
        idx;
        value = value_str,
        label = intervention_label(var_name; value = d.value),
    )
    return DAGMakie.dagplot_comparison(g, int; labels = resolved, kwargs...)
end

function DAGMakie.dagplot_do_comparison(scm::GraphSCM, d::Do; kwargs...)
    return dagplot_do_comparison(scm.graph, d; labels = _scm_labels(scm), kwargs...)
end

function DAGMakie.dagplot_do_comparison(scm::GraphSCM, x::Symbol; kwargs...)
    return dagplot_do_comparison(scm, Do(x); kwargs...)
end

"""
    CausalDynamics.d_separated(state::DAGState, X, Y, Z=())

Named d-separation on an authored [`DAGState`](@ref).
"""
function CausalDynamics.d_separated(state::DAGState, X, Y, Z = ())
    graph, _labels, id_to_idx = _state_bundle(state)
    return CausalDynamics.m_separated(
        graph,
        _state_bidirected(state, id_to_idx),
        _resolve_state_set(id_to_idx, X),
        _resolve_state_set(id_to_idx, Y),
        _resolve_state_set(id_to_idx, Z),
    )
end

"""
    CausalDynamics.backdoor_adjustment_set(state::DAGState)
    CausalDynamics.backdoor_adjustment_set(state::DAGState, X::Symbol, Y::Symbol)

When `X`/`Y` are omitted, uses the state's `exposure` / `outcome` query roles.
Returns `Set{Symbol}` (or `nothing`). With `↔` arcs or `latent` nodes, the set contains
measured variables only.
"""
function CausalDynamics.backdoor_adjustment_set(state::DAGState, X::Symbol, Y::Symbol)
    if _has_unmeasured(state)
        adjustment = _observed_adjustment(state, X, Y)
        return adjustment === nothing ? nothing : Set{Symbol}(adjustment)
    end
    graph, labels, id_to_idx = _state_bundle(state)
    adj = backdoor_adjustment_set(
        graph,
        _resolve_state_node(id_to_idx, X),
        _resolve_state_node(id_to_idx, Y),
    )
    return _state_name_set(labels, adj)
end

function CausalDynamics.backdoor_adjustment_set(state::DAGState)
    graph, labels, id_to_idx = _state_bundle(state)
    x_idx, y_idx = _query_exposure_outcome(state, id_to_idx)
    return backdoor_adjustment_set(state, Symbol(labels[x_idx]), Symbol(labels[y_idx]))
end

function CausalDynamics.is_backdoor_adjustable(state::DAGState, X::Symbol, Y::Symbol)
    _has_unmeasured(state) && return backdoor_adjustment_set(state, X, Y) !== nothing
    graph, _labels, id_to_idx = _state_bundle(state)
    return is_backdoor_adjustable(
        graph,
        _resolve_state_node(id_to_idx, X),
        _resolve_state_node(id_to_idx, Y),
    )
end

function CausalDynamics.is_backdoor_adjustable(state::DAGState)
    _graph, labels, id_to_idx = _state_bundle(state)
    x_idx, y_idx = _query_exposure_outcome(state, id_to_idx)
    return is_backdoor_adjustable(state, Symbol(labels[x_idx]), Symbol(labels[y_idx]))
end

function CausalDynamics.find_backdoor_paths(state::DAGState, X::Symbol, Y::Symbol; kwargs...)
    _reject_bidirected(state, "find_backdoor_paths")
    graph, _labels, id_to_idx = _state_bundle(state)
    return find_backdoor_paths(
        graph,
        _resolve_state_node(id_to_idx, X),
        _resolve_state_node(id_to_idx, Y);
        kwargs...,
    )
end

function CausalDynamics.find_backdoor_paths(state::DAGState; kwargs...)
    _reject_bidirected(state, "find_backdoor_paths")
    graph, _labels, id_to_idx = _state_bundle(state)
    x_idx, y_idx = _query_exposure_outcome(state, id_to_idx)
    return find_backdoor_paths(graph, x_idx, y_idx; kwargs...)
end

"""
    CausalDynamics.identify(state::DAGState, query::CausalQuery; missingness=nothing) -> IdentificationResult
    CausalDynamics.identify(state::DAGState; missingness=nothing) -> IdentificationResult

Name-first causal identification on a [`DAGState`](@ref). When `query` is omitted,
builds a `TotalEffectQuery` from the state's `exposure` and `outcome` query roles.

With `↔` arcs or `latent` nodes:

- total effects use a measured backdoor set, or else the Shpitser–Pearl ID algorithm
  (`strategy = :shpitser_pearl_id`, empty `adjustment`: the estimand is not an adjustment
  formula);
- policy queries require a measured backdoor set;
- front-door and instrumental-variable queries require measured, named mediators or an
  instrument;
- proximal queries require every latent node in the query and no `↔` arcs;
- other query types throw `ArgumentError`.
"""
function CausalDynamics.identify(state::DAGState, query::CausalQuery; missingness = nothing)
    _has_unmeasured(state) && return _identify_unmeasured(state, query; missingness)
    graph, labels, _id_to_idx = _state_bundle(state)
    return CausalDynamics.identify(
        graph, query;
        node_names = _state_node_names(labels),
        missingness = missingness,
    )
end

function CausalDynamics.identify(state::DAGState; missingness = nothing)
    graph, labels, id_to_idx = _state_bundle(state)
    xi, yi = _query_exposure_outcome(state, id_to_idx)
    query = TotalEffectQuery(Symbol(labels[xi]), Symbol(labels[yi]))
    _has_unmeasured(state) && return _identify_unmeasured(state, query; missingness)
    return CausalDynamics.identify(
        graph, query;
        node_names = _state_node_names(labels),
        missingness = missingness,
    )
end

"""
    CausalDynamics.certify_selection(state::DAGState, spec::SelectionSpec; treatment=nothing, outcome=nothing, adjustment=Symbol[])
    CausalDynamics.certify_selection(state::DAGState, treatment::Symbol, outcome::Symbol, selection; adjustment=Symbol[])

Check selection recoverability on a [`DAGState`](@ref). When `treatment` / `outcome`
are omitted in the `SelectionSpec` form, uses the state's `exposure` / `outcome` roles.
"""
function CausalDynamics.certify_selection(
    state::DAGState,
    spec::SelectionSpec;
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
    adjustment::AbstractVector{Symbol} = Symbol[],
)
    (; graph, names, labels, id_to_idx) = _identification_inputs(state)
    t, y = _resolve_state_treatment_outcome(state, labels, id_to_idx, treatment, outcome)
    return CausalDynamics.certify_selection(
        graph, names, t, y, spec;
        adjustment = adjustment,
    )
end

function CausalDynamics.certify_selection(
    state::DAGState,
    treatment::Symbol,
    outcome::Symbol,
    selection::Union{AbstractVector{Symbol}, SelectionSpec, Symbol, MissingnessSpec};
    kwargs...,
)
    (; graph, names) = _identification_inputs(state)
    return CausalDynamics.certify_selection(
        graph, names, treatment, outcome, selection;
        kwargs...,
    )
end

"""
    CausalDynamics.find_selection_adjustment(state::DAGState, spec::SelectionSpec; treatment=nothing, outcome=nothing, forbidden=Symbol[])
    CausalDynamics.find_selection_adjustment(state::DAGState, treatment::Symbol, outcome::Symbol, selection; forbidden=Symbol[])

Search for a joint backdoor and selection adjustment set on a [`DAGState`](@ref).
"""
function CausalDynamics.find_selection_adjustment(
    state::DAGState,
    spec::SelectionSpec;
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
    forbidden::AbstractVector{Symbol} = Symbol[],
)
    (; graph, names, labels, id_to_idx) = _identification_inputs(state)
    t, y = _resolve_state_treatment_outcome(state, labels, id_to_idx, treatment, outcome)
    return CausalDynamics.find_selection_adjustment(
        graph, names, t, y, spec;
        forbidden = forbidden,
    )
end

function CausalDynamics.find_selection_adjustment(
    state::DAGState,
    treatment::Symbol,
    outcome::Symbol,
    selection::Union{AbstractVector{Symbol}, SelectionSpec, Symbol};
    kwargs...,
)
    (; graph, names) = _identification_inputs(state)
    return CausalDynamics.find_selection_adjustment(
        graph, names, treatment, outcome, selection;
        kwargs...,
    )
end

"""
    CausalDynamics.certify_missingness(state::DAGState, spec::MissingnessSpec; treatment=nothing, outcome=nothing)

Verify a [`MissingnessSpec`](@ref) against a [`DAGState`](@ref), defaulting `treatment`
and `outcome` to the state's `exposure` and `outcome` query roles when uniquely set.
"""
function CausalDynamics.certify_missingness(
    state::DAGState,
    spec::MissingnessSpec;
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
)
    _has_unmeasured(state) &&
        _require_observed(state, spec.conditioning_set, "Conditioning variable")
    (; graph, names, labels, id_to_idx) = _identification_inputs(state)
    t, y = _resolve_state_treatment_outcome(
        state, labels, id_to_idx, treatment, outcome;
        require = false,
    )
    return CausalDynamics.certify_missingness(
        spec;
        graph = graph,
        node_names = names,
        treatment = t,
        outcome = y,
    )
end

"""
    CausalDynamics.find_path_mediators(state::DAGState, treatment::Symbol, outcome::Symbol) -> Set{Symbol}
"""
function CausalDynamics.find_path_mediators(state::DAGState, treatment::Symbol, outcome::Symbol)
    graph, labels, _id_to_idx = _state_bundle(state)
    return CausalDynamics.find_path_mediators(
        graph, treatment, outcome;
        node_names = _state_node_names(labels),
    )
end

"""
    CausalDynamics.find_minimal_mediator_sets(state::DAGState, treatment::Symbol, outcome::Symbol; max_candidates=20) -> MinimalMediatorSets{Symbol}
"""
function CausalDynamics.find_minimal_mediator_sets(
    state::DAGState,
    treatment::Symbol,
    outcome::Symbol;
    max_candidates::Int = 20,
)
    graph, labels, _id_to_idx = _state_bundle(state)
    return CausalDynamics.find_minimal_mediator_sets(
        graph, treatment, outcome;
        node_names = _state_node_names(labels),
        max_candidates = max_candidates,
    )
end

function CausalDynamics.infer_backdoor_effect(
    state::DAGState,
    data,
    X::Symbol,
    Y::Symbol;
    kwargs...,
)
    _reject_unmeasured(state, "infer_backdoor_effect")
    graph, labels, id_to_idx = _state_bundle(state)
    xi = _resolve_state_node(id_to_idx, X)
    yi = _resolve_state_node(id_to_idx, Y)
    return CausalDynamics.infer_backdoor_effect(
        graph, data, xi, yi;
        node_names = _state_node_names(labels),
        kwargs...,
    )
end

function CausalDynamics.infer_backdoor_effect(state::DAGState, data; kwargs...)
    _reject_unmeasured(state, "infer_backdoor_effect")
    graph, labels, id_to_idx = _state_bundle(state)
    xi, yi = _query_exposure_outcome(state, id_to_idx)
    return CausalDynamics.infer_backdoor_effect(
        graph, data, xi, yi;
        node_names = _state_node_names(labels),
        kwargs...,
    )
end

"""
    DAGMakie.dagplot_dsep(state::DAGState, x::Symbol, y::Symbol, z=(); kwargs...)
"""
function DAGMakie.dagplot_dsep(state::DAGState, x::Symbol, y::Symbol, z = (); kwargs...)
    _reject_bidirected(state, "dagplot_dsep")
    graph, labels, id_to_idx = _state_bundle(state)
    xi = _resolve_state_node(id_to_idx, x)
    yi = _resolve_state_node(id_to_idx, y)
    zset = _resolve_state_set(id_to_idx, z)
    return dagplot_dsep(
        graph, xi, yi, zset;
        separated = d_separated(graph, Set{Int}((xi,)), Set{Int}((yi,)), zset),
        labels = labels,
        kwargs...,
    )
end

"""
    _dagplot_backdoor_resolved(state, x, y, adjustment; kwargs...)

Draw the backdoor figure, computing a measured adjustment set when none is supplied.
Throw when latent nodes leave no measured set, rather than drawing an empty one.
"""
function _dagplot_backdoor_resolved(
    state::DAGState,
    x::Symbol,
    y::Symbol,
    adjustment;
    kwargs...,
)
    _reject_bidirected(state, "dagplot_backdoor")
    graph, labels, id_to_idx = _state_bundle(state)
    xi = _resolve_state_node(id_to_idx, x)
    yi = _resolve_state_node(id_to_idx, y)
    adj_idx = if adjustment !== nothing
        _require_observed(state, adjustment isa Symbol ? adjustment : collect(adjustment), "Adjustment variable")
        _resolve_state_set(id_to_idx, adjustment)
    elseif _has_unmeasured(state)
        measured = _observed_adjustment(state, x, y)
        measured === nothing && throw(ArgumentError(
            "No measured backdoor adjustment set exists for $x → $y.",
        ))
        _resolve_state_set(id_to_idx, measured)
    else
        adj = backdoor_adjustment_set(graph, xi, yi)
        adj === nothing ? Set{Int}() : Set{Int}(adj)
    end
    return dagplot_backdoor(graph, xi, yi; adjustment = adj_idx, labels = labels, kwargs...)
end

"""
    DAGMakie.dagplot_backdoor(state::DAGState; kwargs...)
    DAGMakie.dagplot_backdoor(state::DAGState, x::Symbol, y::Symbol; kwargs...)
"""
function DAGMakie.dagplot_backdoor(state::DAGState, x::Symbol, y::Symbol; adjustment = nothing, kwargs...)
    return _dagplot_backdoor_resolved(state, x, y, adjustment; kwargs...)
end

function DAGMakie.dagplot_backdoor(state::DAGState; adjustment = nothing, kwargs...)
    _graph, labels, id_to_idx = _state_bundle(state)
    xi, yi = _query_exposure_outcome(state, id_to_idx)
    return _dagplot_backdoor_resolved(
        state, Symbol(labels[xi]), Symbol(labels[yi]), adjustment; kwargs...,
    )
end

"""
    DAGMakie.dagplot_time_indexed(state::DAGState, n_variables, n_times; kwargs...)

Plot an authored time-unrolled [`DAGState`](@ref). `exposure` / `outcome` may be
`Symbol`s (resolved via node labels) or integer indices.
"""
function DAGMakie.dagplot_time_indexed(
    state::DAGState,
    n_variables::Integer,
    n_times::Integer;
    exposure = nothing,
    outcome = nothing,
    kwargs...,
)
    graph, labels, id_to_idx = _state_bundle(state)
    exp_idx = exposure isa Symbol ? _resolve_state_node(id_to_idx, exposure) : exposure
    out_idx = outcome isa Symbol ? _resolve_state_node(id_to_idx, outcome) : outcome
    return dagplot_time_indexed(
        graph, n_variables, n_times;
        labels = labels,
        exposure = exp_idx,
        outcome = out_idx,
        kwargs...,
    )
end

if isdefined(CausalDynamics, :PathGraph) && isdefined(DAGMakie, :dagplot_path_graph)
    DAGMakie.dagplot(pg::CausalDynamics.PathGraph; kwargs...) = DAGMakie.dagplot_path_graph(pg; kwargs...)
end

function _dagplot_reduced(
    g::Union{CausalGraph, TemporalUnrolling};
    keep = nothing,
    groups = nothing,
    query = nothing,
    allow_cycles::Bool = false,
    transitive_reduction::Bool = false,
    kwargs...,
)
    if query !== nothing && keep !== nothing
        throw(ArgumentError("Specify at most one of `query` or `keep`"))
    end

    cur = g
    if query !== nothing
        cur = latent_project(cur, query)
    elseif keep !== nothing
        cur = latent_project(cur, keep)
    elseif cur isa TemporalUnrolling
        cur = CausalDynamics._unrolling_to_causal_graph(cur)
    end

    plot_graph = cur.graph
    gn = get_node_names(cur)
    names_vec = Symbol[get(gn, i, Symbol(:v, i)) for i in 1:nv(cur)]
    bidir = bidirected_edges(cur)
    is_acyclic = true

    if groups !== nothing
        contracted = contract_groups(cur, groups; allow_cycles = allow_cycles)
        if contracted isa CausalGraph
            cur = contracted
            plot_graph = cur.graph
            gn = get_node_names(cur)
            names_vec = Symbol[get(gn, i, Symbol(:v, i)) for i in 1:nv(cur)]
            bidir = bidirected_edges(cur)
        else
            plot_graph = contracted.graph
            names_vec = contracted.names
            bidir = contracted.bidirected
            is_acyclic = contracted.is_acyclic
        end
    end

    if transitive_reduction
        is_acyclic || throw(ArgumentError(
            "transitive_reduction requires an acyclic graph; contracted quotient contains cycles",
        ))
        cur = CausalDynamics.transitive_reduction(cur)
        plot_graph = cur.graph
        gn = get_node_names(cur)
        names_vec = Symbol[get(gn, i, Symbol(:v, i)) for i in 1:nv(cur)]
        bidir = bidirected_edges(cur)
    end

    display_graph = isempty(bidir) ? plot_graph : DAGMakie.MixedGraph(plot_graph, bidir)

    kw_dict = Dict{Symbol, Any}(kwargs)
    caller_subtitle = pop!(kw_dict, :subtitle, nothing)
    if !haskey(kw_dict, :labels) && !haskey(kw_dict, :nlabels)
        kw_dict[:labels] = String.(names_vec)
    end

    fig, ax, p = DAGMakie.dagplot(display_graph; kw_dict...)
    if transitive_reduction
        ax.subtitle = caller_subtitle === nothing ?
            "Visual-only transitive reduction (NOT causally equivalent)" :
            caller_subtitle
    elseif caller_subtitle !== nothing
        ax.subtitle = caller_subtitle
    end
    return fig, ax, p
end

@static if isdefined(DAGMakie, :dagplot_reduced)
"""
    DAGMakie.dagplot_reduced(g::Union{CausalGraph, TemporalUnrolling}; keep=nothing, groups=nothing, query=nothing, allow_cycles=false, transitive_reduction=false, kwargs...)

Apply [`query_keep_set`](@ref) / [`latent_project`](@ref) /
[`contract_groups`](@ref) / [`CausalDynamics.transitive_reduction`](@ref) in
sequence, convert to a `DAGMakie.MixedGraph` (or `DiGraph` when no bidirected
edges remain), and render with `DAGMakie.dagplot`. Adds an explicit visual-only
subtitle warning when `transitive_reduction == true`.
"""
function DAGMakie.dagplot_reduced(
    g::Union{CausalGraph, TemporalUnrolling};
    keep = nothing,
    groups = nothing,
    query = nothing,
    allow_cycles::Bool = false,
    transitive_reduction::Bool = false,
    kwargs...,
)
    return _dagplot_reduced(
        g;
        keep = keep,
        groups = groups,
        query = query,
        allow_cycles = allow_cycles,
        transitive_reduction = transitive_reduction,
        kwargs...,
    )
end
end

include("dagstate_unmeasured.jl")

end # module
