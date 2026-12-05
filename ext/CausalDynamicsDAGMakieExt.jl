"""
CausalDynamics extension for DAGMakie plotting.

Activated by `using DAGMakie`.
"""
module CausalDynamicsDAGMakieExt

using CausalDynamics: CausalDynamics,
    AbstractGraph,
    GraphSCM,
    Do,
    find_backdoor_paths,
    backdoor_adjustment_set,
    d_separated,
    is_backdoor_adjustable,
    variable_index,
    IdentificationResult,
    TotalEffectQuery,
    MediationQuery,
    TemporalUnrolling,
    temporal_node_label,
    PointwiseSupport,
    PointSupport,
    IntervalSupport,
    FromOnsetSupport,
    GlobalSupport
using DAGMakie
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

"""
    plot_identification_result(g, result; node_names=nothing, kwargs...) -> Figure

Highlight treatment, outcome, adjustment, and mediators from an `IdentificationResult`.
"""
function plot_identification_result(g::AbstractGraph, result::IdentificationResult;
    node_names::Union{Nothing, Dict{Int, Symbol}} = nothing,
    kwargs...
)
    labels = if node_names === nothing
        [string(i) for i in 1:nv(g)]
    else
        [string(get(node_names, i, i)) for i in 1:nv(g)]
    end

    sym_to_idx = Dict{Symbol, Int}()
    if node_names !== nothing
        for (i, s) in node_names
            sym_to_idx[s] = i
        end
    end

    query = result.query
    treat_idx = outcome_idx = Int[]
    if query isa TotalEffectQuery
        if query.treatment isa Int
            treat_idx = [query.treatment]
        elseif haskey(sym_to_idx, query.treatment)
            treat_idx = [sym_to_idx[query.treatment]]
        end
        if query.outcome isa Int
            outcome_idx = [query.outcome]
        elseif haskey(sym_to_idx, query.outcome)
            outcome_idx = [sym_to_idx[query.outcome]]
        end
    elseif query isa MediationQuery
        if query.treatment isa Symbol && haskey(sym_to_idx, query.treatment)
            treat_idx = [sym_to_idx[query.treatment]]
        end
        if query.outcome isa Symbol && haskey(sym_to_idx, query.outcome)
            outcome_idx = [sym_to_idx[query.outcome]]
        end
    end

    adj_idx = Int[]
    for a in result.adjustment
        if a isa Int
            push!(adj_idx, a)
        elseif a isa Symbol && haskey(sym_to_idx, a)
            push!(adj_idx, sym_to_idx[a])
        end
    end

    med_idx = Int[]
    for m in result.mediators
        m isa Symbol && haskey(sym_to_idx, m) && push!(med_idx, sym_to_idx[m])
    end

    highlight_nodes = unique(vcat(treat_idx, outcome_idx, adj_idx, med_idx))
    title = "ID: $(result.strategy), identifiable=$(result.identifiable)"
    return plot_causal_graph(g;
        node_labels = labels,
        highlight_nodes = Set(highlight_nodes),
        title = title,
        kwargs...,
    )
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

function _resolve_scm_node(scm::GraphSCM, name::Symbol)
    return variable_index(scm, name)
end

function _resolve_scm_set(scm::GraphSCM, names)
    if names isa Symbol
        return Set{Int}([_resolve_scm_node(scm, names)])
    elseif names === nothing || (names isa Tuple && isempty(names)) ||
           (names isa AbstractVector && isempty(names))
        return Set{Int}()
    else
        return Set{Int}(_resolve_scm_node(scm, name) for name in names)
    end
end

function _state_bundle(state::DAGState)
    (; graph, id_to_idx) = derive_graph(state)
    labels = [node_state(state, id).label for id in state.semantics.order]
    return graph, labels, id_to_idx
end

function _resolve_state_node(id_to_idx, name::Symbol)
    id = NodeID(String(name))
    haskey(id_to_idx, id) || throw(ArgumentError("Unknown node $(repr(name)) in DAGState."))
    return id_to_idx[id]
end

function _resolve_state_set(id_to_idx, names)
    if names isa Symbol
        return Set{Int}([_resolve_state_node(id_to_idx, names)])
    elseif names === nothing || (names isa Tuple && isempty(names)) ||
           (names isa AbstractVector && isempty(names))
        return Set{Int}()
    else
        return Set{Int}(_resolve_state_node(id_to_idx, name) for name in names)
    end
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
    xi, yi = _resolve_scm_node(scm, x), _resolve_scm_node(scm, y)
    zset = _resolve_scm_set(scm, z)
    return dagplot_dsep(
        scm.graph, xi, yi, zset;
        separated = d_separated(scm, x, y, z),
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
    xi, yi = _resolve_scm_node(scm, x), _resolve_scm_node(scm, y)
    adj_syms = adjustment === nothing ? backdoor_adjustment_set(scm, x, y) : adjustment
    adj_idx = adj_syms === nothing ? Set{Int}() :
        Set{Int}(_resolve_scm_node(scm, name) for name in adj_syms)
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
    return d_separated(
        graph,
        _resolve_state_set(id_to_idx, X),
        _resolve_state_set(id_to_idx, Y),
        _resolve_state_set(id_to_idx, Z),
    )
end

"""
    CausalDynamics.backdoor_adjustment_set(state::DAGState)
    CausalDynamics.backdoor_adjustment_set(state::DAGState, X::Symbol, Y::Symbol)

When `X`/`Y` are omitted, uses the state's `exposure` / `outcome` query roles.
Returns `Set{Symbol}` (or `nothing`).
"""
function CausalDynamics.backdoor_adjustment_set(state::DAGState, X::Symbol, Y::Symbol)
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
    adj = backdoor_adjustment_set(graph, x_idx, y_idx)
    return _state_name_set(labels, adj)
end

function CausalDynamics.is_backdoor_adjustable(state::DAGState, X::Symbol, Y::Symbol)
    graph, _labels, id_to_idx = _state_bundle(state)
    return is_backdoor_adjustable(
        graph,
        _resolve_state_node(id_to_idx, X),
        _resolve_state_node(id_to_idx, Y),
    )
end

function CausalDynamics.is_backdoor_adjustable(state::DAGState)
    graph, _labels, id_to_idx = _state_bundle(state)
    x_idx, y_idx = _query_exposure_outcome(state, id_to_idx)
    return is_backdoor_adjustable(graph, x_idx, y_idx)
end

function CausalDynamics.find_backdoor_paths(state::DAGState, X::Symbol, Y::Symbol; kwargs...)
    graph, _labels, id_to_idx = _state_bundle(state)
    return find_backdoor_paths(
        graph,
        _resolve_state_node(id_to_idx, X),
        _resolve_state_node(id_to_idx, Y);
        kwargs...,
    )
end

function CausalDynamics.find_backdoor_paths(state::DAGState; kwargs...)
    graph, _labels, id_to_idx = _state_bundle(state)
    x_idx, y_idx = _query_exposure_outcome(state, id_to_idx)
    return find_backdoor_paths(graph, x_idx, y_idx; kwargs...)
end

"""
    DAGMakie.dagplot_dsep(state::DAGState, x::Symbol, y::Symbol, z=(); kwargs...)
"""
function DAGMakie.dagplot_dsep(state::DAGState, x::Symbol, y::Symbol, z = (); kwargs...)
    graph, labels, id_to_idx = _state_bundle(state)
    xi = _resolve_state_node(id_to_idx, x)
    yi = _resolve_state_node(id_to_idx, y)
    zset = _resolve_state_set(id_to_idx, z)
    return dagplot_dsep(
        graph, xi, yi, zset;
        separated = d_separated(state, x, y, z),
        labels = labels,
        kwargs...,
    )
end

"""
    DAGMakie.dagplot_backdoor(state::DAGState; kwargs...)
    DAGMakie.dagplot_backdoor(state::DAGState, x::Symbol, y::Symbol; kwargs...)
"""
function DAGMakie.dagplot_backdoor(state::DAGState, x::Symbol, y::Symbol; adjustment = nothing, kwargs...)
    graph, labels, id_to_idx = _state_bundle(state)
    xi = _resolve_state_node(id_to_idx, x)
    yi = _resolve_state_node(id_to_idx, y)
    adj_syms = adjustment === nothing ? backdoor_adjustment_set(state, x, y) : adjustment
    adj_idx = adj_syms === nothing ? Set{Int}() :
        Set{Int}(_resolve_state_node(id_to_idx, name) for name in adj_syms)
    return dagplot_backdoor(graph, xi, yi; adjustment = adj_idx, labels = labels, kwargs...)
end

function DAGMakie.dagplot_backdoor(state::DAGState; adjustment = nothing, kwargs...)
    graph, labels, id_to_idx = _state_bundle(state)
    xi, yi = _query_exposure_outcome(state, id_to_idx)
    adj_syms = adjustment === nothing ? backdoor_adjustment_set(state) : adjustment
    adj_idx = adj_syms === nothing ? Set{Int}() :
        Set{Int}(_resolve_state_node(id_to_idx, name) for name in adj_syms)
    return dagplot_backdoor(graph, xi, yi; adjustment = adj_idx, labels = labels, kwargs...)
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

end # module
