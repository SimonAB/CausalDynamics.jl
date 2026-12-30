"""Graph-aware selection-node recoverability checks (Bareinboim & Pearl 2012, 2014)."""

const _SELECTION_STATUSES = (
    :recoverable_unadjusted,
    :recoverable_adjusted,
    :selection_biased,
    :missing_nodes,
)

"""
    SelectionSpec(selection_nodes; label="")
    SelectionSpec(selection_node::Symbol; label="")

Structural specification of sample-selection indicators ``S``.

# Fields
- `selection_nodes::Vector{Symbol}`: selection indicator node names in the DAG
- `label::String`: optional descriptive label
"""
struct SelectionSpec
    selection_nodes::Vector{Symbol}
    label::String
end

function SelectionSpec(
    selection_nodes::AbstractVector{Symbol};
    label::AbstractString = "",
)
    return SelectionSpec(collect(Symbol, selection_nodes), String(label))
end

function SelectionSpec(
    selection_node::Symbol;
    label::AbstractString = "",
)
    return SelectionSpec([selection_node]; label = label)
end

SelectionSpec(spec::MissingnessSpec; label::AbstractString = string(spec.regime)) =
    SelectionSpec(spec.indicators; label = label)

"""
    SelectionCertificate <: AbstractCausalCertificate

Result of [`certify_selection`](@ref) for recoverability of ``P(Y \\mid \\mathrm{do}(A))``
under conditioning on sample-selection nodes ``S``.

# Fields
- `recoverable::Bool`: `true` if ``Y \\perp\\!\\!\\!\\perp S \\mid (A, Z)`` holds in ``G_{\\overline{A}}``
  under valid non-descendant `adjustment_set`
- `status::Symbol`: one of `:recoverable_unadjusted`, `:recoverable_adjusted`,
  `:selection_biased`, or `:missing_nodes`
- `selection_nodes::Vector{Symbol}`: evaluated selection nodes
- `adjustment_set::Vector{Symbol}`: evaluated covariate adjustment set
- `open_selection_paths::Bool`: whether open selection paths remain
- `note::String`: diagnostic summary
- `treatment::Union{Nothing, Symbol}`: treatment variable certified (bound automatically by `certify_selection`)
- `outcome::Union{Nothing, Symbol}`: outcome variable certified (bound automatically by `certify_selection`)
"""
struct SelectionCertificate <: AbstractCausalCertificate
    recoverable::Bool
    status::Symbol
    selection_nodes::Vector{Symbol}
    adjustment_set::Vector{Symbol}
    open_selection_paths::Bool
    note::String
    treatment::Union{Nothing, Symbol}
    outcome::Union{Nothing, Symbol}
end

SelectionCertificate(
    recoverable::Bool,
    status::Symbol,
    selection_nodes::Vector{Symbol},
    adjustment_set::Vector{Symbol},
    open_selection_paths::Bool,
    note::String;
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
) = SelectionCertificate(
    recoverable, status, selection_nodes, adjustment_set, open_selection_paths, note,
    treatment, outcome,
)

function _mutilate_incoming(g::AbstractGraph, target::Int)
    mg = Graphs.DiGraph(Graphs.nv(g))
    for e in Graphs.edges(g)
        dst = Graphs.dst(e)
        dst == target && continue
        Graphs.add_edge!(mg, Graphs.src(e), dst)
    end
    return mg
end

# Expand each MAG bidirected arc to its own latent common parent. Keep original
# vertices at their indices so symbolic resolutions and adjustment candidates
# continue to refer only to observed graph vertices.
function _selection_dag(graph::AbstractGraph)
    graph isa CausalGraph || return graph
    arcs = bidirected_edges(graph)
    isempty(arcs) && return graph.graph
    expanded = Graphs.DiGraph(Graphs.nv(graph) + length(arcs))
    for edge in Graphs.edges(graph.graph)
        Graphs.add_edge!(expanded, Graphs.src(edge), Graphs.dst(edge))
    end
    for (i, (a, b)) in enumerate(arcs)
        latent = Graphs.nv(graph) + i
        Graphs.add_edge!(expanded, latent, a)
        Graphs.add_edge!(expanded, latent, b)
    end
    return expanded
end

function _mutilate_outgoing(g::AbstractGraph, source::Int)
    mg = Graphs.DiGraph(Graphs.nv(g))
    for e in Graphs.edges(g)
        src = Graphs.src(e)
        src == source && continue
        Graphs.add_edge!(mg, src, Graphs.dst(e))
    end
    return mg
end

_resolve_selection_names(graph::AbstractGraph, node_names) =
    _resolve_node_names(graph, node_names)

function _missing_graph_symbols(
    sym_to_idx::Dict{Symbol, Int},
    syms::AbstractVector{Symbol},
)
    missing_syms = Symbol[]
    seen = Set{Symbol}()
    for s in syms
        if !haskey(sym_to_idx, s) && !(s in seen)
            push!(missing_syms, s)
            push!(seen, s)
        end
    end
    return missing_syms
end

"""
    certify_selection(graph, node_names, treatment, outcome, selection_nodes; adjustment=Symbol[]) -> SelectionCertificate

Check Bareinboim & Pearl (2012, 2014) selection recoverability: whether
``Y \\perp\\!\\!\\!\\perp S \\mid (A, Z)`` holds in the mutilated graph ``G_{\\overline{A}}``
(all incoming edges to `treatment` removed) with non-descendant covariates `adjustment`.

Returns a [`SelectionCertificate`](@ref) with `status` in
`(:recoverable_unadjusted, :recoverable_adjusted, :selection_biased, :missing_nodes)`.
"""
function certify_selection(
    graph::AbstractGraph,
    node_names,
    treatment::Symbol,
    outcome::Symbol,
    selection_nodes::AbstractVector{Symbol};
    adjustment::AbstractVector{Symbol} = Symbol[],
)
    sel_syms = collect(Symbol, selection_nodes)
    adj_syms = unique(collect(Symbol, adjustment))

    names = _resolve_selection_names(graph, node_names)
    if names === nothing
        return SelectionCertificate(
            false,
            :missing_nodes,
            sel_syms,
            adj_syms,
            false,
            "node_names must be provided to resolve symbolic treatment, outcome, and selection nodes",
        )
    end

    sym_to_idx = Dict{Symbol, Int}(v => k for (k, v) in names)
    all_syms = vcat(Symbol[treatment, outcome], sel_syms, adj_syms)
    missing_syms = _missing_graph_symbols(sym_to_idx, all_syms)
    if !isempty(missing_syms)
        return SelectionCertificate(
            false,
            :missing_nodes,
            sel_syms,
            adj_syms,
            false,
            "Node(s) missing from graph node_names: $(join(string.(missing_syms), ", "))",
        )
    end

    validate_causal_graph(graph)

    A_idx = sym_to_idx[treatment]
    Y_idx = sym_to_idx[outcome]
    S_idx = Int[sym_to_idx[s] for s in sel_syms]
    Z_idx = Int[sym_to_idx[z] for z in adj_syms]

    if Y_idx in S_idx
        return SelectionCertificate(
            false,
            :selection_biased,
            sel_syms,
            adj_syms,
            true,
            "Outcome :$outcome is a selection node; outcome-dependent selection is unrecoverable.";
            treatment, outcome,
        )
    end

    desc_A = get_descendants(graph, A_idx)
    bad_desc = Symbol[z for (z, zi) in zip(adj_syms, Z_idx) if zi in desc_A]
    if !isempty(bad_desc)
        return SelectionCertificate(
            false,
            :selection_biased,
            sel_syms,
            adj_syms,
            true,
            "Adjustment set contains descendant(s) of treatment :$treatment ($(join(string.(bad_desc), ", "))); post-treatment conditioning is invalid.";
            treatment, outcome,
        )
    end

    if treatment in adj_syms || outcome in adj_syms || !isempty(intersect(adj_syms, sel_syms))
        return SelectionCertificate(
            false,
            :selection_biased,
            sel_syms,
            adj_syms,
            true,
            "Adjustment set must not contain treatment, outcome, or selection nodes.";
            treatment, outcome,
        )
    end

    if isempty(S_idx)
        if isempty(adj_syms)
            return SelectionCertificate(
                true,
                :recoverable_unadjusted,
                sel_syms,
                Symbol[],
                false,
                "No selection nodes specified; selection is trivially recoverable without adjustment.";
                treatment, outcome,
            )
        end
        return SelectionCertificate(
            true,
            :recoverable_adjusted,
            sel_syms,
            adj_syms,
            false,
            "No selection nodes specified; selection is recoverable with covariate adjustment.";
            treatment, outcome,
        )
    end

    expanded = _selection_dag(graph)
    mg = _mutilate_incoming(expanded, A_idx)
    # Selection strictly equal to treatment A is conditionally independent of Y given A.
    S_check = Int[s for s in S_idx if s != A_idx]
    cond = Set{Int}(vcat([A_idx], Z_idx))
    separated = isempty(S_check) ? true : d_separated(mg, Y_idx, Set(S_check), cond)

    if separated
        if isempty(adj_syms)
            return SelectionCertificate(
                true,
                :recoverable_unadjusted,
                sel_syms,
                Symbol[],
                false,
                "Outcome :$outcome is d-separated from selection node(s) $(join(string.(sel_syms), ", ")) given :$treatment in G_bar(:$treatment).";
                treatment, outcome,
            )
        end
        return SelectionCertificate(
            true,
            :recoverable_adjusted,
            sel_syms,
            adj_syms,
            false,
            "Outcome :$outcome is d-separated from selection node(s) $(join(string.(sel_syms), ", ")) given (:$treatment, $(join(string.(adj_syms), ", "))) in G_bar(:$treatment).";
            treatment, outcome,
        )
    end

    cond_str = isempty(adj_syms) ? ":$treatment" : "(:$treatment, $(join(string.(adj_syms), ", ")))"
    return SelectionCertificate(
        false,
        :selection_biased,
        sel_syms,
        adj_syms,
        true,
        "Open path remains between outcome :$outcome and selection node(s) $(join(string.(sel_syms), ", ")) given $cond_str in G_bar(:$treatment); selection bias present.";
        treatment, outcome,
    )
end

certify_selection(
    graph::AbstractGraph,
    node_names,
    treatment::Symbol,
    outcome::Symbol,
    spec::SelectionSpec;
    adjustment::AbstractVector{Symbol} = Symbol[],
) = certify_selection(graph, node_names, treatment, outcome, spec.selection_nodes; adjustment = adjustment)

certify_selection(
    graph::AbstractGraph,
    node_names,
    treatment::Symbol,
    outcome::Symbol,
    selection_node::Symbol;
    adjustment::AbstractVector{Symbol} = Symbol[],
) = certify_selection(graph, node_names, treatment, outcome, [selection_node]; adjustment = adjustment)

certify_selection(
    graph::AbstractGraph,
    node_names,
    treatment::Symbol,
    outcome::Symbol,
    spec::MissingnessSpec;
    adjustment::AbstractVector{Symbol} = spec.conditioning_set,
) = certify_selection(graph, node_names, treatment, outcome, spec.indicators; adjustment = adjustment)

certify_selection(
    graph::CausalGraph,
    treatment::Symbol,
    outcome::Symbol,
    selection;
    kwargs...,
) = certify_selection(graph, nothing, treatment, outcome, selection; kwargs...)

function _is_valid_selection_and_backdoor(
    graph::AbstractGraph,
    mutilated::AbstractGraph,
    A_idx::Int,
    Y_idx::Int,
    S_check::Vector{Int},
    Z_vec::Vector{Int},
)
    Z_set = Set{Int}(Z_vec)
    is_valid_adjustment_set(graph, A_idx, Y_idx, Z_set) || return false
    isempty(S_check) && return true
    cond = Set{Int}(vcat([A_idx], Z_vec))
    return d_separated(mutilated, Y_idx, Set(S_check), cond)
end

function _greedy_prune_valid(vec::Vector{Int}, predicate::F) where {F}
    cur = copy(vec)
    i = 1
    while i <= length(cur)
        trial = Int[cur[j] for j in eachindex(cur) if j != i]
        if predicate(trial)
            cur = trial
        else
            i += 1
        end
    end
    return cur
end

"""
    _ancestral_closure(g, seeds) -> Set{Int}

Return the union of `seeds` and all ancestors of `seeds` in directed graph `g`.
"""
function _ancestral_closure(g::AbstractGraph, seeds)
    seed_set = Set{Int}(seeds)
    return union(seed_set, get_ancestors(g, seed_set))
end

"""
    _moral_graph(g, active_nodes) -> Vector{Set{Int}}

Construct the undirected moralised subgraph of `g` restricted to `active_nodes`
by adding undirected edges for directed arcs and marrying co-parents of each child.
"""
function _moral_graph(g::AbstractGraph, active_nodes::Set{Int})
    n = Graphs.nv(g)
    adj = [Set{Int}() for _ in 1:n]
    for v in active_nodes
        ps = Int[p for p in Graphs.inneighbors(g, v) if p in active_nodes]
        for p in ps
            push!(adj[p], v)
            push!(adj[v], p)
        end
        np = length(ps)
        for i in 1:(np - 1)
            pi = ps[i]
            for j in (i + 1):np
                pj = ps[j]
                push!(adj[pi], pj)
                push!(adj[pj], pi)
            end
        end
    end
    return adj
end

"""
    _moral_separated(adj, sources, targets, sep) -> Bool

Test in ``O(|V| + |E|)`` whether `sep` separates `sources` from `targets` in
the undirected moral graph `adj`.
"""
function _moral_separated(
    adj::Vector{Set{Int}},
    sources,
    targets,
    sep::AbstractSet{Int},
)
    target_set = Set{Int}(targets)
    visited = falses(length(adj))
    queue = Int[]
    for s in sources
        s in sep && continue
        s in target_set && return false
        if !visited[s]
            visited[s] = true
            push!(queue, s)
        end
    end
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        for w in adj[u]
            (w in sep || visited[w]) && continue
            w in target_set && return false
            visited[w] = true
            push!(queue, w)
        end
    end
    return true
end

"""
    _find_minimal_moral_separator(g, sources, targets, allowed, required=Set{Int}()) -> Union{Nothing, Vector{Int}}

Polynomial-time constructive separator search on the ancestral moral graph of
`sources ∪ targets ∪ required` in `g`, following van der Zander, Liśkiewicz &
Textor (2019, DOI `10.1016/j.artint.2018.12.006`). Tests whether `allowed ∪ required`
separates `sources` and `targets` in the moralised ancestral graph and greedily
prunes redundant vertices from `allowed` in ``O(|I|(|V| + |E|))``.
"""
function _find_minimal_moral_separator(
    g::AbstractGraph,
    sources,
    targets,
    allowed::Vector{Int},
    required::AbstractSet{Int} = Set{Int}(),
)
    seeds = union(Set{Int}(sources), Set{Int}(targets), required)
    anc = _ancestral_closure(g, seeds)
    moral = _moral_graph(g, anc)
    cand = Int[v for v in allowed if v in anc && !(v in required)]
    sep = union(Set{Int}(cand), required)
    _moral_separated(moral, sources, targets, sep) || return nothing

    for v in cand
        delete!(sep, v)
        if !_moral_separated(moral, sources, targets, sep)
            push!(sep, v)
        end
    end
    return Int[v for v in cand if v in sep]
end

"""
    _find_selection_adjustment_indices(graph, A_idx, Y_idx, S_idx, candidates) -> Union{Nothing, Vector{Int}}

Find an inclusion-minimal subset of `candidates` satisfying both backdoor
adjustment for `(A_idx, Y_idx)` in `graph` and selection recoverability
``Y \\perp\\!\\!\\!\\perp S \\mid (A, Z)`` in ``G_{\\overline{A}}`` using
polynomial-time ancestral moral-graph separation.
"""
function _find_selection_adjustment_indices(
    graph::AbstractGraph,
    A_idx::Int,
    Y_idx::Int,
    S_idx::AbstractVector{Int},
    candidates::Vector{Int},
)
    A_idx == Y_idx && return nothing
    Y_idx in S_idx && return nothing

    mg = _mutilate_incoming(graph, A_idx)
    S_check = Int[s for s in S_idx if s != A_idx]
    pred = z -> _is_valid_selection_and_backdoor(graph, mg, A_idx, Y_idx, S_check, z)

    pred(Int[]) && return Int[]

    g_bd = _mutilate_outgoing(graph, A_idx)
    z_bd = _find_minimal_moral_separator(g_bd, [A_idx], [Y_idx], candidates, Set{Int}())
    z_bd === nothing && return nothing
    if isempty(S_check)
        pred(z_bd) && return sort!(z_bd)
        return nothing
    end

    z_sel = _find_minimal_moral_separator(mg, [Y_idx], S_check, candidates, Set([A_idx]))
    z_sel === nothing && return nothing

    z_union = sort!(unique(vcat(z_bd, z_sel)))
    if pred(z_union)
        return sort!(_greedy_prune_valid(z_union, pred))
    end

    # If independent separators open a collider in the dual graph, enforce each as required R
    z_bd_given_sel = _find_minimal_moral_separator(
        g_bd, [A_idx], [Y_idx], candidates, Set{Int}(z_sel),
    )
    if z_bd_given_sel !== nothing
        trial = sort!(unique(vcat(z_sel, z_bd_given_sel)))
        pred(trial) && return sort!(_greedy_prune_valid(trial, pred))
    end

    z_sel_given_bd = _find_minimal_moral_separator(
        mg, [Y_idx], S_check, candidates, union(Set([A_idx]), Set{Int}(z_bd)),
    )
    if z_sel_given_bd !== nothing
        trial = sort!(unique(vcat(z_bd, z_sel_given_bd)))
        pred(trial) && return sort!(_greedy_prune_valid(trial, pred))
    end

    anc_all = union(
        _ancestral_closure(g_bd, [A_idx, Y_idx]),
        _ancestral_closure(mg, vcat([A_idx, Y_idx], S_check)),
    )
    rel_all = Int[v for v in candidates if v in anc_all]
    if !isempty(rel_all) && pred(rel_all)
        return sort!(_greedy_prune_valid(rel_all, pred))
    end

    return nothing
end

"""
    find_selection_adjustment(graph, node_names, treatment, outcome, selection_nodes; forbidden=Symbol[]) -> Union{Nothing, Vector{Symbol}}

Search for a valid non-descendant covariate set ``Z`` (disjoint from `forbidden`
and unobserved/unnamed nodes) that satisfies both the backdoor criterion for
`(treatment, outcome)` in `graph` and selection recoverability
``Y \\perp\\!\\!\\!\\perp S \\mid (A, Z)`` in ``G_{\\overline{A}}``, using
polynomial-time ancestral moral-graph separator search (van der Zander,
Liśkiewicz & Textor 2019).

Returns a `Vector{Symbol}` (possibly empty when no covariates are needed) or
`nothing` if no valid adjustment set exists.
"""
function find_selection_adjustment(
    graph::AbstractGraph,
    node_names,
    treatment::Symbol,
    outcome::Symbol,
    selection_nodes::AbstractVector{Symbol};
    forbidden::AbstractVector{Symbol} = Symbol[],
)
    names = _resolve_selection_names(graph, node_names)
    names === nothing && return nothing

    sym_to_idx = Dict{Symbol, Int}(v => k for (k, v) in names)
    sel_syms = collect(Symbol, selection_nodes)
    missing_syms = _missing_graph_symbols(sym_to_idx, vcat(Symbol[treatment, outcome], sel_syms))
    isempty(missing_syms) || return nothing

    validate_causal_graph(graph)

    A_idx = sym_to_idx[treatment]
    Y_idx = sym_to_idx[outcome]
    A_idx == Y_idx && return nothing
    S_idx = Int[sym_to_idx[s] for s in sel_syms]
    Y_idx in S_idx && return nothing

    desc_A = get_descendants(graph, A_idx)
    S_set = Set{Int}(S_idx)
    forb_idx = Set{Int}(sym_to_idx[f] for f in forbidden if haskey(sym_to_idx, f))

    candidates = Int[
        v for v in 1:Graphs.nv(graph)
        if haskey(names, v) &&
           v != A_idx && v != Y_idx &&
           !(v in S_set) &&
           !(v in forb_idx) &&
           !(v in desc_A)
    ]

    found = _find_selection_adjustment_indices(_selection_dag(graph), A_idx, Y_idx, S_idx, candidates)
    found === nothing && return nothing
    return Symbol[names[v] for v in found]
end

find_selection_adjustment(
    graph::AbstractGraph,
    node_names,
    treatment::Symbol,
    outcome::Symbol,
    spec::SelectionSpec;
    forbidden::AbstractVector{Symbol} = Symbol[],
) = find_selection_adjustment(graph, node_names, treatment, outcome, spec.selection_nodes; forbidden = forbidden)

find_selection_adjustment(
    graph::AbstractGraph,
    node_names,
    treatment::Symbol,
    outcome::Symbol,
    selection_node::Symbol;
    forbidden::AbstractVector{Symbol} = Symbol[],
) = find_selection_adjustment(graph, node_names, treatment, outcome, [selection_node]; forbidden = forbidden)

find_selection_adjustment(
    graph::CausalGraph,
    treatment::Symbol,
    outcome::Symbol,
    selection;
    kwargs...,
) = find_selection_adjustment(graph, nothing, treatment, outcome, selection; kwargs...)

function _temporal_node_names(u::TemporalUnrolling)::Dict{Int, Symbol}
    return Dict{Int, Symbol}(
        i => Symbol(temporal_node_label(u, i))
        for i in eachindex(u.index_node)
    )
end

_resolve_temporal_symbol(::TemporalUnrolling, node::Symbol)::Symbol = node
_resolve_temporal_symbol(::TemporalUnrolling, node::Tuple{Symbol, Nothing})::Symbol = node[1]

function _resolve_temporal_symbol(u::TemporalUnrolling, node::Tuple{Symbol, Integer})::Symbol
    var, t_raw = node
    t = Int(t_raw)
    if haskey(u.node_index, (var, t))
        return Symbol(temporal_node_label(u, u.node_index[(var, t)]))
    end
    if haskey(u.node_index, (var, nothing))
        descriptor = _temporal_node_spec(u.spec, var)
        if 0 <= t <= u.T && _active_at(descriptor, t)
            return Symbol(temporal_node_label(u, u.node_index[(var, nothing)]))
        end
    end
    return Symbol(var, "[", t, "]")
end

function _resolve_temporal_symbol(::TemporalUnrolling, node)
    throw(ArgumentError(
        "TemporalUnrolling node must be a Symbol or (Symbol, Int) tuple; got $(typeof(node))",
    ))
end

_resolve_temporal_node_list(u::TemporalUnrolling, node::Symbol) =
    Symbol[_resolve_temporal_symbol(u, node)]
_resolve_temporal_node_list(u::TemporalUnrolling, node::Tuple{Symbol, Integer}) =
    Symbol[_resolve_temporal_symbol(u, node)]
_resolve_temporal_node_list(u::TemporalUnrolling, node::Tuple{Symbol, Nothing}) =
    Symbol[_resolve_temporal_symbol(u, node)]
_resolve_temporal_node_list(u::TemporalUnrolling, spec::SelectionSpec) =
    Symbol[_resolve_temporal_symbol(u, s) for s in spec.selection_nodes]
_resolve_temporal_node_list(u::TemporalUnrolling, nodes::Union{AbstractVector, AbstractSet, Tuple}) =
    Symbol[_resolve_temporal_symbol(u, s) for s in nodes]

"""
    certify_selection(u::TemporalUnrolling, treatment, outcome, selection; adjustment=Symbol[]) -> SelectionCertificate

Resolve `(Symbol, Int)` tuples, `Symbol`s (matching single/enduring nodes or
unrolled labels), or [`SelectionSpec`](@ref) / [`MissingnessSpec`](@ref) on
`u::TemporalUnrolling` to node names of `u.graph` and delegate to
[`certify_selection`](@ref).
"""
function certify_selection(
    u::TemporalUnrolling,
    treatment,
    outcome,
    selection;
    adjustment = Symbol[],
)
    names = _temporal_node_names(u)
    t_sym = _resolve_temporal_symbol(u, treatment)
    y_sym = _resolve_temporal_symbol(u, outcome)
    sel_syms = _resolve_temporal_node_list(u, selection)
    adj_syms = _resolve_temporal_node_list(u, adjustment)
    return certify_selection(u.graph, names, t_sym, y_sym, sel_syms; adjustment = adj_syms)
end

function certify_selection(
    u::TemporalUnrolling,
    treatment,
    outcome,
    spec::MissingnessSpec;
    adjustment = spec.conditioning_set,
)
    names = _temporal_node_names(u)
    t_sym = _resolve_temporal_symbol(u, treatment)
    y_sym = _resolve_temporal_symbol(u, outcome)
    sel_syms = _resolve_temporal_node_list(u, spec.indicators)
    adj_syms = _resolve_temporal_node_list(u, adjustment)
    return certify_selection(u.graph, names, t_sym, y_sym, sel_syms; adjustment = adj_syms)
end

"""
    find_selection_adjustment(u::TemporalUnrolling, treatment, outcome, selection; forbidden=Symbol[]) -> Union{Nothing, Vector{Symbol}}

Resolve `(Symbol, Int)` tuples, `Symbol`s (matching single/enduring nodes or
unrolled labels), or [`SelectionSpec`](@ref) on `u::TemporalUnrolling` to node
names of `u.graph` and delegate to [`find_selection_adjustment`](@ref).
"""
function find_selection_adjustment(
    u::TemporalUnrolling,
    treatment,
    outcome,
    selection;
    forbidden = Symbol[],
)
    names = _temporal_node_names(u)
    t_sym = _resolve_temporal_symbol(u, treatment)
    y_sym = _resolve_temporal_symbol(u, outcome)
    sel_syms = _resolve_temporal_node_list(u, selection)
    forb_syms = _resolve_temporal_node_list(u, forbidden)
    return find_selection_adjustment(u.graph, names, t_sym, y_sym, sel_syms; forbidden = forb_syms)
end

is_certified(c::SelectionCertificate)::Bool = c.recoverable
pch_level(::SelectionCertificate)::Symbol = :L2
stratum_role(::SelectionCertificate)::Symbol = :structural_observable
certificate_status(c::SelectionCertificate)::Symbol = c.status

function certificate_assumptions(c::SelectionCertificate)::Vector{String}
    if c.status === :recoverable_unadjusted
        return String["selection_independent_given_treatment", "correct_graph"]
    elseif c.status === :recoverable_adjusted
        out = String["selection_independent_given_treatment_and_adjustment", "correct_graph"]
        isempty(c.adjustment_set) || push!(
            out, "selection_adjustment_set:" * join(string.(c.adjustment_set), ","),
        )
        return out
    elseif c.status === :selection_biased
        return String["selection_bias_present", "correct_graph"]
    elseif c.status === :missing_nodes
        return String["selection_nodes_not_in_graph"]
    end
    return String[string(c.status)]
end

export SelectionSpec, SelectionCertificate, certify_selection, find_selection_adjustment
