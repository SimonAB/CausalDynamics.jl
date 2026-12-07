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
"""
struct SelectionCertificate <: AbstractCausalCertificate
    recoverable::Bool
    status::Symbol
    selection_nodes::Vector{Symbol}
    adjustment_set::Vector{Symbol}
    open_selection_paths::Bool
    note::String
end

function _mutilate_incoming(g::AbstractGraph, target::Int)
    mg = Graphs.DiGraph(Graphs.nv(g))
    for e in Graphs.edges(g)
        dst = Graphs.dst(e)
        dst == target && continue
        Graphs.add_edge!(mg, Graphs.src(e), dst)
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
            "Outcome :$outcome is a selection node; outcome-dependent selection is unrecoverable.",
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
            "Adjustment set contains descendant(s) of treatment :$treatment ($(join(string.(bad_desc), ", "))); post-treatment conditioning is invalid.",
        )
    end

    if treatment in adj_syms || outcome in adj_syms || !isempty(intersect(adj_syms, sel_syms))
        return SelectionCertificate(
            false,
            :selection_biased,
            sel_syms,
            adj_syms,
            true,
            "Adjustment set must not contain treatment, outcome, or selection nodes.",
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
                "No selection nodes specified; selection is trivially recoverable without adjustment.",
            )
        end
        return SelectionCertificate(
            true,
            :recoverable_adjusted,
            sel_syms,
            adj_syms,
            false,
            "No selection nodes specified; selection is recoverable with covariate adjustment.",
        )
    end

    mg = _mutilate_incoming(graph, A_idx)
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
                "Outcome :$outcome is d-separated from selection node(s) $(join(string.(sel_syms), ", ")) given :$treatment in G_bar(:$treatment).",
            )
        end
        return SelectionCertificate(
            true,
            :recoverable_adjusted,
            sel_syms,
            adj_syms,
            false,
            "Outcome :$outcome is d-separated from selection node(s) $(join(string.(sel_syms), ", ")) given (:$treatment, $(join(string.(adj_syms), ", "))) in G_bar(:$treatment).",
        )
    end

    cond_str = isempty(adj_syms) ? ":$treatment" : "(:$treatment, $(join(string.(adj_syms), ", ")))"
    return SelectionCertificate(
        false,
        :selection_biased,
        sel_syms,
        adj_syms,
        true,
        "Open path remains between outcome :$outcome and selection node(s) $(join(string.(sel_syms), ", ")) given $cond_str in G_bar(:$treatment); selection bias present.",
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

function _search_combinations(
    pool::Vector{Int},
    k::Int,
    start::Int,
    buf::Vector{Int},
    predicate::F,
) where {F}
    if length(buf) == k
        return predicate(buf) ? copy(buf) : nothing
    end
    remaining_needed = k - length(buf)
    limit = length(pool) - remaining_needed + 1
    for i in start:limit
        push!(buf, pool[i])
        hit = _search_combinations(pool, k, i + 1, buf, predicate)
        hit !== nothing && return hit
        pop!(buf)
    end
    return nothing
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
    find_selection_adjustment(graph, node_names, treatment, outcome, selection_nodes; forbidden=Symbol[]) -> Union{Nothing, Vector{Symbol}}

Search for a valid non-descendant covariate set ``Z`` (disjoint from `forbidden`
and unobserved/unnamed nodes) that satisfies both the backdoor criterion for
`(treatment, outcome)` in `graph` and selection recoverability
``Y \\perp\\!\\!\\!\\perp S \\mid (A, Z)`` in ``G_{\\overline{A}}``.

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

    mg = _mutilate_incoming(graph, A_idx)
    S_check = Int[s for s in S_idx if s != A_idx]
    pred = z -> _is_valid_selection_and_backdoor(graph, mg, A_idx, Y_idx, S_check, z)

    if pred(Int[])
        return Symbol[]
    end

    anc = get_ancestors(graph, vcat([A_idx, Y_idx], S_idx))
    rel = Int[v for v in candidates if v in anc]

    if length(rel) <= 14
        buf = Int[]
        for k in 1:length(rel)
            hit = _search_combinations(rel, k, 1, buf, pred)
            if hit !== nothing
                return Symbol[names[v] for v in sort!(hit)]
            end
        end
        return nothing
    end

    # Larger graphs: check small subsets first, then backdoor / Markov-parent heuristics
    buf = Int[]
    for k in 1:min(3, length(rel))
        hit = _search_combinations(rel, k, 1, buf, pred)
        if hit !== nothing
            return Symbol[names[v] for v in sort!(hit)]
        end
    end

    cand_set = Set{Int}(candidates)
    bd = backdoor_adjustment_set(graph, A_idx, Y_idx)
    bd_obs = bd !== nothing && all(v -> v in cand_set, bd) ? sort!(collect(bd)) : Int[]
    pa_S = sort!(collect(intersect(get_parents(graph, S_set), Set(rel))))
    pa_Y = sort!(collect(intersect(get_parents(graph, Y_idx), Set(rel))))

    for trial in (
        bd_obs,
        unique(vcat(bd_obs, pa_S)),
        unique(vcat(bd_obs, pa_Y)),
        unique(vcat(bd_obs, pa_S, pa_Y)),
        rel,
    )
        if !isempty(trial) && pred(trial)
            pruned = _greedy_prune_valid(trial, pred)
            return Symbol[names[v] for v in sort!(pruned)]
        end
    end

    return nothing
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
