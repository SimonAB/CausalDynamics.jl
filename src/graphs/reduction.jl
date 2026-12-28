"""
Sparse-matrix DAG reduction operators:

- [`latent_project`](@ref): Verma–Pearl (1990) latent projection of a semi-Markovian
  [`CausalGraph`](@ref) or [`TemporalUnrolling`](@ref) onto kept variables.
- [`query_keep_set`](@ref): Minimal query-relevant vertex set for a
  [`TotalEffectQuery`](@ref) or [`TemporalEffectQuery`](@ref).
- [`contract_groups`](@ref): Quotient graph contraction via a sparse membership
  matrix with feedback/cycle detection.
- [`transitive_reduction`](@ref): Visual-only transitive skeleton reduction
  (NOT causally equivalent to the input graph).

# References

- Verma, T., & Pearl, J. (1990). Equivalence and synthesis of causal models.
  *Uncertainty in Artificial Intelligence* (UAI), 255–270.
"""

"""
    _boolean_closure(A::SparseMatrixCSC{Bool, Int}) -> SparseMatrixCSC{Bool, Int}

Compute the exact sparse Boolean reachability matrix including the diagonal.
For a DAG, reverse topological propagation unions each node's descendants into
its parents, avoiding repeated sparse matrix products on long chains.
"""
function _boolean_closure(A::SparseMatrixCSC{Bool, Int})::SparseMatrixCSC{Bool, Int}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Adjacency matrix must be square, got $(size(A))"))
    closure = [BitSet((i,)) for i in 1:n]
    n == 0 && return spzeros(Bool, 0, 0)
    graph = SimpleDiGraph(A)
    is_dag(graph) || throw(ArgumentError("Boolean closure requires a DAG"))
    for v in Iterators.reverse(topological_sort_by_dfs(graph))
        for parent in inneighbors(graph, v)
            union!(closure[parent], closure[v])
        end
    end
    rows = Int[]
    cols = Int[]
    sizehint!(rows, n + ne(graph))
    sizehint!(cols, n + ne(graph))
    for i in 1:n, j in closure[i]
        push!(rows, i)
        push!(cols, j)
    end
    return sparse(rows, cols, trues(length(rows)), n, n)
end

function _bool_sparse(M::AbstractMatrix)::SparseMatrixCSC{Bool, Int}
    S = M isa SparseMatrixCSC ? M : sparse(M)
    I_idx, J_idx, V_val = findnz(S)
    keep_i = Int[]
    keep_j = Int[]
    sizehint!(keep_i, length(I_idx))
    sizehint!(keep_j, length(I_idx))
    for k in eachindex(I_idx)
        if !iszero(V_val[k])
            push!(keep_i, I_idx[k])
            push!(keep_j, J_idx[k])
        end
    end
    return sparse(keep_i, keep_j, trues(length(keep_i)), size(M, 1), size(M, 2))
end

function _bool_offdiag(M::AbstractMatrix)::SparseMatrixCSC{Bool, Int}
    m, n = size(M)
    S = M isa SparseMatrixCSC ? M : sparse(M)
    I_idx, J_idx, V_val = findnz(S)
    keep_i = Int[]
    keep_j = Int[]
    sizehint!(keep_i, length(I_idx))
    sizehint!(keep_j, length(I_idx))
    for k in eachindex(I_idx)
        if I_idx[k] != J_idx[k] && !iszero(V_val[k])
            push!(keep_i, I_idx[k])
            push!(keep_j, J_idx[k])
        end
    end
    return sparse(keep_i, keep_j, trues(length(keep_i)), m, n)
end

function _cg_sparse_matrices(cg::CausalGraph)
    n = Graphs.nv(cg.graph)
    a_i = Int[]
    a_j = Int[]
    sizehint!(a_i, Graphs.ne(cg.graph))
    sizehint!(a_j, Graphs.ne(cg.graph))
    for e in Graphs.edges(cg.graph)
        push!(a_i, Graphs.src(e))
        push!(a_j, Graphs.dst(e))
    end
    A = sparse(a_i, a_j, trues(length(a_i)), n, n)

    bidir = bidirected_edges(cg)
    b_i = Int[]
    b_j = Int[]
    sizehint!(b_i, 2 * length(bidir))
    sizehint!(b_j, 2 * length(bidir))
    for (u, v) in bidir
        push!(b_i, u)
        push!(b_j, v)
        push!(b_i, v)
        push!(b_j, u)
    end
    B = sparse(b_i, b_j, trues(length(b_i)), n, n)
    return A, B
end

function _cg_symbol_map(cg::CausalGraph; require_all_named::Bool = true)
    n = Graphs.nv(cg.graph)
    gn = get_node_names(cg)
    idx_to_sym = Vector{Symbol}(undef, n)
    sym_to_idx = Dict{Symbol, Int}()
    for i in 1:n
        sym = if haskey(gn, i)
            gn[i]
        elseif require_all_named
            throw(ArgumentError(
                "CausalGraph vertex $i has no :name property; all vertices must be named",
            ))
        else
            Symbol(:v, i)
        end
        haskey(sym_to_idx, sym) && throw(ArgumentError(
            "Duplicate node name :$sym on CausalGraph (vertices $(sym_to_idx[sym]) and $i)",
        ))
        idx_to_sym[i] = sym
        sym_to_idx[sym] = i
    end
    return idx_to_sym, sym_to_idx
end

function _unrolling_to_causal_graph(u::TemporalUnrolling)::CausalGraph
    n = Graphs.nv(u.graph)
    cg = CausalGraph(n)
    for e in Graphs.edges(u.graph)
        Graphs.add_edge!(cg, Graphs.src(e), Graphs.dst(e))
    end
    for i in 1:n
        set_node_prop!(cg, i, :name, Symbol(temporal_node_label(u, i)))
    end
    return cg
end

function _build_projected_causal_graph(
    names::AbstractVector{Symbol},
    A_dir::SparseMatrixCSC{Bool, Int},
    B_sym::SparseMatrixCSC{Bool, Int},
)::CausalGraph
    k = length(names)
    cg_out = CausalGraph(k)
    ai, aj, av = findnz(A_dir)
    for idx in eachindex(ai)
        av[idx] && Graphs.add_edge!(cg_out, ai[idx], aj[idx])
    end
    for i in 1:k
        set_node_prop!(cg_out, i, :name, names[i])
    end
    bi, bj, bv = findnz(B_sym)
    for idx in eachindex(bi)
        if bv[idx] && bi[idx] < bj[idx]
            add_bidirected_edge!(cg_out, bi[idx], bj[idx])
        end
    end
    validate_causal_graph(cg_out.graph)
    return cg_out
end

"""
    latent_project(cg::CausalGraph, keep::AbstractVector{Symbol}) -> CausalGraph
    latent_project(u::TemporalUnrolling, keep::AbstractVector) -> CausalGraph
    latent_project(g::Union{CausalGraph, TemporalUnrolling}, query::Union{TotalEffectQuery, TemporalEffectQuery}) -> CausalGraph

Compute the Verma–Pearl (1990) latent projection of an acyclic directed mixed
graph (`CausalGraph` or [`TemporalUnrolling`](@ref)) onto the kept node set
`keep`, marginalising all nodes in ``M = V \\setminus K``.

Directed edges ``A^{\\text{proj}}_{KK}`` preserve directed paths through ``M``
and bidirected edges ``B^{\\text{proj}}_{KK}`` capture latent confounding induced
by marginalising ``M``, preserving d/m-separation and Shpitser–Pearl
nonparametric identifiability on ``K``.

For a [`TemporalUnrolling`](@ref), `keep` accepts `Symbol` node labels (e.g.
`Symbol("A[0]")` or a variable name to keep all its unrolled slices) or
`(Symbol, Int)` tuples. Passing a [`TotalEffectQuery`](@ref) or
[`TemporalEffectQuery`](@ref) computes `keep` automatically via
[`query_keep_set`](@ref).
"""
function latent_project(cg::CausalGraph, keep::AbstractVector{Symbol})::CausalGraph
    validate_causal_graph(cg.graph)
    isempty(keep) && throw(ArgumentError("keep must be non-empty"))
    gn = get_node_names(cg)
    isempty(gn) && throw(ArgumentError(
        "CausalGraph has no node names; set :name properties before calling latent_project",
    ))

    sym_to_idx = Dict{Symbol, Int}()
    for (i, sym) in gn
        haskey(sym_to_idx, sym) && throw(ArgumentError(
            "Duplicate node name :$sym on CausalGraph (vertices $(sym_to_idx[sym]) and $i)",
        ))
        sym_to_idx[sym] = i
    end

    keep_syms = Symbol[]
    seen = Set{Symbol}()
    for s in keep
        if !(s in seen)
            haskey(sym_to_idx, s) || throw(ArgumentError(
                "Node :$s in keep was not found in CausalGraph",
            ))
            push!(seen, s)
            push!(keep_syms, s)
        end
    end

    K = Int[sym_to_idx[s] for s in keep_syms]
    K_set = Set{Int}(K)
    M = Int[i for i in 1:Graphs.nv(cg.graph) if !(i in K_set)]

    A, B = _cg_sparse_matrices(cg)
    A_KK = A[K, K]
    A_KM = A[K, M]
    A_MK = A[M, K]
    A_MM = A[M, M]

    B_KK = B[K, K]
    B_KM = B[K, M]
    B_MK = B[M, K]
    B_MM = B[M, M]

    T_MM = _boolean_closure(A_MM)
    R = _bool_sparse(T_MM * A_MK)
    Rt = sparse(transpose(R))
    m_len = length(M)
    I_M = sparse(1:m_len, 1:m_len, trues(m_len), m_len, m_len)

    A_proj = _bool_offdiag(A_KK + A_KM * R)
    B_proj = _bool_offdiag(B_KK + Rt * (I_M + B_MM) * R + B_KM * R + Rt * B_MK)

    return _build_projected_causal_graph(keep_syms, A_proj, B_proj)
end

function latent_project(u::TemporalUnrolling, keep::AbstractVector)::CausalGraph
    isempty(keep) && throw(ArgumentError("keep must be non-empty"))
    cg = _unrolling_to_causal_graph(u)
    names_map = _temporal_node_names(u)
    known_labels = Set{Symbol}(values(names_map))

    keep_syms = Symbol[]
    for item in keep
        if item isa Tuple{Symbol, Integer} || item isa Tuple{Symbol, Nothing}
            push!(keep_syms, _resolve_temporal_symbol(u, item))
        elseif item isa Symbol
            if item in known_labels
                push!(keep_syms, item)
            elseif any(k -> k[1] === item, u.index_node)
                for (i, (var, _t)) in enumerate(u.index_node)
                    var === item && push!(keep_syms, Symbol(temporal_node_label(u, i)))
                end
            else
                push!(keep_syms, item)
            end
        else
            throw(ArgumentError(
                "Unsupported keep entry $(repr(item)); expected Symbol or (Symbol, Int) tuple",
            ))
        end
    end
    return latent_project(cg, keep_syms)
end

latent_project(cg::CausalGraph, query::TotalEffectQuery)::CausalGraph =
    latent_project(cg, query_keep_set(cg, query))

latent_project(u::TemporalUnrolling, query::TemporalEffectQuery)::CausalGraph =
    latent_project(u, query_keep_set(u, query))

latent_project(u::TemporalUnrolling, query::TotalEffectQuery)::CausalGraph =
    latent_project(_unrolling_to_causal_graph(u), query)

latent_project(::CausalGraph, ::TemporalEffectQuery) =
    throw(ArgumentError("TemporalEffectQuery requires a TemporalUnrolling, got CausalGraph"))

"""
    query_keep_set(cg::CausalGraph, query::TotalEffectQuery) -> Vector{Symbol}
    query_keep_set(u::TemporalUnrolling, query::TemporalEffectQuery) -> Vector{Symbol}

Return the query-focused set of node names to retain when projecting a graph
for `query`:

1. `treatment` and `outcome`
2. any backdoor adjustment nodes returned by [`identify`](@ref)
3. all directed mediators (nodes on directed paths from `treatment` to `outcome`)
4. any nodes adjacent to bidirected edges involving `treatment` or `outcome`
"""
function query_keep_set(cg::CausalGraph, query::TotalEffectQuery)::Vector{Symbol}
    validate_causal_graph(cg.graph)
    _, sym_to_idx = _cg_symbol_map(cg; require_all_named = true)
    names = get_node_names(cg)

    X_idx = query.treatment isa Integer ?
        _node_index(cg, Int(query.treatment)) :
        _node_index(cg, Symbol(query.treatment), names)
    Y_idx = query.outcome isa Integer ?
        _node_index(cg, Int(query.outcome)) :
        _node_index(cg, Symbol(query.outcome), names)

    t_sym = names[X_idx]
    y_sym = names[Y_idx]
    kept = Symbol[t_sym, y_sym]

    res = identify(cg, TotalEffectQuery(t_sym, y_sym); node_names = names)
    if res.identifiable && !isempty(res.adjustment)
        for s in res.adjustment
            s in kept || push!(kept, s)
        end
    end

    med_indices = sort!(collect(nodes_on_directed_paths(cg.graph, X_idx, Y_idx)))
    for m in med_indices
        sym = names[m]
        sym in kept || push!(kept, sym)
    end

    for (u, v) in bidirected_edges(cg)
        if u == X_idx || u == Y_idx
            sym = names[v]
            sym in kept || push!(kept, sym)
        elseif v == X_idx || v == Y_idx
            sym = names[u]
            sym in kept || push!(kept, sym)
        end
    end

    return unique(kept)
end

function query_keep_set(u::TemporalUnrolling, query::TemporalEffectQuery)::Vector{Symbol}
    X_idx = temporal_node(u, query.treatment, query.t_treat)
    Y_idx = temporal_node(u, query.outcome, query.t_outcome)
    t_sym = Symbol(temporal_node_label(u, X_idx))
    y_sym = Symbol(temporal_node_label(u, Y_idx))
    kept = Symbol[t_sym, y_sym]

    res = identify(u, query)
    if res.identifiable
        for node_pair in res.temporal_nodes
            sym = _resolve_temporal_symbol(u, node_pair)
            sym in kept || push!(kept, sym)
        end
    end

    proj_graph = causal_projection(u).graph
    med_indices = sort!(collect(nodes_on_directed_paths(proj_graph, X_idx, Y_idx)))
    for m in med_indices
        sym = Symbol(temporal_node_label(u, m))
        sym in kept || push!(kept, sym)
    end

    return unique(kept)
end

query_keep_set(u::TemporalUnrolling, query::TotalEffectQuery)::Vector{Symbol} =
    query_keep_set(_unrolling_to_causal_graph(u), query)

function _normalize_groups(
    groups,
    idx_to_sym::Vector{Symbol},
    sym_to_idx::Dict{Symbol, Int},
)
    n = length(idx_to_sym)
    assigned = Dict{Int, Symbol}()
    macro_targets = Set{Symbol}()

    if groups isa AbstractDict{Symbol, Symbol}
        for (node_sym, macro_sym) in groups
            haskey(sym_to_idx, node_sym) || throw(ArgumentError(
                "Unknown node :$node_sym in groups",
            ))
            v = sym_to_idx[node_sym]
            assigned[v] = macro_sym
            push!(macro_targets, macro_sym)
        end
    elseif groups isa AbstractVector{<:Pair{Symbol, Symbol}}
        for (node_sym, macro_sym) in groups
            haskey(sym_to_idx, node_sym) || throw(ArgumentError(
                "Unknown node :$node_sym in groups",
            ))
            v = sym_to_idx[node_sym]
            if haskey(assigned, v) && assigned[v] != macro_sym
                throw(ArgumentError(
                    "Node :$node_sym assigned to multiple groups (:$(assigned[v]) and :$macro_sym)",
                ))
            end
            assigned[v] = macro_sym
            push!(macro_targets, macro_sym)
        end
    elseif groups isa AbstractDict{Symbol, <:AbstractVector{Symbol}} ||
           groups isa AbstractVector{<:Pair{Symbol, <:AbstractVector{Symbol}}}
        for (macro_sym, members) in groups
            isempty(members) && throw(ArgumentError(
                "Group :$macro_sym has an empty member list",
            ))
            push!(macro_targets, macro_sym)
            for node_sym in members
                haskey(sym_to_idx, node_sym) || throw(ArgumentError(
                    "Unknown node :$node_sym in group :$macro_sym",
                ))
                v = sym_to_idx[node_sym]
                if haskey(assigned, v) && assigned[v] != macro_sym
                    throw(ArgumentError(
                        "Node :$node_sym assigned to multiple groups (:$(assigned[v]) and :$macro_sym)",
                    ))
                end
                assigned[v] = macro_sym
            end
        end
    else
        throw(ArgumentError(
            "groups must be a Dict{Symbol, Symbol} or Vector{Pair{Symbol, Vector{Symbol}}}; " *
            "got $(typeof(groups))",
        ))
    end

    macro_of = Vector{Symbol}(undef, n)
    for v in 1:n
        if haskey(assigned, v)
            macro_of[v] = assigned[v]
        else
            sym = idx_to_sym[v]
            sym in macro_targets && throw(ArgumentError(
                "Unmapped node :$sym collides with macro-node name :$sym; " *
                "include :$sym explicitly in the group if merging was intended",
            ))
            macro_of[v] = sym
        end
    end

    macro_names = Symbol[]
    macro_to_idx = Dict{Symbol, Int}()
    group_idx = Vector{Int}(undef, n)
    for v in 1:n
        msym = macro_of[v]
        if !haskey(macro_to_idx, msym)
            push!(macro_names, msym)
            macro_to_idx[msym] = length(macro_names)
        end
        group_idx[v] = macro_to_idx[msym]
    end
    return macro_names, group_idx
end

function _resolve_temporal_group_node(u::TemporalUnrolling, node)
    node isa Symbol && return node
    if node isa Tuple{Symbol, Integer} || node isa Tuple{Symbol, Nothing}
        return _resolve_temporal_symbol(u, node)
    end
    throw(ArgumentError(
        "Group node must be a Symbol or (Symbol, Int) tuple; got $(typeof(node))",
    ))
end

function _resolve_temporal_groups(u::TemporalUnrolling, groups)
    if groups isa AbstractDict
        if all(p -> p.second isa Symbol, groups)
            return Dict{Symbol, Symbol}(
                _resolve_temporal_group_node(u, k) => v for (k, v) in groups
            )
        end
        return Pair{Symbol, Vector{Symbol}}[
            k => Symbol[_resolve_temporal_group_node(u, m) for m in v]
            for (k, v) in groups
        ]
    elseif groups isa AbstractVector
        if !isempty(groups) && all(p -> p isa Pair && p.second isa Symbol, groups)
            return Pair{Symbol, Symbol}[
                _resolve_temporal_group_node(u, k) => v for (k, v) in groups
            ]
        end
        return Pair{Symbol, Vector{Symbol}}[
            k => Symbol[_resolve_temporal_group_node(u, m) for m in v]
            for (k, v) in groups
        ]
    end
    return groups
end

"""
    contract_groups(cg::CausalGraph, groups; allow_cycles::Bool = false)
    contract_groups(u::TemporalUnrolling, groups; allow_cycles::Bool = false)

Contract node groups into macro-nodes via sparse binary membership matrix
``P \\in \\{0, 1\\}^{k \\times n}``, computing quotient directed edges
``A^{\\text{quot}} = \\operatorname{bool}(P A P^\\top)`` and bidirected edges
``B^{\\text{quot}} = \\operatorname{bool}(P B P^\\top)`` (diagonals cleared).

`groups` may be a `Dict{Symbol, Symbol}` (`node => macro_node`) or
`Vector{Pair{Symbol, Vector{Symbol}}}` (`macro_node => [nodes...]`). Any
unmapped node remains its own singleton macro-node.

When the quotient graph is acyclic, returns a [`CausalGraph`](@ref) with
`bidirected` edges preserved. When the contraction induces directed cycles:
- `allow_cycles = false` (default): throws `ArgumentError` listing the induced
  mutual feedback pairs and cyclic strongly connected components.
- `allow_cycles = true`: returns `(; graph, names, bidirected, feedback_pairs, is_acyclic = false)`.
"""
function contract_groups(
    cg::CausalGraph,
    groups;
    allow_cycles::Bool = false,
)
    validate_causal_graph(cg.graph)
    idx_to_sym, sym_to_idx = _cg_symbol_map(cg; require_all_named = false)
    macro_names, group_idx = _normalize_groups(groups, idx_to_sym, sym_to_idx)

    n = Graphs.nv(cg.graph)
    k = length(macro_names)
    P = sparse(group_idx, collect(1:n), trues(n), k, n)
    Pt = sparse(transpose(P))

    A, B = _cg_sparse_matrices(cg)
    A_quot = _bool_offdiag(P * A * Pt)
    B_quot = _bool_offdiag(P * B * Pt)

    g_quot = Graphs.DiGraph(k)
    ai, aj, av = findnz(A_quot)
    for idx in eachindex(ai)
        av[idx] && Graphs.add_edge!(g_quot, ai[idx], aj[idx])
    end

    bidir_pairs = Tuple{Int, Int}[]
    bi, bj, bv = findnz(B_quot)
    for idx in eachindex(bi)
        if bv[idx] && bi[idx] < bj[idx]
            push!(bidir_pairs, (bi[idx], bj[idx]))
        end
    end
    sort!(bidir_pairs)

    M_fb = A_quot .* sparse(transpose(A_quot))
    fi, fj, fv = findnz(M_fb)
    feedback_pairs = Tuple{Symbol, Symbol}[]
    for idx in eachindex(fi)
        if !iszero(fv[idx]) && fi[idx] < fj[idx]
            push!(feedback_pairs, (macro_names[fi[idx]], macro_names[fj[idx]]))
        end
    end
    sort!(feedback_pairs; by = p -> (String(p[1]), String(p[2])))

    if !is_dag(g_quot)
        if !allow_cycles
            sccs = [
                macro_names[c]
                for c in Graphs.strongly_connected_components(g_quot) if length(c) > 1
            ]
            fb_str = isempty(feedback_pairs) ? "none" :
                join(["$(a) ↔→ $(b)" for (a, b) in feedback_pairs], ", ")
            scc_str = join(["[" * join(string.(c), ", ") * "]" for c in sccs], "; ")
            throw(ArgumentError(
                "Group contraction induces directed cycle(s) " *
                "(SCCs: $scc_str; mutual feedback pairs: $fb_str). " *
                "Pass allow_cycles=true to inspect the cyclic quotient graph.",
            ))
        end
        return (
            graph = g_quot,
            names = macro_names,
            bidirected = bidir_pairs,
            feedback_pairs = feedback_pairs,
            is_acyclic = false,
        )
    end

    cg_out = CausalGraph(g_quot)
    for i in 1:k
        set_node_prop!(cg_out, i, :name, macro_names[i])
    end
    for (u, v) in bidir_pairs
        add_bidirected_edge!(cg_out, u, v)
    end
    return cg_out
end

contract_groups(u::TemporalUnrolling, groups; allow_cycles::Bool = false) =
    contract_groups(_unrolling_to_causal_graph(u), _resolve_temporal_groups(u, groups); allow_cycles = allow_cycles)

"""
    transitive_reduction(cg::CausalGraph) -> CausalGraph
    transitive_reduction(u::TemporalUnrolling) -> CausalGraph

Compute the visual-only transitive reduction of the directed skeleton of `cg`:

```math
T = \\text{\\_boolean\\_closure}(A), \\qquad A_{\\text{tr}} = A \\odot \\neg \\operatorname{bool}(A \\, T \\, A)
```

removing every directed edge ``i \\to j`` that is also reachable via a directed
path of length ``\\ge 2``, while preserving node names and `bidirected` edges.

!!! warning "Visual-only — NOT causally equivalent"
    Transitive reduction is **visual-only** and **NOT causally equivalent** to
    the input graph. Dropping direct edges alters direct vs. indirect causal
    effects, mediation paths, identification formulas, and structural
    faithfulness. Never run causal identification or estimation on a
    transitively reduced graph.
"""
function transitive_reduction(cg::CausalGraph)::CausalGraph
    validate_causal_graph(cg.graph)
    n = Graphs.nv(cg.graph)
    A, _ = _cg_sparse_matrices(cg)
    T = _boolean_closure(A)
    ATA = _bool_sparse(A * T * A)

    cg_out = CausalGraph(n)
    ai, aj, av = findnz(A)
    for idx in eachindex(ai)
        if av[idx] && !ATA[ai[idx], aj[idx]]
            Graphs.add_edge!(cg_out, ai[idx], aj[idx])
        end
    end

    gn = get_node_names(cg)
    for (i, sym) in gn
        set_node_prop!(cg_out, i, :name, sym)
    end
    for (u, v) in bidirected_edges(cg)
        add_bidirected_edge!(cg_out, u, v)
    end
    return cg_out
end

transitive_reduction(u::TemporalUnrolling)::CausalGraph =
    transitive_reduction(_unrolling_to_causal_graph(u))

export latent_project, contract_groups, transitive_reduction, query_keep_set
