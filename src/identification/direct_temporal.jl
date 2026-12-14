# Each rule represents a run of edges in the variable-major numbering used by
# unroll_temporal_dag. A reused parent has stride zero. A reused child has a
# run of length one at its onset, irrespective of the edge's scope.
struct _TemporalRun
    parent::Int
    child::Int
    first_time::Int
    last_time::Int
    lag::Int
    kind::Symbol
end

struct _TemporalPlan
    spec::TemporalDAGSpec
    horizon::Int
    first_id::Vector{Int}
    incoming::Vector{Vector{_TemporalRun}}
    outgoing::Vector{Vector{_TemporalRun}}
end

function _temporal_plan(spec, horizon)
    spec.graph_kind isa TimeUnrolledGraph || throw(ArgumentError("expected TimeUnrolledGraph"))
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative"))
    n = length(spec.nodes)
    starts = ones(Int, n + 1)
    ids = Dict(node.name => i for (i, node) in enumerate(spec.nodes))
    for (i, node) in enumerate(spec.nodes)
        node.onset_time <= horizon || throw(ArgumentError("onset of $(node.name) exceeds horizon"))
        width = is_single_node(node) ? 1 : Base.checked_add(horizon, 1)
        starts[i + 1] = Base.checked_add(starts[i], width)
    end
    plan = _TemporalPlan(spec, horizon, starts, [_TemporalRun[] for _ in 1:n],
        [_TemporalRun[] for _ in 1:n])
    kinds = _relation_kind_lookup(spec)
    for (edges, lo, hi) in ((spec.edges, 0, horizon), (spec.baseline_edges, 0, 0),
                            (spec.transition_edges, 1, horizon))
        for e in edges
            p, c = _validate_lagged_edge(e, spec)
            lag = is_single_node(p) ? 0 : e.lag
            if is_single_node(c)
                a = b = c.onset_time
                a >= lag || throw(ArgumentError("unavailable parent time for $(c.name)"))
            else
                a, b = max(lo, p.onset_time, lag), hi
                a <= b || continue
            end
            # Match causal_projection's variable-pair lookup, including its
            # treatment of baseline and transition declarations.
            kind = get(kinds, (e.parent, e.child), :causal_influence)
            run = _TemporalRun(ids[p.name], ids[c.name], a, b, lag, kind)
            push!(plan.incoming[run.child], run)
            push!(plan.outgoing[run.parent], run)
        end
    end
    _check_temporal_cycles(plan)
    return plan
end

# All arrows advance time or stay on one occasion (assign a reused node
# its onset time). A cycle must therefore fit in one slice. The zero-lag
# graph only gains edges at run starts. Check even disconnected components.
function _check_temporal_cycles(plan)
    times = Set{Int}()
    for runs in plan.incoming, r in runs
        r.lag == 0 && push!(times, r.first_time)
    end
    for t in times
        slice = DiGraph(length(plan.spec.nodes))
        for runs in plan.incoming, r in runs
            r.lag == 0 && r.first_time <= t <= r.last_time || continue
            p = plan.spec.nodes[r.parent]
            is_single_node(p) && p.onset_time != t && continue
            add_edge!(slice, r.parent, r.child)
        end
        is_dag(slice) || throw(ArgumentError("unrolled temporal graph must be acyclic"))
    end
end

function _plan_vertex(plan, name, t)
    node = _temporal_node_spec(plan.spec, name)
    0 <= t <= plan.horizon && _active_at(node, t) ||
        throw(ArgumentError("no active node for $name at time $t"))
    i = findfirst(n -> n.name === name, plan.spec.nodes)
    return plan.first_id[i] + (is_single_node(node) ? 0 : t)
end

function _plan_label(plan, id)
    i = searchsortedlast(plan.first_id, id)
    node = plan.spec.nodes[i]
    return (node.name, is_single_node(node) ? nothing : id - plan.first_id[i])
end

# Ancestral restriction preserves all paths relevant to testing subsets of
# parents of X. Sorting the original IDs also preserves the tie-breaking
# order of the explicit search when several minimal sets exist.
function _direct_adjustment(plan, query)
    x = _plan_vertex(plan, query.treatment, query.t_treat)
    y = _plan_vertex(plan, query.outcome, query.t_outcome)
    x == y && return nothing
    ancestors = Set((x, y))
    pending = [x, y]
    arcs = Tuple{Int,Int}[]
    while !isempty(pending)
        v = pop!(pending)
        i = searchsortedlast(plan.first_id, v)
        c = plan.spec.nodes[i]
        t = is_single_node(c) ? c.onset_time : v - plan.first_id[i]
        for r in plan.incoming[i]
            r.kind === :causal_influence && r.first_time <= t <= r.last_time || continue
            p = plan.spec.nodes[r.parent]
            u = plan.first_id[r.parent] + (is_single_node(p) ? 0 : t - r.lag)
            push!(arcs, (u, v))
            if !(u in ancestors)
                push!(ancestors, u)
                push!(pending, u)
            end
        end
    end
    vertices = sort!(collect(ancestors))
    local_id = Dict(v => i for (i, v) in enumerate(vertices))
    graph = DiGraph(length(vertices))
    for (u, v) in arcs
        add_edge!(graph, local_id[u], local_id[v])
    end
    adj = backdoor_adjustment_set(graph, local_id[x], local_id[y])
    isnothing(adj) && return nothing
    return Set{Tuple{Symbol,Union{Nothing,Int}}}(_plan_label(plan, vertices[i]) for i in adj)
end

# Vertex IDs are positive decimal integers. Emit digits directly to avoid
# allocating two strings per edge in the full-window fingerprint.
function _write_temporal_id(io, id::Int)
    quotient, digit = divrem(id, 10)
    quotient == 0 || _write_temporal_id(io, quotient)
    write(io, UInt8(48 + digit))
    return nothing
end

# Stream exactly graph_fingerprint's sorted, deduplicated edge text. Bound
# storage by the largest fan-out and one digest buffer, not the edge count.
function _plan_provenance(plan)
    digest = SHA.SHA2_256_CTX()
    buffer = IOBuffer()
    print(buffer, "vertices=", last(plan.first_id) - 1, ";edges=")
    constraints = NamedTuple[]
    targets = Tuple{Int,Symbol}[]
    initial = true
    for (i, p) in enumerate(plan.spec.nodes)
        isempty(plan.outgoing[i]) && continue
        for u in plan.first_id[i]:(plan.first_id[i+1] - 1)
            empty!(targets)
            for r in plan.outgoing[i]
                a, b = r.first_time, r.last_time
                if !is_single_node(p)
                    t = u - plan.first_id[i]
                    a - r.lag <= t <= b - r.lag || continue
                    a = b = t + r.lag
                end
                child = plan.spec.nodes[r.child]
                for t in a:b
                    v = plan.first_id[r.child] + (is_single_node(child) ? 0 : t)
                    push!(targets, (v, r.kind))
                end
            end
            sort!(targets)
            previous = 0
            for (v, kind) in targets
                v == previous && continue
                previous = v
                if kind !== :causal_influence
                    push!(constraints, (parent=_plan_label(plan, u), child=_plan_label(plan, v),
                        relation_kind=kind))
                    continue
                end
                initial || write(buffer, ';')
                _write_temporal_id(buffer, u)
                write(buffer, "->")
                _write_temporal_id(buffer, v)
                initial = false
                position(buffer) >= 8192 && SHA.update!(digest, take!(buffer))
            end
        end
    end
    SHA.update!(digest, take!(buffer))
    hash = parse(UInt64, bytes2hex(SHA.digest!(digest)[1:8]); base=16)
    return hash, constraints
end

_default_horizon(q) = max(q.t_treat, q.t_outcome)

"""
    temporal_backdoor_adjustment_nodes(spec::TemporalDAGSpec, query::TemporalEffectQuery; horizon=max(query.t_treat, query.t_outcome))

Find an inclusion-minimal adjustment set in the causal projection for the
complete window `0:horizon`, applying Pearl's backdoor criterion on the
time-unrolled DAG for a longitudinal causal query
([Pearl 1995](https://doi.org/10.1093/biomet/82.4.669);
[Robins 1986](https://doi.org/10.1016/0270-0255(86)90088-6);
[Hernán & Robins](https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/)).
Returns variable/time pairs, using `nothing` for the time of a reused node, or
`nothing` for no solution. Only the ancestral graph of the two endpoints is
constructed. No certificate is hashed.
"""
function temporal_backdoor_adjustment_nodes(spec::TemporalDAGSpec, query::TemporalEffectQuery;
        horizon::Integer = _default_horizon(query))
    return _direct_adjustment(_temporal_plan(spec, Int(horizon)), query)
end

"""
    identify(spec::TemporalDAGSpec, query::TemporalEffectQuery; horizon=max(query.t_treat, query.t_outcome), missingness=nothing, kwargs...)

Identify a temporal effect from lag templates. The search uses the ancestral
graph of the endpoints, and the certificate hashes the full causal projection.
Pass the same horizon to compare certificates with explicit unrolling.
Explicit observation windows, additional edge keywords and missingness
requests use the full unrolling to preserve their semantics.
"""
function identify(spec::TemporalDAGSpec, query::TemporalEffectQuery;
        horizon::Integer = _default_horizon(query), missingness=nothing, kwargs...)
    if !isempty(kwargs) || !isnothing(missingness)
        return identify(unroll_temporal_dag(spec, horizon; kwargs...), query; missingness)
    end
    plan = _temporal_plan(spec, Int(horizon))
    nodes = _direct_adjustment(plan, query)
    hash, constraints = _plan_provenance(plan)
    return _temporal_result(spec, query, nodes, hash, constraints, nothing)
end
