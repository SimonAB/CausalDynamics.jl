"""
    d_separated(g, X, Y, Z)

Check if nodes `X` and `Y` are d-separated by set `Z` in directed acyclic graph `g`.

Uses Bayes-ball (Shachter, 1998, https://arxiv.org/abs/1301.7412).

# Arguments
- `g`: A directed acyclic graph (DiGraph)
- `X`: Source node or set of nodes
- `Y`: Target node or set of nodes
- `Z`: Conditioning set (vector, set, or single node)

# Returns
- `true` if X and Y are d-separated by Z, `false` otherwise
"""
function d_separated(g::AbstractGraph, X, Y, Z)
    X_set = _as_node_set(X)
    Y_set = _as_node_set(Y)
    Z_set = _as_node_set(Z)

    if !isdisjoint(X_set, Y_set)
        return true
    end

    reachable = _active_trail(g, X_set, Z_set)
    return !any(v -> reachable[v], Y_set)
end

function _as_node_set(x::Set)
    return x
end
function _as_node_set(x::AbstractVector)
    return Set(x)
end
function _as_node_set(x::Integer)
    return (x,)
end
function _as_node_set(::Nothing)
    return ()
end

export d_separated

# Bayes-ball with an optional set of vertices whose outgoing edges are absent.
# A ball arriving from a parent rebounds upwards at an observed collider.
# The two arrival directions must be marked independently.
function _active_trail(g, sources, observed, omit = ())
    n = nv(g)
    up, down, reached = falses(n), falses(n), falses(n)
    stack = Tuple{Int,Bool}[(v, true) for v in sources]
    while !isempty(stack)
        v, from_child = pop!(stack)
        seen = from_child ? up : down
        seen[v] && continue
        seen[v] = true
        conditioned = v in observed
        if from_child != conditioned
            for p in inneighbors(g, v)
                p in omit || up[p] || push!(stack, (p, true))
            end
        end
        if !conditioned
            reached[v] = true
            if !(v in omit)
                for w in outneighbors(g, v)
                    down[w] || push!(stack, (w, false))
                end
            end
        end
    end
    return reached
end

"""
    m_separated(g, bidirected, X, Y, Z)

Test m-separation in an acyclic directed mixed graph. Supply the directed
DAG and an iterable of bidirected endpoint pairs. Each pair is expanded to
a distinct latent common parent. Conditioning is restricted to original
vertices. This tests separation only, not general effect identification.
See Richardson (2003), [Markov properties for acyclic directed mixed graphs](https://doi.org/10.1111/1467-9469.00323).
"""
function m_separated(g::AbstractGraph, bidirected, X, Y, Z)
    validate_causal_graph(g)
    for nodes in (X, Y, Z), v in _as_node_set(nodes)
        check_node_index!(g, v)
    end
    expanded = SimpleDiGraph{Int}(g)
    for (a, b) in bidirected
        check_node_indices!(g, a, b)
        a == b && throw(ArgumentError("A bidirected edge needs distinct endpoints"))
        add_vertex!(expanded)
        add_edge!(expanded, nv(expanded), a)
        add_edge!(expanded, nv(expanded), b)
    end
    return d_separated(expanded, X, Y, Z)
end

export m_separated
