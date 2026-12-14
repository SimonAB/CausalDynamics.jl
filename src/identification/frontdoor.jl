"""
    _mediator_set(M) -> Set{Int}

Normalise a frontdoor candidate set `M` (scalar, vector, or set).
"""
function _mediator_set(M)
    if M isa AbstractSet
        return Set{Int}(M)
    elseif M isa AbstractVector
        return Set{Int}(M)
    else
        return Set{Int}([M])
    end
end

"""
    frontdoor_adjustment_set(g, X, Y, M) -> Bool

Return `true` when `M` is a valid frontdoor adjustment set for the effect of `X` on
`Y`.

Test Pearl's three frontdoor conditions jointly
([Pearl 1995](https://doi.org/10.1093/biomet/82.4.669)). See
[Wienöbst et al. (2024)](https://doi.org/10.1609/aaai.v38i18.30043) for linear-time
alternatives to this iterative characterisation.
"""
function frontdoor_adjustment_set(g::AbstractGraph, X::Int, Y::Int, M)
    validate_causal_graph(g)
    check_node_indices!(g, X, Y)

    M_set = _mediator_set(M)
    for m in M_set
        check_node_index!(g, m; label = "Mediator")
    end

    return _frontdoor_maximum(g, X, Y, M_set) == M_set
end

# Remove all candidates with an open backdoor from X. Then remove those
# connected to Y given X with the remaining candidates’ outgoing edges
# absent. Each deletion restores edges, so existing active paths persist.
# At convergence the largest admissible set must intercept every X→Y path.
function _frontdoor_maximum(g, x, y, allowed)
    connected = _active_trail(g, (x,), (), (x,))
    candidates = Set{Int}(v for v in allowed if v != x && v != y && !connected[v])
    while !isempty(candidates)
        open = _active_trail(g, (y,), (x,), candidates)
        n = length(candidates)
        filter!(v -> !open[v], candidates)
        n == length(candidates) && break
    end
    seen = falses(nv(g))
    stack = [x]
    while !isempty(stack)
        v = pop!(stack)
        v == y && return nothing
        (seen[v] || v in candidates) && continue
        seen[v] = true
        append!(stack, outneighbors(g, v))
    end
    return candidates
end

"""
    find_frontdoor_adjustment_set(g, X, Y)

Return the largest frontdoor set or `nothing` if no set is admissible.
"""
function find_frontdoor_adjustment_set(g::AbstractGraph, X::Int, Y::Int)
    validate_causal_graph(g)
    check_node_indices!(g, X, Y)
    return _frontdoor_maximum(g, X, Y, vertices(g))
end

"""
    find_min_frontdoor_adjustment_set(g, X, Y)

Find an inclusion-minimal frontdoor set by testing feasibility after
excluding each candidate. Several vertices may need to be dropped together.
"""
function find_min_frontdoor_adjustment_set(g::AbstractGraph, X::Int, Y::Int)
    current = find_frontdoor_adjustment_set(g, X, Y)
    isnothing(current) && return nothing
    for v in sort!(collect(current))
        v in current || continue
        smaller = _frontdoor_maximum(g, X, Y, setdiff(current, (v,)))
        isnothing(smaller) || (current = smaller)
    end
    return current
end

"""
    list_frontdoor_adjustment_sets(g, X, Y)

List all frontdoor adjustment sets. Output can be exponential. Prefer
[`find_frontdoor_adjustment_set`](@ref) for a single solution.
"""
function list_frontdoor_adjustment_sets(g::AbstractGraph, X::Int, Y::Int)
    maximal = find_frontdoor_adjustment_set(g, X, Y)
    isnothing(maximal) && return Set{Int}[]
    return _enumerate_adjustments(maximal) do required, allowed
        witness = _frontdoor_maximum(g, X, Y, allowed)
        !isnothing(witness) && issubset(required, witness)
    end
end

"""
    find_frontdoor_mediators(g, X, Y)

Return singleton frontdoor adjustment sets between `X` and `Y`.

Each returned set has the form `Set([m])` for a node `m` that is a valid
frontdoor adjustment set on its own (typical textbook mediator between `X`
and `Y`). Validates each candidate with
[`frontdoor_adjustment_set`](@ref) rather than enumerating all frontdoor sets.
"""
function find_frontdoor_mediators(g::AbstractGraph, X::Int, Y::Int)
    validate_causal_graph(g)
    check_node_indices!(g, X, Y)

    mediators = Set{Int}[]
    for m in vertices(g)
        m in (X, Y) && continue
        M = Set{Int}([m])
        _frontdoor_maximum(g, X, Y, M) == M && push!(mediators, M)
    end
    return mediators
end

export frontdoor_adjustment_set,
    find_frontdoor_adjustment_set,
    find_min_frontdoor_adjustment_set,
    list_frontdoor_adjustment_sets,
    find_frontdoor_mediators
