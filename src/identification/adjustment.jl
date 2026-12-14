"""
    find_all_adjustment_sets(g, X, Y)

List valid backdoor adjustment sets using ancestral separator feasibility.
"""
function find_all_adjustment_sets(g::AbstractGraph, X::Int, Y::Int)
    validate_causal_graph(g)
    check_node_indices!(g, X, Y)

    eligible = setdiff(Set{Int}(vertices(g)), (X, Y), get_descendants(g, X))
    return _enumerate_adjustments(eligible) do required, allowed
        # Every feasible interval contains a separator in the ancestral
        # closure of the endpoints and the required vertices (van der Zander
        # et al., 2019). Descendants of X were excluded above.
        seeds = union(required, (X, Y))
        candidate = intersect(allowed, union(seeds, get_ancestors(g, seeds)))
        !_active_trail(g, (X,), candidate, (X,))[Y]
    end
end

"""
    is_valid_adjustment_set(g, X, Y, Z)

Check if `Z` is a valid backdoor adjustment set under Pearl's criterion
([Pearl 1995](https://doi.org/10.1093/biomet/82.4.669)).
"""
function is_valid_adjustment_set(g::AbstractGraph, X::Int, Y::Int, Z::Set)
    check_node_indices!(g, X, Y)

    descendants_X = get_descendants(g, X)
    if X ∈ Z || Y ∈ Z || !isempty(intersect(Z, descendants_X))
        return false
    end

    return !_active_trail(g, (X,), Z, (X,))[Y]
end

"""
    minimal_adjustment_set(g, X, Y)

Minimal backdoor adjustment set (same as `backdoor_adjustment_set`).
"""
function minimal_adjustment_set(g::AbstractGraph, X::Int, Y::Int)
    return backdoor_adjustment_set(g, X, Y)
end

export find_all_adjustment_sets, is_valid_adjustment_set, minimal_adjustment_set

# Partition each feasible interval into disjoint include/exclude branches.
# A result is emitted only when required == allowed.
function _enumerate_adjustments(feasible, eligible)
    result = Set{Int}[]
    stack = [(Set{Int}(), eligible)]
    while !isempty(stack)
        required, allowed = pop!(stack)
        feasible(required, allowed) || continue
        if length(required) == length(allowed)
            push!(result, required)
        else
            v = first(v for v in allowed if !(v in required))
            push!(stack, (union(required, (v,)), allowed))
            push!(stack, (required, setdiff(allowed, (v,))))
        end
    end
    return result
end
