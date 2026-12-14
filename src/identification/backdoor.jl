"""
    backdoor_adjustment_set(g, X, Y)

Find a valid backdoor adjustment set for estimating the causal effect of `X` on `Y`
under Pearl's backdoor criterion
([Pearl 1995](https://doi.org/10.1093/biomet/82.4.669);
search framework of
[van der Zander, Liśkiewicz & Textor 2019](https://doi.org/10.1016/j.artint.2018.12.006)).

Start with the parents of X and discard redundant vertices in the backdoor
graph. Returns an inclusion-minimal set or `nothing` if none exists.

# Arguments
- `g`: Directed acyclic graph
- `X`: Treatment node
- `Y`: Outcome node

# Returns
- `Set{Int}` of adjustment nodes (possibly empty if no backdoors), or `nothing`
"""
function backdoor_adjustment_set(g::AbstractGraph, X::Int, Y::Int)
    validate_causal_graph(g)
    check_node_indices!(g, X, Y)

    parents = Set{Int}(inneighbors(g, X))
    (X == Y || Y in parents) && return nothing
    # Within the ancestors of the endpoints, d-separation is separation in
    # one fixed moral graph, so a single deletion pass suffices.
    for v in inneighbors(g, X)
        delete!(parents, v)
        _active_trail(g, (X,), parents, (X,))[Y] && push!(parents, v)
    end
    return parents
end

"""
    is_backdoor_adjustable(g, X, Y)

Return `true` if a backdoor adjustment set exists (including the empty set when
there are no backdoor paths).
"""
function is_backdoor_adjustable(g::AbstractGraph, X::Int, Y::Int)
    return backdoor_adjustment_set(g, X, Y) !== nothing
end

export backdoor_adjustment_set, is_backdoor_adjustable
