"""
    find_instruments(g, X, Y; conditioning=Set{Int}())

Find instrumental variables for estimating the causal effect of `X` on `Y`,
optionally conditional on covariate set `conditioning` (`W`).

When `conditioning` is empty, a valid instrument `Z` must satisfy:
1. `Z` has a causal effect on `X` (`Z → ... → X`)
2. `Z` affects `Y` only through `X` (exclusion restriction)
3. `Z` has no unblocked backdoor paths to `Y` (independence)

When `conditioning` (`W`) is nonempty, checks conditional IV validity given `W`:
1. `Z ∉ W`, `X ∉ W`, `Y ∉ W`, `Z ∉ {X, Y}`, and `W ∪ {Z}` contains no descendants of `X`
2. Relevance: `Z` is not d-separated from `X` given `W` in `g`
3. Exclusion & independence: in `g` with outgoing edges of `X` removed (``G_{\\underline{X}}``),
   `Z` is d-separated from `Y` given `W`

# Arguments
- `g`: Directed acyclic graph
- `X`: Treatment node
- `Y`: Outcome node
- `conditioning`: Optional covariate set `W` (default empty `Set{Int}()`)

# Returns
- `Vector{Int}` of valid instrumental variables

# References
- Angrist, J. D., & Pischke, J. S. (2009). *Mostly Harmless Econometrics*
- Brito, C., & Pearl, J. (2002). Generalized instrumental variables. *UAI*.
"""
function find_instruments(g::AbstractGraph, X::Int, Y::Int; conditioning = Set{Int}())
    validate_causal_graph(g)
    check_node_indices!(g, X, Y)
    W = _normalize_conditioning_set(g, conditioning)

    instruments = Vector{Int}()  # Pre-allocate for type stability
    candidates = isempty(W) ? sort!(collect(get_ancestors(g, X))) : collect(vertices(g))

    for Z in candidates
        Z == X && continue  # Skip X itself
        if is_valid_instrument(g, Z, X, Y; conditioning = W)
            push!(instruments, Z)
        end
    end

    return instruments
end

function _normalize_conditioning_set(g::AbstractGraph, conditioning)::Set{Int}
    W = conditioning === nothing ? Set{Int}() : _node_set(conditioning)
    for w in W
        check_node_index!(g, w; label = "Conditioning")
    end
    return W
end

function _has_directed_path_avoiding(g::AbstractGraph, source::Int, target::Int, forbidden::Int)::Bool
    source == forbidden && return false
    source == target && return true
    visited = falses(nv(g))
    visited[source] = true
    visited[forbidden] = true
    queue = Int[source]
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        for v in outneighbors(g, u)
            v == target && return true
            if !visited[v]
                visited[v] = true
                push!(queue, v)
            end
        end
    end
    return false
end

function _has_any_backdoor_path(g::AbstractGraph, source::Int, target::Int)::Bool
    # A backdoor path starts with an edge into `source` (p -> source) and continues
    # along undirected edges without revisiting `source` until reaching `target`.
    visited = falses(nv(g))
    visited[source] = true
    queue = Int[]
    for p in Graphs.inneighbors(g, source)
        p == target && return true
        if !visited[p]
            visited[p] = true
            push!(queue, p)
        end
    end
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        for v in outneighbors(g, u)
            v == target && return true
            if !visited[v]
                visited[v] = true
                push!(queue, v)
            end
        end
        for v in Graphs.inneighbors(g, u)
            v == target && return true
            if !visited[v]
                visited[v] = true
                push!(queue, v)
            end
        end
    end
    return false
end

"""
    is_valid_instrument(g, Z, X, Y; conditioning=Set{Int}())

Check if `Z` is a valid instrumental variable for `X → Y`, optionally given
conditioning covariates `conditioning` (`W`).

When `conditioning` is empty (default), checks:
1. **Relevance**: `Z` has a causal effect on `X` (directed path `Z → ... → X`)
2. **Exclusion restriction**: `Z` affects `Y` only through `X` (all paths `Z → Y` go through `X`)
3. **Independence**: `Z` is independent of confounders (no backdoor paths `Z → Y`)

When `conditioning` (`W`) is nonempty, checks conditional IV validity given `W`
(Brito & Pearl 2002):
1. **Disjointness & pre-treatment**: `Z ≠ X`, `Z ≠ Y`, `X ≠ Y`, `Z ∉ W`, `X ∉ W`, `Y ∉ W`,
   and neither `Z` nor any node in `W` is a descendant of `X`
2. **Relevance**: `Z` is not d-separated from `X` given `W` in `g`
3. **Exclusion & independence**: in the manipulated graph ``G_{\\underline{X}}`` with
   outgoing edges of `X` removed, `Z` is d-separated from `Y` given `W`

# Arguments
- `g::AbstractGraph`: Directed acyclic graph
- `Z::Int`: Potential instrument node
- `X::Int`: Treatment node
- `Y::Int`: Outcome node
- `conditioning`: Optional covariate set `W` (default empty `Set{Int}()`)

# Returns
- `Bool`: `true` if `Z` is a valid instrument, `false` otherwise

# References
- Angrist, J. D., & Pischke, J. S. (2009). *Mostly Harmless Econometrics*, Chapter 4
- Brito, C., & Pearl, J. (2002). Generalized instrumental variables. *UAI*.
"""
function is_valid_instrument(
    g::AbstractGraph,
    Z::Int,
    X::Int,
    Y::Int;
    conditioning = Set{Int}(),
)
    check_node_indices!(g, Z, X, Y; names = ("Z", "X", "Y"))
    W = _normalize_conditioning_set(g, conditioning)

    if Z == X || Z == Y || X == Y
        return false
    end
    if Z in W || X in W || Y in W
        return false
    end

    if isempty(W)
        # Preserve original 4-argument unconditional IV semantics
        has_path(g, Z, X) || return false
        _has_directed_path_avoiding(g, Z, Y, X) && return false
        _has_any_backdoor_path(g, Z, Y) && return false
        return true
    end

    desc_X = get_descendants(g, X)
    isdisjoint(W, desc_X) || return false
    Z in desc_X && return false

    # Relevance: Z is not d-separated from X given W
    !d_separated(g, Z, X, W) || return false

    # Exclusion & independence: Z is d-separated from Y given W in G_{\underline{X}}
    return !_active_trail(g, (Z,), W, (X,))[Y]
end

"""
    has_path(g, source, target)

Check if there exists a directed path from source to target.

A directed path follows edges in their forward direction only.

# Arguments
- `g::AbstractGraph`: Directed acyclic graph
- `source::Int`: Source node
- `target::Int`: Target node

# Returns
- `Bool`: `true` if a directed path exists, `false` otherwise

# Examples

```julia
using CausalDynamics, Graphs

g = DiGraph(3)
add_edge!(g, 1, 2)  # X → Y
add_edge!(g, 2, 3)  # Y → Z

has_path(g, 1, 3)  # true (path: 1 → 2 → 3)
has_path(g, 3, 1)  # false (no reverse path)
```

# Notes
- Returns `true` if source == target
- Uses BFS reachability (not path enumeration)
"""
function has_path(g::AbstractGraph, source::Int, target::Int)
    check_node_indices!(g, source, target; names = ("source", "target"))
    return _has_directed_path(g, source, target)
end

export find_instruments, is_valid_instrument
