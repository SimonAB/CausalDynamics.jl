"""
    find_instruments(g, X, Y)

Find instrumental variables for estimating the causal effect of X on Y.

An instrumental variable Z must satisfy:
1. Z has a causal effect on X
2. Z affects Y only through X (exclusion restriction)
3. Z is independent of confounders of X and Y (independence)

# Arguments
- `g`: Directed acyclic graph
- `X`: Treatment node
- `Y`: Outcome node

# Returns
- Vector of potential instrumental variables

# Examples

```julia
using CausalDynamics, Graphs

# IV example
g = DiGraph(4)
add_edge!(g, 1, 2)  # Z → X
add_edge!(g, 2, 3)  # X → Y
add_edge!(g, 4, 2)  # U → X
add_edge!(g, 4, 3)  # U → Y

# Z is a valid instrument
instruments = find_instruments(g, 2, 3)  # [1]
```

# References
- Angrist, J. D., & Pischke, J. S. (2009). *Mostly Harmless Econometrics*
"""
function find_instruments(g::AbstractGraph, X::Int, Y::Int)
    validate_causal_graph(g)
    check_node_indices!(g, X, Y)
    
    instruments = Vector{Int}()  # Pre-allocate for type stability
    
    # Find all nodes that have a directed path to X
    ancestors_X = get_ancestors(g, X)
    
    for Z in ancestors_X
        if Z == X
            continue  # Skip X itself
        end
        
        # Check if Z is a valid instrument
        if is_valid_instrument(g, Z, X, Y)
            push!(instruments, Z)
        end
    end
    
    return instruments
end

"""
    is_valid_instrument(g, Z, X, Y)

Check if Z is a valid instrumental variable for X → Y.

An instrument Z must satisfy three conditions:
1. **Relevance**: Z has a causal effect on X (directed path Z → X)
2. **Exclusion restriction**: Z affects Y only through X (all paths Z → Y go through X)
3. **Independence**: Z is independent of confounders (no backdoor paths Z → Y)

# Arguments
- `g::AbstractGraph`: Directed acyclic graph
- `Z::Int`: Potential instrument node
- `X::Int`: Treatment node
- `Y::Int`: Outcome node

# Returns
- `Bool`: `true` if Z is a valid instrument, `false` otherwise

# Examples

```julia
using CausalDynamics, Graphs

# Valid instrument
g = DiGraph(4)
add_edge!(g, 1, 2)  # Z → X
add_edge!(g, 2, 3)  # X → Y
add_edge!(g, 4, 2)  # U → X
add_edge!(g, 4, 3)  # U → Y

is_valid_instrument(g, 1, 2, 3)  # true

# Invalid: Z has direct path to Y
g2 = DiGraph(3)
add_edge!(g2, 1, 2)  # Z → X
add_edge!(g2, 1, 3)  # Z → Y (violates exclusion)
add_edge!(g2, 2, 3)  # X → Y

is_valid_instrument(g2, 1, 2, 3)  # false
```

# Notes
- The independence condition (3) is checked conservatively: if any backdoor paths exist, returns `false`
- In practice, independence may hold even with backdoor paths if they are blocked

# References
- Angrist, J. D., & Pischke, J. S. (2009). *Mostly Harmless Econometrics*, Chapter 4
"""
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

function is_valid_instrument(g::AbstractGraph, Z::Int, X::Int, Y::Int)
    check_node_indices!(g, Z, X, Y; names = ("Z", "X", "Y"))
    
    # Condition 1: Z has a causal effect on X (there's a directed path Z → X)
    if !has_path(g, Z, X)
        return false
    end
    
    # Condition 2: Z affects Y only through X (exclusion restriction)
    # O(|V|+|E|) BFS check for any directed path Z → Y avoiding X
    if _has_directed_path_avoiding(g, Z, Y, X)
        return false
    end
    
    # Condition 3: Z is independent of confounders (conservative check: no backdoor path Z → Y)
    if _has_any_backdoor_path(g, Z, Y)
        return false
    end
    
    return true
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
