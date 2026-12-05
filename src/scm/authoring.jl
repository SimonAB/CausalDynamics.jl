# SPDX-License-Identifier: MIT

"""
    @scm begin … end

Author a [`GraphSCM`](@ref) from Pearl-style structural assignments.

Each line is `Name := expression`. The left-hand side names the variable; free
names on the right-hand side (other than the reserved noise symbol `u`) become
its parents. Assignment order is the vertex order. The macro builds the DAG and
compiles index-ordered structural equations compatible with
[`simulate_scm`](@ref).

Prefer `@scm` when you need **structure and mechanisms** (simulate, intervene,
counterfactuals, named exogenous draws). For structure-only diagrams, roles,
and interchange, use DAGMakie `@dag` instead.

```julia
scm = @scm begin
    Z := u
    X := Z + u
    Y := Z + u
end

simulate_scm(scm, Dict(:Z => 1.0, :X => 0.0, :Y => 0.0))
```

# Notes
- Use `:=` (structural assignment), not ordinary `=`.
- Private exogenous noise for each equation is written `u`.
- Cycles, duplicate left-hand sides, and unknown names are rejected.
- Mechanisms are deterministic functions of parents and `u`; they do not establish
  causation from data by themselves.
- With DAGMakie loaded, plot via `dagplot(scm)` or `dagfigure(scm)`.
"""
macro scm(block)
    Meta.isexpr(block, :block) || throw(ArgumentError("@scm expects a begin … end block."))
    assignments = Tuple{Symbol, Any}[]
    seen = Set{Symbol}()

    for statement in block.args
        statement isa LineNumberNode && continue
        lhs, rhs = _scm_assignment(statement)
        lhs in seen && throw(ArgumentError("Duplicate structural assignment for $(repr(lhs))."))
        push!(seen, lhs)
        push!(assignments, (lhs, rhs))
    end
    isempty(assignments) && throw(ArgumentError("@scm requires at least one structural assignment."))

    names = Symbol[first(pair) for pair in assignments]
    rhs_list = Any[last(pair) for pair in assignments]
    return :($_authored_scm($(QuoteNode(names)), $(QuoteNode(rhs_list))))
end

function _scm_assignment(statement)
    if Meta.isexpr(statement, :(:=), 2)
        lhs, rhs = statement.args
        lhs isa Symbol || throw(ArgumentError("@scm left-hand sides must be bare variable names."))
        return lhs, Base.remove_linenums!(rhs)
    end
    throw(ArgumentError("@scm statements must look like `X := parents… + u` (use :=, not =)."))
end

function _scm_free_symbols(expr, into::Set{Symbol} = Set{Symbol}())
    if expr isa Symbol
        push!(into, expr)
    elseif expr isa Expr
        # Ignore the callee symbol in calls so `sin`, `+`, etc. are not parents.
        if expr.head === :call && !isempty(expr.args)
            for argument in expr.args[2:end]
                _scm_free_symbols(argument, into)
            end
        else
            for argument in expr.args
                _scm_free_symbols(argument, into)
            end
        end
    end
    return into
end

function _compile_structural_equation(rhs, parents::Vector{Symbol})
    args = Expr(:tuple, parents..., :u)
    return Core.eval(@__MODULE__, Expr(:->, args, Base.remove_linenums!(rhs)))
end

"""
    _authored_scm(names, rhs_list) -> GraphSCM

Build a named [`GraphSCM`](@ref) from parallel vectors of left-hand-side names
and right-hand-side expressions produced by [`@scm`](@ref).
"""
function _authored_scm(names::Vector{Symbol}, rhs_list::Vector)
    length(names) == length(rhs_list) ||
        throw(ArgumentError("Mismatched @scm names and equations."))
    index = Dict(name => i for (i, name) in enumerate(names))
    graph = Graphs.DiGraph(length(names))
    equations = Dict{Int, Function}()

    for (i, (name, rhs)) in enumerate(zip(names, rhs_list))
        symbols = _scm_free_symbols(rhs)
        parents = Symbol[]
        for symbol in symbols
            symbol === :u && continue
            haskey(index, symbol) ||
                throw(ArgumentError("Unknown name $(repr(symbol)) in equation for $(repr(name))."))
            symbol === name &&
                throw(ArgumentError("Structural equation for $(repr(name)) cannot depend on itself."))
            push!(parents, symbol)
        end
        sort!(parents; by = parent -> index[parent])
        for parent in parents
            Graphs.add_edge!(graph, index[parent], i)
        end
        equations[i] = _compile_structural_equation(rhs, parents)
    end

    try
        Graphs.topological_sort(graph)
    catch
        throw(ArgumentError("@scm assignments must define an acyclic system."))
    end

    return GraphSCM(graph, equations, Set{Int}(), names)
end

export @scm
