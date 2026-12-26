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
    (; graph, parent_lists, external_checks) = _scm_structure(
        names, rhs_list; allow_external = true,
    )

    checks = Expr[
        :(
            $(esc(:(@isdefined($sym)))) ||
            throw(ArgumentError($(string(
                "Unknown name ", repr(sym), " in equation for ", repr(eqn_name), ".",
            ))))
        )
        for (sym, eqn_name) in external_checks
    ]
    closures = Expr[
        esc(Expr(:->, Expr(:tuple, parents..., :u), rhs))
        for (parents, rhs) in zip(parent_lists, rhs_list)
    ]

    return Expr(
        :block,
        checks...,
        :($_build_authored_scm(
            $(QuoteNode(graph)),
            $(QuoteNode(names)),
            Function[$(closures...)],
        )),
    )
end

function _scm_assignment(statement)
    if Meta.isexpr(statement, :(:=), 2) || Meta.isexpr(statement, :≔, 2)
        lhs, rhs = statement.args
        lhs isa Symbol || throw(ArgumentError("@scm left-hand sides must be bare variable names."))
        return lhs, Base.remove_linenums!(rhs)
    end
    throw(ArgumentError("@scm statements must look like `X := parents… + u` or `X ≔ parents… + u` (use := or ≔, not =)."))
end

function _collect_bound_names!(
    bound::Set{Symbol},
    expr,
    free::Set{Symbol},
    outer_bound::Set{Symbol},
)
    if expr isa Symbol
        push!(bound, expr)
    elseif expr isa Expr
        if expr.head === :(::)
            length(expr.args) == 2 &&
                _collect_bound_names!(bound, expr.args[1], free, outer_bound)
        elseif expr.head === :(=) || expr.head === :kw
            length(expr.args) >= 2 && _scm_free_symbols(expr.args[2], free, outer_bound)
            !isempty(expr.args) &&
                _collect_bound_names!(bound, expr.args[1], free, outer_bound)
        elseif expr.head === :tuple || expr.head === :block ||
               expr.head === :parameters || expr.head === :...
            for arg in expr.args
                arg isa LineNumberNode && continue
                _collect_bound_names!(bound, arg, free, outer_bound)
            end
        end
    end
    return bound
end

function _walk_generator_clause!(
    clause,
    into::Set{Symbol},
    local_bound::Set{Symbol},
)
    if Meta.isexpr(clause, :filter)
        for j in 2:length(clause.args)
            _walk_generator_clause!(clause.args[j], into, local_bound)
        end
        !isempty(clause.args) && _scm_free_symbols(clause.args[1], into, local_bound)
    elseif Meta.isexpr(clause, :(=), 2)
        _scm_free_symbols(clause.args[2], into, local_bound)
        _collect_bound_names!(local_bound, clause.args[1], into, local_bound)
    else
        _scm_free_symbols(clause, into, local_bound)
    end
    return local_bound
end

function _scm_free_symbols(
    expr,
    into::Set{Symbol} = Set{Symbol}(),
    bound::Set{Symbol} = Set{Symbol}(),
)
    if expr isa Symbol
        expr in bound || push!(into, expr)
    elseif expr isa Expr
        head = expr.head
        args = expr.args
        if head === :quote
            return into
        elseif head === :call
            if !isempty(args)
                callee = args[1]
                if !(callee isa Symbol || Meta.isexpr(callee, :.))
                    _scm_free_symbols(callee, into, bound)
                end
                for i in 2:length(args)
                    _scm_free_symbols(args[i], into, bound)
                end
            end
        elseif head === :.
            if length(args) == 2 && Meta.isexpr(args[2], :tuple)
                _scm_free_symbols(args[2], into, bound)
            else
                for arg in args
                    _scm_free_symbols(arg, into, bound)
                end
            end
        elseif head === :kw
            length(args) >= 2 && _scm_free_symbols(args[2], into, bound)
        elseif head === :tuple
            for arg in args
                if Meta.isexpr(arg, :(=), 2)
                    _scm_free_symbols(arg.args[2], into, bound)
                else
                    _scm_free_symbols(arg, into, bound)
                end
            end
        elseif head === :ref
            if !isempty(args)
                _scm_free_symbols(args[1], into, bound)
                for i in 2:length(args)
                    arg = args[i]
                    (arg === :end || arg === :begin) && continue
                    _scm_free_symbols(arg, into, bound)
                end
            end
        elseif head === :let
            if length(args) == 2
                local_bound = copy(bound)
                bindings = args[1]
                if Meta.isexpr(bindings, :block)
                    for b in bindings.args
                        b isa LineNumberNode && continue
                        if Meta.isexpr(b, :(=), 2)
                            _scm_free_symbols(b.args[2], into, local_bound)
                            _collect_bound_names!(local_bound, b.args[1], into, local_bound)
                        elseif b isa Symbol
                            push!(local_bound, b)
                        end
                    end
                elseif Meta.isexpr(bindings, :(=), 2)
                    _scm_free_symbols(bindings.args[2], into, local_bound)
                    _collect_bound_names!(local_bound, bindings.args[1], into, local_bound)
                elseif bindings isa Symbol
                    push!(local_bound, bindings)
                end
                _scm_free_symbols(args[2], into, local_bound)
            end
        elseif head === :(->)
            if length(args) == 2
                local_bound = copy(bound)
                _collect_bound_names!(local_bound, args[1], into, local_bound)
                _scm_free_symbols(args[2], into, local_bound)
            end
        elseif head === :generator
            if !isempty(args)
                local_bound = copy(bound)
                for i in 2:length(args)
                    _walk_generator_clause!(args[i], into, local_bound)
                end
                _scm_free_symbols(args[1], into, local_bound)
            end
        elseif head === :macrocall
            for i in 3:length(args)
                _scm_free_symbols(args[i], into, bound)
            end
        else
            for arg in args
                _scm_free_symbols(arg, into, bound)
            end
        end
    end
    return into
end

function _scm_structure(
    names::Vector{Symbol},
    rhs_list::Vector;
    allow_external::Bool = false,
)
    length(names) == length(rhs_list) ||
        throw(ArgumentError("Mismatched @scm names and equations."))
    index = Dict{Symbol, Int}(name => i for (i, name) in enumerate(names))
    graph = Graphs.DiGraph(length(names))
    parent_lists = Vector{Vector{Symbol}}(undef, length(names))
    external_checks = Tuple{Symbol, Symbol}[]
    seen_external = Set{Tuple{Symbol, Symbol}}()

    for (i, (name, rhs)) in enumerate(zip(names, rhs_list))
        symbols = _scm_free_symbols(rhs)
        parents = Symbol[]
        for symbol in symbols
            symbol === :u && continue
            if haskey(index, symbol)
                symbol === name &&
                    throw(ArgumentError("Structural equation for $(repr(name)) cannot depend on itself."))
                push!(parents, symbol)
            else
                allow_external ||
                    throw(ArgumentError("Unknown name $(repr(symbol)) in equation for $(repr(name))."))
                key = (symbol, name)
                if !(key in seen_external)
                    push!(seen_external, key)
                    push!(external_checks, key)
                end
            end
        end
        sort!(parents; by = parent -> index[parent])
        for parent in parents
            Graphs.add_edge!(graph, index[parent], i)
        end
        parent_lists[i] = parents
    end

    Graphs.is_cyclic(graph) &&
        throw(ArgumentError("@scm assignments must define an acyclic system."))

    return (; graph, parent_lists, external_checks)
end

function _build_authored_scm(
    graph::Graphs.DiGraph,
    names::Vector{Symbol},
    equations::Vector{Function},
)
    eqs = Dict{Int, Function}(i => equations[i] for i in eachindex(equations))
    return GraphSCM(copy(graph), eqs, Set{Int}(), names)
end

"""
    _authored_scm(names, rhs_list) -> GraphSCM

Validate named [`@scm`](@ref) structural assignments (rejecting unknown names,
self-dependencies, and cycles). Maintained for structural-validation tests;
`@scm` compiles escaped closures directly in the caller's scope.
"""
function _authored_scm(names::Vector{Symbol}, rhs_list::Vector)
    _scm_structure(names, rhs_list; allow_external = false)
    throw(ArgumentError("Direct `_authored_scm(names, rhs_list)` cannot capture caller scope; use `@scm`."))
end

export @scm
