"""
Shpitser–Pearl (2006) semi-Markovian `ID` algorithm: c-component factorisation,
exact symbolic identification formulas, and hedge witnesses for proved
non-identifiability.

# References

- Shpitser, I., & Pearl, J. (2006). Identification of joint interventional
  distributions in recursive semi-Markovian causal models. *AAAI*, Theorem 4,
  Algorithm `ID`.
- Tian, J., & Pearl, J. (2002). A general identification condition for causal
  effects. *AAAI*.
"""

"""
    IDFormula

Abstract supertype for symbolic identification formulas produced by
[`shpitser_pearl_id`](@ref).
"""
abstract type IDFormula end

"""
    IDOne()

Unit constant ``1`` in an [`IDFormula`](@ref) expression.
"""
struct IDOne <: IDFormula end

"""
    IDProbability(vars, given=Int[])

Observational probability factor ``P(\\mathrm{vars} \\mid \\mathrm{given})``
over integer vertex indices.
"""
struct IDProbability <: IDFormula
    vars::Vector{Int}
    given::Vector{Int}
end
IDProbability(vars::Vector{Int}) = IDProbability(vars, Int[])

"""
    IDProduct(factors)

Product of [`IDFormula`](@ref) subexpressions.
"""
struct IDProduct <: IDFormula
    factors::Vector{IDFormula}
end

"""
    IDSum(vars, body)

Marginal summation ``\\sum_{\\mathrm{vars}} \\mathrm{body}``.
"""
struct IDSum <: IDFormula
    vars::Vector{Int}
    body::IDFormula
end

"""
    IDRatio(numerator, denominator)

Ratio ``\\mathrm{numerator} / \\mathrm{denominator}`` of [`IDFormula`](@ref)
expressions.
"""
struct IDRatio <: IDFormula
    numerator::IDFormula
    denominator::IDFormula
end

Base.:(==)(::IDOne, ::IDOne) = true
Base.:(==)(a::IDProbability, b::IDProbability) = a.vars == b.vars && a.given == b.given
Base.:(==)(a::IDProduct, b::IDProduct) = a.factors == b.factors
Base.:(==)(a::IDSum, b::IDSum) = a.vars == b.vars && a.body == b.body
Base.:(==)(a::IDRatio, b::IDRatio) = a.numerator == b.numerator && a.denominator == b.denominator

Base.hash(::IDOne, h::UInt) = hash(:IDOne, h)
Base.hash(a::IDProbability, h::UInt) = hash((:IDProbability, a.vars, a.given), h)
Base.hash(a::IDProduct, h::UInt) = hash((:IDProduct, a.factors), h)
Base.hash(a::IDSum, h::UInt) = hash((:IDSum, a.vars, a.body), h)
Base.hash(a::IDRatio, h::UInt) = hash((:IDRatio, a.numerator, a.denominator), h)

"""
    IDResult <: AbstractCausalCertificate

Output of [`shpitser_pearl_id`](@ref) and [`identify_formula`](@ref).

# Fields
- `identifiable::Bool`: `true` if ``P_x(y)`` is nonparametrically identifiable
- `identification_status::Symbol`: `:identified` or `:proved_nonidentifiable`
- `formula::Union{Nothing, IDFormula}`: symbolic identifying functional when identified
- `formula_string::String`: human-readable formula (empty string when non-identifiable)
- `hedge::Union{Nothing, NamedTuple{(:F, :F_prime), Tuple{Vector{Int}, Vector{Int}}}}`:
  witness pair ``(F, F')`` from `ID` line 5 when proved non-identifiable
- `c_components::Vector{Vector{Int}}`: c-component partition of the input graph
"""
struct IDResult <: AbstractCausalCertificate
    identifiable::Bool
    identification_status::Symbol
    formula::Union{Nothing, IDFormula}
    formula_string::String
    hedge::Union{Nothing, NamedTuple{(:F, :F_prime), Tuple{Vector{Int}, Vector{Int}}}}
    c_components::Vector{Vector{Int}}
end

is_certified(r::IDResult)::Bool = r.identifiable
pch_level(::IDResult)::Symbol = :L2
stratum_role(::IDResult)::Symbol = :structural
certificate_status(r::IDResult)::Symbol = r.identification_status
certificate_assumptions(::IDResult)::Vector{String} =
    String["semimarkovian_admg", "positivity", "correct_graph"]

function Base.show(io::IO, r::IDResult)
    if r.identifiable
        print(io, "IDResult(:identified, \"", r.formula_string, "\")")
    else
        print(io, "IDResult(:proved_nonidentifiable, hedge=", r.hedge, ")")
    end
end

# Internal distribution wrappers passed recursively inside ID(y, x, P, G).
abstract type _IDDist end
struct _ObsJoint <: _IDDist end
struct _ComputedDist <: _IDDist
    expr::IDFormula
end

function _sp_normalize_bidirected(g::AbstractGraph, bidirected)
    pairs = Tuple{Int, Int}[]
    for pair in bidirected
        length(pair) == 2 || throw(ArgumentError("Invalid bidirected edge $pair; expected 2-tuple"))
        u, v = Int(pair[1]), Int(pair[2])
        check_node_index!(g, u; label = "Bidirected endpoint")
        check_node_index!(g, v; label = "Bidirected endpoint")
        u == v && throw(ArgumentError("Bidirected edges require distinct endpoints, got ($u, $v)"))
        push!(pairs, minmax(u, v))
    end
    return sort!(unique!(pairs))
end

function _sp_resolve_node(g::AbstractGraph, node, names, label::AbstractString)
    if node isa Integer
        idx = Int(node)
        check_node_index!(g, idx; label = label)
        return idx
    elseif node isa Symbol
        return _node_index(g, node, names)
    elseif node isa AbstractString
        return _node_index(g, Symbol(node), names)
    else
        throw(ArgumentError(
            "$label must be an Integer, Symbol, or AbstractString (or collection thereof); " *
            "got $(typeof(node))",
        ))
    end
end

function _sp_resolve_nodes(g::AbstractGraph, spec, names, label::AbstractString)::Vector{Int}
    spec === nothing && return Int[]
    if spec isa Union{Integer, Symbol, AbstractString}
        return Int[_sp_resolve_node(g, spec, names, label)]
    elseif spec isa Union{AbstractVector, AbstractSet, Tuple}
        out = Int[_sp_resolve_node(g, item, names, label) for item in spec]
        return sort!(unique!(out))
    else
        throw(ArgumentError(
            "$label must be a node or collection of nodes; got $(typeof(spec))",
        ))
    end
end

"""
    c_components(g, bidirected=Tuple{Int,Int}[]; subset=1:nv(g)) -> Vector{Vector{Int}}
    c_components(pg::PathGraph; subset=1:nv(pg.directed)) -> Vector{Vector{Int}}

Decompose the bidirected edges of `(g, bidirected)` (restricted to vertices in
`subset`) into connected components (confounded components / c-components,
Tian & Pearl 2002; Shpitser & Pearl 2006).

Returns sorted vertex lists sorted lexicographically by their smallest vertex.
"""
function c_components(
    g::AbstractGraph,
    bidirected = Tuple{Int, Int}[];
    subset = 1:nv(g),
)
    Graphs.is_directed(g) || throw(ArgumentError("c_components requires a directed graph"))
    sub = sort!(unique!(Int[Int(v) for v in subset]))
    for v in sub
        check_node_index!(g, v)
    end
    norm_bidir = _sp_normalize_bidirected(g, bidirected)
    return _c_components_sorted(norm_bidir, sub)
end

c_components(pg::PathGraph; subset = 1:nv(pg.directed)) =
    c_components(pg.directed, pg.bidirected; subset = subset)

c_components(cg::CausalGraph; subset = 1:nv(cg)) =
    c_components(cg.graph, bidirected_edges(cg); subset = subset)

function _c_components_sorted(
    norm_bidir::Vector{Tuple{Int, Int}},
    subset::Vector{Int},
)::Vector{Vector{Int}}
    isempty(subset) && return Vector{Int}[]
    sub_set = Set{Int}(subset)
    adj = Dict{Int, Vector{Int}}(v => Int[] for v in subset)
    for (u, v) in norm_bidir
        if (u in sub_set) && (v in sub_set)
            push!(adj[u], v)
            push!(adj[v], u)
        end
    end

    visited = Set{Int}()
    comps = Vector{Int}[]
    queue = Int[]
    for start in subset
        start in visited && continue
        comp = Int[]
        empty!(queue)
        push!(queue, start)
        push!(visited, start)
        head = 1
        while head <= length(queue)
            curr = queue[head]
            head += 1
            push!(comp, curr)
            for nb in adj[curr]
                if !(nb in visited)
                    push!(visited, nb)
                    push!(queue, nb)
                end
            end
        end
        sort!(comp)
        push!(comps, comp)
    end
    sort!(comps; by = first)
    return comps
end

function _deterministic_toposort(g::AbstractGraph)::Vector{Int}
    n = nv(g)
    indeg = Int[length(inneighbors(g, v)) for v in 1:n]
    # The least available index breaks ties without repeatedly sorting the frontier.
    ready = BitSet(v for v in 1:n if iszero(indeg[v]))
    order = Int[]
    sizehint!(order, n)
    while !isempty(ready)
        u = first(ready)
        delete!(ready, u)
        push!(order, u)
        for v in outneighbors(g, u)
            indeg[v] -= 1
            indeg[v] == 0 && push!(ready, v)
        end
    end
    length(order) == n || throw(ArgumentError("Graph must be a directed acyclic graph (DAG)"))
    return order
end

# In a mutilated graph a treatment is still its own ancestor, but traversal
# stops there. Each vertex is enqueued once, including when there are bows.
function _id_ancestors(g::AbstractGraph, seeds, active, cut_incoming = ())
    visited = BitSet()
    queue = Int[]
    for v in seeds
        if v in active && !(v in visited)
            push!(visited, v)
            push!(queue, v)
        end
    end
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        u in cut_incoming && continue
        for v in inneighbors(g, u)
            if v in active && !(v in visited)
                push!(visited, v)
                push!(queue, v)
            end
        end
    end
    return visited
end

function _free_vars(f::IDFormula)::Set{Int}
    f isa IDOne && return Set{Int}()
    f isa IDProbability && return union(Set{Int}(f.vars), Set{Int}(f.given))
    if f isa IDProduct
        out = Set{Int}()
        for fac in f.factors
            union!(out, _free_vars(fac))
        end
        return out
    elseif f isa IDSum
        return setdiff(_free_vars(f.body), Set{Int}(f.vars))
    elseif f isa IDRatio
        return union(_free_vars(f.numerator), _free_vars(f.denominator))
    end
    return Set{Int}()
end

function _id_product(factors::Vector{IDFormula})::IDFormula
    nums = IDFormula[]
    dens = IDFormula[]
    function collect_factor!(fac::IDFormula)
        if fac isa IDOne
            return
        elseif fac isa IDProduct
            for sub in fac.factors
                collect_factor!(sub)
            end
        elseif fac isa IDRatio
            collect_num!(fac.numerator)
            collect_den!(fac.denominator)
        else
            push!(nums, fac)
        end
    end
    function collect_num!(fac::IDFormula)
        if fac isa IDOne
            return
        elseif fac isa IDProduct
            for sub in fac.factors
                collect_num!(sub)
            end
        else
            push!(nums, fac)
        end
    end
    function collect_den!(fac::IDFormula)
        if fac isa IDOne
            return
        elseif fac isa IDProduct
            for sub in fac.factors
                collect_den!(sub)
            end
        else
            push!(dens, fac)
        end
    end

    for fac in factors
        collect_factor!(fac)
    end

    # Cancel identical factors appearing in both numerator and denominator.
    if !isempty(dens)
        kept_nums = IDFormula[]
        rem_dens = copy(dens)
        for nf in nums
            idx = findfirst(==(nf), rem_dens)
            if idx !== nothing
                deleteat!(rem_dens, idx)
            else
                push!(kept_nums, nf)
            end
        end
        nums = kept_nums
        dens = rem_dens
    end

    num_expr = isempty(nums) ? IDOne() : (length(nums) == 1 ? nums[1] : IDProduct(nums))
    isempty(dens) && return num_expr
    den_expr = length(dens) == 1 ? dens[1] : IDProduct(dens)
    num_expr == den_expr && return IDOne()
    return IDRatio(num_expr, den_expr)
end

function _id_ratio(num::IDFormula, den::IDFormula)::IDFormula
    den isa IDOne && return num
    num == den && return IDOne()
    if num isa IDRatio || den isa IDRatio
        n_num, n_den = num isa IDRatio ? (num.numerator, num.denominator) : (num, IDOne())
        d_num, d_den = den isa IDRatio ? (den.numerator, den.denominator) : (den, IDOne())
        return _id_product(IDFormula[n_num, d_den, IDRatio(IDOne(), n_den), IDRatio(IDOne(), d_num)])
    end
    return IDRatio(num, den)
end

function _marginalise(expr::IDFormula, marg_in::AbstractVector{Int})::IDFormula
    marg = unique(Int[v for v in marg_in])
    isempty(marg) && return expr

    expr isa IDOne && return IDOne()
    if expr isa IDSum
        combined = unique(vcat(marg, expr.vars))
        return _marginalise(expr.body, combined)
    elseif expr isa IDProbability
        if isempty(expr.given)
            rem = Int[v for v in expr.vars if !(v in marg)]
            return isempty(rem) ? IDOne() : IDProbability(rem, Int[])
        elseif Set(expr.vars) == Set(marg) && isdisjoint(Set(expr.vars), Set(expr.given))
            return IDOne()
        end
        return IDSum(marg, expr)
    elseif expr isa IDRatio
        if isdisjoint(Set(marg), _free_vars(expr.denominator))
            return _id_ratio(_marginalise(expr.numerator, marg), expr.denominator)
        end
        return IDSum(marg, expr)
    elseif expr isa IDProduct
        factors = copy(expr.factors)
        rem_marg = copy(marg)
        changed = true
        while changed && !isempty(rem_marg)
            changed = false
            for u in rem_marg
                idxs = Int[i for (i, fac) in enumerate(factors) if u in _free_vars(fac)]
                length(idxs) == 1 || continue
                idx = idxs[1]
                fac = factors[idx]
                if fac isa IDProbability && (u in fac.vars)
                    if length(fac.vars) == 1
                        deleteat!(factors, idx)
                    else
                        factors[idx] = IDProbability(Int[v for v in fac.vars if v != u], copy(fac.given))
                    end
                    filter!(!=(u), rem_marg)
                    changed = true
                    break
                elseif fac isa IDRatio && !(u in _free_vars(fac.denominator))
                    new_fac = _id_ratio(_marginalise(fac.numerator, Int[u]), fac.denominator)
                    if new_fac isa IDOne
                        deleteat!(factors, idx)
                    else
                        factors[idx] = new_fac
                    end
                    filter!(!=(u), rem_marg)
                    changed = true
                    break
                end
            end
        end
        body = isempty(factors) ? IDOne() : (length(factors) == 1 ? factors[1] : _id_product(factors))
        (isempty(rem_marg) || body isa IDOne) && return body
        return IDSum(rem_marg, body)
    end
    return IDSum(marg, expr)
end

function _cond_factor(
    P::_IDDist,
    v_i::Int,
    pre::Vector{Int},
    V::Vector{Int},
)::IDFormula
    if P isa _ObsJoint
        return IDProbability(Int[v_i], copy(pre))
    end
    # P isa _ComputedDist
    keep_num = Set{Int}(pre)
    push!(keep_num, v_i)
    marg_num = Int[u for u in V if !(u in keep_num)]
    num = _marginalise(P.expr, marg_num)
    isempty(pre) && return num
    keep_den = Set{Int}(pre)
    marg_den = Int[u for u in V if !(u in keep_den)]
    den = _marginalise(P.expr, marg_den)
    return _id_ratio(num, den)
end

function _order_by_topo(vars::AbstractVector{Int}, topo::Vector{Int})::Vector{Int}
    s = Set{Int}(vars)
    return Int[v for v in topo if v in s]
end

function _id_recurse(
    g::AbstractGraph,
    norm_bidir::Vector{Tuple{Int, Int}},
    topo::Vector{Int},
    Y::Vector{Int},
    X::Vector{Int},
    P::Union{Nothing, _IDDist},
    V::Vector{Int},
)
    # A Boolean query follows the same district recursion without building kernels.
    decided = (ok = true, formula = nothing, hedge = nothing)
    if isempty(Y)
        isnothing(P) && return decided
        return (ok = true, formula = IDOne(), hedge = nothing)
    end

    # Line 1: X == ∅ -> ∑_{V \ Y} P(V)
    if isempty(X)
        isnothing(P) && return decided
        if P isa _ObsJoint
            return (ok = true, formula = IDProbability(_order_by_topo(Y, topo), Int[]), hedge = nothing)
        else
            marg = _order_by_topo(setdiff(V, Y), topo)
            return (ok = true, formula = _marginalise(P.expr, marg), hedge = nothing)
        end
    end

    V_set = Set{Int}(V)

    # Line 2: V \ An(Y)_G != ∅ -> restrict to An(Y)_G
    anc_Y = collect(_id_ancestors(g, Y, V_set))
    if length(anc_Y) < length(V)
        X_A = sort!(intersect(X, anc_Y))
        P_A = if !(P isa _ComputedDist)
            P
        else
            marg = _order_by_topo(setdiff(V, anc_Y), topo)
            _ComputedDist(_marginalise(P.expr, marg))
        end
        return _id_recurse(g, norm_bidir, topo, Y, X_A, P_A, anc_Y)
    end

    # Line 3: W = (V \ X) \ An(Y)_{G_{\overline{X}}} != ∅ -> absorb W into X
    X_set = Set{Int}(X)
    anc_mutil = _id_ancestors(g, Y, V_set, X_set)
    W = Int[v for v in V if !(v in X_set) && !(v in anc_mutil)]
    if !isempty(W)
        X_new = sort!(union(X, W))
        return _id_recurse(g, norm_bidir, topo, Y, X_new, P, V)
    end

    # Line 4: C(G \ X) = {S_1, ..., S_k} with k > 1
    V_minus_X = sort!(setdiff(V, X))
    comps_minus_X = _c_components_sorted(norm_bidir, V_minus_X)
    if length(comps_minus_X) > 1
        sub_formulas = IDFormula[]
        for S_i in comps_minus_X
            X_i = sort!(setdiff(V, S_i))
            res_i = _id_recurse(g, norm_bidir, topo, S_i, X_i, P, V)
            res_i.ok || return res_i
            isnothing(P) || push!(sub_formulas, res_i.formula)
        end
        isnothing(P) && return decided
        prod_expr = _id_product(sub_formulas)
        marg = _order_by_topo(setdiff(V, union(Y, X)), topo)
        formula = isempty(marg) ? prod_expr : _marginalise(prod_expr, marg)
        return (ok = true, formula = formula, hedge = nothing)
    end

    # Now length(comps_minus_X) == 1
    S = comps_minus_X[1]
    comps_G = _c_components_sorted(norm_bidir, V)

    # Line 5: C(G \ X) = {S} and C(G) = {V(G)} -> Hedge witness
    if length(comps_G) == 1
        return (
            ok = false,
            formula = nothing,
            hedge = (F = copy(V), F_prime = copy(S)),
        )
    end

    pi_V = Int[v for v in topo if v in V_set]
    S_set = Set{Int}(S)

    # Line 6: S ∈ C(G)
    if any(==(S), comps_G)
        isnothing(P) && return decided
        factors = IDFormula[]
        for (pos, v_i) in enumerate(pi_V)
            v_i in S_set || continue
            pre = pi_V[1:(pos - 1)]
            push!(factors, _cond_factor(P, v_i, pre, V))
        end
        prod_expr = _id_product(factors)
        marg = _order_by_topo(setdiff(S, Y), topo)
        formula = isempty(marg) ? prod_expr : _marginalise(prod_expr, marg)
        return (ok = true, formula = formula, hedge = nothing)
    end

    # Line 7: S ⊂ S' ∈ C(G)
    S_prime = nothing
    for comp in comps_G
        if issubset(S_set, Set{Int}(comp))
            S_prime = comp
            break
        end
    end
    S_prime === nothing && error("Internal error in Shpitser-Pearl ID: no enclosing c-component for $S")
    X_prime = sort!(intersect(X, S_prime))
    isnothing(P) && return _id_recurse(g, norm_bidir, topo, Y, X_prime, nothing, S_prime)
    S_prime_set = Set{Int}(S_prime)

    factors = IDFormula[]
    for (pos, v_i) in enumerate(pi_V)
        v_i in S_prime_set || continue
        pre = pi_V[1:(pos - 1)]
        push!(factors, _cond_factor(P, v_i, pre, V))
    end
    p_prime = _id_product(factors)
    return _id_recurse(g, norm_bidir, topo, Y, X_prime, _ComputedDist(p_prime), S_prime)
end

function _base_var_label(v::Int, node_names::Union{Nothing, Dict{Int, Symbol}})::String
    if node_names !== nothing && haskey(node_names, v)
        return string(node_names[v])
    end
    return "V$v"
end

function _fresh_prime_label(
    base::String,
    used_labels::Set{String},
)::String
    cand = base * "'"
    while cand in used_labels
        cand *= "'"
    end
    return cand
end

function _format_id_expr(
    f::IDFormula,
    env::Dict{Int, String},
    bound_or_fixed::Set{Int},
    used_labels::Set{String},
    node_names::Union{Nothing, Dict{Int, Symbol}},
)::String
    if f isa IDOne
        return "1"
    elseif f isa IDProbability
        lhs = join([get(env, v, _base_var_label(v, node_names)) for v in f.vars], ", ")
        if isempty(f.given)
            return "P($lhs)"
        else
            rhs = join([get(env, v, _base_var_label(v, node_names)) for v in f.given], ", ")
            return "P($lhs | $rhs)"
        end
    elseif f isa IDSum
        new_env = copy(env)
        new_bound = copy(bound_or_fixed)
        new_used = copy(used_labels)
        var_strs = String[]
        for v in f.vars
            base = _base_var_label(v, node_names)
            if v in bound_or_fixed
                lbl = _fresh_prime_label(base, new_used)
                new_env[v] = lbl
                push!(new_used, lbl)
                push!(var_strs, lbl)
            else
                new_env[v] = base
                push!(new_used, base)
                push!(var_strs, base)
            end
            push!(new_bound, v)
        end
        body_str = _format_id_expr(f.body, new_env, new_bound, new_used, node_names)
        return "∑_{$(join(var_strs, ", "))} $body_str"
    elseif f isa IDProduct
        parts = String[]
        n = length(f.factors)
        for (i, fac) in enumerate(f.factors)
            s = _format_id_expr(fac, env, bound_or_fixed, used_labels, node_names)
            if (fac isa IDSum && i < n) || fac isa IDRatio
                push!(parts, "($s)")
            else
                push!(parts, s)
            end
        end
        return join(parts, " ")
    elseif f isa IDRatio
        num_s = _format_id_expr(f.numerator, env, bound_or_fixed, used_labels, node_names)
        den_s = _format_id_expr(f.denominator, env, bound_or_fixed, used_labels, node_names)
        if f.numerator isa IDSum || f.numerator isa IDProduct || f.numerator isa IDRatio
            num_s = "($num_s)"
        end
        if f.denominator isa IDSum || f.denominator isa IDProduct || f.denominator isa IDRatio
            den_s = "($den_s)"
        end
        return "$num_s / $den_s"
    end
    return string(f)
end

"""
    format_id_formula(f::IDFormula; node_names=nothing, fixed_vars=Int[]) -> String

Render an [`IDFormula`](@ref) as a readable symbolic probability expression,
priming bound summation variables that collide with fixed intervention targets
or outer summation binders.
"""
function format_id_formula(
    f::IDFormula;
    node_names = nothing,
    fixed_vars = Int[],
)::String
    names = if node_names isa Dict{Int, Symbol}
        node_names
    elseif node_names === nothing
        nothing
    else
        Dict{Int, Symbol}(Int(k) => Symbol(v) for (k, v) in pairs(node_names))
    end
    env = Dict{Int, String}()
    used_labels = Set{String}()
    if names !== nothing
        for (k, v) in names
            lbl = string(v)
            env[k] = lbl
            push!(used_labels, lbl)
        end
    end
    for v in fixed_vars
        lbl = _base_var_label(Int(v), names)
        env[Int(v)] = lbl
        push!(used_labels, lbl)
    end
    return _format_id_expr(f, env, Set{Int}(Int.(fixed_vars)), used_labels, names)
end

Base.show(io::IO, f::IDFormula) = print(io, format_id_formula(f))

function _id_inputs(g, bidirected, X, Y, node_names)
    validate_causal_graph(g)
    names = _resolve_node_names(g, node_names)
    norm_bidir = _sp_normalize_bidirected(g, bidirected)
    X_vec = _sp_resolve_nodes(g, X, names, "Treatment")
    Y_vec = _sp_resolve_nodes(g, Y, names, "Outcome")
    isdisjoint(Set(X_vec), Set(Y_vec)) || throw(ArgumentError(
        "Treatment X and outcome Y must be disjoint; got overlap $(intersect(X_vec, Y_vec))",
    ))

    return names, norm_bidir, X_vec, Y_vec
end

"""
    shpitser_pearl_id(g, bidirected, X, Y; node_names=nothing) -> IDResult
    shpitser_pearl_id(g, X, Y; node_names=nothing) -> IDResult
    shpitser_pearl_id(pg::PathGraph, X, Y) -> IDResult

Run the complete Shpitser–Pearl (2006) `ID(y, x, P, G)` algorithm for the
interventional distribution ``P_x(y)`` in an acyclic directed mixed graph
`(g, bidirected)`.

Returns an [`IDResult`](@ref) containing:
- `identifiable`: `true` if identified, `false` if proved non-identifiable
- `identification_status`: `:identified` or `:proved_nonidentifiable`
- `formula` / `formula_string`: symbolic identifying functional when identified
- `hedge`: `(F = ..., F_prime = ...)` hedge witness when non-identifiable
- `c_components`: c-component decomposition of the full graph
"""
function shpitser_pearl_id(
    g::AbstractGraph,
    bidirected,
    X,
    Y;
    node_names = nothing,
)::IDResult
    names, norm_bidir, X_vec, Y_vec = _id_inputs(g, bidirected, X, Y, node_names)
    V_all = collect(1:nv(g))
    comps_all = _c_components_sorted(norm_bidir, V_all)
    topo = _deterministic_toposort(g)

    res = _id_recurse(g, norm_bidir, topo, Y_vec, X_vec, _ObsJoint(), V_all)
    if res.ok
        fstr = format_id_formula(res.formula; node_names = names, fixed_vars = X_vec)
        return IDResult(
            true,
            :identified,
            res.formula,
            fstr,
            nothing,
            comps_all,
        )
    else
        return IDResult(
            false,
            :proved_nonidentifiable,
            nothing,
            "",
            res.hedge,
            comps_all,
        )
    end
end

shpitser_pearl_id(g::AbstractGraph, X, Y; node_names = nothing)::IDResult =
    shpitser_pearl_id(g, Tuple{Int, Int}[], X, Y; node_names = node_names)

shpitser_pearl_id(cg::CausalGraph, X, Y; node_names = nothing)::IDResult =
    shpitser_pearl_id(cg.graph, bidirected_edges(cg), X, Y; node_names = _resolve_node_names(cg, node_names))

shpitser_pearl_id(pg::PathGraph, X, Y)::IDResult =
    shpitser_pearl_id(pg.directed, pg.bidirected, X, Y; node_names = pg.labels)

"""
    identify_formula(g, bidirected, X, Y; node_names=nothing) -> IDResult
    identify_formula(g, X, Y; node_names=nothing) -> IDResult
    identify_formula(cg::CausalGraph, X, Y; node_names=nothing) -> IDResult
    identify_formula(pg::PathGraph, X, Y) -> IDResult

Alias for [`shpitser_pearl_id`](@ref), returning an [`IDResult`](@ref) with the
symbolic identification formula or hedge witness.
"""
identify_formula(g::AbstractGraph, bidirected, X, Y; node_names = nothing)::IDResult =
    shpitser_pearl_id(g, bidirected, X, Y; node_names = node_names)

identify_formula(g::AbstractGraph, X, Y; node_names = nothing)::IDResult =
    shpitser_pearl_id(g, Tuple{Int, Int}[], X, Y; node_names = node_names)

identify_formula(cg::CausalGraph, X, Y; node_names = nothing)::IDResult =
    shpitser_pearl_id(cg, X, Y; node_names = node_names)

identify_formula(pg::PathGraph, X, Y)::IDResult =
    shpitser_pearl_id(pg, X, Y)

"""
    is_identifiable(g, bidirected, X, Y; node_names=nothing) -> Bool
    is_identifiable(g, X, Y; node_names=nothing) -> Bool
    is_identifiable(cg::CausalGraph, X, Y; node_names=nothing) -> Bool
    is_identifiable(pg::PathGraph, X, Y) -> Bool

Return `true` iff ``P_x(y)`` is nonparametrically identifiable in `(g, bidirected)`
according to the Shpitser–Pearl (2006) `ID` algorithm.
"""
function is_identifiable(g::AbstractGraph, bidirected, X, Y; node_names = nothing)::Bool
    _, edges, x, y = _id_inputs(g, bidirected, X, Y, node_names)
    # Fully observed DAGs admit the truncated factorisation.
    isempty(edges) && return true
    return _id_recurse(g, edges, Int[], y, x, nothing, collect(1:nv(g))).ok
end

is_identifiable(g::AbstractGraph, X, Y; node_names = nothing)::Bool =
    is_identifiable(g, (), X, Y; node_names)

is_identifiable(cg::CausalGraph, X, Y; node_names = nothing)::Bool =
    is_identifiable(cg.graph, bidirected_edges(cg), X, Y; node_names = _resolve_node_names(cg, node_names))

is_identifiable(pg::PathGraph, X, Y)::Bool =
    is_identifiable(pg.directed, pg.bidirected, X, Y; node_names = pg.labels)

"""
    identify(g::AbstractGraph, bidirected::AbstractVector{<:Tuple{<:Integer,<:Integer}}, query::TotalEffectQuery; node_names=nothing, missingness=nothing) -> IdentificationResult
    identify(pg::PathGraph, query::TotalEffectQuery; missingness=nothing) -> IdentificationResult

Identify a [`TotalEffectQuery`](@ref) in a semi-Markovian ADMG `(g, bidirected)`
using [`shpitser_pearl_id`](@ref). Returns an [`IdentificationResult`](@ref)
with `strategy = :shpitser_pearl_id` and `identification_status` equal to
`:identified` or `:proved_nonidentifiable`.
"""
function identify(
    g::AbstractGraph,
    bidirected::AbstractVector{<:Tuple{<:Integer, <:Integer}},
    query::TotalEffectQuery;
    node_names = nothing,
    missingness = nothing,
)
    names = _resolve_node_names(g, node_names)
    X = _sp_resolve_node(g, query.treatment, names, "Treatment")
    Y = _sp_resolve_node(g, query.outcome, names, "Outcome")
    norm_bidir = _sp_normalize_bidirected(g, bidirected)
    id_res = shpitser_pearl_id(g, norm_bidir, X, Y; node_names = names)

    T = names === nothing ? Int : Symbol
    empty_vec = T[]
    t_sym = names === nothing ? nothing : get(names, X, nothing)
    y_sym = names === nothing ? nothing : get(names, Y, nothing)
    miss = _missingness_cert(
        missingness;
        graph = g, node_names = names, treatment = t_sym, outcome = y_sym,
    )
    ghash = isempty(norm_bidir) ? graph_fingerprint(g) :
            stable_hash64((graph_fingerprint(g), norm_bidir))

    return IdentificationResult(
        query = query,
        graph_hash = ghash,
        adjustment = empty_vec,
        mediators = empty_vec,
        moc = empty_vec,
        strategy = :shpitser_pearl_id,
        identifiable = id_res.identifiable,
        assumptions = Symbol[:semimarkovian_admg, :positivity, :correct_graph],
        temporal_nodes = Tuple{T, Union{Nothing, Int}}[],
        missingness = miss,
        identification_status = id_res.identification_status,
    )
end

identify(pg::PathGraph, query::TotalEffectQuery; missingness = nothing) =
    identify(pg.directed, pg.bidirected, query; node_names = pg.labels, missingness = missingness)

"""
    identify(cg::CausalGraph, query::TotalEffectQuery; node_names=nothing, missingness=nothing) -> IdentificationResult
    identify(cg::CausalGraph, treatment::Symbol, outcome::Symbol; node_names=nothing, missingness=nothing) -> IdentificationResult

Identify the total causal effect of `treatment` on `outcome` on a
[`CausalGraph`](@ref). Automatically routes to [`shpitser_pearl_id`](@ref)
when `!isempty(bidirected_edges(cg))`, and falls back to backdoor
identification otherwise.
"""
function identify(
    cg::CausalGraph,
    query::TotalEffectQuery;
    node_names = nothing,
    missingness = nothing,
)
    bidir = bidirected_edges(cg)
    names = _resolve_node_names(cg, node_names)
    if !isempty(bidir)
        return identify(cg.graph, bidir, query; node_names = names, missingness = missingness)
    end
    return _identify_backdoor(cg, query; node_names = names, missingness = missingness)
end

function identify(
    cg::CausalGraph,
    treatment::Symbol,
    outcome::Symbol;
    node_names = nothing,
    missingness = nothing,
)
    return identify(
        cg,
        TotalEffectQuery(treatment, outcome);
        node_names = node_names,
        missingness = missingness,
    )
end

export IDFormula, IDOne, IDProbability, IDProduct, IDSum, IDRatio, IDResult
export c_components, format_id_formula, shpitser_pearl_id, identify_formula, is_identifiable
