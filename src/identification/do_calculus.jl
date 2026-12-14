const _PathVariables = Tuple{Vararg{Symbol}}
const _PathInterval = Union{Nothing,Tuple{Float64,Float64}}
_path_variables(xs::Symbol) = (xs,)
_path_variables(xs) = Tuple(sort!(unique!(collect(Symbol, xs))))

"""
    PathEffectQuery(; outcome, intervention, conditioning=(), interval=nothing, value=nothing)

Ask for a conditional path distribution under a perfect intervention, in the
path-level do-calculus of
[Boeken & Mooij (2026)](https://arxiv.org/html/2607.12140v3). Names refer to
vertices in a process or split graph. With `value=nothing` the target path is
a free argument of the resulting formula. A specified value is a symbolic
reference to a prescribed path and requires evidence for any evaluation
outside an observational almost-sure statement.
"""
struct PathEffectQuery{V}
    outcome::_PathVariables
    intervention::_PathVariables
    conditioning::_PathVariables
    interval::_PathInterval
    value::V
end

function PathEffectQuery(; outcome, intervention, conditioning = (), interval = nothing, value = nothing)
    a, b, c = _path_variables.((outcome, intervention, conditioning))
    isempty(a) && throw(ArgumentError("A path query needs an outcome"))
    isempty(b) && throw(ArgumentError("A path query needs an intervention target"))
    isdisjoint(a,b) && isdisjoint(a,c) && isdisjoint(b,c) ||
        throw(ArgumentError("Outcome, intervention and conditioning must be disjoint"))
    if interval !== nothing
        start, stop = interval
        0 <= start < stop < Inf || throw(ArgumentError("Invalid intervention interval $interval"))
        interval = (Float64(start), Float64(stop))
    end
    return PathEffectQuery(a, b, c, interval, value)
end

"""A symbolic probability expression over path variables."""
abstract type AbstractPathExpression end

"""
A family of probability kernels. `given` holds ordinary conditioning
variables, whereas `actions` indexes a law under perfect intervention.
`bindings` preserves the intervention arguments after an action–observation
exchange. Each kernel carries the exact graph domain in `domain`.
"""
struct PathKernel <: AbstractPathExpression
    outcomes::_PathVariables
    given::_PathVariables
    actions::_PathVariables
    bindings::_PathVariables
    domain::NamedTuple
    function PathKernel(outcomes, given, actions, bindings, domain::NamedTuple)
        a,b,c,d = _path_variables.((outcomes,given,actions,bindings))
        isempty(a) && throw(ArgumentError("A probability kernel requires outcomes"))
        isdisjoint(a,b) && isdisjoint(a,c) && isdisjoint(b,c) && issubset(d,b) ||
            throw(ArgumentError("Inconsistent kernel arguments or intervention bindings"))
        new(a,b,c,d,domain)
    end
end

"""
A product of path kernels, ordered by conditional dependence. The binders
and measures in any enclosing integral determine the meaning of the product.
"""
struct PathProduct <: AbstractPathExpression
    factors::Tuple{Vararg{AbstractPathExpression}}
    function PathProduct(factors)
        flat = AbstractPathExpression[]
        for f in factors
            f isa PathProduct ? append!(flat,f.factors) : push!(flat,f)
        end
        isempty(flat) && throw(ArgumentError("A product requires factors"))
        # Flatten associative products while preserving kernel composition order.
        new(Tuple(flat))
    end
end

"""Integrate the given integrand over `variables` under the explicit path kernel `measure`."""
struct PathIntegral <: AbstractPathExpression
    variables::_PathVariables
    integrand::AbstractPathExpression
    measure::PathKernel
    function PathIntegral(variables, integrand, measure::PathKernel)
        xs = _path_variables(variables)
        xs == measure.outcomes || throw(ArgumentError("Integral and measure variables disagree"))
        new(xs,integrand,measure)
    end
end

"""Marginalise `variables` from a joint path kernel."""
struct PathMarginalisation <: AbstractPathExpression
    variables::_PathVariables
    joint::PathKernel
    function PathMarginalisation(variables, joint::PathKernel)
        xs = _path_variables(variables)
        issubset(xs,joint.outcomes) || throw(ArgumentError("Can only marginalise joint outcomes"))
        new(xs,joint)
    end
end

"""Graphical and evidential assessment of one proposed rule application."""
struct PathRuleCheck
    passed::Bool
    rule::Int
    input::PathKernel
    output::PathKernel
    separation::Union{Nothing,SigmaSeparationReport}
    certificate::PathCertificate
    theorem::String
    scope::NamedTuple
end

"""An explicit probability or do-calculus rewrite, with its input and output."""
struct PathProofStep
    rule::Symbol
    input::AbstractPathExpression
    output::AbstractPathExpression
    variables::_PathVariables
    check::Union{Nothing,PathRuleCheck}
end

"""Result of bounded search for a path formula and its replayable proof steps."""
struct PathDerivation
    query::PathEffectQuery
    initial::PathKernel
    formula::Union{Nothing,AbstractPathExpression}
    steps::Tuple{Vararg{PathProofStep}}
    identification_status::Symbol
    certificate::PathCertificate
    explored::Int
    reason::Symbol
end

_path_vertex(g::PathGraph, v::Integer) = Int(v)
function _path_vertex(g::PathGraph, v::Symbol)
    result = findfirst(==(v), g.labels)
    result === nothing && throw(ArgumentError("Unknown path vertex $v"))
    return result
end
_path_vertices(g, xs::Union{Symbol,Integer}) = [_path_vertex(g, xs)]
_path_vertices(g, ::Nothing) = Int[]
_path_vertices(g, xs) = Int[_path_vertex(g, x) for x in xs]

function sigma_separation_report(g::PathGraph, X, Y, Z)
    x, y, z = (_path_vertices(g, group) for group in (X, Y, Z))
    return sigma_separation_report(g.directed, g.bidirected, x, y, z)
end
function sigma_separated(g::PathGraph, X, Y, Z; kwargs...)
    x, y, z = (_path_vertices(g, group) for group in (X, Y, Z))
    return sigma_separated(g.directed, g.bidirected, x, y, z; kwargs...)
end
acyclify(g::PathGraph) = acyclify(g.directed, g.bidirected)
replay_sigma_witness(g::PathGraph, report::SigmaSeparationReport) =
    replay_sigma_witness(g.directed, g.bidirected, report)

function _path_applicability(g, q)
    foreach(x -> _path_vertices(g, x), (q.outcome, q.intervention, q.conditioning))
    g.kind in (:process, :split) || return :unsupported_graph
    q.interval === nothing && return :applicable
    g.kind === :split || return :requires_time_split
    for v in _path_vertices(g, q.intervention)
        support = g.nodes[v].temporal_support
        support isa IntervalSupport && (support.start, support.stop) == q.interval ||
            return :unaligned_intervention_interval
    end
    return :applicable
end

function _path_domain(g, q)
    return (; graph_hash = g.fingerprint, graph_kind = g.kind, interval = q.interval,
            target = q.intervention, value = q.value)
end

function _path_evidence(evidence, key, scope, description)
    matches = [o for o in evidence if o.key === key && o.scope == scope]
    isempty(matches) && return PathObligation(key; justification = description, scope)
    for state in (:contradicted, :unresolved, :assumed, :established), item in matches
        item.state === state && return item
    end
    error("Invalid path evidence")
end

function _path_base_evidence(g, q, evidence, rule)
    requirements = [
        :causal_sde => "The mechanisms are a causal SDE system in the sense of the theorem",
        :nondegenerate_noise => "The theorem's fresh exogenous noise condition holds",
    ]
    if g.kind === :split
        push!(requirements, :assumption_1 => "Assumption 1 holds in the parent causal SDE system",
              :eligible_partition => "The graph represents the theorem's interval-split system")
    else
        push!(requirements,
              :essential_unique_solvability => "All endogenous subsets are essentially uniquely solvable")
    end
    obligations = PathObligation[
        _path_evidence(evidence, key, (;), description) for (key, description) in requirements
    ]
    if rule != 1
        scope = _path_domain(g, q)
        push!(obligations, _path_evidence(evidence, :admissibility, scope,
            "The prescribed intervention is admissible on these targets and this interval"))
    end
    return obligations
end

function _rule_kernels(g, q, rule, conditioning)
    a, b = q.outcome, q.intervention
    c = _path_variables(conditioning)
    domain = _path_domain(g, q)
    ac = _path_variables((b..., c...))
    observational = PathKernel(a, c, (), (), domain)
    conditioned = PathKernel(a, ac, (), rule == 2 ? b : (), domain)
    action = PathKernel(a, c, b, (), domain)
    return rule == 1 ? (conditioned, observational) : (action, rule == 2 ? conditioned : observational)
end

function _rule_directed_graph(g, q, rule)
    rule == 1 && return g.directed
    directed = SimpleDiGraph{Int}(g.directed)
    for target in _path_vertices(g, q.intervention)
        add_vertex!(directed)
        add_edge!(directed, nv(directed), target)
    end
    return directed
end

function _rule_separation(g, q, rule, conditioning)
    rule == 1 && return sigma_separation_report(g, q.outcome, q.intervention, conditioning)
    directed = _rule_directed_graph(g, q, rule)
    regime_nodes = nv(g.directed)+1:nv(directed)
    z = _path_vertices(g, conditioning)
    rule == 2 && append!(z, _path_vertices(g, q.intervention))
    return sigma_separation_report(directed, g.bidirected, _path_vertices(g, q.outcome), regime_nodes, z)
end

function _rule_check(g, q, rule, conditioning, evidence)
    c = _path_variables(conditioning)
    isdisjoint(c, q.outcome) && isdisjoint(c, q.intervention) ||
        throw(ArgumentError("The rule's conditioning variables must be disjoint from outcome and target"))
    input, output = _rule_kernels(g, q, rule, c)
    applicable = _path_applicability(g, q)
    separation = applicable === :applicable ? _rule_separation(g, q, rule, c) : nothing
    theorem = if g.kind === :split
        "Boeken and Mooij (2026), Theorem 15"
    else
        "Boeken and Mooij (2026), Theorem 12"
    end
    domain = input.domain
    scope = (; domain, conditioning = c, outcome = q.outcome,
             equality_under = rule == 1 ? :joint_observational_conditioning :
                              rule == 2 ? :conditional_observational_at_target : :observational_conditioning,
             target_scope = rule == 1 ? :joint_observational :
                            rule == 2 ? :eligible_observational_almost_sure : :prescribed)
    obligations = _path_base_evidence(g, q, evidence, rule)
    if rule != 1
        support_scope = (; domain, conditioning = c)
        prefix = "rule$rule"
        if !isempty(c)
            push!(obligations, _path_evidence(evidence, Symbol(prefix * "_forward_ac"), support_scope,
                "Observational conditioning law is absolutely continuous with respect to the interventional law"))
            push!(obligations, _path_evidence(evidence, Symbol(prefix * "_reverse_ac"), support_scope,
                "Interventional conditioning law is absolutely continuous with respect to the observational law"))
        end
        if rule == 2 && q.value !== nothing
            push!(obligations, _path_evidence(evidence, :rule2_target_scope, scope,
                "An independent pointwise argument extends the almost-sure exchange to this prescribed path"))
        end
    end
    checked = separation !== nothing && separation.separated
    regime_nodes = rule == 1 ? () : Tuple(label => (nv(g.directed) + j)
                                          for (j, label) in enumerate(q.intervention))
    context = (; applicability = applicable, scope, rule, theorem, regime_nodes,
               transformation = rule == 1 ? :original : :append_intervention_nodes)
    certificate = PathCertificate(:do_rule; context, obligations, checked,
                                  evidence = separation === nothing ? nothing : separation.certificate)
    passed = checked && certificate_status(certificate) !== :contradicted
    return PathRuleCheck(passed, rule, input, output, separation, certificate, theorem, scope)
end

"""
    check_do_rule(g, query, rule; obligations=())

Test a deletion (Rules 1 and 3) or action-to-observation exchange (Rule 2)
following [Boeken & Mooij (2026), Theorems 12 and 15](https://arxiv.org/html/2607.12140v3)
(process graph and time-split graph respectively). The augmented graph retains
the original edges and adds intervention nodes. The certificate records the
equality's scope and both directions of domination when inferring an
interventional conditional from observations.
"""
function check_do_rule(g::PathGraph, q::PathEffectQuery, rule::Integer; obligations = ())
    rule in 1:3 || throw(ArgumentError("Use do-calculus rule 1, 2 or 3"))
    return _rule_check(g, q, Int(rule), q.conditioning, obligations)
end

# These keys contain the graph, path arguments, conditioning and integration scope.
_path_key(k::PathKernel) = (:kernel, k.outcomes, k.given, k.actions, k.bindings, k.domain)
_path_key(p::PathProduct) = (:product, Tuple(_path_key(f) for f in p.factors))
_path_key(i::PathIntegral) = (:integral, i.variables, _path_key(i.integrand), _path_key(i.measure))
_path_key(m::PathMarginalisation) = (:marginalisation, m.variables, _path_key(m.joint))

_path_observational(k::PathKernel) = isempty(k.actions)
_path_observational(i::PathIntegral) = _path_observational(i.integrand) && _path_observational(i.measure)
_path_observational(p::PathProduct) = all(_path_observational, p.factors)

function _path_step(g, q, input, operation, variables, evidence)
    all(in(g.labels), variables) && variables == _path_variables(variables) || return nothing
    if operation === :total_probability
        input isa PathKernel && !isempty(variables) && input.outcomes == q.outcome &&
            input.actions == q.intervention || return nothing
        isdisjoint(variables, (input.outcomes..., input.given..., input.actions...)) || return nothing
        given = _path_variables((input.given..., variables...))
        integrand = PathKernel(input.outcomes, given, input.actions, (), input.domain)
        measure = PathKernel(variables, input.given, input.actions, (), input.domain)
        output = PathIntegral(variables, integrand, measure)
        return PathProofStep(operation, input, output, variables, nothing)
    end
    rule, weight = if operation === :exchange_action
        (2, false)
    elseif operation === :delete_action
        (3, false)
    elseif operation === :delete_weight_action
        (3, true)
    else
        return nothing
    end
    kernel = weight && input isa PathIntegral ? input.measure :
             !weight && input isa PathIntegral ? input.integrand : input
    kernel isa PathKernel && kernel.actions == q.intervention || return nothing
    weight && !(input isa PathIntegral) && return nothing
    variables == kernel.given || return nothing
    local_query = PathEffectQuery(; outcome = kernel.outcomes, intervention = q.intervention,
                                  conditioning = kernel.given, q.interval, q.value)
    check = check_do_rule(g, local_query, rule; obligations = evidence)
    check.passed && isequal(_path_key(check.input), _path_key(kernel)) || return nothing
    output = if input isa PathIntegral
        weight ? PathIntegral(input.variables, input.integrand, check.output) :
                 PathIntegral(input.variables, check.output, input.measure)
    else
        check.output
    end
    return PathProofStep(operation, input, output, variables, check)
end

function _path_derivation(g, q, initial, formula, steps, explored, reason)
    proven = formula !== nothing
    evidence = Tuple(unique!([o for s in steps if s.check !== nothing for o in s.check.certificate.obligations]))
    context = (; domain = initial.domain, conditioning = q.conditioning,
               outcome = q.outcome, reason)
    certificate = PathCertificate(:derivation; context, obligations = evidence, checked = proven)
    status = is_certified(certificate) ? :identified :
             reason in (:unsupported_graph, :requires_time_split, :unaligned_intervention_interval) ?
             :unsupported_model_class : :not_identified_by_procedure
    return PathDerivation(q, initial, formula, steps, status, certificate, explored, reason)
end

"""
    derive_do_formula(g, query; max_depth=6, max_states=1024, obligations=())

Search breadth-first over single action deletions, action–observation
exchanges and the law of total probability, applying the path-level
do-calculus of [Boeken & Mooij (2026)](https://arxiv.org/html/2607.12140v3).
Adjustment candidates are subsets of the other path vertices. A conditional
formula carries the undischarged premises and retains
`:not_identified_by_procedure` until those premises are established. Search
exhaustion is a procedural result.
"""
function derive_do_formula(g::PathGraph, q::PathEffectQuery; max_depth::Integer = 6,
                           max_states::Integer = 1024, obligations = ())
    max_depth >= 0 || throw(ArgumentError("max_depth must be nonnegative"))
    max_states >= 1 || throw(ArgumentError("max_states must be positive"))
    initial, _ = _rule_kernels(g, q, 3, q.conditioning)
    applicable = _path_applicability(g, q)
    applicable === :applicable || return _path_derivation(g, q, initial, nothing, (), 0, applicable)
    queue = Tuple{AbstractPathExpression,Tuple}[(initial, ())]
    visited = Set{Any}([_path_key(initial)])
    candidates = sort!(setdiff(g.labels, q.outcome, q.intervention, q.conditioning))
    conditional = nothing
    limit = :exhausted
    explored = 0
    for (expr, steps) in queue
        explored += 1
        if _path_observational(expr)
            result = _path_derivation(g, q, initial, expr, steps, explored, :derived)
            replayed = replay_derivation(g, result; obligations)
            is_certified(replayed) && return result
            certificate_status(replayed) === :conditional && conditional === nothing && (conditional = result)
            continue
        end
        if length(steps) >= max_depth
            limit === :state_limit || (limit = :depth_limit)
            continue
        end
        proposed = Tuple{Symbol,_PathVariables}[]
        kernel = expr isa PathIntegral ? expr.integrand : expr
        if kernel isa PathKernel && !isempty(kernel.actions)
            push!(proposed, (:delete_action, kernel.given), (:exchange_action, kernel.given))
        end
        if expr isa PathIntegral && !isempty(expr.measure.actions)
            push!(proposed, (:delete_weight_action, expr.measure.given))
        end
        if isempty(steps)
            max_mask = (big(1) << length(candidates)) - 1
            mask_limit = min(max_mask, max_states)
            for mask in 1:mask_limit
                variables = Tuple(v for (i,v) in enumerate(candidates) if isodd(mask >> (i-1)))
                push!(proposed, (:total_probability, variables))
            end
            mask_limit < max_mask && (limit = :state_limit)
        end
        for (operation, variables) in proposed
            step = _path_step(g, q, expr, operation, variables, obligations)
            step === nothing && continue
            key = _path_key(step.output)
            key in visited && continue
            if length(queue) >= max_states
                limit = :state_limit
                break
            end
            push!(visited, key)
            push!(queue, (step.output, (steps..., step)))
        end
    end
    conditional === nothing || return conditional
    return _path_derivation(g, q, initial, nothing, (), explored, limit)
end

_sigma_key(r::Nothing) = nothing
_sigma_key(r::SigmaSeparationReport) =
    (r.separated, r.walk, r.edges, r.triples, r.blocked_triples, r.components, r.certificate.context)
_check_key(c::Nothing) = nothing
_check_key(c::PathRuleCheck) =
    (c.passed, c.rule, _path_key(c.input), _path_key(c.output), c.theorem, c.scope,
     _sigma_key(c.separation), c.certificate.context)

"""
    replay_derivation(g, proof; obligations=())

Reconstruct each input, output, graph transformation and rule check using
the current graph and caller-supplied evidence. A changed graph, altered
step or contradicted premise invalidates replay. Evidence in the supplied
proof cannot discharge its own obligations.
"""
function replay_derivation(g::PathGraph, proof::PathDerivation; obligations = ())
    q = proof.query
    initial, _ = _rule_kernels(g, q, 3, q.conditioning)
    context = (; domain = initial.domain, conditioning = q.conditioning, outcome = q.outcome)
    invalid(reason) = PathCertificate(:derivation; context = (; context..., reason), checked = false)
    isequal(_path_key(initial), _path_key(proof.initial)) || return invalid(:initial_mismatch)
    applicable = _path_applicability(g, q)
    applicable === :applicable || return invalid(applicable)
    proof.formula === nothing && return invalid(:no_formula)
    expression = initial
    replayed = PathProofStep[]
    for supplied in proof.steps
        step = _path_step(g, q, expression, supplied.rule, supplied.variables, obligations)
        if step === nothing
            # Distinguish a contradicted premise from an invalid structural rewrite.
            candidate = _path_step(g, q, expression, supplied.rule, supplied.variables,
                                   [o for o in obligations if o.state !== :contradicted])
            if candidate !== nothing && candidate.check !== nothing
                denied = Tuple(o for o in obligations if o.state === :contradicted &&
                               any(x -> x.key === o.key && x.scope == o.scope,
                                   candidate.check.certificate.obligations))
                isempty(denied) || return PathCertificate(:derivation; context,
                                                            obligations = denied, checked = false)
            end
            return invalid(:invalid_step)
        end
        isequal(_path_key(step.input), _path_key(supplied.input)) &&
            isequal(_path_key(step.output), _path_key(supplied.output)) &&
            isequal(_check_key(step.check), _check_key(supplied.check)) ||
            return invalid(:step_mismatch)
        if step.check !== nothing
            report = step.check.separation
            directed = _rule_directed_graph(g, q, step.check.rule)
            replay_sigma_witness(directed, g.bidirected, report) ||
                return invalid(:separation_mismatch)
        end
        expression = step.output
        push!(replayed, step)
    end
    isequal(_path_key(expression), _path_key(proof.formula)) &&
        _path_observational(expression) || return invalid(:formula_mismatch)
    return _path_derivation(g, q, initial, expression, Tuple(replayed), length(replayed), :derived).certificate
end

export PathEffectQuery, AbstractPathExpression, PathKernel, PathProduct, PathIntegral, PathMarginalisation
export PathRuleCheck, PathProofStep, PathDerivation, check_do_rule, derive_do_formula, replay_derivation
