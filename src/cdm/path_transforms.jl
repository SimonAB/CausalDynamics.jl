export time_split, collapse, marginalise, subsample, path_certificate

# A graph view and a numerical law are deliberately separate products.
function _path_node(node, support, representation=:trajectory)
    TemporalNodeSpec(node.name, support, representation, node.referent, node.causal_role)
end

# A closure's printed name alone does not distinguish two parameterisations.
# Also include its captured values. Changes to globals require semantics_id.
_path_capture(f) = f isa Function ? ntuple(i -> getfield(f,i),fieldcount(typeof(f))) : ()
function _path_captures(m)
    coeffs(dict) = [(k,_path_capture(dict[k])) for k in sort!(collect(keys(dict)))]
    return ([(_path_capture(f.drift), _path_capture(f.prehistory),
              coeffs(f.diffusion), coeffs(f.jumps)) for f in m.mechanisms],
            [(_path_capture(j.intensity),_path_capture(j.mark)) for j in m.jump_drivers],
            [_path_capture(f) for f in values(m.observations)])
end

function path_graph(m::DynamicSCM)
    g = SimpleDiGraph(length(m.names))
    shared = Dict{Symbol,Vector{Int}}()
    for (i, f) in enumerate(m.mechanisms)
        parents = copy(f.parents)
        for j in m.jump_drivers
            haskey(f.jumps, j.name) && append!(parents, j.parents)
        end
        for x in parents
            k = m.spec.index[x]
            k == i || add_edge!(g, k, i)
        end
        for w in union(f.drivers, keys(f.jumps))
            push!(get!(shared, w, Int[]), i)
        end
    end
    pairs = [(i,j) for vs in values(shared) for i in vs for j in vs if i < j]
    nodes = [_path_node(f.temporal, IntervalSupport(m.tspan...)) for f in m.mechanisms]
    # Explicit versioning is necessary for callbacks reading external mutable state.
    semantics = (m.semantics_id, m.parameters, m.permitted_interventions,
                 m.mechanisms, m.jump_drivers, m.observations, _path_captures(m))
    PathGraph(g, pairs, m.names; nodes, semantics)
end

struct ReducedDSCM
    original::DynamicSCM
    executable::DynamicSCM
    names::Vector{Symbol}
    tspan::Tuple{Float64,Float64}
    eliminated::Vector{Symbol}
    route::Symbol
    certificate::PathCertificate
end

const _PathProcess = Union{DynamicSCM,ReducedDSCM}

struct PartitionedDSCM{M<:_PathProcess}
    model::M
    times::Vector{Float64}
    kind::Symbol
    certificate::PathCertificate
end

"""
    path_certificate(transformation)
    path_certificate(solution; obligations=())

Return the obligations and provenance recorded for a marginalisation, time split
or sampling operation. For a numerical solution record the model, realised
schedule and exogenous coupling. Mathematical solvability, admissibility and
regularity remain separate from solver success. Supply evidence with the
exact scope returned by the initial certificate.
"""
path_certificate(m::Union{ReducedDSCM,PartitionedDSCM}) = m.certificate

function path_certificate(s::DSCMSolution; obligations=())
    actions = Tuple(_dscm_normalise(a) for a in _dscm_interventions(s.interventions))
    scope = (; model=s.diagnostics.model_hash, coordinates=Tuple(s.names),
             regime=stable_hash64(actions))
    required = [:essential_unique_solvability => "The intervened system has a unique solution"]
    isempty(actions) || push!(required,:admissibility => "The schedule and policy information are admissible")
    any(a -> a.kind === :path,actions) &&
        push!(required,:path_regularity => "The prescribed paths have the declared left limits and regularity")
    claims = [_path_evidence(obligations,key,scope,description) for (key,description) in required]
    context = (; scope..., coupling=stable_hash64(s.replay), starts=Tuple(s.diagnostics.starts),
               changed=Tuple(s.diagnostics.changed), unchanged=Tuple(s.diagnostics.unchanged))
    PathCertificate(:execution; context, obligations=claims, checked=s.diagnostics.retcode === :success,
                    evidence=(; actions, replay=s.replay, diagnostics=s.diagnostics))
end

function _path_grid(times, span; partition=false)
    grid = Float64[times...]
    !isempty(grid) && all(isfinite, grid) && all(>(0), diff(grid)) &&
        first(span) ≤ first(grid) ≤ last(grid) ≤ last(span) ||
        throw(ArgumentError("times must be finite, strictly increasing and within the horizon"))
    if partition && (length(grid) < 2 || (first(grid),last(grid)) != span)
        throw(ArgumentError("a partition must include both ends of the horizon"))
    end
    grid
end

function _path_view(model, times, kind)
    grid = _path_grid(times, model.tspan; partition=kind === :split)
    context = (original=path_graph(model).fingerprint, times=Tuple(grid), kind=kind)
    obligations = model isa ReducedDSCM ? model.certificate.obligations : ()
    cert = PathCertificate(kind; context, obligations,
        evidence=kind === :split ? :left_closed_terminal_included : :evaluation_only)
    PartitionedDSCM(model, grid, kind, cert)
end

"""
    time_split(model, partition)
    time_split(solution, partition)

Partition the whole horizon into left-closed intervals, including the final
endpoint in the last piece. At a boundary the new increment starts from the
preceding left limit, so a jump belongs to the new piece. Numerical splitting
retains the original driving noise jointly. [Boeken & Mooij, Definition 8](https://arxiv.org/html/2607.12140v3#S7).
"""
time_split(m::_PathProcess, times) = _path_view(m, times, :split)

"""
    subsample(model, times)
    subsample(solution, times)

Keep right-continuous evaluations at the stated visits
([Boeken & Mooij, Definitions 10–11](https://arxiv.org/html/2406.01161v4#S5)).
The model evaluates the full history internally. The returned records exclude
paths between visits and carry no assumption of first-order Markov dependence.
"""
subsample(m::_PathProcess, times) = _path_view(m, times, :sampled)

function subsample(s::DSCMSolution, times)
    grid = _path_grid(times, (first(s.t), last(s.t)))
    values = [path_value(s, x, t) for x in s.names, t in grid]
    return (names=copy(s.names), t=grid, values=values)
end

"""
    collapse(split)

Rejoin a partitioned model or its trajectory increments
([Boeken & Mooij, Definitions 12–13](https://arxiv.org/html/2406.01161v4#S5)).
Endpoint samples alone do not determine the original trajectory.
"""
function collapse(v::PartitionedDSCM)
    v.kind === :split || throw(ArgumentError("cannot reconstruct a path from visits"))
    v.model
end

function path_graph(v::ReducedDSCM)
    ids = [v.original.spec.index[x] for x in v.names]
    pg = _path_projection(path_graph(v.original), ids)
    PathGraph(pg.directed, pg.bidirected, pg.labels; nodes=pg.nodes, kind=:marginal,
        semantics=(pg.fingerprint, v.route, path_graph(v.executable).fingerprint))
end

function path_graph(v::PartitionedDSCM)
    pg = path_graph(v.model)
    sampled = v.kind === :sampled
    count = length(v.times) - !sampled
    n = length(pg.labels)
    g = SimpleDiGraph(n*count)
    pairs = Tuple{Int,Int}[]
    labels = Symbol[]
    nodes = TemporalNodeSpec[]
    # For a history functional every preceding piece of a parent can matter.
    # For sampled endpoints unresolved innovations can persist through memory.
    reach = sampled ? [findall(!iszero, bfs_parents(pg.directed,i)) for i in 1:n] : Vector{Int}[]
    for k in 1:count
        offset = n*(k-1)
        t = v.times[k]
        for (i,node) in enumerate(pg.nodes)
            push!(labels, Symbol(pg.labels[i], "_", sampled ? k-1 : k))
            push!(nodes, sampled ? _path_node(node,PointSupport(t),:state) :
                  _path_node(node,IntervalSupport(t,v.times[k+1])))
            if sampled
                for j in union(i:i,reach[i]), b in k+1:count
                    add_edge!(g,offset+i,n*(b-1)+j)
                end
            else
                for a in 1:k-1
                    add_edge!(g,n*(a-1)+i,offset+i)
                end
                for parent in inneighbors(pg.directed,i), a in 1:k
                    add_edge!(g,n*(a-1)+parent,offset+i)
                end
            end
        end
        if !sampled
            append!(pairs, ((offset+i,offset+j) for (i,j) in pg.bidirected))
        end
    end
    if sampled
        # Conservative projection. A common innovation may reach several
        # coordinates and later visits even with independent driving increments.
        descendants = [union(i:i, reach[i]) for i in 1:n]
        active = v.model isa ReducedDSCM ? (1:n) :
            findall(f -> !isempty(f.drivers) || !isempty(f.jumps), v.model.mechanisms)
        sources = [descendants[i] for i in active]
        append!(sources, [union(descendants[i],descendants[j]) for (i,j) in pg.bidirected])
        for source in sources
            targets = [n*(k-1)+j for k in 1:count if v.times[k] > 0 for j in source]
            for i in targets, j in targets
                i < j && push!(pairs, (i,j))
            end
        end
    end
    kind = !sampled && v.model isa ReducedDSCM ? :marginal : v.kind
    PathGraph(g, pairs, labels; kind, nodes, semantics=(pg.fingerprint,v.times,v.kind))
end

struct PathPieces{S}
    names::Vector{Symbol}
    partition::Vector{Float64}
    pieces::Vector{NamedTuple{(:t,:values,:left,:stop_left),
        Tuple{Vector{Float64},Matrix{Float64},Matrix{Float64},Vector{Float64}}}}
    metadata::S
end

function time_split(s::DSCMSolution, times)
    grid = _path_grid(times, (first(s.t),last(s.t)); partition=true)
    metadata = (; s.replay, s.diagnostics, s.interventions, s.events, s.saveat, s.saved)
    knots = sort!(unique!(vcat(s.t, grid)))
    pieces = map(1:length(grid)-1) do k
        a,b = grid[k],grid[k+1]
        ts = filter(t -> a ≤ t < b || (t == b == last(grid)), knots)
        origin = k == 1 ? zeros(length(s.names)) : [path_value(s,x,a; side=:left) for x in s.names]
        values = [path_value(s,x,t) for x in s.names, t in ts] .- origin
        left = [path_value(s,x,t; side=:left) for x in s.names, t in ts] .- origin
        stop_left = [path_value(s,x,b; side=:left) for x in s.names] .- origin
        (t=ts, values=values, left=left, stop_left=stop_left)
    end
    PathPieces(copy(s.names),grid,pieces,metadata)
end

function collapse(s::PathPieces)
    length(s.pieces) + 1 == length(s.partition) ||
        throw(ArgumentError("incompatible number of path pieces"))
    origin = zeros(length(s.names))
    t = Float64[]
    right, left = Matrix{Float64}[], Matrix{Float64}[]
    for (k,piece) in enumerate(s.pieces)
        !isempty(piece.t) && first(piece.t) == s.partition[k] &&
            (k == length(s.pieces) ? last(piece.t) == s.partition[k+1] :
                                     last(piece.t) < s.partition[k+1]) ||
            throw(ArgumentError("incompatible segment boundaries"))
        size(piece.left) == size(piece.values) == (length(origin),length(piece.t)) &&
            length(piece.stop_left) == length(origin) ||
            throw(DimensionMismatch("incompatible path coordinates"))
        k == 1 || all(iszero,view(piece.left,:,1)) ||
            throw(ArgumentError("a subsequent piece must start with zero left increment"))
        append!(t,piece.t)
        push!(right,piece.values .+ origin)
        push!(left,piece.left .+ origin)
        origin .+= piece.stop_left
    end
    _path_grid(t,(first(s.partition),last(s.partition)); partition=true)
    m = s.metadata
    DSCMSolution(s.names,t,hcat(right...),hcat(left...),m.saveat,m.saved,
                 m.replay,m.diagnostics,m.interventions,m.events)
end

function solve_dscm(v::PartitionedDSCM; kwargs...)
    s = solve_dscm(v.model; kwargs...)
    v.kind === :split ? time_split(s,v.times) : subsample(s,v.times)
end

# Limit the supplied solution operator's information to the requested prefix.
struct _PrefixHistory{H}
    history::H
    time::Float64
    side::Symbol
end
function (h::_PrefixHistory)(x, s=h.time; side=:default)
    s <= h.time || throw(DSCMSolverError(:history,h.time,"future read in solution map"))
    if s == h.time && h.side === :left
        side === :right && throw(DSCMSolverError(:history,h.time,"right limit unavailable"))
        side = :left
    end
    h.history(x,s; side)
end

struct _SubstitutedHistory{H,M,P}
    history::H
    time::Float64
    maps::M
    parameters::P
    allowed::Vector{Symbol}
end
function (h::_SubstitutedHistory)(x, s=h.time; side=:default)
    x in h.allowed || throw(DSCMSolverError(:history,h.time,"undeclared parent $x"))
    haskey(h.maps,x) || return h.history(x,s; side)
    isfinite(s) && s <= h.time || throw(DSCMSolverError(:history,h.time,"invalid solution time"))
    side in (:default,:left,:right) || throw(ArgumentError("invalid limit"))
    prefix = _PrefixHistory(h.history,Float64(s),side)
    _dscm_real(h.maps[x](s,prefix,h.parameters),s,"solution for $x")
end

function _substituted_model(model, hidden, maps)
    keys_set = Set(keys(maps))
    keys_set == Set(hidden) || throw(ArgumentError("supply a solution for every eliminated coordinate"))
    for f in model.mechanisms
        if f.name in hidden && (!isempty(f.drivers) || !isempty(f.jumps))
            throw(ArgumentError("use lazy marginalisation to retain stochastic drivers of $(f.name)"))
        end
    end
    # A retained parent of a hidden subsystem becomes a potential history
    # input. Restrict the solver interface to those declared dependencies.
    function expand(parents)
        seen = Set{Symbol}()
        stack = copy(parents)
        while !isempty(stack)
            x = pop!(stack)
            x in seen && continue
            push!(seen,x)
            x in hidden && append!(stack, model.mechanisms[model.spec.index[x]].parents)
        end
        [x for x in model.names if x in seen && x ∉ hidden]
    end
    function wrap(f,parents)
        isempty(intersect(parents,hidden)) && return f
        return (t,h,p,args...) -> _dscm_eval(f,t,_SubstitutedHistory(h,t,maps,p,parents),p,args...)
    end
    function substitute(f)
        isempty(intersect(f.parents,hidden)) && return f
        PathMechanism(f.name; initial=f.initial, prehistory=f.prehistory,
            temporal=f.temporal, parents=expand(f.parents), drivers=f.drivers,
            drift=wrap(f.drift,f.parents), history=:path,
            diffusion=Dict(k=>wrap(v,f.parents) for (k,v) in f.diffusion),
            jumps=Dict(k=>wrap(v,f.parents) for (k,v) in f.jumps))
    end
    mechanisms = [substitute(f) for f in model.mechanisms if f.name ∉ hidden]
    jumps = [JumpDriver(j.name; intensity=wrap(j.intensity,j.parents), bound=j.bound,
                         parents=expand(j.parents), mark=j.mark) for j in model.jump_drivers]
    DynamicSCM(model; mechanisms, jump_drivers=jumps, observations=NamedTuple())
end

"""
    marginalise(model, hidden; solutions=nothing, route=:lazy, obligations=())

Retain the joint numerical dynamics internally by default, returning only
the remaining coordinates. Alternatively supply deterministic solution maps
`name => (t, history, parameters) -> value` for the eliminated subsystem.
Use `route=:analytic` for a declared analytic identity or `:numerical` for
an approximate map. Maps see only the retained history up to the requested
time. Eliminate stochastic coordinates lazily to preserve their drivers.
Solvability and correctness of supplied maps remain explicit obligations.
See [Boeken & Mooij, Definition 6](https://arxiv.org/html/2607.12140v3#S4).
"""
function marginalise(model::_PathProcess, hidden; solutions=nothing,
                     route=isnothing(solutions) ? :lazy : :numerical, obligations=())
    xs = hidden isa Symbol ? [hidden] : Symbol[hidden...]
    !isempty(xs) && allunique(xs) && all(in(model.names),xs) ||
        throw(ArgumentError("specify distinct retained coordinates to eliminate"))
    names = setdiff(model.names,xs)
    isempty(names) && throw(ArgumentError("retain at least one coordinate"))
    route in (:lazy,:analytic,:numerical) && ((route === :lazy) == isnothing(solutions)) ||
        throw(ArgumentError("use :lazy without solutions or :analytic/:numerical with solutions"))
    original = model isa DynamicSCM ? model : model.original
    eliminated = setdiff(original.names,names)
    if model isa ReducedDSCM && (route !== :lazy || model.route !== :lazy)
        throw(ArgumentError("supply joint solution maps on the original system"))
    end
    executable = route === :lazy ? original : _substituted_model(original,xs,Dict(pairs(solutions)))
    claims = PathObligation[obligations...]
    required = [:essential_unique_solvability, :subsystem_solvability]
    route === :lazy || push!(required,:solution_map)
    for key in required
        any(o -> o.key == key,claims) || push!(claims,PathObligation(key))
    end
    if model isa ReducedDSCM
        append!(claims,model.certificate.obligations)
    end
    context = (original=path_graph(original).fingerprint, eliminated=Tuple(eliminated),
               route=route, retained=Tuple(names), solution=path_graph(executable).fingerprint)
    cert = PathCertificate(:marginalisation; context, obligations=claims,
                           checked=route !== :numerical, evidence=route)
    ReducedDSCM(original,executable,names,model.tspan,eliminated,route,cert)
end

function solve_dscm(v::ReducedDSCM; interventions=(), kwargs...)
    certificate_status(v.certificate) === :contradicted &&
        throw(ArgumentError("contradicted marginalisation premise"))
    actions = DSCMIntervention[_dscm_normalise(x) for x in _dscm_interventions(interventions)]
    for (i,a) in pairs(actions)
        a.variable in v.eliminated && throw(ArgumentError("intervene before eliminating $(a.variable)"))
        info = a.information_set
        !isnothing(info) && !isdisjoint(info,v.eliminated) &&
            throw(ArgumentError("policy requires eliminated information"))
        if isnothing(info) && v.route === :lazy
            # Do not inherit the original mechanism's access to hidden parents.
            actions[i] = DSCMIntervention(a.variable,a.kind,a.value,a.interval,a.trigger,
                                          Symbol[],a.breakpoints,a.left)
        end
    end
    s = solve_dscm(v.executable; interventions=actions, kwargs...)
    ids = [v.executable.spec.index[x] for x in v.names]
    DSCMSolution(copy(v.names),s.t,s.values[ids,:],s.left[ids,:],s.saveat,s.saved[ids,:],
                 s.replay,s.diagnostics,s.interventions,s.events)
end

# A bare interval query on a model refers to that same window for all
# coordinates. To contrast different windows use an explicit split and labels.
function _path_problem(m::DynamicSCM, q::PathEffectQuery)
    isnothing(q.interval) && return path_graph(m), q
    grid = sort!(unique!([m.tspan..., q.interval...]))
    pg = path_graph(time_split(m,grid))
    k = findfirst(==(first(q.interval)),grid)
    in_window(xs) = [Symbol(x,"_",k) for x in xs]
    names = (q.outcome...,q.intervention...,q.conditioning...)
    all(in(m.names),names) || throw(ArgumentError("use process names or pass an explicit split model"))
    mapped = PathEffectQuery(; outcome=in_window(q.outcome), intervention=in_window(q.intervention),
        conditioning=in_window(q.conditioning), q.interval, q.value)
    return pg, mapped
end
_path_problem(v::Union{ReducedDSCM,PartitionedDSCM}, q) = path_graph(v), q

const _PathModel = Union{_PathProcess,PartitionedDSCM}

function check_do_rule(m::_PathModel, q::PathEffectQuery, rule::Integer; kwargs...)
    pg, query = _path_problem(m,q)
    check_do_rule(pg, query, rule; kwargs...)
end

function derive_do_formula(m::_PathModel, q::PathEffectQuery; kwargs...)
    pg, query = _path_problem(m,q)
    derive_do_formula(pg, query; kwargs...)
end

function replay_derivation(m::_PathModel, proof::PathDerivation; kwargs...)
    interval = proof.query.interval
    if m isa DynamicSCM && !isnothing(interval)
        last(interval) <= last(m.tspan) ||
            return PathCertificate(:derivation; checked=false, context=(reason=:changed_horizon,))
        m = time_split(m,sort!(unique!([m.tspan...,interval...])))
    end
    pg = path_graph(m)
    proof.initial.domain.graph_hash == pg.fingerprint ||
        return PathCertificate(:derivation; checked=false, context=(reason=:changed_model,))
    replay_derivation(pg,proof; kwargs...)
end

# Display-only views are deliberately ineligible for causal rule applications.
function path_graph(pg::PathGraph, check::PathRuleCheck)
    check.input.domain.graph_hash == pg.fingerprint ||
        throw(ArgumentError("rule check belongs to another path graph"))
    check.rule == 1 && return pg
    g = copy(pg.directed)
    labels, nodes = copy(pg.labels), copy(pg.nodes)
    for (target, id) in check.certificate.context.regime_nodes
        i = _path_vertex(pg,target)
        id == nv(g)+1 || throw(ArgumentError("incompatible intervention vertex"))
        add_vertex!(g)
        add_edge!(g,id,i)
        label = Symbol("do(",target,")")
        push!(labels,label)
        push!(nodes,TemporalNodeSpec(label; temporal_support=pg.nodes[i].temporal_support,
                                     value_representation=:trajectory))
    end
    return PathGraph(g,pg.bidirected,labels; nodes,kind=:augmented,semantics=pg.fingerprint)
end

function path_graph(pg::PathGraph, surrogate::SigmaAcyclification)
    reference = acyclify(pg)
    all(k -> getfield(reference,k) == getfield(surrogate,k), fieldnames(SigmaAcyclification)) ||
        throw(ArgumentError("acyclification does not match this graph"))
    PathGraph(surrogate.directed,surrogate.bidirected,pg.labels; nodes=pg.nodes,
              kind=:acyclification,semantics=pg.fingerprint)
end
