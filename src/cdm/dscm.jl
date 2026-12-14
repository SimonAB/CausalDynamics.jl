"""
    PathMechanism(name; initial=0, prehistory=nothing, parents=[], drivers=[],
                  drift, diffusion=nothing, jumps=Dict(), temporal, history=:path)

One scalar Itô assignment in the sense of a dynamic structural causal model
([Boeken & Mooij 2024](https://arxiv.org/html/2406.01161v4); extended causal
SDE treatment [2026](https://arxiv.org/html/2607.12140v3)). Coefficients take
`(t, h, p)`; a jump increment takes `(t, h, p, mark)`. Supply diffusion
coefficients and jump increments by driver name. Brownian driver names are
shared across coordinates. Declare every state read in `parents`, including the
coordinate itself. `history=:current` opts into the memoryless SciML interface.
`prehistory(t)` supplies negative-time data.
"""
struct PathMechanism
    name::Symbol
    initial::Float64
    prehistory
    parents::Vector{Symbol}
    drivers::Vector{Symbol}
    drift
    diffusion::Dict{Symbol, Any}
    jumps::Dict{Symbol, Any}
    temporal::TemporalNodeSpec
    history::Symbol
end

_dscm_zero(t, h, p) = 0.0
_dscm_coefficients(::Nothing) = Dict{Symbol, Any}()
_dscm_coefficients(coefficients) = Dict{Symbol, Any}(pairs(coefficients))

function PathMechanism(name::Symbol; initial::Real=0.0, prehistory=nothing,
                       parents=(), drivers=(), drift=_dscm_zero,
                       diffusion=nothing, jumps=Dict(),
                       temporal=TemporalNodeSpec(name), history::Symbol=:path)
    history in (:current, :path) || throw(ArgumentError("history must be :current or :path"))
    isfinite(initial) || throw(ArgumentError("initial value must be finite"))
    temporal.name == name || throw(ArgumentError("temporal metadata must name :$name"))
    coefficients = _dscm_coefficients(diffusion)
    brownian = unique(Symbol[drivers...; keys(coefficients)...])
    return PathMechanism(name, Float64(initial), prehistory, unique(Symbol[parents...]),
                         brownian, drift, coefficients, _dscm_coefficients(jumps),
                         temporal, history)
end

"""
    JumpDriver(name; intensity, bound, parents=[], mark=identity)

A marked counting process. The finite non-negative deterministic `bound` must
dominate the predictable intensity under every regime using the same replay.
`mark(u)` transforms an independent Uniform(0, 1) mark. Several mechanisms
can consume the same event and mark and update simultaneously.
"""
struct JumpDriver
    name::Symbol
    intensity
    bound::Float64
    parents::Vector{Symbol}
    mark
end

function JumpDriver(name::Symbol; intensity, bound::Real, parents=(), mark=identity)
    isfinite(bound) && bound >= 0 || throw(ArgumentError("invalid jump bound for :$name"))
    return JumpDriver(name, intensity, Float64(bound), unique(Symbol[parents...]), mark)
end

"""
    DynamicSCM(mechanisms, (0, horizon); jump_drivers=[], observations=NamedTuple(),
               permitted_interventions=nothing, parameters=nothing, semantics_id=nothing)

A dynamic structural causal model (DSCM): named non-anticipating path
assignments, a model-time horizon, shared exogenous drivers, observation
functions and a permission map (target => allowed kinds). The vocabulary and
solvability obligations follow
[Boeken & Mooij (2024)](https://arxiv.org/html/2406.01161v4) and the path-level
graphs, Markov properties and do-calculus of
[Boeken & Mooij (2026)](https://arxiv.org/html/2607.12140v3). This type is a
Julia implementation of that class, not a competing formalism. Use
`DynamicSCM(model; mechanisms=...)` to rebuild a model. `semantics_id` may
identify a version of callbacks or parameters backed by external state.
"""
struct DynamicSCM
    names::Vector{Symbol}
    mechanisms::Vector{PathMechanism}
    tspan::Tuple{Float64, Float64}
    spec::ContinuousCDMSpec
    drivers::Vector{Symbol}
    jump_drivers::Vector{JumpDriver}
    observations
    permitted_interventions
    parameters
    semantics_id
end

function DynamicSCM(mechanisms::AbstractVector{<:PathMechanism}, tspan;
                    jump_drivers=JumpDriver[], observations=NamedTuple(),
                    permitted_interventions=nothing, parameters=nothing,
                    semantics_id=nothing)
    names = Symbol[m.name for m in mechanisms]
    !isempty(names) && allunique(names) ||
        throw(ArgumentError("provide at least one mechanism with a unique name"))
    length(tspan) == 2 && first(tspan) == 0 && isfinite(last(tspan)) && last(tspan) > 0 ||
        throw(ArgumentError("tspan must run from 0 to a finite positive horizon"))
    spec = ContinuousCDMSpec(names; parents=Dict(m.name => m.parents for m in mechanisms))
    drivers = unique(Symbol[w for m in mechanisms for w in m.drivers])
    jumps = collect(JumpDriver, jump_drivers)
    jump_names = [j.name for j in jumps]
    allunique(jump_names) || throw(ArgumentError("jump drivers must have unique names"))
    isempty(intersect(drivers, jump_names)) ||
        throw(ArgumentError("Brownian and jump driver names must be distinct"))
    all(j -> all(in(names), j.parents), jumps) ||
        throw(ArgumentError("jump intensity declares an unknown parent"))
    all(m -> all(in(jump_names), keys(m.jumps)), mechanisms) ||
        throw(ArgumentError("mechanism refers to an unknown jump driver"))
    return DynamicSCM(names, collect(PathMechanism, mechanisms), (0.0, Float64(last(tspan))),
                      spec, drivers, jumps, observations, permitted_interventions,
                      parameters, semantics_id)
end

function DynamicSCM(model::DynamicSCM; mechanisms=model.mechanisms, tspan=model.tspan,
                    jump_drivers=model.jump_drivers, observations=model.observations,
                    permitted_interventions=model.permitted_interventions,
                    parameters=model.parameters, semantics_id=model.semantics_id)
    return DynamicSCM(mechanisms, tspan; jump_drivers, observations,
                      permitted_interventions, parameters, semantics_id)
end

"""
    DSCMIntervention

A scheduled path or coefficient replacement under the DSCM intervention
semantics of [Boeken & Mooij](https://arxiv.org/html/2406.01161v4)
([2026 SDE treatment](https://arxiv.org/html/2607.12140v3)).
`trigger(t, h, p)` can instead activate the replacement at the first accepted
mesh time at which it returns true, within the given interval.
`information_set` restricts policy history reads. A supplied `left` callback
and declared `breakpoints` describe discontinuities of a prescribed path.
The default replacement interval starts at baseline and includes the terminal
time.
"""
struct DSCMIntervention{F, G, L} <: AbstractContinuousIntervention
    variable::Symbol
    kind::Symbol
    value::F
    interval::Tuple{Float64, Float64}
    trigger::G
    information_set::Union{Nothing, Vector{Symbol}}
    breakpoints::Vector{Float64}
    left::L
end

function _dscm_intervention(variable, kind, value; interval=(0.0, Inf), trigger=nothing,
                            information_set=nothing, breakpoints=(), left=nothing)
    a, b = interval
    isfinite(a) && 0 <= a < b || throw(ArgumentError("expected 0 ≤ start < stop"))
    times = sort!(unique!(Float64[breakpoints...]))
    all(t -> a < t < b, times) || throw(ArgumentError("breakpoints must be inside the interval"))
    if kind != :path && (!isempty(times) || left !== nothing)
        throw(ArgumentError("only a prescribed path can declare left limits and breakpoints"))
    end
    information = isnothing(information_set) ? nothing : unique(Symbol[information_set...])
    return DSCMIntervention(variable, kind, value, (Float64(a), Float64(b)),
                            trigger, information, times, left)
end

"""    do_path(variable, path; kwargs...)

Replace the target assignment by a prescribed path `path(t, h, p)` on
the intervention interval. Drift, Brownian coefficients and jumps for this
coordinate are suppressed until release.
"""
do_path(variable::Symbol, path; kwargs...) = _dscm_intervention(variable, :path, path; kwargs...)

"""    do_drift(variable, coefficient; kwargs...)

Replace the target's drift, retaining its other mechanisms.
"""
do_drift(variable::Symbol, coefficient; kwargs...) =
    _dscm_intervention(variable, :drift, coefficient; kwargs...)

"""    do_diffusion(variable, coefficients; kwargs...)

Replace the target's Brownian coefficients. Keys must be declared drivers
of the target. An omitted coefficient is zero.
"""
do_diffusion(variable::Symbol, coefficients; kwargs...) =
    _dscm_intervention(variable, :diffusion, _dscm_coefficients(coefficients); kwargs...)

"""    do_intensity(driver, intensity; kwargs...)

Replace a counting-process intensity under its original dominating bound.
"""
do_intensity(driver::Symbol, intensity; kwargs...) =
    _dscm_intervention(driver, :intensity, intensity; kwargs...)

"""
    DSCMSolverError

An explicit numerical failure with a machine-readable `reason` and the
model time of failure.
"""
struct DSCMSolverError <: Exception
    reason::Symbol
    time::Float64
    message::String
end

Base.showerror(io::IO, e::DSCMSolverError) =
    print(io, "DSCM ", e.reason, " at model time ", e.time, ": ", e.message)

function _dscm_real(value, t, what)
    value isa Real && isfinite(Float64(value)) ||
        throw(DSCMSolverError(:nonfinite, t, "$what must be a finite real"))
    return Float64(value)
end

_dscm_eval(f, args...) = f(args...)
_dscm_eval(x::Real, args...) = x

# An accessor reads the present evaluation state and an accepted prefix. Its
# optional predictable mode changes the default continuity at the current time.
"""Read declared current or past values as `h(name, time; side=:left)` or `h(name)`."""
struct DSCMHistory{F, S, L}
    read_past::F
    current::S
    current_left::L
    index::Dict{Symbol, Int}
    allowed::Vector{Symbol}
    time::Float64
    current_only::Bool
    predictable::Bool
end

function (h::DSCMHistory)(name::Symbol, s::Real=h.time; side::Symbol=:default)
    isfinite(s) && s <= h.time ||
        throw(DSCMSolverError(:history, h.time, "invalid or future history query for :$name at $s"))
    name in h.allowed ||
        throw(DSCMSolverError(:history, h.time, "undeclared history read of :$name"))
    side in (:default, :left, :right) || throw(ArgumentError("side must be :left or :right"))
    if s == h.time
        h.predictable && side == :right &&
            throw(DSCMSolverError(:history, h.time, "predictable update cannot read the event's right limit"))
        state = side == :left ? h.current_left : h.current
        return state[h.index[name]]
    end
    h.current_only &&
        throw(DSCMSolverError(:history, h.time, "past query in a :current mechanism"))
    return h.read_past(h.index[name], Float64(s), side == :left ? :left : :right)
end

"""
    history_integral(h, f, a, b; panels=32)

Approximate a distributed-delay functional by composite midpoint quadrature,
evaluating `f(h, s)` at each midpoint.
"""
function history_integral(h, f, a::Real, b::Real; panels::Integer=32)
    isfinite(a) && a <= b <= h.time ||
        throw(DSCMSolverError(:history, h.time, "invalid history integral limits"))
    panels > 0 || throw(ArgumentError("panels must be positive"))
    Δ = (b - a) / panels
    iszero(Δ) && return 0.0
    return Δ * sum(_dscm_real(f(h, a + (i - 0.5) * Δ), h.time, "history integrand")
                   for i in 1:panels)
end

function _dscm_history_value(t, right, left, i, s, side)
    j = searchsortedlast(t, s)
    if t[j] == s
        return (side == :left ? left : right)[j][i]
    end
    α = (s - t[j]) / (t[j + 1] - t[j])
    return (1 - α) * right[j][i] + α * left[j + 1][i]
end

function _dscm_prehistory(mechanism, s)
    value = isnothing(mechanism.prehistory) ? mechanism.initial : mechanism.prehistory(s)
    return _dscm_real(value, s, "prehistory for :$(mechanism.name)")
end

"""
    DSCMSolution

Numerical trajectory with `t` and state-by-time arrays `values` and `left`.
Observation times are recorded separately in `saveat` and `saved`. Replay
and accepted events are retained for coupled comparisons.
"""
struct DSCMSolution{R, D, I, E}
    names::Vector{Symbol}
    t::Vector{Float64}
    values::Matrix{Float64}
    left::Matrix{Float64}
    saveat::Vector{Float64}
    saved::Matrix{Float64}
    replay::R
    diagnostics::D
    interventions::I
    events::E
end

"""    path_value(solution, name, t; side=:right)

Evaluate a numerical path within the solved horizon, with linear interpolation
from the right limit at one knot to the left limit at the next.
"""
function path_value(solution::DSCMSolution, name::Symbol, t::Real; side::Symbol=:right)
    first(solution.t) <= t <= last(solution.t) || throw(ArgumentError("time outside solved horizon"))
    side in (:left, :right) || throw(ArgumentError("side must be :left or :right"))
    i = findfirst(==(name), solution.names)
    isnothing(i) && throw(ArgumentError("unknown variable :$name"))
    return _dscm_history_value(solution.t, eachcol(solution.values),
                               eachcol(solution.left), i, t, side)
end

"""    observe_dscm(model, solution, name, t, noise)

Evaluate the named observation `(t, h, parameters, noise)`. Pass measurement
noise explicitly to control its coupling across regimes.
"""
function observe_dscm(model::DynamicSCM, solution::DSCMSolution, name::Symbol, t::Real, noise)
    current = [path_value(solution, v, t) for v in model.names]
    past(i, s, side) = s < 0 ? _dscm_prehistory(model.mechanisms[i], s) :
                       path_value(solution, model.names[i], s; side)
    left = [path_value(solution, v, t; side=:left) for v in model.names]
    h = DSCMHistory(past, current, left, model.spec.index, model.names, Float64(t), false, false)
    return model.observations[name](t, h, model.parameters, noise)
end

"""
    DSCMCandidate(time, height, uniform_mark)

One atom of a driving Poisson random measure restricted to the dominating
strip. The atom is accepted when its height is strictly below the intensity.
"""
struct DSCMCandidate
    time::Float64
    height::Float64
    uniform_mark::Float64
end

"""
    DSCMReplay

Shared exogenous inputs for a numerical comparison. Stores Brownian knot
values with bridge keys for off-grid evaluations and all Poisson atoms in
each dominating strip, including rejected candidates.
"""
struct DSCMReplay
    t::Vector{Float64}
    brownian::Dict{Symbol, Vector{Float64}}
    bridge_keys::Dict{Symbol, UInt64}
    candidates::Dict{Symbol, Vector{DSCMCandidate}}
    bounds::Dict{Symbol, Float64}
end

function _dscm_grid(stop, dt, max_steps)
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be positive and finite"))
    max_steps >= 1 || throw(ArgumentError("max_steps must be positive"))
    n = ceil(stop / dt)
    n <= max_steps ||
        throw(DSCMSolverError(:step_limit, 0.0, "integration mesh exceeds max_steps"))
    return collect(range(0.0, stop; length=Int(n) + 1))
end

"""
    dscm_replay(model; dt=0.01, rng=Random.default_rng(), max_candidates=100_000)

Generate Brownian values on a mesh no coarser than `dt` and independent
Poisson random measures under the model's jump bounds. Conditional bridges
provide the same Brownian value at a time even when two solvers visit their
times in different orders.
"""
function dscm_replay(model::DynamicSCM; dt::Real=0.01, rng=Random.default_rng(),
                     max_candidates::Integer=100_000, max_steps::Integer=1_000_000)
    t = _dscm_grid(last(model.tspan), dt, max_steps)
    brownian = Dict(w => [0.0; cumsum(sqrt.(diff(t)) .* randn(rng, length(t) - 1))]
                    for w in model.drivers)
    keys = Dict(w => rand(rng, UInt64) for w in model.drivers)
    candidates = Dict{Symbol, Vector{DSCMCandidate}}()
    bounds = Dict(j.name => j.bound for j in model.jump_drivers)
    max_candidates >= 0 || throw(ArgumentError("max_candidates must be non-negative"))
    total_candidates = 0
    for driver in model.jump_drivers
        atoms = DSCMCandidate[]
        s = 0.0
        while driver.bound > 0
            next = s + randexp(rng) / driver.bound
            next > last(t) && break
            next > s ||
                throw(DSCMSolverError(:explosion, s, "Poisson candidate time ceased to advance"))
            total_candidates += 1
            total_candidates <= max_candidates ||
                throw(DSCMSolverError(:candidate_limit, next, "Poisson candidate budget exhausted"))
            push!(atoms, DSCMCandidate(next, rand(rng) * driver.bound, rand(rng)))
            s = next
        end
        candidates[driver.name] = atoms
    end
    return DSCMReplay(t, brownian, keys, candidates, bounds)
end

# A binary tree of conditionally independent bridge ordinates. SplitMix64
# separates the tree streams and Box–Muller transforms the keyed uniforms.
function _dscm_mix(key::UInt64)
    z = key + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

_dscm_open_uniform(key::UInt64) = (Float64(key >> 12) + 0.5) * 0x1.0p-52

function _dscm_brownian(replay::DSCMReplay, driver, t)
    times = replay.t
    values = replay.brownian[driver]
    i = searchsortedlast(times, t)
    t == times[i] && return values[i]
    a, b = times[i], times[i + 1]
    x, y = values[i], values[i + 1]
    key = _dscm_mix(replay.bridge_keys[driver] ⊻ UInt64(i))
    # At an unrepresentable midpoint there cannot be a representable query
    # strictly between the two ends. The depth cap also handles subnormals.
    for _ in 1:1075
        middle = a + (b - a) / 2
        if middle == a || middle == b
            break
        end
        α = (middle - a) / (b - a)
        u = _dscm_open_uniform(_dscm_mix(key))
        v = _dscm_open_uniform(_dscm_mix(key ⊻ 0x6a09e667f3bcc909))
        z = sqrt(-2 * log(u)) * cospi(2 * v)
        midpoint = (1 - α) * x + α * y + sqrt((middle - a) * (1 - α)) * z
        t == middle && return midpoint
        if t < middle
            b, y = middle, midpoint
            key = _dscm_mix(key ⊻ 0xbb67ae8584caa73b)
        else
            a, x = middle, midpoint
            key = _dscm_mix(key ⊻ 0x3c6ef372fe94f82b)
        end
    end
    α = (t - a) / (b - a)
    return (1 - α) * x + α * y
end

function _dscm_check_replay(model, replay)
    times = replay.t
    length(times) > 1 && (first(times), last(times)) == model.tspan &&
        issorted(times) && allunique(times) && all(isfinite, times) ||
        throw(ArgumentError("replay mesh must cover the model horizon"))
    for driver in model.drivers
        haskey(replay.brownian, driver) && haskey(replay.bridge_keys, driver) ||
            throw(ArgumentError("no Brownian replay for :$driver"))
        v = replay.brownian[driver]
        length(v) == length(times) && first(v) == 0 && all(isfinite, v) ||
            throw(ArgumentError("invalid Brownian replay for :$driver"))
    end
    for driver in model.jump_drivers
        get(replay.bounds, driver.name, -Inf) == driver.bound &&
            haskey(replay.candidates, driver.name) ||
            throw(ArgumentError("replay has no matching dominating strip for :$(driver.name)"))
        previous = 0.0
        for atom in replay.candidates[driver.name]
            previous < atom.time <= last(times) && 0 <= atom.height < driver.bound &&
                0 <= atom.uniform_mark < 1 ||
                throw(ArgumentError("invalid Poisson atom for :$(driver.name)"))
            previous = atom.time
        end
    end
    return replay
end

_dscm_normalise(doit::DSCMIntervention) = doit
_dscm_normalise(doit::DoPin) = _dscm_intervention(doit.variable, :path, doit.value)
_dscm_normalise(doit::DoInitialCondition) = _dscm_intervention(doit.variable, :ic, doit.value)
_dscm_normalise(doit) = throw(ArgumentError("unsupported DSCM intervention $(typeof(doit))"))
_dscm_interventions(::Nothing) = ()
_dscm_interventions(x::ContinuousInterventionSet) = x.interventions
_dscm_interventions(x::AbstractCausalIntervention) = (x,)
_dscm_interventions(x) = x

function _dscm_schedule(model, interventions)
    schedule = DSCMIntervention[_dscm_normalise(x) for x in _dscm_interventions(interventions)]
    permissions = model.permitted_interventions
    for (j, action) in pairs(schedule)
        a, b = action.interval
        a <= last(model.tspan) && (isinf(b) || b <= last(model.tspan)) ||
            throw(ArgumentError("intervention interval must lie within the model horizon"))
        target = action.variable
        if action.kind == :intensity
            any(x -> x.name == target, model.jump_drivers) ||
                throw(ArgumentError("unknown intensity target :$target"))
        else
            haskey(model.spec.index, target) ||
                throw(ArgumentError("unknown intervention target :$target"))
            if action.kind == :diffusion
                m = model.mechanisms[model.spec.index[target]]
                all(in(m.drivers), keys(action.value)) ||
                    throw(ArgumentError("diffusion intervention introduces an undeclared Brownian driver"))
            end
        end
        isnothing(permissions) || action.kind in get(permissions, target, ()) ||
            throw(ArgumentError("$(action.kind) intervention on :$target is outside its permitted domain"))
        info = action.information_set
        isnothing(info) || all(in(model.names), info) ||
            throw(ArgumentError("intervention information set contains an unknown variable"))
        all(t -> t <= last(model.tspan), action.breakpoints) ||
            throw(ArgumentError("path breakpoint outside the model horizon"))
        !isempty(action.breakpoints) && isnothing(action.left) && !(action.value isa Real) &&
            throw(ArgumentError("supply left limits for a discontinuous prescribed path"))
        isnothing(action.trigger) || !isnothing(info) ||
            throw(ArgumentError("stopping-time interventions require an explicit information_set"))
        for other in @view schedule[1:j-1]
            same_target = other.variable == target
            overlaps = max(a, first(other.interval)) < min(b, last(other.interval))
            same_assignment = action.kind == other.kind
            path_conflict = (:path in (action.kind, other.kind)) &&
                            !(:intensity in (action.kind, other.kind))
            if :ic in (action.kind, other.kind)
                path_conflict &= iszero(max(a, first(other.interval)))
            end
            same_target && overlaps && (same_assignment || path_conflict) &&
                throw(ArgumentError("overlapping interventions on :$target"))
        end
    end
    return schedule
end

function _dscm_active(schedule, starts, target, kind, t)
    i = findfirst(eachindex(schedule)) do j
        a = schedule[j]
        a.variable == target && a.kind == kind && starts[j] <= t < last(a.interval)
    end
    return isnothing(i) ? nothing : schedule[i]
end

function _dscm_history(model, t, u, past, parents; predictable=false, current_only=false,
                       current_left=u)
    return DSCMHistory(past, u, current_left, model.spec.index, parents, t, current_only, predictable)
end

function _dscm_action_history(model, action, t, u, past; predictable=false, default=Symbol[],
                              current_left=u)
    info = isnothing(action.information_set) ? default : action.information_set
    return _dscm_history(model, t, u, past, info; predictable, current_left)
end

function _dscm_start!(starts, schedule, model, t, u, past; current_left=u)
    for (j, action) in pairs(schedule)
        a, b = action.interval
        isinf(starts[j]) && a <= t < b || continue
        isnothing(action.trigger) || action.trigger(t,
            _dscm_action_history(model, action, t, u, past; current_left), model.parameters) || continue
        starts[j] = t
    end
end

function _dscm_path_updates!(u, incoming, model, schedule, starts, t, past)
    for (j, action) in pairs(schedule)
        action.kind == :path && starts[j] <= t < last(action.interval) || continue
        starts[j] == t || t in action.breakpoints || continue
        h = _dscm_action_history(model, action, t, incoming, past; predictable=true)
        u[model.spec.index[action.variable]] =
            _dscm_real(_dscm_eval(action.value, t, h, model.parameters), t, "prescribed path")
    end
    return u
end

function _dscm_step(model, u, ul, t, s, past, schedule, starts, ΔW)
    next = copy(u)
    for (i, m) in pairs(model.mechanisms)
        path = _dscm_active(schedule, starts, m.name, :path, t)
        if !isnothing(path)
            # Evaluated at the incoming endpoint once all other coordinates
            # have received their continuous updates.
            continue
        end
        drift = _dscm_active(schedule, starts, m.name, :drift, t)
        diffusion = _dscm_active(schedule, starts, m.name, :diffusion, t)
        h = _dscm_history(model, t, u, past, m.parents; current_only=(m.history == :current),
                          current_left=ul)
        h_drift = isnothing(drift) ? h :
                  _dscm_action_history(model, drift, t, u, past; default=m.parents, current_left=ul)
        b = isnothing(drift) ? m.drift : drift.value
        next[i] += (s - t) * _dscm_real(_dscm_eval(b, t, h_drift, model.parameters), t, "drift")
        coefficients = isnothing(diffusion) ? m.diffusion : diffusion.value
        h_diffusion = isnothing(diffusion) ? h :
                      _dscm_action_history(model, diffusion, t, u, past; default=m.parents, current_left=ul)
        for w in m.drivers
            coefficient = get(coefficients, w, _dscm_zero)
            σ = _dscm_real(_dscm_eval(coefficient, t, h_diffusion, model.parameters), t, "diffusion")
            next[i] += σ * ΔW[w]
        end
    end
    return next
end

function _dscm_finish_continuous!(incoming, model, schedule, starts, t, s, past, u)
    state = copy(incoming)
    trial_past(i, r, side) = r <= t ? past(i, r, side) :
        u[i] + ((r - t) / (s - t)) * (state[i] - u[i])
    for (i, m) in pairs(model.mechanisms)
        action = _dscm_active(schedule, starts, m.name, :path, t)
        if !isnothing(action)
            h = _dscm_action_history(model, action, s, state, trial_past; predictable=true)
            callback = isnothing(action.left) ? action.value : action.left
            incoming[i] = _dscm_real(_dscm_eval(callback, s, h, model.parameters), s, "path left limit")
        end
    end
    return incoming
end

function _dscm_intensity(model, driver, schedule, starts, t, state, past; predictable,
                         current_left=state)
    action = _dscm_active(schedule, starts, driver.name, :intensity, t)
    h = isnothing(action) ? _dscm_history(model, t, state, past, driver.parents; predictable, current_left) :
        _dscm_action_history(model, action, t, state, past; default=driver.parents, predictable, current_left)
    intensity = isnothing(action) ? driver.intensity : action.value
    λ = _dscm_eval(intensity, t, h, model.parameters)
    λ isa Real && isfinite(λ) && 0 <= λ <= driver.bound ||
        throw(DSCMSolverError(:intensity, t, "intensity for :$(driver.name) is outside [0, $(driver.bound)]"))
    return λ
end

function _dscm_jump!(right, events, model, schedule, starts, t, incoming, past, atom_group)
    for (driver, atom) in atom_group
        λ = _dscm_intensity(model, driver, schedule, starts, t, incoming, past; predictable=true)
        atom.height < λ || continue
        mark = driver.mark(atom.uniform_mark)
        push!(events, (; time=t, driver=driver.name, mark))
        for (i, m) in pairs(model.mechanisms)
            isnothing(_dscm_active(schedule, starts, m.name, :path, t)) || continue
            haskey(m.jumps, driver.name) || continue
            h = _dscm_history(model, t, incoming, past, m.parents; predictable=true,
                              current_only=(m.history == :current))
            update = _dscm_eval(m.jumps[driver.name], t, h, model.parameters, mark)
            right[i] += _dscm_real(update, t, "jump increment for :$(m.name)")
        end
    end
end

function _dscm_atoms(model, replay)
    bytime = Dict{Float64, Vector{Tuple{JumpDriver, DSCMCandidate}}}()
    for driver in model.jump_drivers, atom in replay.candidates[driver.name]
        push!(get!(() -> Tuple{JumpDriver, DSCMCandidate}[], bytime, atom.time), (driver, atom))
    end
    return bytime
end

function _dscm_saveat(saveat, times)
    isnothing(saveat) && return Float64[]
    stop = last(times)
    requested = saveat isa Real ? _dscm_grid(stop, saveat, 1_000_000) : Float64[saveat...]
    issorted(requested) && allunique(requested) && all(s -> 0 <= s <= stop, requested) ||
        throw(ArgumentError("saveat must contain ordered unique times within the horizon"))
    return requested
end

"""
    solve_dscm(model; dt=0.01, interventions=(), replay=nothing, saveat=nothing, kwargs...)

Euler–Maruyama for causal history functionals, with continuous-time thinning
of bounded jump intensities. The mesh includes scheduled boundaries and
Poisson candidates. Observation times do not alter it. The predictable
updates at each candidate use the common incoming state and accepted past.
This solver provides a reproducible numerical approximation. Use a smaller
`dt` with the same replay to assess sensitivity to time discretisation.
"""
function solve_dscm(model::DynamicSCM; dt::Real=0.01, interventions=(), replay=nothing,
                    saveat=nothing, rng=Random.default_rng(), max_steps::Integer=1_000_000,
                    max_candidates::Integer=100_000, explosion_limit::Real=1e12)
    isfinite(explosion_limit) && explosion_limit > 0 ||
        throw(ArgumentError("explosion_limit must be finite and positive"))
    schedule = _dscm_schedule(model, interventions)
    stop = last(model.tspan)
    replay = isnothing(replay) ? dscm_replay(model; dt, rng, max_candidates, max_steps) :
             _dscm_check_replay(model, replay)
    bytime = _dscm_atoms(model, replay)
    times = _dscm_grid(stop, dt, max_steps)
    append!(times, keys(bytime))
    for action in schedule
        append!(times, filter(t -> 0 <= t <= stop, action.interval))
        append!(times, action.breakpoints)
    end
    times = sort!(unique!(times))
    length(times) - 1 <= max_steps ||
        throw(DSCMSolverError(:step_limit, 0.0, "integration mesh plus event boundaries exceeds max_steps"))
    saved_at = _dscm_saveat(saveat, times)
    starts = fill(Inf, length(schedule))
    accepted_t = Float64[0.0]
    left = [[_dscm_prehistory(m, 0.0) for m in model.mechanisms]]
    right = [[m.initial for m in model.mechanisms]]
    past(i, s, side) = s < 0 ? _dscm_prehistory(model.mechanisms[i], s) :
                       _dscm_history_value(accepted_t, right, left, i, s, side)
    for action in schedule
        action.kind == :ic || continue
        right[1][model.spec.index[action.variable]] =
            _dscm_real(action.value, 0.0, "initial-condition replacement")
    end
    initial = copy(right[1])
    _dscm_start!(starts, schedule, model, 0.0, initial, past; current_left=left[1])
    _dscm_path_updates!(right[1], initial, model, schedule, starts, 0.0, past)
    all(x -> abs(x) <= explosion_limit, right[1]) ||
        throw(DSCMSolverError(:explosion, 0.0, "initial state exceeded explosion_limit"))
    events = NamedTuple[]
    empty_group = Tuple{JumpDriver, DSCMCandidate}[]
    brownian = Dict(w => 0.0 for w in model.drivers)
    increments = copy(brownian)
    for j in 2:length(times)
        t, s = times[j - 1], times[j]
        u, ul = last(right), last(left)
        for driver in model.jump_drivers
            _dscm_intensity(model, driver, schedule, starts, t, u, past; predictable=false, current_left=ul)
        end
        for w in model.drivers
            next = _dscm_brownian(replay, w, s)
            increments[w] = next - brownian[w]
            brownian[w] = next
        end
        incoming = _dscm_step(model, u, ul, t, s, past, schedule, starts, increments)
        _dscm_finish_continuous!(incoming, model, schedule, starts, t, s, past, u)
        all(x -> abs(x) <= explosion_limit, incoming) ||
            throw(DSCMSolverError(:explosion, s, "incoming state exceeded explosion_limit"))
        at_event = copy(incoming)
        # Interior history queries interpolate to the incoming endpoint.
        event_past(i, r, side) = r <= t ? past(i, r, side) :
            u[i] + ((r - t) / (s - t)) * (incoming[i] - u[i])
        # Scheduled path replacements suppress event increments from their
        # start, even though event intensities read the common left limit.
        for (k, action) in pairs(schedule)
            if isnothing(action.trigger) && first(action.interval) == s
                starts[k] = s
            end
        end
        _dscm_jump!(at_event, events, model, schedule, starts, s, incoming, event_past,
                    get(bytime, s, empty_group))
        _dscm_start!(starts, schedule, model, s, at_event, event_past; current_left=incoming)
        current = copy(at_event)
        _dscm_path_updates!(current, incoming, model, schedule, starts, s, event_past)
        all(x -> abs(x) <= explosion_limit, current) ||
            throw(DSCMSolverError(:explosion, s, "updated state exceeded explosion_limit"))
        push!(accepted_t, s)
        push!(left, incoming)
        push!(right, current)
    end
    saved = Matrix{Float64}(undef, length(model.names), length(saved_at))
    for (j, s) in pairs(saved_at), i in eachindex(model.names)
        saved[i, j] = past(i, s, :right)
    end
    diagnostics = (; retcode=:success, algorithm=:euler_maruyama_thinning,
                   model_hash=path_graph(model).fingerprint,
                   changed=unique([a.variable for (j,a) in pairs(schedule) if isfinite(starts[j])]),
                   unchanged=setdiff(model.names,[a.variable for (j,a) in pairs(schedule)
                       if isfinite(starts[j]) && a.kind !== :intensity]),
                   interpolation=:linear_between_limits, rejected_steps=0,
                   steps=length(times)-1, max_step=maximum(diff(times)),
                   jump_candidates=sum(length, values(bytime); init=0),
                   accepted_jumps=length(events), starts=copy(starts))
    return DSCMSolution(copy(model.names), accepted_t, reduce(hcat, right), reduce(hcat, left),
                        saved_at, saved, replay, diagnostics, interventions, events)
end

"""
    dscm_refinement(model; dt=0.01, interventions=(), replay=nothing, compare_at, kwargs...)

Run two resolutions using the same exogenous inputs. Return both numerical
paths and per-coordinate maximum discrepancies at the comparison times.
This is a coupled sensitivity check, with no inferred convergence order.
"""
function dscm_refinement(model::DynamicSCM; dt::Real=0.01, interventions=(), replay=nothing,
                          compare_at=range(model.tspan...; length=101), kwargs...)
    coarse = solve_dscm(model; dt, interventions, replay, saveat=compare_at, kwargs...)
    fine = solve_dscm(model; dt=dt/2, interventions, replay=coarse.replay,
                     saveat=compare_at, kwargs...)
    isempty(coarse.saveat) && throw(ArgumentError("provide at least one comparison time"))
    discrepancy = vec(maximum(abs.(coarse.saved - fine.saved); dims=2))
    return (; coarse, fine, max_abs_error=Dict(zip(model.names, discrepancy)))
end

"""
    sciml_problem(model::DynamicSCM; kwargs...)

Build an optional SciML problem for a class with a corresponding extension.
Use `history=:current` for ODEs and memoryless Itô SDEs. For joint general
history and jump models use [`solve_dscm`](@ref).
"""
function sciml_problem end

"""
    dscm_example(; horizon=8.0)

An illustrative parasite burden, immune response, immune memory and exposure
model. Brownian inputs to burden and immune response are independent. Each
exposure event adds a marked increment to burden and advances its count.
The demonstration assay observes burden and immune activity with user-supplied
measurement noise.
"""
function dscm_example(; horizon=8.0)
    mechanisms = [
        PathMechanism(:P; initial=0.8, parents=[:P, :I],
            drift=(t, h, p) -> 0.9h(:P)/(1 + h(:P)^2) - 0.55h(:I)*h(:P) - 0.18h(:P),
            diffusion=(W_P=0.12,), jumps=(exposure=(t, h, p, z) -> z,)),
        PathMechanism(:I; initial=0.4, parents=[:P, :I, :M],
            drift=(t, h, p) -> 0.8h(:P)^2/(1 + h(:P)^2) + 0.3h(:M) - 0.75h(:I),
            diffusion=(W_I=0.08,)),
        PathMechanism(:M; initial=0.25, parents=[:I, :M],
            drift=(t, h, p) -> h(:I) - h(:M)),
        PathMechanism(:N; jumps=(exposure=1,)),
    ]
    exposure = JumpDriver(:exposure; intensity=0.65, bound=1.0, mark=u -> 0.25 + 0.5u)
    observations = (Y=(t, h, p, ε) -> (P=h(:P) + ε[1], I=h(:I) + ε[2]),)
    return DynamicSCM(mechanisms, (0.0, horizon); jump_drivers=[exposure], observations)
end

export PathMechanism, JumpDriver, DynamicSCM, DSCMIntervention, DSCMHistory, DSCMSolution,
       DSCMCandidate, DSCMReplay, DSCMSolverError, do_path, do_drift, do_diffusion,
       do_intensity, dscm_replay, solve_dscm, sciml_problem, path_value, history_integral,
       observe_dscm, dscm_refinement, dscm_example

# Extension hooks. The fallback reports the dependency required by the
# requested route without making it a dependency of the graphical core.
_dscm_sciml_noise(model, ::Nothing) = nothing
function _dscm_sciml_noise(model, replay)
    throw(ArgumentError("load DiffEqNoiseProcess to use Brownian replay in a SciML problem"))
end

function _dscm_sciml_jumps(model, problem, schedule, starts, jump_mode, rng)
    throw(ArgumentError("load JumpProcesses to build a SciML jump problem"))
end
