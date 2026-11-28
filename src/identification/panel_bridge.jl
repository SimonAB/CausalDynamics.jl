"""Map temporal identification certificates to wide-panel column names."""

"""
    OutcomeKind

Outcome family for a DAG node when planning targeted estimation.

Use `OutcomeKind.count_outcome` for nonnegative count nodes (planner sets
`family_outcome` to `:negbin` or `:poisson` on [`EstimationPlan`](@ref)).
Use `OutcomeKind.binary` for presence endpoints (`family_outcome = :binomial`).
"""
@enum OutcomeKind begin
    gaussian
    binary
    count_outcome
    hurdle
end

"""
    NodeOutcomeSpec(kind; presence_var=nothing, intensity_var=nothing)

Metadata for how a temporal node is observed in wide panels. For hurdle
outcomes (`OutcomeKind.hurdle`), `presence_var` and `intensity_var` name the
wide-table base symbols (time suffix added via [`panel_column_name`](@ref)).
"""
struct NodeOutcomeSpec
    kind::OutcomeKind
    presence_var::Union{Nothing, Symbol}
    intensity_var::Union{Nothing, Symbol}

    NodeOutcomeSpec(kind::OutcomeKind) = new(kind, nothing, nothing)
    function NodeOutcomeSpec(
        kind::OutcomeKind,
        presence_var::Symbol,
        intensity_var::Symbol,
    )
        return new(kind, presence_var, intensity_var)
    end
end

function _outcome_spec(
    outcome_specs::Dict{Symbol, NodeOutcomeSpec},
    var::Symbol,
)
    return get(outcome_specs, var, NodeOutcomeSpec(gaussian))
end

function _hurdle_panel_columns(
    spec::NodeOutcomeSpec,
    query::TemporalEffectQuery,
    unrolling::TemporalUnrolling,
    name_fn,
)
    pres_var = spec.presence_var
    int_var = spec.intensity_var
    pres_var === nothing && throw(ArgumentError(
        "hurdle NodeOutcomeSpec for :$(query.outcome) requires presence_var",
    ))
    int_var === nothing && throw(ArgumentError(
        "hurdle NodeOutcomeSpec for :$(query.outcome) requires intensity_var",
    ))
    node_names = _temporal_node_names(unrolling.spec)
    presence_col = if pres_var in node_names
        _panel_column(unrolling, pres_var, query.t_outcome, name_fn)
    else
        name_fn(pres_var, query.t_outcome)
    end
    intensity_col = if int_var in node_names
        _panel_column(unrolling, int_var, query.t_outcome, name_fn)
    else
        name_fn(int_var, query.t_outcome)
    end
    return (presence = presence_col, intensity = intensity_col)
end

"""Map one declared temporal node to its wide-panel column name."""
function _panel_column(
    unrolling::TemporalUnrolling,
    variable::Symbol,
    time::Union{Nothing, Int},
    name_fn,
)
    descriptor = _temporal_node_spec(unrolling.spec, variable)
    if is_single_node(descriptor)
        single_node(unrolling, variable)
    else
        time === nothing && throw(ArgumentError(
            "pointwise node :$variable requires a time for panel mapping",
        ))
        temporal_node(unrolling, variable, time)
    end
    return is_single_node(descriptor) ?
        variable : name_fn(variable, time::Int)
end

"""
    temporal_adjustment_columns(result, unrolling; skip, name_fn) -> Vector{Symbol}

Map `result.temporal_nodes` (pairs `(variable, time)`) to wide-table column
symbols using [`panel_column_name`](@ref) by default.

Single-node supports map to their bare symbols; pointwise variables use
`name_fn(variable, time)`. Symbols in `skip` are omitted.
"""
function temporal_adjustment_columns(
    result::IdentificationResult,
    unrolling::TemporalUnrolling;
    skip::AbstractVector{Symbol} = Symbol[],
    name_fn = panel_column_name,
)
    omit = Set(skip)
    cols = Symbol[]
    seen = Set{Symbol}()
    for (var, t) in result.temporal_nodes
        var in omit && continue
        col = _panel_column(unrolling, var, t, name_fn)
        if col in seen
            continue
        end
        push!(cols, col)
        push!(seen, col)
    end
    return cols
end

"""
    adjustment_columns(unrolling, query; kwargs...) -> Vector{Symbol}

Identify a [`TemporalEffectQuery`](@ref) on `unrolling` and return wide baseline
column names for estimation (convenience wrapper around
[`temporal_adjustment_columns`](@ref)).
"""
function adjustment_columns(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery;
    missingness = nothing,
    kwargs...,
)
    result = identify(unrolling, query; missingness = missingness)
    return temporal_adjustment_columns(result, unrolling; kwargs...)
end

"""
    query_panel_columns(unrolling, query::TemporalEffectQuery; name_fn) -> NamedTuple

Wide columns for treatment and outcome implied by a temporal query.
"""
function query_panel_columns(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery;
    name_fn = panel_column_name,
    outcome_specs::Dict{Symbol, NodeOutcomeSpec} = Dict{Symbol, NodeOutcomeSpec}(),
)
    treat_col = _panel_column(unrolling, query.treatment, query.t_treat, name_fn)
    spec = _outcome_spec(outcome_specs, query.outcome)
    if spec.kind == hurdle
        hurdle_cols = _hurdle_panel_columns(spec, query, unrolling, name_fn)
        out_col = hurdle_cols.presence
    else
        out_col = _panel_column(unrolling, query.outcome, query.t_outcome, name_fn)
    end
    return (treatment = treat_col, outcome = out_col)
end

"""
    EstimationPlan

Planner output linking temporal identification to a CausalTargeted engine and
wide-panel column names.
"""
struct EstimationPlan
    engine::Symbol
    treatment::Symbol
    outcome::Symbol
    presence_col::Union{Nothing, Symbol}
    intensity_col::Union{Nothing, Symbol}
    family_outcome::Union{Nothing, Symbol}
    baseline::Vector{Symbol}
    query::TemporalEffectQuery
    identifiable::Bool
    strategy::Symbol
    adjustment_columns::Vector{Symbol}
    missing_columns::Vector{Symbol}
    min_complete_n::Union{Nothing, Int}
    estimability::Union{Nothing, Symbol}
    missingness_note::String
    capture_conditioned::Bool
end

function EstimationPlan(
    engine::Symbol,
    treatment::Symbol,
    outcome::Symbol,
    baseline::Vector{Symbol},
    query::TemporalEffectQuery,
    identifiable::Bool,
    strategy::Symbol,
    adjustment_columns::Vector{Symbol},
    missing_columns::Vector{Symbol};
    presence_col::Union{Nothing, Symbol} = nothing,
    intensity_col::Union{Nothing, Symbol} = nothing,
    family_outcome::Union{Nothing, Symbol} = nothing,
    min_complete_n::Union{Nothing, Int} = nothing,
    estimability::Union{Nothing, Symbol} = nothing,
    missingness_note::String = "",
    capture_conditioned::Bool = false,
)
    return EstimationPlan(
        engine, treatment, outcome, presence_col, intensity_col, family_outcome,
        baseline, query, identifiable, strategy,
        adjustment_columns, missing_columns,
        min_complete_n, estimability, missingness_note, capture_conditioned,
    )
end

function Base.show(io::IO, plan::EstimationPlan)
    hurdle = plan.presence_col !== nothing ? ", hurdle" : ""
    fam = plan.family_outcome === nothing ? "" : ", family=$(plan.family_outcome)"
    power = plan.estimability === :underpowered ? " [underpowered]" :
        plan.estimability === :empty ? " [empty]" :
        plan.estimability === :structural_skip ? " [structural_skip]" : ""
    print(io, "EstimationPlan(", plan.engine, ", ",
        plan.treatment, " → ", plan.outcome, hurdle, fam,
        ", baseline=", length(plan.baseline), " cols",
        plan.identifiable ? "" : " [not identifiable]", power, ")")
end

"""Map planner outcome kind to CausalTargeted `family_outcome` hint."""
function _family_outcome_for_spec(
    spec::NodeOutcomeSpec;
    count_family::Symbol = :negbin,
)
    if spec.kind == binary
        return :binomial
    elseif spec.kind == count_outcome
        count_family in (:poisson, :negbin) || throw(ArgumentError(
            "count_family must be :poisson or :negbin; got $count_family",
        ))
        return count_family
    end
    return nothing
end

"""
    _targeted_engine_for_query(query, discrete_treatment, outcome_spec) -> Symbol

Choose a default CausalTargeted runner symbol for a temporal query.
"""
function _targeted_engine_for_query(
    query::TemporalEffectQuery,
    discrete_treatment::Bool,
    outcome_spec::NodeOutcomeSpec = NodeOutcomeSpec(gaussian),
)
    if outcome_spec.kind == hurdle
        return :two_part_discrete_lmtp
    end
    if query.t_treat == query.t_outcome
        return discrete_treatment ? :discrete_lmtp : :lmtp_grid
    end
    if query.treatment == query.outcome && query.t_treat < query.t_outcome
        return :sequential_lmtp
    end
    return :lmtp_grid
end

"""
    CausalDynamics.resolve_panel_query(unrolling, query, column_names; missingness, skip, name_fn, outcome_specs)

Identify a temporal query and resolve its wide-panel columns before choosing an
estimator or examining sample support. Returns the query, identification
result, declared outcome spec, treatment and outcome columns, and any hurdle
component columns. `adjustment_columns` and `missing_columns` partition the
mapped adjustment columns according to `available_columns`.
"""
function resolve_panel_query(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery,
    column_names;
    missingness = nothing,
    skip::AbstractVector{Symbol} = Symbol[],
    name_fn = panel_column_name,
    outcome_specs::Dict{Symbol, NodeOutcomeSpec} = Dict{Symbol, NodeOutcomeSpec}(),
)
    result = identify(unrolling, query; missingness = missingness)
    outcome_spec = _outcome_spec(outcome_specs, query.outcome)
    qcols = query_panel_columns(
        unrolling,
        query;
        name_fn = name_fn,
        outcome_specs = outcome_specs,
    )
    baseline = temporal_adjustment_columns(
        result, unrolling; skip = skip, name_fn = name_fn,
    )
    avail = Set(column_names)
    present = Symbol[c for c in baseline if c in avail]
    missing_cols = Symbol[c for c in baseline if !(c in avail)]
    presence_col = nothing
    intensity_col = nothing
    if outcome_spec.kind == hurdle
        hurdle_cols = _hurdle_panel_columns(outcome_spec, query, unrolling, name_fn)
        presence_col = hurdle_cols.presence
        intensity_col = hurdle_cols.intensity
    end
    return (
        query = query,
        result = result,
        outcome_spec = outcome_spec,
        treatment = qcols.treatment,
        outcome = qcols.outcome,
        presence_col = presence_col,
        intensity_col = intensity_col,
        adjustment_columns = present,
        missing_columns = missing_cols,
        available_columns = avail,
    )
end

"""
    CausalDynamics.panel_query_support(inputs; data=nothing, min_n=10)

Return `min_complete_n`, `estimability`, `missingness_note`, and
`capture_conditioned` for inputs from `CausalDynamics.resolve_panel_query`.
An absent outcome column marks a structural skip. When `data` is supplied,
count complete cases across the treatment, outcome, present adjustment columns
and any hurdle component columns.
"""
function panel_query_support(inputs; data = nothing, min_n::Int = 10)
    (; result, treatment, outcome, presence_col, intensity_col) = inputs
    present = inputs.adjustment_columns
    avail = inputs.available_columns
    min_complete_n = nothing
    estimability = nothing
    missingness_note = ""
    capture_conditioned = false
    cert = result.missingness
    if cert !== nothing
        missingness_note = cert.note
        capture_conditioned = cert.time_indexed
    end
    if !(outcome in avail)
        estimability = :structural_skip
        if isempty(missingness_note)
            missingness_note = "outcome column :$(outcome) absent from panel"
        end
    elseif presence_col !== nothing && !(presence_col in avail)
        estimability = :structural_skip
        if isempty(missingness_note)
            missingness_note = "presence column :$(presence_col) absent from panel"
        end
    end
    if data !== nothing
        analysis_cols = unique(vcat(
            [treatment, outcome],
            present,
            presence_col === nothing ? Symbol[] : [presence_col],
            intensity_col === nothing ? Symbol[] : [intensity_col],
        ))
        sup = identification_support(data, analysis_cols; min_n = min_n)
        min_complete_n = sup.min_complete_n
        if estimability !== :structural_skip
            estimability = sup.estimability
        end
    end
    return (; min_complete_n, estimability, missingness_note, capture_conditioned)
end

"""
    plan_targeted_estimation(unrolling, query, column_names; ...)

Run temporal identification and return an [`EstimationPlan`](@ref) with engine
choice (`:discrete_lmtp`, `:two_part_discrete_lmtp`, `:lmtp_grid`,
`:sequential_lmtp`), treatment/outcome columns, and adjustment columns present in
`column_names`.

`discrete_treatment=true` (default) selects `:discrete_lmtp` for same-time
contrasts; set `false` for continuous shift LMTP.

`outcome_specs` maps DAG node symbols to [`NodeOutcomeSpec`](@ref); hurdle nodes
populate `presence_col` and `intensity_col` for two-part LMTP runners.
`OutcomeKind.binary` sets `family_outcome = :binomial`; `count_outcome` sets
`:negbin` by default or `count_family = :poisson`.

Pass `data=` (wide `NamedTuple` or table-like object) to attach empirical
`min_complete_n` and `estimability` from [`identification_support`](@ref) on
treatment, outcome, and adjustment columns.
"""
function plan_targeted_estimation(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery,
    column_names;
    missingness = nothing,
    skip::AbstractVector{Symbol} = Symbol[],
    name_fn = panel_column_name,
    discrete_treatment::Bool = true,
    outcome_specs::Dict{Symbol, NodeOutcomeSpec} = Dict{Symbol, NodeOutcomeSpec}(),
    count_family::Symbol = :negbin,
    data = nothing,
    min_n::Int = 10,
)
    inputs = resolve_panel_query(
        unrolling, query, column_names;
        missingness = missingness, skip = skip, name_fn = name_fn,
        outcome_specs = outcome_specs,
    )
    (; result, outcome_spec) = inputs
    engine = _targeted_engine_for_query(query, discrete_treatment, outcome_spec)
    family_outcome = _family_outcome_for_spec(outcome_spec; count_family = count_family)
    support = panel_query_support(inputs; data = data, min_n = min_n)
    return EstimationPlan(
        engine,
        inputs.treatment,
        inputs.outcome,
        inputs.adjustment_columns,
        query,
        result.identifiable,
        result.strategy,
        inputs.adjustment_columns,
        inputs.missing_columns;
        presence_col = inputs.presence_col,
        intensity_col = inputs.intensity_col,
        family_outcome = family_outcome,
        support...,
    )
end

export OutcomeKind, NodeOutcomeSpec
export temporal_adjustment_columns, adjustment_columns, query_panel_columns
export EstimationPlan, plan_targeted_estimation

"""
    identification_support(data, columns; min_n=10) -> NamedTuple

Empirical support for an adjustment / analysis column set on a row-aligned
`NamedTuple` or `DataFrame`-like object (columns as vectors).

Returns `min_complete_n` (complete cases across `columns`) and `estimability`
(`:ok`, `:underpowered`, or `:empty` when no rows remain).
"""
function identification_support(
    data,
    columns::AbstractVector{Symbol};
    min_n::Int = 10,
)
    cols = collect(columns)
    isempty(cols) && return (min_complete_n = length(_column_vec(data, first(propertynames(data)))), estimability = :ok)
    n = length(_column_vec(data, cols[1]))
    complete = trues(n)
    for c in cols
        v = _column_vec(data, c)
        length(v) == n || throw(ArgumentError("column :$c length $(length(v)) ≠ $n"))
        for i in 1:n
            complete[i] = complete[i] && !_ismissing_or_nan(v[i])
        end
    end
    min_complete_n = Base.count(complete)
    estimability = if min_complete_n == 0
        :empty
    elseif min_complete_n < min_n
        :underpowered
    else
        :ok
    end
    return (min_complete_n = min_complete_n, estimability = estimability)
end

_ismissing_or_nan(x) = ismissing(x) || (x isa Real && !isfinite(x))

function _column_vec(data, col::Symbol)
    if data isa NamedTuple
        return getproperty(data, col)
    elseif hasproperty(data, col)
        return getproperty(data, col)
    else
        throw(ArgumentError("column :$col not found"))
    end
end

export identification_support

"""
    plan_session_estimation(unrolling, query, session; kwargs...) -> EstimationPlan

Like [`plan_targeted_estimation`](@ref) for a **single session slice** from long
capture data. When `query.t_outcome != session`, runs
[`check_time_resolution`](@ref) and warns if resolution mismatches.

Pass `data=` as the **session slice** (see `session_slice`), not the
full long panel.
"""
function plan_session_estimation(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery,
    session::Integer,
    column_names;
    measured_at::AbstractDict{Symbol, Int} = Dict{Symbol, Int}(),
    kwargs...,
)
    session = Int(session)
    if query.t_outcome != session
        mat = isempty(measured_at) ?
            Dict(query.outcome => session) :
            merge(Dict(query.outcome => session), measured_at)
        issues = check_time_resolution(query, mat; warn = false)
        if !isempty(issues)
            @warn "plan_session_estimation: query time $(query.t_outcome) " *
                  "≠ slice session $session ($(issues[1].message))"
        end
    end
    return plan_targeted_estimation(unrolling, query, column_names; kwargs...)
end

export plan_session_estimation
"""
    session_slice(df, session; id=:id, session_col=nothing, rename_session=true)

Extract a single capture session from a long-format table. Implemented in the
`DataFrames` package extension (`using DataFrames`).
"""
function session_slice end
export session_slice
