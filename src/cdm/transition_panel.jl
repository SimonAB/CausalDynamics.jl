"""Pooled irregular-transition (Δt-aware) panel builder and temporal adjustment mapper."""

const _TRANSITION_RESERVED_COLS = (
    :id,
    :time_prev,
    :time_curr,
    :delta_t,
    :transition_index,
)

"""
    TransitionPanelSpec(; id_col=:id, time_col=:t, state_cols, static_cols=Symbol[], min_gap=1, max_gap=nothing)

Specification for converting irregular longitudinal observations into pooled
consecutive transition records ``(\\mathrm{prev} \\to \\mathrm{curr})``.

# Fields
- `id_col::Symbol`: unit identifier column (mapped to `:id` in output rows)
- `time_col::Symbol`: chronological index column (used to compute `delta_t`)
- `state_cols::Vector{Symbol}`: time-varying columns emitted as `<col>_prev` and `<col>`
- `static_cols::Vector{Symbol}`: time-invariant columns carried forward onto each transition
- `min_gap::Int`: minimum allowed `delta_t = time_curr - time_prev` (default `1`)
- `max_gap::Union{Nothing, Int}`: optional maximum allowed `delta_t` (`nothing` for unbounded)
"""
struct TransitionPanelSpec
    id_col::Symbol
    time_col::Symbol
    state_cols::Vector{Symbol}
    static_cols::Vector{Symbol}
    min_gap::Int
    max_gap::Union{Nothing, Int}

    function TransitionPanelSpec(
        id_col::Symbol,
        time_col::Symbol,
        state_cols::Vector{Symbol},
        static_cols::Vector{Symbol},
        min_gap::Int,
        max_gap::Union{Nothing, Int},
    )
        min_gap >= 0 || throw(ArgumentError("min_gap must be ≥ 0, got $min_gap"))
        if max_gap !== nothing && max_gap < min_gap
            throw(ArgumentError("max_gap ($max_gap) must be ≥ min_gap ($min_gap)"))
        end
        length(unique(state_cols)) == length(state_cols) || throw(ArgumentError(
            "state_cols must not contain duplicates",
        ))
        length(unique(static_cols)) == length(static_cols) || throw(ArgumentError(
            "static_cols must not contain duplicates",
        ))
        overlap = intersect(state_cols, static_cols)
        isempty(overlap) || throw(ArgumentError(
            "columns cannot appear in both state_cols and static_cols: $overlap",
        ))
        prev_cols = Symbol[Symbol(c, "_prev") for c in state_cols]
        all_out = vcat(collect(_TRANSITION_RESERVED_COLS), static_cols, prev_cols, state_cols)
        length(unique(all_out)) == length(all_out) || throw(ArgumentError(
            "output transition column names collide with reserved names $(_TRANSITION_RESERVED_COLS) or *_prev suffixes",
        ))
        return new(id_col, time_col, state_cols, static_cols, min_gap, max_gap)
    end
end

function TransitionPanelSpec(;
    id_col::Symbol = :id,
    time_col::Symbol = :t,
    state_cols::AbstractVector{Symbol},
    static_cols::AbstractVector{Symbol} = Symbol[],
    min_gap::Integer = 1,
    max_gap::Union{Nothing, Integer} = nothing,
)
    mg = max_gap === nothing ? nothing : Int(max_gap)
    return TransitionPanelSpec(
        id_col,
        time_col,
        collect(Symbol, state_cols),
        collect(Symbol, static_cols),
        Int(min_gap),
        mg,
    )
end

@inline function _row_get(row::AbstractDict, col::Symbol)
    if haskey(row, col)
        return row[col]
    elseif haskey(row, String(col))
        return row[String(col)]
    else
        throw(ArgumentError("column :$col not found in row"))
    end
end

@inline function _row_get(row, col::Symbol)
    hasproperty(row, col) || throw(ArgumentError("column :$col not found in row"))
    return getproperty(row, col)
end

function _is_columnar_table(rows)
    rows isa NamedTuple && return true
    if !(rows isa AbstractVector) && !(rows isa Tuple)
        pnames = propertynames(rows)
        if !isempty(pnames)
            first_col = getproperty(rows, first(pnames))
            return first_col isa AbstractVector
        end
    end
    return false
end

function _extract_row_sequence(rows, required_cols::Vector{Symbol})
    if _is_columnar_table(rows)
        isempty(required_cols) && return NamedTuple[]
        for c in required_cols
            hasproperty(rows, c) || throw(ArgumentError("column :$c not found in table"))
        end
        first_vec = getproperty(rows, required_cols[1])
        n = length(first_vec)
        for c in required_cols
            length(getproperty(rows, c)) == n || throw(ArgumentError(
                "column :$c length $(length(getproperty(rows, c))) ≠ $n",
            ))
        end
        names_tup = Tuple(required_cols)
        vecs = [getproperty(rows, c) for c in required_cols]
        return [
            NamedTuple{names_tup}(ntuple(j -> vecs[j][i], length(required_cols)))
            for i in 1:n
        ]
    end
    return collect(rows)
end

"""
    build_transition_rows(rows; id_col=:id, time_col=:t, state_cols, static_cols=Symbol[], max_gap=nothing, min_gap=1) -> NamedTuple
    build_transition_rows(rows, spec::TransitionPanelSpec) -> NamedTuple

Build pooled consecutive transition records ``(\\mathrm{prev} \\to \\mathrm{curr})`` from
irregular longitudinal observations.

Accepts a vector of `NamedTuple`s (or `Dict`/row objects), a columnar `NamedTuple`
of vectors, or a `DataFrame`-compatible column table. Rows are grouped by
`id_col`, sorted chronologically by `time_col`, and consecutive pairs with
`min_gap <= delta_t <= max_gap` are emitted with columns:
`id`, `time_prev`, `time_curr`, `delta_t`, `transition_index`, `static_cols...`,
`<state>_prev...`, and `<state>...`.

Returns `(; rows, n_units, n_transitions, skipped_gaps)`.
"""
function build_transition_rows(
    rows;
    id_col::Symbol = :id,
    time_col::Symbol = :t,
    state_cols::AbstractVector{Symbol},
    static_cols::AbstractVector{Symbol} = Symbol[],
    max_gap::Union{Nothing, Integer} = nothing,
    min_gap::Integer = 1,
)
    spec = TransitionPanelSpec(
        id_col = id_col,
        time_col = time_col,
        state_cols = state_cols,
        static_cols = static_cols,
        min_gap = min_gap,
        max_gap = max_gap,
    )
    return build_transition_rows(rows, spec)
end

function build_transition_rows(rows, spec::TransitionPanelSpec)
    required_cols = unique(vcat([spec.id_col, spec.time_col], spec.static_cols, spec.state_cols))
    seq = _extract_row_sequence(rows, required_cols)
    if isempty(seq)
        return (rows = NamedTuple[], n_units = 0, n_transitions = 0, skipped_gaps = 0)
    end

    unit_order = Any[]
    grouped = Dict{Any, Vector{Any}}()
    for r in seq
        uid = _row_get(r, spec.id_col)
        ismissing(uid) && throw(ArgumentError("id column :$(spec.id_col) contains missing"))
        tval = _row_get(r, spec.time_col)
        ismissing(tval) && throw(ArgumentError("time column :$(spec.time_col) contains missing"))
        if !haskey(grouped, uid)
            push!(unit_order, uid)
            grouped[uid] = Any[r]
        else
            push!(grouped[uid], r)
        end
    end

    prev_cols = Symbol[Symbol(c, "_prev") for c in spec.state_cols]
    out_names = Tuple(vcat(
        collect(_TRANSITION_RESERVED_COLS),
        spec.static_cols,
        prev_cols,
        spec.state_cols,
    ))
    n_static = length(spec.static_cols)
    n_state = length(spec.state_cols)

    out_rows = NamedTuple[]
    skipped_gaps = 0
    n_units_with_transitions = 0

    for uid in unit_order
        urows = grouped[uid]
        length(urows) < 2 && continue
        sort!(urows; by = r -> _row_get(r, spec.time_col))

        unit_t_idx = 0
        for k in 2:length(urows)
            prev_row = urows[k - 1]
            curr_row = urows[k]
            t_prev = _row_get(prev_row, spec.time_col)
            t_curr = _row_get(curr_row, spec.time_col)
            dt = t_curr - t_prev

            if dt < spec.min_gap || (spec.max_gap !== nothing && dt > spec.max_gap)
                skipped_gaps += 1
                continue
            end

            unit_t_idx += 1
            static_vals = ntuple(j -> _row_get(curr_row, spec.static_cols[j]), n_static)
            prev_vals = ntuple(j -> _row_get(prev_row, spec.state_cols[j]), n_state)
            curr_vals = ntuple(j -> _row_get(curr_row, spec.state_cols[j]), n_state)

            rec = NamedTuple{out_names}((
                uid,
                t_prev,
                t_curr,
                dt,
                unit_t_idx,
                static_vals...,
                prev_vals...,
                curr_vals...,
            ))
            push!(out_rows, rec)
        end
        if unit_t_idx > 0
            n_units_with_transitions += 1
        end
    end

    final_rows = isempty(out_rows) ? NamedTuple[] : identity.(out_rows)
    return (
        rows = final_rows,
        n_units = n_units_with_transitions,
        n_transitions = length(final_rows),
        skipped_gaps = skipped_gaps,
    )
end

function _map_transition_node_col(var::Symbol, t::Union{Nothing, Int}, t_outcome::Int)
    if t === nothing || t == t_outcome
        return var
    elseif t == t_outcome - 1
        return Symbol(var, "_prev")
    elseif t < t_outcome - 1
        return Symbol(var, "_lag", t_outcome - t)
    else
        return Symbol(var, "_lead", t - t_outcome)
    end
end

"""
    transition_adjustment_columns(spec::TemporalDAGSpec, treatment::Symbol, outcome::Symbol; lag=1, irregular_gaps=true, skip=Symbol[]) -> Vector{Symbol}
    transition_adjustment_columns(spec::TemporalDAGSpec, treatment::Symbol, outcome::Symbol, transition_panel::NamedTuple; lag=1, skip=Symbol[]) -> Vector{Symbol}

Unroll a transition window (`T = max(2, lag + 1)`) for `spec`, identify the
transition query `(treatment at T - lag) -> (outcome at T)`, and map identified
adjustment nodes to transition-panel columns (`<var>_prev` for `t = T - 1`,
`<var>` for `t = T` or static single-node supports).

When `irregular_gaps=true` (or when `transition_panel.rows` contains irregular
`delta_t` gaps), `:delta_t` is appended to the returned adjustment columns.
"""
function transition_adjustment_columns(
    spec::TemporalDAGSpec,
    treatment::Symbol,
    outcome::Symbol;
    lag::Int = 1,
    irregular_gaps::Bool = true,
    skip::AbstractVector{Symbol} = Symbol[],
)
    lag >= 0 || throw(ArgumentError("lag must be ≥ 0, got $lag"))
    T = max(2, lag + 1)
    t_outcome = T
    t_treat = T - lag

    unrolling = unroll_temporal_dag(spec, T)
    query = TemporalEffectQuery(treatment, outcome, t_treat, t_outcome)
    result = identify(unrolling, query)
    result.identifiable || return Symbol[]

    omit = Set{Symbol}(skip)
    sorted_nodes = sort(
        result.temporal_nodes;
        by = p -> (p[2] === nothing ? -1 : p[2], String(p[1])),
    )

    cols = Symbol[]
    seen = Set{Symbol}()
    for (var, t) in sorted_nodes
        var in omit && continue
        col = _map_transition_node_col(var, t, t_outcome)
        if !(col in seen)
            push!(cols, col)
            push!(seen, col)
        end
    end

    if irregular_gaps && !(:delta_t in omit) && !(:delta_t in seen)
        push!(cols, :delta_t)
    end

    return cols
end

function transition_adjustment_columns(
    spec::TemporalDAGSpec,
    treatment::Symbol,
    outcome::Symbol,
    transition_panel::NamedTuple;
    lag::Int = 1,
    skip::AbstractVector{Symbol} = Symbol[],
)
    has_irregular = if haskey(transition_panel, :rows) && !isempty(transition_panel.rows)
        dts = [r.delta_t for r in transition_panel.rows]
        length(unique(dts)) > 1 || any(dt -> dt != 1, dts)
    else
        false
    end
    return transition_adjustment_columns(
        spec, treatment, outcome;
        lag = lag, irregular_gaps = has_irregular, skip = skip,
    )
end

export TransitionPanelSpec, build_transition_rows, transition_adjustment_columns
