module CausalDynamicsDataFramesExt

using CausalDynamics
using CausalDynamics: GraphSCM, _simulate_scm_columns
using DataFrames
using Random

"""
    Random.rand(scm::GraphSCM, n::Integer; rng=Random.default_rng()) -> DataFrame

Draw `n` i.i.d. samples from a named [`GraphSCM`](@ref) into a `DataFrame`
(standard normal private noise). Requires DataFrames.

```julia
using CausalDynamics, DataFrames, StableRNGs
df = rand(scm, 500; rng = StableRNG(1))
```
"""
function Random.rand(scm::GraphSCM, n::Integer; rng::AbstractRNG = Random.default_rng())
    cols = _simulate_scm_columns(scm, n; rng)
    return DataFrame(cols, scm.names; copycols = false)
end

"""
    DataFrame(panel::CDMPanel)

Wide `DataFrame` in [`CDMPanel`](@ref) column order.
"""
function DataFrames.DataFrame(panel::CDMPanel; kwargs...)
    return DataFrame(NamedTuple(panel); kwargs...)
end

"""
    encode_to_panel(df, X, spec) -> DataFrame

Append representation codes from high-dim matrix `X` onto a copy of `df`.
Existing columns are preserved; `spec.code_names` must not collide with `df`.
"""
function CausalDynamics.encode_to_panel(
    df::DataFrame,
    X::AbstractMatrix{<:Real},
    spec::RepresentationSpec,
)
    n = nrow(df)
    size(X, 1) == n || throw(ArgumentError(
        "X has $(size(X, 1)) rows; expected nrow(df)=$n",
    ))
    for name in spec.code_names
        name in propertynames(df) && throw(ArgumentError(
            "code name :$name already exists in DataFrame",
        ))
    end
    codes = encode_to_panel(X, spec)
    out = copy(df)
    for name in spec.code_names
        out[!, name] = codes[name]
    end
    return out
end

"""
    session_slice(df, session; id=:id, session_col=nothing, rename_session=true) -> DataFrame

Extract one capture session from a long table (one row per unit × session). When
`session_col` is set, filter rows where that column equals `session`. With
`rename_session=true`, strip a trailing session suffix from column names
(e.g. `fec_4` → `fec`).
"""
function CausalDynamics.session_slice(
    df::DataFrame,
    session::Integer;
    id::Symbol = :id,
    session_col::Union{Nothing, Symbol} = nothing,
    rename_session::Bool = true,
    rename_occasion::Union{Nothing, Bool} = nothing,
)
    if rename_occasion !== nothing
        Base.depwarn("`rename_occasion` is deprecated; use `rename_session`.", :session_slice)
        rename_session = rename_occasion
    end
    session = Int(session)
    out = if session_col === nothing
        copy(df)
    else
        mask = [v == session for v in df[!, session_col]]
        df[mask, :]
    end
    if rename_session && session_col !== nothing
        suffix = string(session)
        for col in propertynames(out)
            col == id && continue
            col == session_col && continue
            scol = string(col)
            if endswith(scol, suffix)
                new_name = Symbol(scol[1:(end - length(suffix))])
                if !(new_name in propertynames(out))
                    rename!(out, col => new_name)
                end
            end
        end
    end
    return out
end

end
