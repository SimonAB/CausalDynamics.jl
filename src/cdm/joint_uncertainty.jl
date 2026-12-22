export joint_uncertainty, joint_covariance, contrast_uncertainty,
       propagate_uncertainty, uncertainty_components, mean_mcse

# Row factor F has one centred row per independent unit or replicate.
# The covariance is F'F. Long trajectories need never allocate a T × T matrix.
struct _GramCov <: AbstractMatrix{Float64}
    factor::Matrix{Float64}
end
Base.size(c::_GramCov) = (size(c.factor, 2), size(c.factor, 2))
Base.getindex(c::_GramCov, i::Int, j::Int) = dot(view(c.factor, :, i), view(c.factor, :, j))
Base.:*(c::_GramCov, a::AbstractVector{<:Real}) = c.factor' * (c.factor * a)

struct JointUncertainty{C,R,I,M}
    labels::Vector{Symbol}
    estimate::Vector{Float64}
    covariance::C
    rows::R
    ids::I
    metadata::M
    status::Symbol
end

function _joint_values(x, what)
    all(v -> v isa Real && !(v isa Bool) && isfinite(v), x) ||
        throw(ArgumentError("$what requires finite real entries"))
    y = Float64.(x)
    all(isfinite, y) || throw(ArgumentError("$what exceeds the representable range"))
    return y
end

"""
    joint_uncertainty(labels, estimate; kind, context, covariance=nothing, rows=nothing,
                      ids=nothing, source=:analytic, retain=false, iid=false,
                      status=:available, diagnostics=(;))

Describe a vector in one population under one conditioning and sampling design.
Supply either its analytical covariance or a matrix with one joint realisation
per row. Use realisations from equal-weight draws (`:draws`), paired bootstrap
replicates (`:bootstrap`) or unscaled independent-unit influences (`:influence`).
For draws, pass `nothing` as the estimate to use the sample mean.

The required named tuple `context` records `population`, `conditioning` and
`unit`. Supply one unique row ID per joint row, or a matching ID matrix for
separately recorded columns. Passing one vector asserts pre-alignment.
Set `retain=true` to keep rows and a lazy covariance. Withheld inference
retains its status without manufacturing a covariance.
"""
function joint_uncertainty(labels, estimate; kind::Symbol, context::NamedTuple,
        covariance=nothing, rows=nothing, ids=nothing, source::Symbol=:analytic,
        retain::Bool=false, iid::Bool=false, status::Symbol=:available,
        diagnostics::NamedTuple=(;))
    names = collect(Symbol, labels)
    p = length(names)
    p > 0 && allunique(names) || throw(ArgumentError("distinct coordinate labels required"))
    all(k -> haskey(context, k) && !ismissing(context[k]) && context[k] !== nothing,
        (:population, :conditioning, :unit)) || throw(ArgumentError("incomplete context"))
    kind in (:sampling, :posterior, :predictive, :heterogeneity, :filtering,
             :smoothing, :algorithmic, :monte_carlo) || throw(ArgumentError("unknown variance kind"))
    source in (:analytic, :draws, :bootstrap, :influence) || throw(ArgumentError("unknown source"))
    source in (:bootstrap, :influence) && kind !== :sampling &&
        throw(ArgumentError("bootstrap and influence rows describe sampling variance"))
    iid && source !== :draws && throw(ArgumentError("iid is for independent draws only"))
    n = isnothing(rows) ? 0 : size(rows, 1)
    meta = (; kind, context, source, iid, n, diagnostics)
    if isnothing(estimate)
        source === :draws && rows isa AbstractMatrix && n >= 2 ||
            throw(ArgumentError("point estimate required"))
        estimate = vec(mean(_joint_values(rows, "draws"); dims=1))
    end
    μ = vec(_joint_values(collect(estimate), "estimate"))
    length(μ) == p || throw(DimensionMismatch("one estimate per coordinate required"))
    if status !== :available
        return JointUncertainty(names, μ, nothing, nothing, nothing, meta, status)
    end
    if source === :analytic
        isnothing(rows) && isnothing(ids) || throw(ArgumentError("unexpected analytic rows"))
        isnothing(covariance) && return JointUncertainty(names, μ, nothing, nothing,
                                                        nothing, meta, :unknown_covariance)
        A = _joint_values(covariance, "covariance")
        size(A) == (p, p) || throw(DimensionMismatch("covariance must be $p by $p"))
        scale = maximum(abs, A)
        Σ = iszero(scale) ? zeros(p, p) : scale .* _validate_cov(A ./ scale, p, "covariance")
        all(>=(0), diag(Σ)) || throw(ArgumentError("negative marginal variance"))
        return JointUncertainty(names, μ, Σ, nothing, nothing, meta, status)
    end
    isnothing(covariance) || throw(ArgumentError("supply only one covariance source"))
    rows isa AbstractMatrix && size(rows, 2) == p && n >= 2 ||
        throw(DimensionMismatch("at least two rows with $p columns required"))
    if ids isa AbstractMatrix
        size(ids) == size(rows) || throw(DimensionMismatch("ID matrix must match rows"))
        all(col -> isequal(col, ids[:, 1]), eachcol(ids)) ||
            throw(ArgumentError("unaligned coordinate IDs"))
        ids = ids[:, 1]
    end
    ids isa AbstractVector && length(ids) == n && allunique(ids) &&
        all(id -> !ismissing(id) && !isnothing(id), ids) ||
        throw(ArgumentError("unique aligned row IDs required"))
    X = Matrix(_joint_values(rows, "rows"))
    scale = source === :influence ? sqrt(n * (n - 1.0)) : sqrt(n - 1.0)
    F = (X .- mean(X; dims=1)) ./ scale
    all(col -> isfinite(sum(abs2, col)), eachcol(F)) || throw(ArgumentError("variance overflow"))
    Σ = retain ? _GramCov(F) : F' * F
    return JointUncertainty(names, μ, Σ, retain ? X : nothing, collect(ids), meta, status)
end

"""Return the joint covariance matrix, possibly lazy, or `nothing` when withheld."""
joint_covariance(u::JointUncertainty) = u.covariance

"""Report statistical interpretation, design, source, diagnostics and availability."""
uncertainty_components(u::JointUncertainty) = (; u.metadata..., u.status)

"""Return Monte Carlo SEs of means for explicitly independent draws only."""
function mean_mcse(u::JointUncertainty)
    u.status === :available && u.metadata.iid || return nothing
    return sqrt.(diag(u.covariance) ./ u.metadata.n)
end

"""Evaluate a labelled linear contrast, preserving pairing and refusal status."""
function contrast_uncertainty(u::JointUncertainty, weights::NamedTuple; label::Symbol=:contrast)
    Set(keys(weights)) == Set(u.labels) || throw(ArgumentError("weights must name every coordinate"))
    a = _joint_values([weights[k] for k in u.labels], "weights")
    return propagate_uncertainty(x -> dot(a, x), u; labels=[label],
        method=isnothing(u.rows) ? :delta : :linear, jacobian=permutedims(a))
end

_joint_output(x::Real) = [x]
_joint_output(x::AbstractVector) = collect(x)

"""
    propagate_uncertainty(f, u; labels, method=:delta, jacobian=nothing)

Apply a vector-to-scalar or vector-to-vector map. For `:delta`, supply a
Jacobian matrix evaluated at the estimate, or a callable returning one.
Use `:monte_carlo` for retained joint draws or paired bootstrap replicates.
The bootstrap point is the transformed original fit. The draw-based point is
the mean of transformed draws. Influence rows always require a Jacobian.
"""
function propagate_uncertainty(f, u::JointUncertainty; labels, method::Symbol=:delta, jacobian=nothing)
    m = u.metadata
    method in (:delta, :monte_carlo, :linear) || throw(ArgumentError("unsupported propagation"))
    diagnostics = (; parent=m.diagnostics, source=m.source, method)
    params = (; kind=m.kind, context=m.context, diagnostics)
    if u.status !== :available
        return joint_uncertainty(labels, _joint_output(f(u.estimate)); params..., status=u.status)
    end
    if method === :monte_carlo || (method === :linear && m.source !== :influence)
        !isnothing(u.rows) && m.source in (:draws, :bootstrap) ||
            throw(ArgumentError("retained draws or paired bootstrap replicates required"))
        X = stack(x -> _joint_output(f(x)), eachrow(u.rows); dims=1)
        point = m.source === :draws ? nothing : _joint_output(f(u.estimate))
        return joint_uncertainty(labels, point; params..., source=m.source,
            rows=X, ids=u.ids, iid=m.iid, retain=true)
    end
    isnothing(jacobian) && throw(ArgumentError("Jacobian required"))
    J = jacobian isa AbstractMatrix ? jacobian : jacobian(u.estimate)
    size(J) == (length(labels), length(u.labels)) || throw(DimensionMismatch("Jacobian size"))
    J = _joint_values(J, "Jacobian")
    point = _joint_output(f(u.estimate))
    if m.source === :influence && !isnothing(u.rows)
        return joint_uncertainty(labels, point; params..., source=:influence,
            rows=u.rows * J', ids=u.ids, retain=true)
    end
    C = u.covariance
    Σ = if C isa _GramCov
        G = C.factor * J'
        G' * G
    else
        J * C * J'
    end
    return joint_uncertainty(labels, point; params..., covariance=Σ)
end

"""
    joint_uncertainty(first, second, rest...)

Join retained columns from the same analysis. Each input must declare the same
`context.pairing` (an identifier for a particular joint fit or replicate
design), row order, statistical interpretation and source. Coincidental row
numbers in independently generated samples do not establish pairing.
"""
function joint_uncertainty(first::JointUncertainty, second::JointUncertainty,
                           rest::JointUncertainty...)
    parts = (first, second, rest...)
    m = first.metadata
    pairing = get(m.context, :pairing, nothing)
    isnothing(pairing) || ismissing(pairing) ? throw(ArgumentError("unknown pairing")) : nothing
    all(parts) do v
        v.status === :available && !isnothing(v.rows) && isequal(v.ids, first.ids) &&
            isequal(v.metadata.context, m.context) && v.metadata.kind === m.kind &&
            v.metadata.iid == m.iid && v.metadata.source === m.source
    end || throw(ArgumentError("incompatible analyses, unavailable rows or unaligned IDs"))
    return joint_uncertainty(vcat(map(v -> v.labels, parts)...),
        vcat(map(v -> v.estimate, parts)...); kind=m.kind, context=m.context,
        rows=hcat(map(v -> v.rows, parts)...), source=m.source, ids=first.ids,
        retain=true, iid=m.iid, diagnostics=(; parents=map(v -> v.metadata.diagnostics, parts)))
end
