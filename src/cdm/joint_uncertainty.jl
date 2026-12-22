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

function _normalise_estimate(estimate, names::Vector{Symbol})
    raw = if estimate isa NamedTuple
        Set(keys(estimate)) == Set(names) ||
            throw(ArgumentError("estimate keys must match coordinate labels"))
        [estimate[k] for k in names]
    elseif estimate isa Real
        [estimate]
    elseif estimate isa AbstractVector || estimate isa Tuple
        collect(estimate)
    else
        throw(ArgumentError("estimate must be a vector, tuple, named tuple, or scalar"))
    end
    μ = _joint_values(raw, "estimate")
    length(μ) == length(names) || throw(DimensionMismatch("one estimate per coordinate required"))
    return μ
end

function _validate_joint_covariance(covariance, p::Int)
    covariance isa AbstractArray || throw(ArgumentError("covariance must be a matrix"))
    covariance isa AbstractMatrix && size(covariance) == (p, p) ||
        throw(DimensionMismatch("covariance must be $p by $p"))
    raw = Matrix{Float64}(_joint_values(covariance, "covariance"))
    for j in 1:p, i in (j + 1):p
        scale_ij = max(abs(raw[i, j]), abs(raw[j, i]),
                       sqrt(abs(raw[i, i])) * sqrt(abs(raw[j, j])))
        abs(raw[i, j] - raw[j, i]) <= 1e-12 * scale_ij ||
            throw(ArgumentError("covariance must be symmetric"))
    end
    A = 0.5 .* raw .+ 0.5 .* raw'
    for i in 1:p
        A[i, i] = raw[i, i]
    end
    all(isfinite, A) || throw(ArgumentError("covariance exceeds the representable range"))
    all(>=(0.0), diag(A)) || throw(ArgumentError("negative marginal variance"))
    d = sqrt.(diag(A))
    for i in 1:p
        if d[i] == 0.0 && !all(iszero, view(A, i, :))
            throw(ArgumentError("covariance must be positive semidefinite"))
        end
    end
    pos = findall(>(0.0), d)
    if !isempty(pos)
        R = (A[pos, pos] ./ d[pos]) ./ d[pos]'
        all(isfinite, R) || throw(ArgumentError("covariance must be positive semidefinite"))
        R = 0.5 .* R .+ 0.5 .* R'
        minimum(eigvals(Symmetric(R))) >= -1e-10 ||
            throw(ArgumentError("covariance must be positive semidefinite"))
    end
    return A
end

function _clamp_psd_roundoff(Σ::AbstractMatrix{Float64}, tol::Float64)
    S = 0.5 .* Matrix{Float64}(Σ) .+ 0.5 .* Matrix{Float64}(Σ)'
    for i in axes(Σ, 1)
        S[i, i] = Float64(Σ[i, i])
    end
    all(isfinite, S) || throw(ArgumentError("propagated covariance exceeds the representable range"))
    if size(S, 1) == 1
        if S[1, 1] < 0.0 && abs(S[1, 1]) <= tol
            S[1, 1] = 0.0
        end
        return S
    end
    E = eigen(Symmetric(S))
    if (any(<(0.0), E.values) || any(<(0.0), diag(S))) && minimum(E.values) >= -tol
        B = E.vectors * Diagonal(sqrt.(max.(E.values, 0.0)))
        S = B * B'
        S = 0.5 .* S .+ 0.5 .* S'
        for i in axes(S, 1)
            if S[i, i] <= 0.0 && abs(S[i, i]) <= tol
                S[i, i] = 0.0
                S[i, :] .= 0.0
                S[:, i] .= 0.0
            end
        end
    end
    return S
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
        X0 = Matrix(_joint_values(rows, "draws"))
        shift0 = X0[1:1, :]
        Y0 = X0 .- shift0
        mY0 = mean(Y0; dims=1)
        all(isfinite, mY0) || throw(ArgumentError("draws exceed the representable range"))
        estimate = vec(shift0 .+ mY0)
    end
    μ = _normalise_estimate(estimate, names)
    if status !== :available
        return JointUncertainty(names, μ, nothing, nothing, nothing, meta, status)
    end
    if source === :analytic
        isnothing(rows) && isnothing(ids) || throw(ArgumentError("unexpected analytic rows"))
        isnothing(covariance) && return JointUncertainty(names, μ, nothing, nothing,
                                                        nothing, meta, :unknown_covariance)
        Σ = _validate_joint_covariance(covariance, p)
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
    shift = X[1:1, :]
    Y = X .- shift
    centered = Y .- mean(Y; dims=1)
    scale = source === :influence ? sqrt(n * (n - 1.0)) : sqrt(n - 1.0)
    F = centered ./ scale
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
        method=isnothing(u.rows) ? :delta : :linear, jacobian=permutedims(a),
        point=[dot(a, u.estimate)])
end

_joint_output(x::Real) = [x]
_joint_output(x::AbstractVector) = collect(x)
_joint_output(x::Tuple) = collect(x)
_joint_output(x::NamedTuple) = x
_joint_output(x) = throw(ArgumentError("propagated output must be a real scalar or vector"))

"""
    propagate_uncertainty(f, u; labels, method=:delta, jacobian=nothing, point=nothing)

Apply a vector-to-scalar or vector-to-vector map. For `:delta`, supply a
Jacobian matrix evaluated at the estimate, or a callable returning one.
Use `:monte_carlo` for retained joint draws or paired bootstrap replicates.
Use `:linear` for linear maps: when retained `:draws` or `:bootstrap` rows are
available it transforms the rows directly; when `u` has `:analytic` covariance,
`retain=false`, or `:influence` rows it propagates via `jacobian` (``J C J^\\top``).
When `point` is `nothing`, the bootstrap and Jacobian point is `f(u.estimate)`
and the draw-based point is the mean of transformed draws; supply `point` to
override this explicitly. Influence rows always require a Jacobian.
"""
function propagate_uncertainty(f, u::JointUncertainty; labels, method::Symbol=:delta,
                               jacobian=nothing, point=nothing)
    m = u.metadata
    method in (:delta, :monte_carlo, :linear) || throw(ArgumentError("unsupported propagation"))
    diagnostics = (; parent=m.diagnostics, source=m.source, method)
    params = (; kind=m.kind, context=m.context, diagnostics)
    if u.status !== :available
        est = isnothing(point) ? _joint_output(f(u.estimate)) : _joint_output(point)
        return joint_uncertainty(labels, est; params..., status=u.status)
    end
    if method === :monte_carlo ||
            (method === :linear && !isnothing(u.rows) && m.source in (:draws, :bootstrap))
        !isnothing(u.rows) && m.source in (:draws, :bootstrap) ||
            throw(ArgumentError("retained draws or paired bootstrap replicates required"))
        X = stack(x -> _joint_output(f(x)), eachrow(u.rows); dims=1)
        est = if !isnothing(point)
            _joint_output(point)
        elseif m.source === :draws
            nothing
        else
            _joint_output(f(u.estimate))
        end
        return joint_uncertainty(labels, est; params..., source=m.source,
            rows=X, ids=u.ids, iid=m.iid, retain=true)
    end
    isnothing(jacobian) && throw(ArgumentError("Jacobian required"))
    J_raw = if jacobian isa AbstractMatrix
        jacobian
    elseif applicable(jacobian, u.estimate)
        jacobian(u.estimate)
    else
        throw(ArgumentError("Jacobian must be a matrix or callable"))
    end
    J_raw isa AbstractMatrix || throw(ArgumentError("Jacobian must be a matrix"))
    size(J_raw) == (length(labels), length(u.labels)) || throw(DimensionMismatch("Jacobian size"))
    J = _joint_values(J_raw, "Jacobian")
    est = isnothing(point) ? _joint_output(f(u.estimate)) : _joint_output(point)
    if m.source === :influence && !isnothing(u.rows)
        return joint_uncertainty(labels, est; params..., source=:influence,
            rows=u.rows * J', ids=u.ids, retain=true)
    end
    C = u.covariance
    Σ, tol = if C isa _GramCov
        G = C.factor * J'
        G' * G, 1e-12 * max(opnorm(G, Inf) * opnorm(G, 1), 1.0)
    else
        J * C * J', 1e-12 * max(opnorm(Matrix(C), 1), 1.0) * max(opnorm(J, 1)^2, 1.0)
    end
    Σ = _clamp_psd_roundoff(Σ, tol)
    return joint_uncertainty(labels, est; params..., covariance=Σ)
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
    m_context = Dict(pairs(m.context))
    all(parts) do v
        v.status === :available && !isnothing(v.rows) && isequal(v.ids, first.ids) &&
            isequal(Dict(pairs(v.metadata.context)), m_context) && v.metadata.kind === m.kind &&
            v.metadata.iid == m.iid && v.metadata.source === m.source
    end || throw(ArgumentError("incompatible analyses, unavailable rows or unaligned IDs"))
    return joint_uncertainty(vcat(map(v -> v.labels, parts)...),
        vcat(map(v -> v.estimate, parts)...); kind=m.kind, context=m.context,
        rows=hcat(map(v -> v.rows, parts)...), source=m.source, ids=first.ids,
        retain=true, iid=m.iid, diagnostics=(; parents=map(v -> v.metadata.diagnostics, parts)))
end
