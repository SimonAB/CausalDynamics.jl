export joint_uncertainty, joint_covariance, contrast_uncertainty,
       propagate_uncertainty, uncertainty_components, mean_mcse,
       uncertainty_cache_key, UncertaintyCache, cache_get!, invalidate!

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
                      center=true, status=:available, diagnostics=(;))

Describe a vector in one population under one conditioning and sampling design.
Supply either its analytical covariance or a matrix with one joint realisation
per row. Use realisations from equal-weight draws (`:draws`), paired bootstrap
replicates (`:bootstrap`) or unscaled independent-unit influences (`:influence`).
For draws, pass `nothing` as the estimate to use the sample mean.
For an estimator defined by an uncentred sandwich, `center=false` preserves
the supplied influence cross-product divided by `n * (n - 1)`. The caller
must incorporate any design-specific scaling into the rows.

The required named tuple `context` records `population`, `conditioning` and
`unit`. Supply one unique row ID per joint row, or a matching ID matrix for
separately recorded columns. Passing one vector asserts pre-alignment.
Set `retain=true` to keep rows and a lazy covariance. Withheld inference
retains its status without manufacturing a covariance.
"""
function joint_uncertainty(labels, estimate; kind::Symbol, context::NamedTuple,
        covariance=nothing, rows=nothing, ids=nothing, source::Symbol=:analytic,
        retain::Bool=false, iid::Bool=false, center::Bool=true, status::Symbol=:available,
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
    center || source === :influence || throw(ArgumentError("center=false requires influence rows"))
    meta = (; kind, context, source, iid, n, diagnostics, center)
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
    centered = if center
        Y = X .- X[1:1, :]
        Y .- mean(Y; dims=1)
    else
        X
    end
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

function _normalise_hessians(hessian, u::JointUncertainty, k::Int)
    p = length(u.labels)
    H_raw = applicable(hessian, u.estimate) ? hessian(u.estimate) : hessian
    mats = if H_raw isa AbstractMatrix
        k == 1 || throw(DimensionMismatch("single Hessian matrix requires scalar output (got $k outputs)"))
        [H_raw]
    elseif H_raw isa AbstractVector || H_raw isa Tuple
        length(H_raw) == k || throw(DimensionMismatch("expected $k Hessian matrices, got $(length(H_raw))"))
        collect(H_raw)
    else
        throw(ArgumentError("hessian must be a matrix, vector of matrices, or callable"))
    end
    out = Vector{Matrix{Float64}}(undef, k)
    for idx in 1:k
        M = mats[idx]
        M isa AbstractMatrix && size(M) == (p, p) ||
            throw(DimensionMismatch("Hessian $idx must be $p by $p"))
        Mf = Matrix{Float64}(_joint_values(M, "Hessian"))
        out[idx] = 0.5 .* (Mf .+ Mf')
    end
    return out
end

function _gauss_hermite_1d(order::Int)
    order >= 2 || throw(ArgumentError("quadrature order must be at least 2"))
    offdiag = [sqrt(Float64(i)) for i in 1:(order - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, order), offdiag))
    nodes = Vector{Float64}(F.values)
    weights = [F.vectors[1, q]^2 for q in 1:order]
    weights ./= sum(weights)
    return (; nodes, weights)
end

function _cholesky_factor(C::AbstractMatrix{Float64})
    S = 0.5 .* (Matrix{Float64}(C) .+ Matrix{Float64}(C)')
    F = cholesky(Symmetric(S); check = false)
    if issuccess(F)
        return Matrix{Float64}(F.L)
    end
    # Allow semidefinite symmetric covariance via eigendecomposition
    E = eigen(Symmetric(S))
    minimum(E.values) >= -1e-10 * max(1.0, maximum(abs, E.values)) ||
        throw(ArgumentError("covariance must be positive semidefinite"))
    return E.vectors * Diagonal(sqrt.(max.(E.values, 0.0)))
end

function _propagate_budgeted_mc(f, u::JointUncertainty, labels, params;
        relative_mcse::Real, abs_tol::Real, min_draws::Int, batch_size::Int,
        max_draws::Int, rng::AbstractRNG, sampler)
    _joint_values([relative_mcse], "relative_mcse")
    relative_mcse > 0 || throw(ArgumentError("relative_mcse must be positive"))
    _joint_values([abs_tol], "abs_tol")
    abs_tol > 0 || throw(ArgumentError("abs_tol must be positive"))
    min_draws >= 2 || throw(ArgumentError("min_draws must be at least 2"))
    batch_size >= 1 || throw(ArgumentError("batch_size must be positive"))
    max_draws >= min_draws || throw(ArgumentError("max_draws must be at least min_draws"))

    draw_fn = if sampler !== nothing
        sampler
    else
        isnothing(u.covariance) && throw(ArgumentError(
            "budgeted Monte Carlo without sampler requires analytic or retained covariance"))
        L = _cholesky_factor(Matrix(u.covariance))
        p = length(u.estimate)
        (r, n_b) -> begin
            Z = randn(r, p, n_b)
            return transpose(u.estimate .+ L * Z) # n_b × p
        end
    end

    k = length(labels)
    rows_buf = Vector{Matrix{Float64}}()
    n_total = 0
    # Running Welford moments per coordinate for stopping check
    mean_acc = zeros(Float64, k)
    m2_acc = zeros(Float64, k)
    met = false
    achieved_mcse = fill(Inf, k)
    achieved_rel = fill(Inf, k)

    while n_total < max_draws
        n_next = n_total == 0 ? min(min_draws, max_draws) : min(batch_size, max_draws - n_total)
        X_in = draw_fn(rng, n_next)
        Y_batch = Matrix{Float64}(undef, n_next, k)
        for i in 1:n_next
            yi = _joint_values(_joint_output(f(collect(view(X_in, i, :)))), "propagated draw")
            length(yi) == k || throw(DimensionMismatch("propagated output length mismatch"))
            @inbounds for j in 1:k
                Y_batch[i, j] = yi[j]
            end
        end
        push!(rows_buf, Y_batch)
        for i in 1:n_next
            n_total += 1
            @inbounds for j in 1:k
                delta = Y_batch[i, j] - mean_acc[j]
                mean_acc[j] += delta / n_total
                m2_acc[j] += delta * (Y_batch[i, j] - mean_acc[j])
            end
        end
        if n_total >= min_draws
            all_ok = true
            @inbounds for j in 1:k
                sdj = sqrt(max(0.0, m2_acc[j] / (n_total - 1)))
                mcsej = sdj / sqrt(n_total)
                denom = max(sdj, Float64(abs_tol))
                relj = mcsej / denom
                achieved_mcse[j] = mcsej
                achieved_rel[j] = relj
                tolj = max(Float64(relative_mcse) * sdj, Float64(abs_tol))
                if !(mcsej <= tolj)
                    all_ok = false
                end
            end
            if all_ok
                met = true
                break
            end
        end
    end

    X_all = reduce(vcat, rows_buf)
    diag_mc = merge(params.diagnostics, (;
        relative_mcse_target = Float64(relative_mcse),
        abs_tol = Float64(abs_tol),
        max_draws = max_draws,
        n_draws = n_total,
        achieved_mcse = achieved_mcse,
        achieved_relative_mcse = maximum(achieved_rel),
        stopping_criterion_met = met,
        budget_exhausted = !met,
    ))
    return joint_uncertainty(labels, nothing; kind = params.kind, context = params.context,
        diagnostics = diag_mc, source = :draws, rows = X_all,
        ids = collect(1:n_total), iid = true, retain = true)
end

"""
    propagate_uncertainty(f, u; labels, method=:delta, jacobian=nothing, hessian=nothing,
                          point=nothing, order=9, max_dim=4, alpha=1.0, beta=2.0, kappa=0.0,
                          relative_mcse=nothing, abs_tol=1e-8, min_draws=500, batch_size=500,
                          max_draws=100_000, rng=Random.default_rng(), sampler=nothing)

Apply a vector-to-scalar or vector-to-vector map to `u::JointUncertainty`:
- `:delta`: first-order Taylor propagation via `jacobian` (`J C J'`).
- `:second_order`: Gaussian second-order bias and covariance correction via
  `jacobian` and `hessian` (`μ_i = f_i + 0.5 tr(H_i Σ)`,
  `Σ_ij = J_i Σ J_j' + 0.5 tr(H_i Σ H_j Σ)`).
- `:unscented`: scaled unscented sigma-point propagation on Gaussian `(u.estimate, u.covariance)`.
- `:quadrature`: tensor-product probabilist's Gauss–Hermite quadrature (`order`, `max_dim`).
- `:linear`: exact row propagation for retained `:draws`/`:bootstrap`, else `J C J'`.
- `:monte_carlo` (alias `:mc`): propagates retained `:draws`/`:bootstrap` rows, or when
  `relative_mcse` is supplied, runs an explicit budgeted Monte Carlo simulation
  recording `achieved_relative_mcse`, `n_draws`, and `budget_exhausted`.
"""
function propagate_uncertainty(f, u::JointUncertainty; labels, method::Symbol=:delta,
                               jacobian=nothing, hessian=nothing, point=nothing,
                               order::Int=9, max_dim::Int=4,
                               alpha::Real=1.0, beta::Real=2.0, kappa::Real=0.0,
                               relative_mcse::Union{Nothing, Real}=nothing,
                               abs_tol::Real=1e-8,
                               min_draws::Int=500,
                               batch_size::Int=500,
                               max_draws::Int=100_000,
                               rng::AbstractRNG=Random.default_rng(),
                               sampler=nothing)
    method = method === :mc ? :monte_carlo : method
    m = u.metadata
    method in (:delta, :second_order, :unscented, :quadrature, :monte_carlo, :linear) ||
        throw(ArgumentError("unsupported propagation method :$method"))
    diagnostics = (; parent=m.diagnostics, source=m.source, method)
    params = (; kind=m.kind, context=m.context, diagnostics)
    if u.status !== :available
        est = isnothing(point) ? _joint_output(f(u.estimate)) : _joint_output(point)
        return joint_uncertainty(labels, est; params..., status=u.status)
    end
    if method === :monte_carlo && relative_mcse !== nothing
        return _propagate_budgeted_mc(f, u, labels, params;
            relative_mcse, abs_tol, min_draws, batch_size, max_draws, rng, sampler)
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
    if method === :unscented
        isnothing(u.covariance) && throw(ArgumentError("covariance required for :unscented"))
        p = length(u.estimate)
        a, b, kap = Float64(alpha), Float64(beta), Float64(kappa)
        (isfinite(a) && a > 0 && isfinite(b) && isfinite(kap)) ||
            throw(ArgumentError("unscented parameters alpha, beta, kappa must be finite with alpha > 0"))
        λ = a * a * (p + kap) - p
        (p + λ) > 0 || throw(ArgumentError("unscented scaling p + λ must be positive"))
        L = _cholesky_factor(Matrix(u.covariance)) .* sqrt(p + λ)
        pts = Vector{Vector{Float64}}(undef, 2p + 1)
        pts[1] = copy(u.estimate)
        for j in 1:p
            col = view(L, :, j)
            pts[1 + j] = u.estimate .+ col
            pts[1 + p + j] = u.estimate .- col
        end
        wm = fill(1.0 / (2.0 * (p + λ)), 2p + 1)
        wc = copy(wm)
        wm[1] = λ / (p + λ)
        wc[1] = λ / (p + λ) + (1.0 - a * a + b)
        Y = stack(x -> _joint_values(_joint_output(f(x)), "unscented output"), pts; dims = 2)
        k = size(Y, 1)
        k == length(labels) || throw(DimensionMismatch("output length must match labels"))
        μ_out = Y * wm
        D = Y .- μ_out
        Σ = zeros(Float64, k, k)
        for idx in 1:(2p + 1)
            di = view(D, :, idx)
            Σ .+= wc[idx] .* (di * transpose(di))
        end
        tol = 1e-12 * max(opnorm(Σ, 1), 1.0)
        Σ = _clamp_psd_roundoff(Σ, tol)
        diag_ut = merge(diagnostics, (; alpha = a, beta = b, kappa = kap, n_sigma_points = 2p + 1))
        return joint_uncertainty(labels, isnothing(point) ? μ_out : _joint_output(point);
            kind = m.kind, context = m.context, diagnostics = diag_ut, covariance = Σ)
    end
    if method === :quadrature
        isnothing(u.covariance) && throw(ArgumentError("covariance required for :quadrature"))
        p = length(u.estimate)
        p <= max_dim || throw(ArgumentError(
            "tensor-product Gauss-Hermite quadrature dimension $p exceeds max_dim=$max_dim"))
        gh = _gauss_hermite_1d(order)
        L = _cholesky_factor(Matrix(u.covariance))
        n_pts = order^p
        k = length(labels)
        Y = Matrix{Float64}(undef, k, n_pts)
        W = Vector{Float64}(undef, n_pts)
        z = Vector{Float64}(undef, p)
        idx = 0
        for ci in CartesianIndices(ntuple(_ -> order, p))
            idx += 1
            w = 1.0
            @inbounds for d in 1:p
                q = ci[d]
                z[d] = gh.nodes[q]
                w *= gh.weights[q]
            end
            W[idx] = w
            yi = _joint_values(_joint_output(f(u.estimate .+ L * z)), "quadrature output")
            length(yi) == k || throw(DimensionMismatch("output length must match labels"))
            @inbounds for j in 1:k
                Y[j, idx] = yi[j]
            end
        end
        W ./= sum(W)
        μ_out = Y * W
        D = Y .- μ_out
        Σ = (D .* reshape(W, 1, n_pts)) * transpose(D)
        tol = 1e-12 * max(opnorm(Σ, 1), 1.0)
        Σ = _clamp_psd_roundoff(Σ, tol)
        diag_gh = merge(diagnostics, (; order, dimension = p, n_points = n_pts))
        return joint_uncertainty(labels, isnothing(point) ? μ_out : _joint_output(point);
            kind = m.kind, context = m.context, diagnostics = diag_gh, covariance = Σ)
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
    if method === :second_order
        isnothing(hessian) && throw(ArgumentError("Hessian required for :second_order"))
        isnothing(u.covariance) && throw(ArgumentError("covariance required for :second_order"))
        C = Matrix{Float64}(u.covariance)
        k = length(labels)
        Hs = _normalise_hessians(hessian, u, k)
        f0 = _joint_values(_joint_output(f(u.estimate)), "point estimate")
        length(f0) == k || throw(DimensionMismatch("output length must match labels"))
        μ_out = [f0[i] + 0.5 * tr(Hs[i] * C) for i in 1:k]
        Σ = J * C * transpose(J)
        for i in 1:k, j in i:k
            add = 0.5 * tr(Hs[i] * C * Hs[j] * C)
            Σ[i, j] += add
            i != j && (Σ[j, i] += add)
        end
        tol = 1e-12 * max(opnorm(Σ, 1), 1.0)
        Σ = _clamp_psd_roundoff(Σ, tol)
        return joint_uncertainty(labels, isnothing(point) ? μ_out : _joint_output(point);
            params..., covariance = Σ)
    end
    est = isnothing(point) ? _joint_output(f(u.estimate)) : _joint_output(point)
    if m.source === :influence && !isnothing(u.rows)
        return joint_uncertainty(labels, est; params..., source=:influence,
            rows=u.rows * J', ids=u.ids, retain=true, center=get(m, :center, true))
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
            v.metadata.iid == m.iid && v.metadata.source === m.source &&
            get(v.metadata, :center, true) == get(m, :center, true)
    end || throw(ArgumentError("incompatible analyses, unavailable rows or unaligned IDs"))
    return joint_uncertainty(vcat(map(v -> v.labels, parts)...),
        vcat(map(v -> v.estimate, parts)...); kind=m.kind, context=m.context,
        rows=hcat(map(v -> v.rows, parts)...), source=m.source, ids=first.ids,
        retain=true, iid=m.iid, center=get(m, :center, true),
        diagnostics=(; parents=map(v -> v.metadata.diagnostics, parts)))
end

# ---------------------------------------------------------------------------
# Content-addressed cache identity & descendant invalidation (VP07.07–08)
# ---------------------------------------------------------------------------

"""
    uncertainty_cache_key(; data_hash, mechanism, estimand, intervention,
                          conditioning, config, seed, package_version)

Compute a deterministic SHA-256 hex digest identifying an uncertainty calculation
across data, mechanism, estimand, intervention, conditioning, fitting
configuration, randomisation seed, and package revision.
"""
function uncertainty_cache_key(;
        data_hash,
        mechanism,
        estimand,
        intervention,
        conditioning,
        config,
        seed,
        package_version = string(pkgversion(@__MODULE__)))
    payload = join((
        "data=$(repr(data_hash))",
        "mechanism=$(repr(mechanism))",
        "estimand=$(repr(estimand))",
        "intervention=$(repr(intervention))",
        "conditioning=$(repr(conditioning))",
        "config=$(repr(config))",
        "seed=$(repr(seed))",
        "package_version=$(repr(package_version))",
    ), "\n")
    return bytes2hex(sha256(payload))
end

"""
Dependency-aware cache for invariant posterior draws, factorisations, nuisance
fits, and covariance operators. `invalidate!(cache, tag)` removes every cached
entry attached to `tag` or any descendant of `tag`.
"""
mutable struct UncertaintyCache
    entries::Dict{String, Any}
    key_tags::Dict{String, Set{Symbol}}
    dependents::Dict{Symbol, Set{Symbol}}
    hits::Int
    misses::Int
end

UncertaintyCache() = UncertaintyCache(Dict{String, Any}(), Dict{String, Set{Symbol}}(),
    Dict{Symbol, Set{Symbol}}(), 0, 0)

"""Retrieve cached result for `key` from `cache`, or compute, store, and register
any `(parent => child)` dependency edges for transitive invalidation."""
function cache_get!(compute::Function, cache::UncertaintyCache, key::AbstractString;
        tags::AbstractVector{Symbol} = Symbol[],
        dependencies::AbstractVector{Pair{Symbol, Symbol}} = Pair{Symbol, Symbol}[])
    k = String(key)
    for (parent, child) in dependencies
        push!(get!(Set{Symbol}, cache.dependents, parent), child)
    end
    if haskey(cache.entries, k)
        cache.hits += 1
        return cache.entries[k]
    end
    cache.misses += 1
    val = compute()
    cache.entries[k] = val
    cache.key_tags[k] = Set{Symbol}(tags)
    return val
end

"""Invalidate `node` and all transitive descendants in `cache`, returning the
number of evicted cache entries."""
function invalidate!(cache::UncertaintyCache, node::Symbol)
    affected = Set{Symbol}([node])
    queue = Symbol[node]
    while !isempty(queue)
        cur = popfirst!(queue)
        for child in get(cache.dependents, cur, Set{Symbol}())
            if !(child in affected)
                push!(affected, child)
                push!(queue, child)
            end
        end
    end
    evicted = 0
    for k in collect(keys(cache.entries))
        if !isempty(intersect(get(cache.key_tags, k, Set{Symbol}()), affected))
            delete!(cache.entries, k)
            delete!(cache.key_tags, k)
            evicted += 1
        end
    end
    return evicted
end
