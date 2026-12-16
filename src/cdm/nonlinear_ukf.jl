export ukf_filter_smooth

"""
    _safe_cholesky(A; base_jitter=1e-12, max_tries=8) -> (Cholesky, Matrix{Float64})

Compute a Cholesky factorisation of the symmetrised matrix `A`, applying
progressive diagonal jitter and, if necessary, an eigenvalue floor to preserve
symmetry and positive definiteness under finite-precision arithmetic or negative
unscented covariance weights.
"""
function _safe_cholesky(
    A::AbstractMatrix{<:Real};
    base_jitter::Float64 = 1e-12,
    max_tries::Int = 8,
)
    S = _symmetrize(A)
    F = cholesky(Symmetric(S); check = false)
    issuccess(F) && return F, S

    scale = max(1.0, maximum(abs, diag(S)))
    jitter = base_jitter * scale
    for _ in 1:max_tries
        S_reg = S + jitter * I
        F = cholesky(Symmetric(S_reg); check = false)
        issuccess(F) && return F, S_reg
        jitter *= 10.0
    end

    eig = eigen(Symmetric(S))
    floor_val = max(base_jitter * scale, 1e-12)
    vals = max.(eig.values, floor_val)
    S_psd = _symmetrize(eig.vectors * Diagonal(vals) * eig.vectors')
    F = cholesky(Symmetric(S_psd); check = false)
    issuccess(F) || throw(ArgumentError("covariance matrix could not be regularised to positive definite"))
    return F, S_psd
end

function _coerce_state_vec(val, dim::Int, name::AbstractString)
    if val isa Real && dim == 1
        v = [Float64(val)]
    elseif val isa AbstractVector{<:Real}
        length(val) == dim || throw(DimensionMismatch("$name must return a vector of length $dim, got $(length(val))"))
        v = Float64.(val)
    else
        throw(ArgumentError("$name must return a real vector of length $dim"))
    end
    all(isfinite, v) || throw(ArgumentError("$name returned non-finite values"))
    return v
end

function _normalise_observations(Y, obs_dim::Int)
    if Y isa AbstractMatrix
        m, T = size(Y)
        m == obs_dim || throw(DimensionMismatch("Y has $m rows, expected obs_dim = $obs_dim from R"))
        T >= 1 || throw(ArgumentError("Y must have at least one time step"))
        out = Matrix{Union{Missing, Float64}}(undef, m, T)
        for t in 1:T, i in 1:m
            v = Y[i, t]
            if ismissing(v)
                out[i, t] = missing
            elseif v isa Real && isfinite(v)
                out[i, t] = Float64(v)
            else
                throw(ArgumentError("Y[$i, $t] must be missing or a finite real number"))
            end
        end
        return out
    elseif Y isa AbstractVector
        T = length(Y)
        T >= 1 || throw(ArgumentError("Y must have at least one time step"))
        out = Matrix{Union{Missing, Float64}}(undef, obs_dim, T)
        for t in 1:T
            col = Y[t]
            if ismissing(col)
                out[:, t] .= missing
            elseif col isa AbstractVector
                length(col) == obs_dim || throw(DimensionMismatch("Y[$t] has length $(length(col)), expected $obs_dim"))
                for i in 1:obs_dim
                    v = col[i]
                    if ismissing(v)
                        out[i, t] = missing
                    elseif v isa Real && isfinite(v)
                        out[i, t] = Float64(v)
                    else
                        throw(ArgumentError("Y[$t][$i] must be missing or a finite real number"))
                    end
                end
            elseif obs_dim == 1 && col isa Real && isfinite(col)
                out[1, t] = Float64(col)
            else
                throw(ArgumentError("each entry of Y must be missing or an observation vector of length $obs_dim"))
            end
        end
        return out
    else
        throw(ArgumentError("Y must be an obs_dim × T matrix or a length-T vector of observation vectors"))
    end
end

function _sigma_points(μ::Vector{Float64}, P::Matrix{Float64}, γ::Float64)
    d = length(μ)
    L = _factor_mvn(P)
    X = Matrix{Float64}(undef, d, 2d + 1)
    X[:, 1] = μ
    for i in 1:d
        @views X[:, 1 + i] .= μ .+ γ .* L[:, i]
        @views X[:, 1 + d + i] .= μ .- γ .* L[:, i]
    end
    return X
end

# Accumulate symmetric deviations from the central point to avoid cancelling
# large weighted copies of the same state when α is small.
function _sigma_mean(points::Matrix{Float64}, d::Int, weight::Float64)
    central = view(points, :, 1)
    offset = zeros(Float64, size(points, 1))
    for i in 1:d
        @views offset .+= (points[:, 1 + i] .- central) .+ (points[:, 1 + d + i] .- central)
    end
    return central .+ weight .* offset
end

"""
    ukf_filter_smooth(Y, f, h, Q, R, μ0, P0; α=1e-1, β=2.0, κ=0.0)

Run multivariate Unscented Kalman Filtering (UKF) and Unscented
Rauch–Tung–Striebel (URTS) smoothing for a discrete-time nonlinear state-space
model with additive Gaussian noise:

```math
x_t = f(x_{t-1}, t-1) + w_{t-1}, \\quad w_{t-1} \\sim \\mathcal{N}(0, Q), \\qquad
y_t = h(x_t, t) + v_t, \\quad v_t \\sim \\mathcal{N}(0, R),
```

with initial prior ``x_1 \\sim \\mathcal{N}(\\mu_0, P_0)`` updated directly by
the first observation ``y_1``.

# Arguments
- `Y`: ``m \\times T`` observation matrix or length-``T`` vector of
  observation vectors (entries or entire columns may be `missing` for skipped
  visits or partially observed components).
- `f(x, t)`: state transition mapping a length-``d`` state vector and time index
  `t` to a length-``d`` `Vector{Float64}`.
- `h(x, t)`: observation mapping a length-``d`` state vector and time index `t`
  to a length-``m`` `Vector{Float64}`.
- `Q`, `R`: ``d \\times d`` process and ``m \\times m`` observation noise
  covariance matrices.
- `μ0`, `P0`: length-``d`` prior mean and ``d \\times d`` prior covariance for
  ``x_1``.
- `α`, `β`, `κ`: unscented transform scaling parameters (Wan & van der Merwe
  2000). Defaults: `α = 1e-1`, `β = 2.0`, `κ = 0.0`.

# Returns
A `NamedTuple` with fields:
- `filtered_mean::Matrix{Float64}` (``d \\times T``)
- `filtered_cov::Vector{Matrix{Float64}}` (length ``T``, each ``d \\times d``)
- `smoothed_mean::Matrix{Float64}` (``d \\times T``)
- `smoothed_cov::Vector{Matrix{Float64}}` (length ``T``, each ``d \\times d``)
- `loglik::Float64`: approximate log-likelihood from Gaussian innovations
- `n_steps::Int`: number of time steps ``T``
- `state_dim::Int`: state dimension ``d``
- `obs_dim::Int`: observation dimension ``m``
- `method::Symbol`: `:ukf_urts`

The callbacks follow column numbering. The first measurement calls `h(x, 1)`
and the first transition calls `f(x, 1)`. When recording baseline as model
time zero, `h(x, k)` corresponds to time `k - 1` and `f(x, k)` advances to
time `k`. The output gives marginal Gaussian moments at each time. Covariance
regularisation can affect results near a singularity.

# References
- Särkkä, S. (2008). Unscented Rauch–Tung–Striebel Smoother.
  [doi:10.1109/TAC.2008.919531](https://doi.org/10.1109/TAC.2008.919531).
- Särkkä, S. (2013). *Bayesian Filtering and Smoothing*. Cambridge University
  Press. Algorithms 5.15 and 9.2.
- Wan, E. A., & van der Merwe, R. (2000). The unscented Kalman filter for
  nonlinear estimation. *Proceedings of IEEE AS-SPCC*, 153–158.
  [doi:10.1109/ASSPCC.2000.882463](https://doi.org/10.1109/ASSPCC.2000.882463).
"""
function ukf_filter_smooth(
    Y,
    f,
    h,
    Q,
    R,
    μ0,
    P0;
    α::Float64 = 1e-1,
    β::Float64 = 2.0,
    κ::Float64 = 0.0,
)
    μ0_vec = μ0 isa Real ? [Float64(μ0)] : Float64.(collect(μ0))
    d = length(μ0_vec)
    d >= 1 || throw(ArgumentError("state dimension d must be at least 1"))
    all(isfinite, μ0_vec) || throw(ArgumentError("μ0 must contain finite real values"))

    obs_dim = R isa Real ? 1 : R isa AbstractMatrix ? size(R, 1) :
        throw(ArgumentError("R must be an m × m matrix or scalar variance"))
    obs_dim >= 1 || throw(ArgumentError("observation dimension m must be at least 1"))

    P0_mat = _validate_cov(P0, d, "P0")
    Q_mat = _validate_cov(Q, d, "Q")
    R_mat = _validate_cov(R, obs_dim, "R")
    Y_mat = _normalise_observations(Y, obs_dim)
    T = size(Y_mat, 2)

    isfinite(α) && α > 0 || throw(ArgumentError("α must be finite and strictly positive"))
    isfinite(β) && β >= 0 || throw(ArgumentError("β must be finite and non-negative"))
    isfinite(κ) && (d + κ) > 0 || throw(ArgumentError("d + κ must be positive"))

    n_plus_λ = α^2 * (d + κ)
    off_centre_weight = 0.5 / n_plus_λ
    isfinite(n_plus_λ) && isfinite(off_centre_weight) ||
        throw(ArgumentError("α and κ yield invalid sigma-point weights"))
    γ = sqrt(n_plus_λ)

    n_sig = 2d + 1
    wc = fill(off_centre_weight, n_sig)
    wc[1] = 1.0 - d / n_plus_λ + (1.0 - α^2 + β)

    filtered_mean = Matrix{Float64}(undef, d, T)
    filtered_cov = Vector{Matrix{Float64}}(undef, T)
    pred_mean = Vector{Vector{Float64}}(undef, T)
    pred_cov = Vector{Matrix{Float64}}(undef, T)
    cross_time_cov = Vector{Matrix{Float64}}(undef, T)

    X_prop = Matrix{Float64}(undef, d, n_sig)
    Y_sig = Matrix{Float64}(undef, obs_dim, n_sig)
    loglik = 0.0

    for t in 1:T
        if t == 1
            m_pred = copy(μ0_vec)
            P_pred = copy(P0_mat)
        else
            m_prev = filtered_mean[:, t - 1]
            P_prev = filtered_cov[t - 1]
            X_prev = _sigma_points(m_prev, P_prev, γ)
            for j in 1:n_sig
                X_prop[:, j] = _coerce_state_vec(f(X_prev[:, j], t - 1), d, "f")
            end
            m_pred = _sigma_mean(X_prop, d, off_centre_weight)
            dX_prop = X_prop .- m_pred
            dX_prev = X_prev .- m_prev
            P_pred_raw = (dX_prop .* wc') * dX_prop' .+ Q_mat
            _, P_pred = _safe_cholesky(P_pred_raw)
            cross_time_cov[t] = (dX_prev .* wc') * dX_prop'
        end

        pred_mean[t] = m_pred
        pred_cov[t] = P_pred

        y_col = view(Y_mat, :, t)
        obs_idx = findall(!ismissing, y_col)
        if isempty(obs_idx)
            filtered_mean[:, t] = m_pred
            filtered_cov[t] = copy(P_pred)
        else
            X_pred = _sigma_points(m_pred, P_pred, γ)
            for j in 1:n_sig
                Y_sig[:, j] = _coerce_state_vec(h(X_pred[:, j], t), obs_dim, "h")
            end
            μ_y = _sigma_mean(Y_sig, d, off_centre_weight)
            dY = Y_sig .- μ_y
            dX_pred = X_pred .- m_pred
            S_full = (dY .* wc') * dY' .+ R_mat
            C_full = (dX_pred .* wc') * dY'

            if length(obs_idx) == obs_dim
                y_obs = Float64.(y_col)
                μ_obs = μ_y
                S_obs = S_full
                C_obs = C_full
            else
                y_obs = Float64.(y_col[obs_idx])
                μ_obs = μ_y[obs_idx]
                S_obs = S_full[obs_idx, obs_idx]
                C_obs = C_full[:, obs_idx]
            end

            F_S, S_spd = _safe_cholesky(S_obs)
            K = (F_S \ C_obs')'
            ν = y_obs .- μ_obs

            m_new = m_pred .+ K * ν
            P_new_raw = P_pred .- K * S_spd * K'
            _, P_new = _safe_cholesky(P_new_raw)

            filtered_mean[:, t] = m_new
            filtered_cov[t] = P_new

            z = F_S.L \ ν
            logdet_S = 2.0 * sum(log, diag(F_S.L))
            loglik += -0.5 * (length(obs_idx) * log(2π) + logdet_S + dot(z, z))
        end
    end

    smoothed_mean = Matrix{Float64}(undef, d, T)
    smoothed_cov = Vector{Matrix{Float64}}(undef, T)
    smoothed_mean[:, T] = filtered_mean[:, T]
    smoothed_cov[T] = copy(filtered_cov[T])

    for t in (T - 1):-1:1
        F_Ppred, _ = _safe_cholesky(pred_cov[t + 1])
        G = (F_Ppred \ cross_time_cov[t + 1]')'
        smoothed_mean[:, t] = filtered_mean[:, t] .+ G * (smoothed_mean[:, t + 1] .- pred_mean[t + 1])
        P_s_raw = filtered_cov[t] .+ G * (smoothed_cov[t + 1] .- pred_cov[t + 1]) * G'
        _, smoothed_cov[t] = _safe_cholesky(P_s_raw)
    end

    return (;
        filtered_mean,
        filtered_cov,
        smoothed_mean,
        smoothed_cov,
        loglik,
        n_steps = T,
        state_dim = d,
        obs_dim,
        method = :ukf_urts,
    )
end
