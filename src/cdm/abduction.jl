export abduct_linear_gaussian, abduct_nonlinear_smc

"""
    _symmetrize(M)

Return the exact symmetric average `(M + M') / 2` as `Matrix{Float64}`.
"""
function _symmetrize(M::AbstractMatrix{<:Real})
    A = Matrix{Float64}(M)
    return 0.5 .* (A .+ A')
end

function _as_matrix(val, name::AbstractString)
    mat = val isa Real ? reshape([Float64(val)], 1, 1) : Matrix{Float64}(val)
    all(isfinite, mat) || throw(ArgumentError("$name must contain finite real values"))
    return mat
end

function _as_vector(val, name::AbstractString)
    vec = val isa Real ? [Float64(val)] : Vector{Float64}(val)
    all(isfinite, vec) || throw(ArgumentError("$name must contain finite real values"))
    return vec
end

function _validate_cov(val, dim::Int, name::AbstractString; require_pd::Bool = false)
    mat = _as_matrix(val, name)
    size(mat) == (dim, dim) || throw(DimensionMismatch("$name must be $dim × $dim, got $(size(mat))"))
    isapprox(mat, mat'; atol = 1e-12, rtol = 1e-12) ||
        throw(ArgumentError("$name must be symmetric"))
    sym = _symmetrize(mat)
    if require_pd
        C = cholesky(Symmetric(sym); check = false)
        issuccess(C) || throw(ArgumentError("$name must be positive definite"))
    else
        vals = eigvals(Symmetric(sym))
        minimum(vals) >= -1e-12 * max(1.0, maximum(abs, vals)) ||
            throw(ArgumentError("$name must be positive semidefinite"))
    end
    return sym
end

"""
    _factor_mvn(Σ)

Compute a Cholesky or clamped-eigendecomposition square root factor `L` such that
`L * z` has covariance `Σ` when `z ~ N(0, I)`.
"""
function _factor_mvn(Σ::AbstractMatrix{Float64})
    sym = _symmetrize(Σ)
    C = cholesky(Symmetric(sym); check = false)
    if issuccess(C)
        return Matrix{Float64}(C.L)
    end
    E = eigen(Symmetric(sym))
    λ = sqrt.(max.(E.values, 0.0))
    return E.vectors * Diagonal(λ)
end

function _normalise_controls(B, u_factual, u_cf, d::Int, T::Int)
    if B === nothing && u_factual === nothing && u_cf === nothing
        return zeros(Float64, d, T), zeros(Float64, d, T)
    end
    B_mat = if B === nothing
        Matrix{Float64}(I, d, d)
    elseif B isa AbstractVector
        length(B) == d || throw(DimensionMismatch("B vector must have length $d"))
        reshape(Float64.(B), d, 1)
    else
        _as_matrix(B, "B")
    end
    size(B_mat, 1) == d || throw(DimensionMismatch("B must have $d rows, got $(size(B_mat, 1))"))
    all(isfinite, B_mat) || throw(ArgumentError("B must contain finite real values"))
    p = size(B_mat, 2)

    u_f = _normalise_control_series(u_factual, p, T, "u_factual")
    u_c = _normalise_control_series(u_cf, p, T, "u_cf")
    return B_mat * u_f, B_mat * u_c
end

function _normalise_control_series(u, p::Int, T::Int, name::AbstractString)
    u === nothing && return zeros(Float64, p, T)
    if u isa Real
        p == 1 || throw(DimensionMismatch("$name scalar requires control dimension 1, got $p"))
        isfinite(u) || throw(ArgumentError("$name must be finite"))
        return fill(Float64(u), 1, T)
    elseif u isa AbstractVector
        all(isfinite, u) || throw(ArgumentError("$name must contain finite real values"))
        if p == 1 && length(u) == T
            return reshape(Float64.(u), 1, T)
        elseif length(u) == p
            return repeat(Float64.(u), 1, T)
        else
            throw(DimensionMismatch("$name vector of length $(length(u)) does not match ($p, $T)"))
        end
    elseif u isa AbstractMatrix
        size(u) == (p, T) || throw(DimensionMismatch("$name must have size ($p, $T), got $(size(u))"))
        mat = Matrix{Float64}(u)
        all(isfinite, mat) || throw(ArgumentError("$name must contain finite real values"))
        return mat
    else
        throw(ArgumentError("$name must be nothing, a Real, an AbstractVector, or an AbstractMatrix"))
    end
end

function _normalise_lg_observations(Y, m::Int)
    if Y isa AbstractVector
        m == 1 || throw(DimensionMismatch("vector observations require measurement dimension 1, got $m"))
        Y_mat = reshape(collect(Y), 1, :)
    elseif Y isa AbstractMatrix
        Y_mat = Y
    else
        throw(ArgumentError("Y must be an AbstractMatrix of size m × (T+1) or an AbstractVector for m=1"))
    end
    size(Y_mat, 1) == m || throw(DimensionMismatch("Y must have $m rows, got $(size(Y_mat, 1))"))
    size(Y_mat, 2) >= 1 || throw(ArgumentError("Y must have at least 1 time column (t=0)"))
    all(v -> ismissing(v) || (v isa Real && isfinite(v)), Y_mat) ||
        throw(ArgumentError("Y must contain only finite real values or missing"))
    return Y_mat
end

function _kalman_filter_forward(Y_mat, F_mat, H_mat, Q_mat, R_mat, μ0_vec, P0_mat, b_factual)
    d = length(μ0_vec)
    n_steps = size(Y_mat, 2)
    T = n_steps - 1

    filtered_mean = Matrix{Float64}(undef, d, n_steps)
    filtered_cov = Vector{Matrix{Float64}}(undef, n_steps)
    pred_mean = Matrix{Float64}(undef, d, n_steps)
    pred_cov = Vector{Matrix{Float64}}(undef, n_steps)

    loglik = 0.0
    m_curr = copy(μ0_vec)
    P_curr = copy(P0_mat)
    I_d = Matrix{Float64}(I, d, d)

    for k in 1:n_steps
        if k > 1
            t = k - 1
            m_curr = F_mat * m_curr + view(b_factual, :, t)
            P_curr = _symmetrize(F_mat * P_curr * F_mat' + Q_mat)
        end
        pred_mean[:, k] = m_curr
        pred_cov[k] = copy(P_curr)

        obs_idx = findall(!ismissing, view(Y_mat, :, k))
        if !isempty(obs_idx)
            y_obs = Float64.(Y_mat[obs_idx, k])
            H_obs = H_mat[obs_idx, :]
            R_obs = R_mat[obs_idx, obs_idx]

            innov = y_obs - H_obs * m_curr
            S = _symmetrize(H_obs * P_curr * H_obs' + R_obs)
            C = cholesky(Symmetric(S); check = false)
            if issuccess(C)
                loglik += -0.5 * (length(obs_idx) * log(2π) + logdet(C) + dot(innov, C \ innov))
                K = Matrix{Float64}((C \ (H_obs * P_curr))')
            else
                S_pinv = pinv(Symmetric(S))
                K = P_curr * H_obs' * S_pinv
            end
            m_curr = m_curr + K * innov
            IKH = I_d - K * H_obs
            P_curr = _symmetrize(IKH * P_curr * IKH' + K * R_obs * K')
        end

        filtered_mean[:, k] = m_curr
        filtered_cov[k] = copy(P_curr)
    end

    return filtered_mean, filtered_cov, pred_mean, pred_cov, loglik, T
end

function _carter_kohn_ffbs(
    rng::Random.AbstractRNG,
    F_mat::Matrix{Float64},
    Q_mat::Matrix{Float64},
    filtered_mean::Matrix{Float64},
    filtered_cov::Vector{Matrix{Float64}},
    pred_mean::Matrix{Float64},
    pred_cov::Vector{Matrix{Float64}},
    n_draws::Int,
)
    d, n_steps = size(filtered_mean)
    T = n_steps - 1
    I_d = Matrix{Float64}(I, d, d)

    # Precompute backward smoothing gains J_t and Joseph-form conditional factors L_t
    gains = Vector{Matrix{Float64}}(undef, T)
    cond_factors = Vector{Matrix{Float64}}(undef, T)
    for k in 1:T
        P_t = filtered_cov[k]
        P_pred_next = pred_cov[k + 1]
        C_pred = cholesky(Symmetric(P_pred_next); check = false)
        J_t = if issuccess(C_pred)
            Matrix{Float64}((C_pred \ (F_mat * P_t))')
        else
            P_t * F_mat' * pinv(Symmetric(P_pred_next))
        end
        gains[k] = J_t
        IJF = I_d - J_t * F_mat
        V_t = _symmetrize(IJF * P_t * IJF' + J_t * Q_mat * J_t')
        cond_factors[k] = _factor_mvn(V_t)
    end

    terminal_factor = _factor_mvn(filtered_cov[n_steps])
    draws = Array{Float64, 3}(undef, d, n_steps, n_draws)

    for s in 1:n_draws
        draws[:, n_steps, s] = filtered_mean[:, n_steps] + terminal_factor * randn(rng, d)
        for k in T:-1:1
            μ_back = filtered_mean[:, k] +
                     gains[k] * (view(draws, :, k + 1, s) - view(pred_mean, :, k + 1))
            draws[:, k, s] = μ_back + cond_factors[k] * randn(rng, d)
        end
    end

    return draws
end

function _summarise_abduction_draws(
    factual_draws::Array{Float64, 3},
    cf_draws::Array{Float64, 3},
    level::Float64,
)
    d, n_steps, _ = size(factual_draws)
    effect_draws = cf_draws .- factual_draws
    α = (1.0 - level) / 2.0
    q_low, q_high = α, 1.0 - α

    factual_mean = dropdims(mean(factual_draws; dims = 3); dims = 3)
    cf_mean = dropdims(mean(cf_draws; dims = 3); dims = 3)
    effect_mean = dropdims(mean(effect_draws; dims = 3); dims = 3)

    cf_lower = Matrix{Float64}(undef, d, n_steps)
    cf_upper = Matrix{Float64}(undef, d, n_steps)
    effect_lower = Matrix{Float64}(undef, d, n_steps)
    effect_upper = Matrix{Float64}(undef, d, n_steps)

    for k in 1:n_steps, i in 1:d
        cf_slice = view(cf_draws, i, k, :)
        eff_slice = view(effect_draws, i, k, :)
        cf_lower[i, k] = quantile(cf_slice, q_low)
        cf_upper[i, k] = quantile(cf_slice, q_high)
        effect_lower[i, k] = quantile(eff_slice, q_low)
        effect_upper[i, k] = quantile(eff_slice, q_high)
    end

    return (;
        factual_mean,
        cf_mean,
        cf_lower,
        cf_upper,
        effect_mean,
        effect_lower,
        effect_upper,
    )
end

"""
    abduct_linear_gaussian(Y, F, H, Q, R, μ0, P0;
        B=nothing, u_factual=nothing, u_cf=nothing,
        n_draws=200, level=0.95, rng=Random.default_rng())

Perform Level-3 counterfactual abduction and replay for a discrete-time
linear-Gaussian state-space model with noisy observations via exact
Carter–Kohn / Frühwirth-Schnatter forward-filtering backward-sampling (FFBS).

# Model
- Initial state: ``X_0 \\sim \\mathcal{N}(\\mu_0, P_0)``
- Transition (``t = 1, \\dots, T``): ``X_t = F X_{t-1} + B u_t + w_t``, ``w_t \\sim \\mathcal{N}(0, Q)``
- Observation (``t = 0, \\dots, T``): ``Y_t = H X_t + v_t``, ``v_t \\sim \\mathcal{N}(0, R)``

Supply `Y` as an `m × (T + 1)` matrix where column `1` corresponds to ``t = 0``
and column `T + 1` corresponds to ``t = T``. Entries or entire columns may be
`missing` for skipped visits.

Each posterior trajectory ``X^{(s)}_{0:T} \\sim P(X_{0:T} \\mid Y_{0:T})`` yields
exact implied process innovations ``w^{(s)}_t = X^{(s)}_t - (F X^{(s)}_{t-1} + B u_{\\text{factual}, t})``,
which are held constant alongside ``X^{(s)}_0`` when replaying forward under `u_cf`.

# Returns
A `NamedTuple` with fields:
- `factual_draws`: `(d, T + 1, n_draws)` array of posterior state trajectories
- `cf_draws`: `(d, T + 1, n_draws)` array of counterfactual trajectories
- `innovation_draws`: `(d, T, n_draws)` array of abducted process noises ``w^{(s)}_{1:T}``
- `factual_mean`, `cf_mean`, `cf_lower`, `cf_upper`: `(d, T + 1)` summaries
- `effect_mean`, `effect_lower`, `effect_upper`: `(d, T + 1)` summaries of ``X^{\\text{cf}} - X``
- `filtered_mean`: `(d, T + 1)` Kalman filtered means
- `filtered_cov`: `Vector{Matrix{Float64}}` of length `T + 1`
- `loglik`: marginal log-likelihood ``\\log p(Y_{0:T})``
- `n_draws`, `level`

# References
- Carter, C. K., & Kohn, R. (1994). On Gibbs sampling for state space models.
  *Biometrika*, *81*(3), 541–553.
  [doi:10.1093/biomet/81.3.541](https://doi.org/10.1093/biomet/81.3.541).
- Frühwirth-Schnatter, S. (1994). Data augmentation and dynamic linear models.
  *Journal of Time Series Analysis*, *15*(2), 183–202.
"""
function abduct_linear_gaussian(
    Y,
    F,
    H,
    Q,
    R,
    μ0,
    P0;
    B = nothing,
    u_factual = nothing,
    u_cf = nothing,
    n_draws::Int = 200,
    level::Float64 = 0.95,
    rng::Random.AbstractRNG = Random.default_rng(),
)
    n_draws >= 1 || throw(ArgumentError("n_draws must be ≥ 1, got $n_draws"))
    0.0 < level < 1.0 || throw(ArgumentError("level must satisfy 0 < level < 1, got $level"))

    μ0_vec = _as_vector(μ0, "μ0")
    d = length(μ0_vec)
    d >= 1 || throw(ArgumentError("state dimension must be ≥ 1"))

    F_mat = _as_matrix(F, "F")
    size(F_mat) == (d, d) || throw(DimensionMismatch("F must be $d × $d, got $(size(F_mat))"))

    H_mat = _as_matrix(H, "H")
    size(H_mat, 2) == d || throw(DimensionMismatch("H must have $d columns, got $(size(H_mat, 2))"))
    m = size(H_mat, 1)
    m >= 1 || throw(ArgumentError("measurement dimension must be ≥ 1"))

    Q_mat = _validate_cov(Q, d, "Q")
    R_mat = _validate_cov(R, m, "R")
    P0_mat = _validate_cov(P0, d, "P0")

    Y_mat = _normalise_lg_observations(Y, m)
    T = size(Y_mat, 2) - 1
    b_factual, b_cf = _normalise_controls(B, u_factual, u_cf, d, T)

    filtered_mean, filtered_cov, pred_mean, pred_cov, loglik, _ =
        _kalman_filter_forward(Y_mat, F_mat, H_mat, Q_mat, R_mat, μ0_vec, P0_mat, b_factual)

    factual_draws = _carter_kohn_ffbs(
        rng, F_mat, Q_mat, filtered_mean, filtered_cov, pred_mean, pred_cov, n_draws,
    )

    innovation_draws = Array{Float64, 3}(undef, d, T, n_draws)
    cf_draws = Array{Float64, 3}(undef, d, T + 1, n_draws)

    for s in 1:n_draws
        cf_draws[:, 1, s] = view(factual_draws, :, 1, s)
        for t in 1:T
            w_t = view(factual_draws, :, t + 1, s) - (F_mat * view(factual_draws, :, t, s) + view(b_factual, :, t))
            innovation_draws[:, t, s] = w_t
            cf_draws[:, t + 1, s] = F_mat * view(cf_draws, :, t, s) + view(b_cf, :, t) + w_t
        end
    end

    summaries = _summarise_abduction_draws(factual_draws, cf_draws, level)

    return (;
        factual_draws,
        cf_draws,
        innovation_draws,
        summaries.factual_mean,
        summaries.cf_mean,
        summaries.cf_lower,
        summaries.cf_upper,
        summaries.effect_mean,
        summaries.effect_lower,
        summaries.effect_upper,
        filtered_mean,
        filtered_cov,
        loglik,
        n_draws,
        level,
    )
end

# ---------------------------------------------------------------------------
# Nonlinear SMC abduction (Bootstrap PF + GDW 2004 FFBSi)
# ---------------------------------------------------------------------------

function _extract_init_state(val)
    if val isa Tuple && length(val) == 2
        return val[1]
    end
    return val
end

function _state_to_vec(x::Real)
    return Float64[Float64(x)]
end

function _state_to_vec(x::AbstractVector{<:Real})
    return Float64.(x)
end

function _vec_to_state(v::AbstractVector{Float64}, ::Real)
    return Float64(v[1])
end

function _vec_to_state(v::AbstractVector{Float64}, ::AbstractVector)
    return Vector{Float64}(v)
end

function _extract_smc_observations(Y)
    if Y isa AbstractVector
        n_steps = length(Y)
        n_steps >= 1 || throw(ArgumentError("Y must contain at least 1 time step (t=0)"))
        obs = Vector{Any}(undef, n_steps)
        for k in 1:n_steps
            obs[k] = ismissing(Y[k]) ? missing : Y[k]
        end
        return obs
    elseif Y isa AbstractMatrix
        n_steps = size(Y, 2)
        n_steps >= 1 || throw(ArgumentError("Y must have at least 1 time column (t=0)"))
        obs = Vector{Any}(undef, n_steps)
        for k in 1:n_steps
            col = view(Y, :, k)
            obs[k] = all(ismissing, col) ? missing : collect(col)
        end
        return obs
    else
        throw(ArgumentError("Y must be an AbstractMatrix of size m × (T+1) or an AbstractVector"))
    end
end

function _systematic_resample(rng::Random.AbstractRNG, w::Vector{Float64})
    n = length(w)
    ancestors = Vector{Int}(undef, n)
    u0 = rand(rng) / n
    cdf = 0.0
    j = 1
    @inbounds for i in 1:n
        u = u0 + (i - 1) / n
        while u > cdf + w[j] && j < n
            cdf += w[j]
            j += 1
        end
        ancestors[i] = j
    end
    return ancestors
end

function _categorical_draw(rng::Random.AbstractRNG, probs::Vector{Float64})
    u = rand(rng)
    cdf = 0.0
    @inbounds for i in eachindex(probs)
        cdf += probs[i]
        if u <= cdf
            return i
        end
    end
    return length(probs)
end

function _normalise_log_weights(logw::Vector{Float64}, n_particles::Int)
    max_lw = maximum(logw)
    if !isfinite(max_lw)
        w = fill(1.0 / n_particles, n_particles)
        return w, -Inf, 1.0
    end
    w = exp.(logw .- max_lw)
    sum_w = sum(w)
    if !isfinite(sum_w) || sum_w <= 0.0
        w = fill(1.0 / n_particles, n_particles)
        return w, -Inf, 1.0
    end
    ll_inc = max_lw + log(sum_w)
    w ./= sum_w
    ess = 1.0 / sum(abs2, w)
    return w, ll_inc, ess
end

function _forward_bootstrap_pf(
    obs_list::Vector{Any},
    transition,
    obs_loglik,
    init_sampler,
    noise_sampler,
    n_particles::Int,
    rng::Random.AbstractRNG,
)
    n_steps = length(obs_list)
    T = n_steps - 1

    particles = Vector{Vector{Any}}(undef, n_steps)
    weights = Vector{Vector{Float64}}(undef, n_steps)
    ancestors = Vector{Vector{Int}}(undef, n_steps)
    noises = Vector{Vector{Any}}(undef, n_steps)
    ess = Vector{Float64}(undef, n_steps)

    # t = 0 (index k = 1)
    p0 = Vector{Any}(undef, n_particles)
    logw0 = Vector{Float64}(undef, n_particles)
    y0 = obs_list[1]
    for i in 1:n_particles
        x0 = _extract_init_state(init_sampler(rng))
        p0[i] = x0
        ll = y0 === missing ? 0.0 : Float64(obs_loglik(y0, x0, 0))
        logw0[i] = -log(n_particles) + ll
    end
    particles[1] = p0
    ancestors[1] = collect(1:n_particles)
    noises[1] = Vector{Any}(undef, 0)
    w0, ll0, ess0 = _normalise_log_weights(logw0, n_particles)
    weights[1] = w0
    ess[1] = ess0
    loglik = ll0

    # t = 1:T (index k = t + 1)
    for t in 1:T
        k = t + 1
        prev_w = weights[k - 1]
        if ess[k - 1] < 0.75 * n_particles
            anc = _systematic_resample(rng, prev_w)
            log_base_w = fill(-log(n_particles), n_particles)
        else
            anc = collect(1:n_particles)
            log_base_w = log.(max.(prev_w, 1e-300))
        end

        pk = Vector{Any}(undef, n_particles)
        uk = Vector{Any}(undef, n_particles)
        logwk = Vector{Float64}(undef, n_particles)
        yk = obs_list[k]

        for i in 1:n_particles
            u_t = noise_sampler(rng, t)
            x_t = transition(particles[k - 1][anc[i]], t, u_t)
            pk[i] = x_t
            uk[i] = u_t
            ll = yk === missing ? 0.0 : Float64(obs_loglik(yk, x_t, t))
            logwk[i] = log_base_w[i] + ll
        end

        particles[k] = pk
        ancestors[k] = anc
        noises[k] = uk
        wk, llk, essk = _normalise_log_weights(logwk, n_particles)
        weights[k] = wk
        ess[k] = essk
        loglik += llk
    end

    return particles, weights, ancestors, noises, ess, loglik
end

struct _LocalGaussianKernel
    mean::Vector{Float64}
    chol::Cholesky{Float64, Matrix{Float64}}
    logdet_val::Float64
end

function _build_transition_kernels(
    particles_prev::Vector{Any},
    t::Int,
    transition,
    u_probes::Vector{Any},
    d::Int,
)
    n_particles = length(particles_prev)
    m = length(u_probes)
    kernels = Vector{_LocalGaussianKernel}(undef, n_particles)
    Z = Matrix{Float64}(undef, d, m)
    I_d = Matrix{Float64}(I, d, d)

    for i in 1:n_particles
        x_prev = particles_prev[i]
        for j in 1:m
            Z[:, j] = _state_to_vec(transition(x_prev, t, u_probes[j]))
        end
        μ = vec(mean(Z; dims = 2))
        centered = Z .- μ
        Σ = (centered * centered') ./ max(m - 1, 1)
        scale = max(tr(Σ) / d, 1e-14)
        jitter = max(1e-14, 1e-10 * scale)
        Σ_reg = _symmetrize(Σ) + jitter * I_d
        C = cholesky(Symmetric(Σ_reg))
        kernels[i] = _LocalGaussianKernel(μ, C, logdet(C))
    end

    return kernels
end

function _eval_kernel_logpdf(kernel::_LocalGaussianKernel, x_next_vec::Vector{Float64})
    d = length(x_next_vec)
    diff = x_next_vec - kernel.mean
    return -0.5 * (d * log(2π) + kernel.logdet_val + dot(diff, kernel.chol \ diff))
end

function _pack_noise(u::Real)
    return Float64[Float64(u)], v -> Float64(v[1])
end

function _pack_noise(u::AbstractVector{<:Real})
    return Float64.(u), v -> Vector{Float64}(v)
end

function _pack_noise(u::NamedTuple)
    ks = keys(u)
    vals = values(u)
    if all(v -> v isa Real, vals)
        return Float64[Float64(v) for v in vals], v -> NamedTuple{ks}(Tuple(v))
    end
    return nothing, nothing
end

_pack_noise(::Any) = (nothing, nothing)

function _abduct_step_noise(
    transition,
    x_prev,
    t::Int,
    x_next,
    u_fwd,
    u_probes::Vector{Any},
)
    x_target = _state_to_vec(x_next)
    u0_vec, unpack = _pack_noise(u_fwd)
    if u0_vec === nothing
        # Non-numeric noise fallback: select closest probe from noise_sampler
        best_u = u_fwd
        best_err = sum(abs2, _state_to_vec(transition(x_prev, t, u_fwd)) - x_target)
        for u_cand in u_probes
            err = sum(abs2, _state_to_vec(transition(x_prev, t, u_cand)) - x_target)
            if err < best_err
                best_err = err
                best_u = u_cand
            end
        end
        return best_u
    end

    p = length(u0_vec)
    d = length(x_target)
    zero_vec = zeros(Float64, p)

    eval_res(u_v) = _state_to_vec(transition(x_prev, t, unpack(u_v))) - x_target

    u = copy(u0_vec)
    r = try
        eval_res(u)
    catch
        return u_fwd
    end
    err = sum(abs2, r)

    # Prefer zero start when closer (exact 1-step solution for additive noise)
    try
        r_zero = eval_res(zero_vec)
        err_zero = sum(abs2, r_zero)
        if err_zero < err
            u = zero_vec
            r = r_zero
            err = err_zero
        end
    catch
    end

    err <= 1e-20 && return unpack(u)

    h = 1e-7
    J = Matrix{Float64}(undef, d, p)
    I_p = Matrix{Float64}(I, p, p)

    for _ in 1:8
        err <= 1e-20 && break
        for j in 1:p
            u_pert = copy(u)
            step_j = h * max(1.0, abs(u[j]))
            u_pert[j] += step_j
            r_pert = try
                eval_res(u_pert)
            catch
                return u_fwd
            end
            J[:, j] = (r_pert - r) ./ step_j
        end

        H_lm = _symmetrize(J' * J) + 1e-10 * I_p
        δu = -(H_lm \ (J' * r))
        all(isfinite, δu) || break

        accepted = false
        for α in (1.0, 0.5, 0.25, 0.125)
            u_cand = u + α * δu
            r_cand = try
                eval_res(u_cand)
            catch
                continue
            end
            err_cand = sum(abs2, r_cand)
            if err_cand < err
                u = u_cand
                r = r_cand
                err = err_cand
                accepted = true
                break
            end
        end
        accepted || break
    end

    return unpack(u)
end

function _backward_ffbsi(
    particles::Vector{Vector{Any}},
    weights::Vector{Vector{Float64}},
    ancestors::Vector{Vector{Int}},
    noises::Vector{Vector{Any}},
    transition,
    noise_sampler,
    transition_logdensity,
    n_draws::Int,
    d::Int,
    rng::Random.AbstractRNG,
)
    n_steps = length(particles)
    T = n_steps - 1
    n_particles = length(particles[1])

    u_probes_by_t = Vector{Vector{Any}}(undef, T)
    kernels_by_t = transition_logdensity === nothing ?
        Vector{Vector{_LocalGaussianKernel}}(undef, T) : nothing

    if T >= 1
        m_probe = min(max(64, 4 * d), 128)
        for t in 1:T
            u_probes = Any[noise_sampler(rng, t) for _ in 1:m_probe]
            u_probes_by_t[t] = u_probes
            if transition_logdensity === nothing
                kernels_by_t[t] = _build_transition_kernels(particles[t], t, transition, u_probes, d)
            end
        end
    end

    factual_trajs = Vector{Vector{Any}}(undef, n_draws)
    abducted_noises = Vector{Vector{Any}}(undef, n_draws)
    log_bw = Vector{Float64}(undef, n_particles)

    for s in 1:n_draws
        x_traj = Vector{Any}(undef, n_steps)
        u_traj = Vector{Any}(undef, T)

        j_next = _categorical_draw(rng, weights[n_steps])
        x_traj[n_steps] = particles[n_steps][j_next]

        for t in T:-1:1
            k_prev = t
            k_next = t + 1
            x_next = x_traj[k_next]
            w_prev = weights[k_prev]

            if transition_logdensity !== nothing
                for i in 1:n_particles
                    log_bw[i] = log(max(w_prev[i], 1e-300)) +
                                Float64(transition_logdensity(x_next, particles[k_prev][i], t))
                end
            else
                x_next_vec = _state_to_vec(x_next)
                kernels = kernels_by_t[t]
                for i in 1:n_particles
                    log_bw[i] = log(max(w_prev[i], 1e-300)) +
                                _eval_kernel_logpdf(kernels[i], x_next_vec)
                end
            end

            max_lb = maximum(log_bw)
            j_prev = if isfinite(max_lb)
                bw = exp.(log_bw .- max_lb)
                sum_bw = sum(bw)
                if isfinite(sum_bw) && sum_bw > 0.0
                    bw ./= sum_bw
                    _categorical_draw(rng, bw)
                else
                    ancestors[k_next][j_next]
                end
            else
                ancestors[k_next][j_next]
            end

            x_prev = particles[k_prev][j_prev]
            x_traj[k_prev] = x_prev
            if j_prev == ancestors[k_next][j_next]
                u_traj[t] = noises[k_next][j_next]
            else
                u_traj[t] = _abduct_step_noise(
                    transition, x_prev, t, x_next, noises[k_next][j_next], u_probes_by_t[t],
                )
            end
            j_next = j_prev
        end

        factual_trajs[s] = x_traj
        abducted_noises[s] = u_traj
    end

    return factual_trajs, abducted_noises
end

"""
    abduct_nonlinear_smc(Y, transition, obs_loglik, init_sampler;
        noise_sampler, cf_transition=transition, transition_logdensity=nothing,
        n_particles=300, n_draws=100, level=0.95, rng=Random.default_rng())
    abduct_nonlinear_smc(Y, transition, obs_loglik, init_sampler, noise_sampler; kwargs...)

Perform Level-3 counterfactual abduction and replay for a discrete-time nonlinear
state-space model via a systematic-resampling bootstrap particle filter followed by
Godsill, Doucet & West (2004) backward-simulation particle smoothing (FFBSi).

# Arguments
- `Y`: observations as an `m × (T + 1)` matrix or length-`(T + 1)` vector
  (column/entry `1` is ``t = 0``; `missing` skips the observation update at that step)
- `transition(x_prev, t, u_t) -> x_t`: factual transition for ``t = 1, \\dots, T``
- `obs_loglik(y_t, x_t, t) -> Float64`: observation log-likelihood (returns `0.0` if `y_t === missing`)
- `init_sampler(rng) -> x0` or `(x0, u0)`: prior draw at ``t = 0``
- `noise_sampler(rng, t) -> u_t`: exogenous innovation sampler for ``t = 1, \\dots, T``
- `cf_transition(x_cf_prev, t, u_t) -> x_cf_t`: counterfactual transition replaying the abducted `u_t`
- `transition_logdensity`: optional `(x_next, x_prev, t) -> Float64` log-density; when omitted,
  a local Gaussian transition kernel is estimated from `transition` and `noise_sampler`

# Returns
A `NamedTuple` with fields:
- `factual_draws`, `cf_draws`: `(d, T + 1, n_draws)` arrays
- `factual_mean`, `cf_mean`, `cf_lower`, `cf_upper`: `(d, T + 1)` summaries
- `effect_mean`, `effect_lower`, `effect_upper`: `(d, T + 1)` summaries of ``X^{\\text{cf}} - X``
- `min_ess`: minimum effective sample size across filtering steps
- `loglik`: particle filter marginal log-likelihood estimate
- `n_draws`, `n_particles`, `level`

# References
- Godsill, S. J., Doucet, A., & West, M. (2004). Monte Carlo smoothing for nonlinear
  time series models. *Journal of the American Statistical Association*, *99*(465), 156–168.
  [doi:10.1198/016214504000000151](https://doi.org/10.1198/016214504000000151).
"""
function abduct_nonlinear_smc(
    Y,
    transition,
    obs_loglik,
    init_sampler;
    noise_sampler = nothing,
    transition_logdensity = nothing,
    cf_transition = transition,
    n_particles::Int = 300,
    n_draws::Int = 100,
    level::Float64 = 0.95,
    rng::Random.AbstractRNG = Random.default_rng(),
)
    noise_sampler === nothing && throw(ArgumentError(
        "noise_sampler must be provided (as a keyword argument or 5th positional argument)",
    ))
    n_particles >= 1 || throw(ArgumentError("n_particles must be ≥ 1, got $n_particles"))
    n_draws >= 1 || throw(ArgumentError("n_draws must be ≥ 1, got $n_draws"))
    0.0 < level < 1.0 || throw(ArgumentError("level must satisfy 0 < level < 1, got $level"))

    obs_list = _extract_smc_observations(Y)
    n_steps = length(obs_list)
    T = n_steps - 1

    particles, weights, ancestors, noises, ess, loglik = _forward_bootstrap_pf(
        obs_list, transition, obs_loglik, init_sampler, noise_sampler, n_particles, rng,
    )

    d = length(_state_to_vec(particles[1][1]))
    factual_trajs, abducted_noises = _backward_ffbsi(
        particles, weights, ancestors, noises, transition, noise_sampler,
        transition_logdensity, n_draws, d, rng,
    )

    factual_draws = Array{Float64, 3}(undef, d, n_steps, n_draws)
    cf_draws = Array{Float64, 3}(undef, d, n_steps, n_draws)

    for s in 1:n_draws
        x_traj = factual_trajs[s]
        u_traj = abducted_noises[s]
        x_cf = x_traj[1]
        factual_draws[:, 1, s] = _state_to_vec(x_traj[1])
        cf_draws[:, 1, s] = _state_to_vec(x_cf)
        for t in 1:T
            factual_draws[:, t + 1, s] = _state_to_vec(x_traj[t + 1])
            x_cf = cf_transition(x_cf, t, u_traj[t])
            cf_draws[:, t + 1, s] = _state_to_vec(x_cf)
        end
    end

    summaries = _summarise_abduction_draws(factual_draws, cf_draws, level)

    return (;
        factual_draws,
        cf_draws,
        summaries.factual_mean,
        summaries.cf_mean,
        summaries.cf_lower,
        summaries.cf_upper,
        summaries.effect_mean,
        summaries.effect_lower,
        summaries.effect_upper,
        min_ess = minimum(ess),
        loglik,
        n_draws,
        n_particles,
        level,
    )
end

function abduct_nonlinear_smc(
    Y,
    transition,
    obs_loglik,
    init_sampler,
    noise_sampler;
    kwargs...,
)
    return abduct_nonlinear_smc(
        Y, transition, obs_loglik, init_sampler;
        noise_sampler = noise_sampler,
        kwargs...,
    )
end
