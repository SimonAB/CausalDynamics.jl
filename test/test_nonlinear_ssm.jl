using Test
using LinearAlgebra
using Random
using Statistics
using CausalDynamics

function _exact_kalman_rts(Y, F, H, Q, R, μ0, P0; b = zeros(length(μ0)), c = zeros(size(H, 1)))
    d = length(μ0)
    m, T = size(Y)
    m_filt = Matrix{Float64}(undef, d, T)
    P_filt = Vector{Matrix{Float64}}(undef, T)
    m_pred = Vector{Vector{Float64}}(undef, T)
    P_pred = Vector{Matrix{Float64}}(undef, T)
    loglik = 0.0

    for t in 1:T
        if t == 1
            mp = copy(μ0)
            Pp = copy(P0)
        else
            mp = F * m_filt[:, t - 1] .+ b
            Pp = 0.5 .* (F * P_filt[t - 1] * F' .+ Q .+ (F * P_filt[t - 1] * F' .+ Q)')
        end
        m_pred[t] = mp
        P_pred[t] = Pp

        obs_idx = findall(!ismissing, view(Y, :, t))
        if isempty(obs_idx)
            m_filt[:, t] = mp
            P_filt[t] = copy(Pp)
        else
            Ht = H[obs_idx, :]
            Rt = R[obs_idx, obs_idx]
            ct = c[obs_idx]
            yt = Float64.(Y[obs_idx, t])
            S = 0.5 .* (Ht * Pp * Ht' .+ Rt .+ (Ht * Pp * Ht' .+ Rt)')
            K = (Pp * Ht') / cholesky(Symmetric(S))
            ν = yt .- Ht * mp .- ct
            m_filt[:, t] = mp .+ K * ν
            ImKH = I - K * Ht
            P_new = ImKH * Pp * ImKH' .+ K * Rt * K'
            P_filt[t] = 0.5 .* (P_new .+ P_new')
            loglik += -0.5 * (length(obs_idx) * log(2π) + logdet(Symmetric(S)) + dot(ν, cholesky(Symmetric(S)) \ ν))
        end
    end

    m_smooth = copy(m_filt)
    P_smooth = copy(P_filt)
    for t in (T - 1):-1:1
        G = (P_filt[t] * F') / cholesky(Symmetric(P_pred[t + 1]))
        m_smooth[:, t] = m_filt[:, t] .+ G * (m_smooth[:, t + 1] .- m_pred[t + 1])
        Ps = P_filt[t] .+ G * (P_smooth[t + 1] .- P_pred[t + 1]) * G'
        P_smooth[t] = 0.5 .* (Ps .+ Ps')
    end

    return (; m_filt, P_filt, m_smooth, P_smooth, loglik)
end

@testset "Multivariate UKF + URTS and Practical Identifiability" begin
    @testset "UKF/URTS exact parity on 2D linear-Gaussian system" begin
        rng = MersenneTwister(101)
        F = [0.85 0.15; -0.10 0.78]
        b = [0.12, -0.08]
        H = [1.0 0.4; -0.3 0.9]
        c = [0.25, -0.15]
        Q = [0.20 0.05; 0.05 0.15]
        R = [0.35 0.06; 0.06 0.25]
        μ0 = [0.4, -0.3]
        P0 = [1.0 0.2; 0.2 0.8]

        T = 20
        X = Matrix{Float64}(undef, 2, T)
        Y = Matrix{Union{Missing, Float64}}(undef, 2, T)
        Lq = cholesky(Symmetric(Q)).L
        Lr = cholesky(Symmetric(R)).L
        X[:, 1] = μ0 .+ cholesky(Symmetric(P0)).L * randn(rng, 2)
        Y[:, 1] = H * X[:, 1] .+ c .+ Lr * randn(rng, 2)
        for t in 2:T
            X[:, t] = F * X[:, t - 1] .+ b .+ Lq * randn(rng, 2)
            Y[:, t] = H * X[:, t] .+ c .+ Lr * randn(rng, 2)
        end
        # Introduce both full-column missing visits and partial missingness.
        Y[:, 5] .= missing
        Y[1, 11] = missing
        Y[:, 15] .= missing

        kf = _exact_kalman_rts(Y, F, H, Q, R, μ0, P0; b, c)
        ukf = ukf_filter_smooth(
            Y,
            (x, t) -> F * x .+ b,
            (x, t) -> H * x .+ c,
            Q,
            R,
            μ0,
            P0,
        )

        @test ukf.method == :ukf_urts
        @test ukf.n_steps == T
        @test ukf.state_dim == 2
        @test ukf.obs_dim == 2
        @test ukf.filtered_mean ≈ kf.m_filt atol = 1e-10
        @test ukf.smoothed_mean ≈ kf.m_smooth atol = 1e-10
        for t in 1:T
            @test ukf.filtered_cov[t] ≈ kf.P_filt[t] atol = 1e-10
            @test ukf.smoothed_cov[t] ≈ kf.P_smooth[t] atol = 1e-10
        end
        @test ukf.loglik ≈ kf.loglik atol = 1e-10
    end

    @testset "2D nonlinear damped oscillator tracking with missing visits" begin
        rng = MersenneTwister(202)
        dt = 0.15
        γ_damp = 0.12
        ω = 1.4
        f_osc(x, t) = [
            x[1] + dt * x[2],
            x[2] + dt * (-ω^2 * sin(x[1]) - γ_damp * x[2]),
        ]
        # Nonlinear observation (both coordinates observed with mild nonlinearity)
        h_osc(x, t) = [
            x[1] + 0.05 * x[1]^3,
            x[2],
        ]

        Q = Diagonal([0.004, 0.008]) |> Matrix
        R = Diagonal([0.18, 0.18]) |> Matrix
        μ0 = [1.1, 0.0]
        P0 = Diagonal([0.05, 0.05]) |> Matrix

        T = 60
        X_true = Matrix{Float64}(undef, 2, T)
        Y_raw = Matrix{Float64}(undef, 2, T)
        Y_miss = Matrix{Union{Missing, Float64}}(undef, 2, T)
        Lq = cholesky(Symmetric(Q)).L
        Lr = cholesky(Symmetric(R)).L

        X_true[:, 1] = copy(μ0)
        Y_raw[:, 1] = h_osc(X_true[:, 1], 1) .+ Lr * randn(rng, 2)
        Y_miss[:, 1] = Y_raw[:, 1]
        for t in 2:T
            X_true[:, t] = f_osc(X_true[:, t - 1], t - 1) .+ Lq * randn(rng, 2)
            Y_raw[:, t] = h_osc(X_true[:, t], t) .+ Lr * randn(rng, 2)
            Y_miss[:, t] = Y_raw[:, t]
        end

        missing_cols = [8, 9, 20, 21, 35, 36, 48]
        for t in missing_cols
            Y_miss[:, t] .= missing
        end
        obs_cols = [t for t in 1:T if !(t in missing_cols)]

        # Also test vector-of-vectors input with missing entries
        Y_vec = Union{Missing, Vector{Float64}}[
            t in missing_cols ? missing : Vector{Float64}(Y_raw[:, t]) for t in 1:T
        ]

        res = ukf_filter_smooth(Y_miss, f_osc, h_osc, Q, R, μ0, P0)
        res_vec = ukf_filter_smooth(Y_vec, f_osc, h_osc, Q, R, μ0, P0)
        @test res_vec.smoothed_mean ≈ res.smoothed_mean atol = 1e-12
        @test res_vec.loglik ≈ res.loglik atol = 1e-12

        raw_rmse = sqrt(mean(abs2, Y_raw[:, obs_cols] .- X_true[:, obs_cols]))
        filt_rmse = sqrt(mean(abs2, res.filtered_mean .- X_true))
        smooth_rmse = sqrt(mean(abs2, res.smoothed_mean .- X_true))

        @test smooth_rmse < filt_rmse
        @test smooth_rmse < raw_rmse
        @test all(isfinite, res.filtered_mean)
        @test all(isfinite, res.smoothed_mean)
        @test isfinite(res.loglik)
        for t in 1:T
            @test issymmetric(res.smoothed_cov[t])
            @test all(>(0.0), eigvals(Symmetric(res.smoothed_cov[t])))
        end
    end

    @testset "Fisher information sensitivity: identifiable vs sloppy product model" begin
        ts = collect(0.2:0.4:4.0)
        σ_obs = 0.05

        # Identifiable 2-parameter exponential decay: μ(t) = θ₁ * exp(-θ₂ * t)
        obs_ident(θ) = θ[1] .* exp.(-θ[2] .* ts)
        θ_id = [2.5, 0.8]

        sens_scalar = fisher_information_sensitivity(obs_ident, θ_id, σ_obs^2; param_names = [:A, :λ])
        sens_vec = fisher_information_sensitivity(obs_ident, θ_id, fill(σ_obs^2, length(ts)); param_names = [:A, :λ])
        sens_mat = fisher_information_sensitivity(obs_ident, θ_id, Diagonal(fill(σ_obs^2, length(ts))) |> Matrix; param_names = [:A, :λ])

        @test sens_scalar.fim ≈ sens_vec.fim atol = 1e-12
        @test sens_scalar.fim ≈ sens_mat.fim atol = 1e-12
        @test sens_scalar.identifiable_rank == 2
        @test sens_scalar.practically_identifiable === true
        @test size(sens_scalar.sloppy_directions) == (2, 0)
        @test all(isfinite, sens_scalar.parameter_se)
        @test all(>(0.0), sens_scalar.parameter_se)
        @test sens_scalar.param_names == [:A, :λ]

        # Structurally / practically unidentifiable product model: μ(t) = (θ₁ * θ₂) * exp(-t)
        obs_prod(θ) = (θ[1] * θ[2]) .* exp.(-ts)
        θ_prod = [2.0, 2.0]
        sens_unid = fisher_information_sensitivity(obs_prod, θ_prod, σ_obs^2)

        @test sens_unid.identifiable_rank == 1
        @test sens_unid.practically_identifiable === false
        @test size(sens_unid.sloppy_directions) == (2, 1)
        null_dir = normalize([1.0, -1.0])
        @test abs(dot(sens_unid.sloppy_directions[:, 1], null_dir)) ≈ 1.0 atol = 1e-6
        @test all(isnan, sens_unid.parameter_se)

        # Partially identifiable model: θ₁ identifiable, θ₂ dummy/unidentifiable
        obs_partial(θ) = θ[1] .* exp.(-ts)
        sens_part = fisher_information_sensitivity(obs_partial, [2.0, 5.0], σ_obs^2)
        @test sens_part.identifiable_rank == 1
        @test sens_part.practically_identifiable === false
        @test isfinite(sens_part.parameter_se[1]) && sens_part.parameter_se[1] > 0.0
        @test isnan(sens_part.parameter_se[2])
    end

    @testset "Whitened sensitivity rank for tall and wide Jacobians" begin
        times = collect(range(0.0, 1.0; length = 2_000))
        tall = fisher_information_sensitivity(θ -> θ[1] .+ θ[2] .* times, [0.0, 0.0], 1.0)
        @test tall.identifiable_rank == 2
        @test size(tall.eigenvectors) == (2, 2)
        @test tall.fim ≈ [2_000.0 sum(times); sum(times) sum(abs2, times)]
        tall_diagonal = fisher_information_sensitivity(
            θ -> θ[1] .+ θ[2] .* times, [0.0, 0.0], Diagonal(ones(length(times))),
        )
        @test tall_diagonal.fim ≈ tall.fim

        wide = fisher_information_sensitivity(θ -> [θ[1] + θ[2]], zeros(3), 1.0; rcond_tol = 0.0)
        @test wide.identifiable_rank == 1
        @test size(wide.sloppy_directions) == (3, 2)
        @test wide.jacobian * wide.sloppy_directions ≈ zeros(1, 2) atol = 1e-12
    end

    @testset "UKF edge cases: 1D state/obs and all-missing trajectory" begin
        f1(x, t) = [0.9 * x[1]]
        h1(x, t) = [1.5 * x[1]]
        Q1 = reshape([0.1], 1, 1)
        R1 = reshape([0.2], 1, 1)
        μ01 = [0.5]
        P01 = reshape([0.4], 1, 1)
        Y_all_miss = Matrix{Union{Missing, Float64}}(missing, 1, 5)
        res_miss = ukf_filter_smooth(Y_all_miss, f1, h1, Q1, R1, μ01, P01)
        @test res_miss.loglik == 0.0
        @test res_miss.smoothed_mean ≈ res_miss.filtered_mean atol = 1e-12
        for t in 1:5
            @test res_miss.smoothed_cov[t] ≈ res_miss.filtered_cov[t] atol = 1e-12
        end
    end

    @testset "Profile fallback on unavailable finite differences" begin
        # The finite difference at the initial nuisance coordinate straddles a
        # hard domain bound. The optimum lies in the simplex's initial direction.
        nll(θ) = θ[2] < 0 ? Inf : (θ[1] - 1)^2 + (θ[2] - 0.4)^2
        prof = profile_likelihood_grid(nll, [1.0, 0.0], 1, [0.0, 1.0, 2.0])
        @test prof.profile_nll ≈ [1.0, 0.0, 1.0] atol = 1e-10
    end

    @testset "Profile likelihood grid: sharp identifiable vs flat non-identifiable" begin
        rng = MersenneTwister(303)
        ts = collect(0.2:0.3:3.5)
        σ = 0.05

        # Identifiable model: μ(t) = θ₁ * exp(-θ₂ * t)
        θ_true_id = [2.5, 0.8]
        y_id = θ_true_id[1] .* exp.(-θ_true_id[2] .* ts) .+ σ .* randn(rng, length(ts))
        nll_id(θ) = 0.5 * sum(abs2, (y_id .- θ[1] .* exp.(-θ[2] .* ts)) ./ σ)

        prof_id = profile_likelihood_grid(nll_id, θ_true_id, 2, collect(range(0.4, 1.3; length = 11)))
        @test prof_id.flat_profile === false
        @test maximum(prof_id.delta_nll) > 3.84
        @test minimum(prof_id.delta_nll) ≈ 0.0 atol = 1e-12

        # Unidentifiable product model: μ(t) = (θ₁ * θ₂) * exp(-t)
        θ_true_prod = [2.0, 2.0]
        y_prod = (θ_true_prod[1] * θ_true_prod[2]) .* exp.(-ts) .+ σ .* randn(rng, length(ts))
        nll_prod(θ) = 0.5 * sum(abs2, (y_prod .- (θ[1] * θ[2]) .* exp.(-ts)) ./ σ)

        prof_prod = profile_likelihood_grid(nll_prod, θ_true_prod, 1, collect(range(0.8, 3.6; length = 11)))
        @test prof_prod.flat_profile === true
        @test maximum(prof_prod.delta_nll) < 1e-6
    end
end
