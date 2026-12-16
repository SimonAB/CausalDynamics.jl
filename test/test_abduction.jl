using Test
using LinearAlgebra
using Random
using Statistics
using CausalDynamics

@testset "Noisy-observation L3 counterfactual abduction" begin
    @testset "Zero-observation-noise collapse (linear-Gaussian)" begin
        rng = MersenneTwister(101)
        d, m, T = 2, 2, 8
        F = [0.85 0.15; -0.05 0.75]
        H = [1.0 0.2; -0.1 1.0]
        B = reshape([1.0, 0.5], 2, 1)
        Q = [0.12 0.02; 0.02 0.09]
        μ0 = [0.5, -0.3]
        P0 = [0.4 0.05; 0.05 0.3]

        u_factual = reshape(fill(0.2, T), 1, T)
        u_cf = reshape(fill(1.4, T), 1, T)

        # Simulate true unit trajectory and noise-free observations
        chol_P0 = cholesky(Symmetric(P0)).L
        chol_Q = cholesky(Symmetric(Q)).L
        X_true = Matrix{Float64}(undef, d, T + 1)
        X_cf_true = Matrix{Float64}(undef, d, T + 1)
        W_true = Matrix{Float64}(undef, d, T)
        X_true[:, 1] = μ0 + chol_P0 * randn(rng, d)
        X_cf_true[:, 1] = X_true[:, 1]
        for t in 1:T
            W_true[:, t] = chol_Q * randn(rng, d)
            X_true[:, t + 1] = F * X_true[:, t] + B * u_factual[:, t] + W_true[:, t]
            X_cf_true[:, t + 1] = F * X_cf_true[:, t] + B * u_cf[:, t] + W_true[:, t]
        end

        R_tiny = 1e-10 * Matrix{Float64}(I, m, m)
        Y_exact = H * X_true  # noise-free observations as R -> 1e-10 * I

        res = abduct_linear_gaussian(
            Y_exact, F, H, Q, R_tiny, μ0, P0;
            B = B, u_factual = u_factual, u_cf = u_cf,
            n_draws = 150, level = 0.95, rng = MersenneTwister(102),
        )

        @test size(res.factual_draws) == (d, T + 1, 150)
        @test size(res.cf_draws) == (d, T + 1, 150)
        @test size(res.innovation_draws) == (d, T, 150)
        @test size(res.filtered_mean) == (d, T + 1)
        @test length(res.filtered_cov) == T + 1
        @test res.n_draws == 150
        @test res.level == 0.95

        # Posterior collapses to exact true states and counterfactual trajectory
        @test maximum(abs, res.factual_mean .- X_true) < 1e-4
        @test maximum(abs, res.cf_mean .- X_cf_true) < 1e-4
        @test maximum(abs, res.innovation_draws[:, :, 1] .- W_true) < 1e-4
        @test maximum(res.cf_upper .- res.cf_lower) < 1e-4
        @test maximum(res.effect_upper .- res.effect_lower) < 1e-4

        # Check shrinkage compared to noisy R = 0.5 * I
        R_noisy = 0.5 * Matrix{Float64}(I, m, m)
        res_noisy = abduct_linear_gaussian(
            Y_exact, F, H, Q, R_noisy, μ0, P0;
            B = B, u_factual = u_factual, u_cf = u_cf,
            n_draws = 150, level = 0.95, rng = MersenneTwister(103),
        )
        @test maximum(res.cf_upper .- res.cf_lower) < 0.01 * minimum(res_noisy.cf_upper .- res_noisy.cf_lower)

        # Replay identity holds to machine precision for every draw
        for s in 1:res.n_draws, t in 1:T
            replayed = F * res.factual_draws[:, t, s] + B * u_factual[:, t] + res.innovation_draws[:, t, s]
            @test replayed ≈ res.factual_draws[:, t + 1, s] atol = 1e-12
        end
    end

    @testset "Empirical 95% CI calibration across 40 replications" begin
        rng = MersenneTwister(2026)
        d, m, T = 2, 2, 6
        F = [0.8 0.1; -0.05 0.7]
        H = [1.0 0.0; 0.3 0.9]
        B = reshape([0.8, -0.2], 2, 1)
        Q = [0.25 0.04; 0.04 0.2]
        R = [0.35 0.05; 0.05 0.3]
        μ0 = [0.0, 0.0]
        P0 = [0.6 0.1; 0.1 0.5]
        u_factual = zeros(1, T)
        u_cf = ones(1, T)

        chol_P0 = cholesky(Symmetric(P0)).L
        chol_Q = cholesky(Symmetric(Q)).L
        chol_R = cholesky(Symmetric(R)).L

        n_reps = 40
        covered = 0
        for rep in 1:n_reps
            X = Matrix{Float64}(undef, d, T + 1)
            X_cf = Matrix{Float64}(undef, d, T + 1)
            Y = Matrix{Float64}(undef, m, T + 1)
            X[:, 1] = μ0 + chol_P0 * randn(rng, d)
            X_cf[:, 1] = X[:, 1]
            Y[:, 1] = H * X[:, 1] + chol_R * randn(rng, m)
            for t in 1:T
                w = chol_Q * randn(rng, d)
                X[:, t + 1] = F * X[:, t] + B * u_factual[:, t] + w
                X_cf[:, t + 1] = F * X_cf[:, t] + B * u_cf[:, t] + w
                Y[:, t + 1] = H * X[:, t + 1] + chol_R * randn(rng, m)
            end

            res = abduct_linear_gaussian(
                Y, F, H, Q, R, μ0, P0;
                B = B, u_factual = u_factual, u_cf = u_cf,
                n_draws = 500, level = 0.95, rng = MersenneTwister(1000 + rep),
            )
            # Check component 1 of terminal counterfactual state X_cf(T)
            if res.cf_lower[1, end] <= X_cf[1, end] <= res.cf_upper[1, end]
                covered += 1
            end
        end
        coverage = covered / n_reps
        @test 0.85 <= coverage <= 1.0
    end

    @testset "Missing visit handling (linear-Gaussian)" begin
        rng = MersenneTwister(303)
        F = reshape([0.85], 1, 1)
        H = reshape([1.0], 1, 1)
        Q = reshape([0.2], 1, 1)
        R = reshape([0.25], 1, 1)
        μ0 = [0.0]
        P0 = reshape([0.5], 1, 1)
        T = 6

        Y_full = Union{Missing, Float64}[0.2 0.5 0.9 1.1 0.8 0.6 0.4]
        Y_miss = copy(Y_full)
        Y_miss[:, 3] .= missing
        Y_miss[:, 5] .= missing

        res_miss = abduct_linear_gaussian(
            Y_miss, F, H, Q, R, μ0, P0;
            u_factual = zeros(1, T), u_cf = ones(1, T),
            n_draws = 200, rng = MersenneTwister(304),
        )
        @test isfinite(res_miss.loglik)
        @test all(isfinite, res_miss.factual_mean)
        @test all(isfinite, res_miss.cf_mean)
        # Missing visit at k=3 (t=2) must propagate prior uncertainty rather than shrinking
        @test res_miss.filtered_cov[3][1, 1] > res_miss.filtered_cov[2][1, 1]
        # Next observed visit at k=4 (t=3) shrinks covariance again
        @test res_miss.filtered_cov[4][1, 1] < res_miss.filtered_cov[3][1, 1]

        # Partial missingness in 2D measurement
        F2 = [0.8 0.1; 0.0 0.7]
        H2 = Matrix{Float64}(I, 2, 2)
        Q2 = 0.2 * Matrix{Float64}(I, 2, 2)
        R2 = 0.3 * Matrix{Float64}(I, 2, 2)
        Y2 = Union{Missing, Float64}[0.1 missing 0.5 0.4; -0.2 missing missing 0.3]
        res2 = abduct_linear_gaussian(Y2, F2, H2, Q2, R2, zeros(2), Matrix{Float64}(I, 2, 2); n_draws = 50, rng = rng)
        @test isfinite(res2.loglik)
        @test all(isfinite, res2.cf_draws)
    end

    @testset "Nonlinear SMC parity with linear-Gaussian FFBS" begin
        rng = MersenneTwister(404)
        F_val = 0.8
        H_val = 1.1
        q_std = 0.35
        r_std = 0.4
        μ0_val = 0.2
        p0_std = 0.6
        T = 6

        u_f = [0.0, 0.0, 0.2, 0.2, 0.0, 0.0]
        u_c = [0.0, 0.0, 1.2, 1.2, 1.2, 1.2]

        # Generate observations from the linear-Gaussian model
        x = μ0_val + p0_std * randn(rng)
        Y = Matrix{Float64}(undef, 1, T + 1)
        Y[1, 1] = H_val * x + r_std * randn(rng)
        for t in 1:T
            x = F_val * x + u_f[t] + q_std * randn(rng)
            Y[1, t + 1] = H_val * x + r_std * randn(rng)
        end

        lg_res = abduct_linear_gaussian(
            Y, F_val, H_val, q_std^2, r_std^2, μ0_val, p0_std^2;
            B = 1.0, u_factual = u_f, u_cf = u_c,
            n_draws = 600, rng = MersenneTwister(405),
        )

        transition = (x_prev, t, u_t) -> F_val * x_prev + u_f[t] + u_t
        cf_transition = (x_prev, t, u_t) -> F_val * x_prev + u_c[t] + u_t
        obs_loglik = (y_t, x_t, t) -> begin
            y_t === missing && return 0.0
            y_val = y_t isa AbstractVector ? y_t[1] : y_t
            return -0.5 * (log(2π * r_std^2) + ((y_val - H_val * x_t) / r_std)^2)
        end
        init_sampler = r -> μ0_val + p0_std * randn(r)
        noise_sampler = (r, t) -> q_std * randn(r)

        smc_res = abduct_nonlinear_smc(
            Y, transition, obs_loglik, init_sampler;
            noise_sampler = noise_sampler,
            cf_transition = cf_transition,
            n_particles = 500, n_draws = 250,
            rng = MersenneTwister(406),
        )

        @test size(smc_res.factual_draws) == (1, T + 1, 250)
        @test size(smc_res.cf_draws) == (1, T + 1, 250)
        @test smc_res.min_ess > 20.0
        @test isfinite(smc_res.loglik)
        @test abs(smc_res.loglik - lg_res.loglik) < 0.35
        @test maximum(abs, smc_res.factual_mean .- lg_res.factual_mean) < 0.2
        @test maximum(abs, smc_res.cf_mean .- lg_res.cf_mean) < 0.25
        @test maximum(abs, smc_res.effect_mean .- lg_res.effect_mean) < 0.2
    end

    @testset "Nonlinear saturating transition counterfactual recovery" begin
        rng = MersenneTwister(505)
        T = 8
        q_std = 0.06
        r_std = 0.05
        a_f = fill(0.0, T)
        a_c = fill(1.1, T)

        # Saturating additive-noise transition: x_t = tanh(0.9 * x_{t-1} + 0.8 * a_t) + w_t
        f_trans = (x, t, w) -> tanh(0.9 * x + 0.8 * a_f[t]) + w
        cf_trans = (x, t, w) -> tanh(0.9 * x + 0.8 * a_c[t]) + w
        obs_ll = (y, x, t) -> y === missing ? 0.0 : -0.5 * (log(2π * r_std^2) + ((y - x) / r_std)^2)
        init_s = r -> (0.1 + 0.05 * randn(r), 0.0)  # test (x0, u0) tuple return
        noise_s = (r, t) -> q_std * randn(r)

        x_true = Vector{Float64}(undef, T + 1)
        x_cf_true = Vector{Float64}(undef, T + 1)
        Y_vec = Vector{Union{Missing, Float64}}(undef, T + 1)
        x_true[1] = 0.1
        x_cf_true[1] = 0.1
        Y_vec[1] = x_true[1] + r_std * randn(rng)
        for t in 1:T
            w = q_std * randn(rng)
            x_true[t + 1] = f_trans(x_true[t], t, w)
            x_cf_true[t + 1] = cf_trans(x_cf_true[t], t, w)
            Y_vec[t + 1] = (t == 4) ? missing : x_true[t + 1] + r_std * randn(rng)
        end

        # Also test 5-positional-arg call with noise_sampler
        res = abduct_nonlinear_smc(
            Y_vec, f_trans, obs_ll, init_s, noise_s;
            cf_transition = cf_trans,
            n_particles = 500, n_draws = 200,
            rng = MersenneTwister(506),
        )

        @test all(isfinite, res.cf_mean)
        @test maximum(abs, vec(res.factual_mean) .- x_true) < 0.15
        @test maximum(abs, vec(res.cf_mean) .- x_cf_true) < 0.15
        # Counterfactual trajectory must respect tanh saturation below ~1.2 (since |tanh| < 1 plus small noise)
        @test res.cf_mean[1, end] > res.factual_mean[1, end] + 0.4
        @test res.cf_lower[1, end] <= x_cf_true[end] <= res.cf_upper[1, end] ||
              abs(res.cf_mean[1, end] - x_cf_true[end]) < 0.15

        # Non-additive noise inside tanh: x_t = tanh(0.8 * x_{t-1} + 0.6 * a_t + w_t)
        f_inner = (x, t, w) -> tanh(0.8 * x + 0.6 * a_f[t] + w)
        cf_inner = (x, t, w) -> tanh(0.8 * x + 0.6 * a_c[t] + w)
        x2 = zeros(T + 1)
        x2_cf = zeros(T + 1)
        Y2 = Vector{Float64}(undef, T + 1)
        x2[1] = 0.05
        x2_cf[1] = 0.05
        Y2[1] = x2[1] + r_std * randn(rng)
        for t in 1:T
            w = q_std * randn(rng)
            x2[t + 1] = f_inner(x2[t], t, w)
            x2_cf[t + 1] = cf_inner(x2_cf[t], t, w)
            Y2[t + 1] = x2[t + 1] + r_std * randn(rng)
        end

        res2 = abduct_nonlinear_smc(
            Y2, f_inner, obs_ll, r -> 0.05 + 0.05 * randn(r);
            noise_sampler = noise_s,
            cf_transition = cf_inner,
            n_particles = 400, n_draws = 150,
            rng = MersenneTwister(507),
        )
        @test maximum(abs, vec(res2.cf_mean) .- x2_cf) < 0.15
    end

    @testset "Vector states and explicit transition_logdensity in SMC" begin
        rng = MersenneTwister(606)
        F = [0.75 0.15; -0.05 0.8]
        H = [1.0 0.2; 0.0 1.0]
        Q = [0.15 0.0; 0.0 0.12]
        R = [0.2 0.0; 0.0 0.2]
        μ0 = [0.3, -0.2]
        P0 = [0.3 0.0; 0.0 0.3]
        T = 5
        u_f = zeros(2, T)
        u_c = repeat([0.8, -0.4], 1, T)

        chol_Q = cholesky(Symmetric(Q)).L
        chol_R = cholesky(Symmetric(R)).L
        chol_P0 = cholesky(Symmetric(P0)).L
        X = Matrix{Float64}(undef, 2, T + 1)
        Y = Matrix{Float64}(undef, 2, T + 1)
        X[:, 1] = μ0 + chol_P0 * randn(rng, 2)
        Y[:, 1] = H * X[:, 1] + chol_R * randn(rng, 2)
        for t in 1:T
            X[:, t + 1] = F * X[:, t] + u_f[:, t] + chol_Q * randn(rng, 2)
            Y[:, t + 1] = H * X[:, t + 1] + chol_R * randn(rng, 2)
        end

        lg = abduct_linear_gaussian(
            Y, F, H, Q, R, μ0, P0;
            B = Matrix{Float64}(I, 2, 2), u_factual = u_f, u_cf = u_c,
            n_draws = 500, rng = MersenneTwister(607),
        )

        Q_inv = inv(Q)
        logdet_Q = logdet(Q)
        R_inv = inv(R)
        logdet_R = logdet(R)

        smc_vec = abduct_nonlinear_smc(
            Y,
            (x, t, w) -> F * x + u_f[:, t] + w,
            (y, x, t) -> begin
                y === missing && return 0.0
                d_y = Float64.(y) - H * x
                return -0.5 * (2 * log(2π) + logdet_R + dot(d_y, R_inv * d_y))
            end,
            r -> μ0 + chol_P0 * randn(r, 2);
            noise_sampler = (r, t) -> chol_Q * randn(r, 2),
            transition_logdensity = (x_next, x_prev, t) -> begin
                d_x = x_next - (F * x_prev + u_f[:, t])
                return -0.5 * (2 * log(2π) + logdet_Q + dot(d_x, Q_inv * d_x))
            end,
            cf_transition = (x, t, w) -> F * x + u_c[:, t] + w,
            n_particles = 500, n_draws = 200,
            rng = MersenneTwister(608),
        )
        @test size(smc_vec.factual_draws) == (2, T + 1, 200)
        @test maximum(abs, smc_vec.factual_mean .- lg.factual_mean) < 0.2
        @test maximum(abs, smc_vec.cf_mean .- lg.cf_mean) < 0.25
    end

    @testset "Singular Gaussian evidence" begin
        # Two noiseless channels observe exactly the same random state.
        y = reshape([0.4, 0.4], 2, 1)
        H = ones(2, 1)
        args = (1.0, H, 0.0, zeros(2, 2), 0.0, 1.0)
        res = abduct_linear_gaussian(y, args...; n_draws = 20, rng = MersenneTwister(609))
        @test all(x -> isapprox(x, 0.4; atol = 1e-9), res.factual_draws)
        @test res.loglik ≈ -0.5 * (log(2π) + log(2.0) + 0.4^2)

        y[2] = -0.4
        @test_throws ArgumentError abduct_linear_gaussian(y, args...; n_draws = 1)
    end

    @testset "Conditional innovation when a transition has two inverses" begin
        transition = (x, t, u) -> u^2
        logdensity = (x, prev, t) -> -0.5 * (log(2π * x) + x)
        sample_noise = (rng, t) -> randn(rng)
        # Unit Gaussian noise conditional on its square has two equiprobable signs.
        conditional_noise = (rng, next, prev, t) -> (rand(rng, Bool) ? 1 : -1) * sqrt(next)
        args = ([missing, 0.8], transition, (y, x, t) -> -0.5 * ((y - x) / 0.2)^2, rng -> 0.0)
        res = abduct_nonlinear_smc(
            args...; noise_sampler = sample_noise, transition_logdensity = logdensity,
            abduct_noise = conditional_noise, cf_transition = (x, t, u) -> u,
            n_draws = 200, rng = MersenneTwister(610),
        )
        @test res.cf_draws[1, 2, :] .^ 2 ≈ res.factual_draws[1, 2, :]
        @test 60 < count(>(0), res.cf_draws[1, 2, :]) < 140
        @test_throws ArgumentError abduct_nonlinear_smc(
            args...; noise_sampler = sample_noise, transition_logdensity = logdensity,
            abduct_noise = (rng, next, prev, t) -> 0.0, n_draws = 1,
            rng = MersenneTwister(610),
        )
        @test_throws ArgumentError abduct_nonlinear_smc(
            [0.0], transition, (y, x, t) -> -Inf, rng -> 0.0;
            noise_sampler = sample_noise, n_particles = 10,
        )
    end

    @testset "Edge cases and input validation" begin
        # T = 0 single-time-step boundary
        res0 = abduct_linear_gaussian(reshape([0.5], 1, 1), 0.9, 1.0, 0.1, 0.1, 0.0, 1.0; n_draws = 20)
        @test size(res0.factual_draws) == (1, 1, 20)
        @test size(res0.innovation_draws) == (1, 0, 20)
        @test res0.cf_draws == res0.factual_draws

        res0_smc = abduct_nonlinear_smc(
            [0.5], (x, t, u) -> x + u, (y, x, t) -> -0.5 * (y - x)^2, r -> randn(r);
            noise_sampler = (r, t) -> randn(r), n_particles = 50, n_draws = 20, rng = MersenneTwister(701),
        )
        @test size(res0_smc.factual_draws) == (1, 1, 20)
        @test res0_smc.cf_draws == res0_smc.factual_draws

        # Error checks
        @test_throws ArgumentError abduct_linear_gaussian(reshape([0.5], 1, 1), 0.9, 1.0, 0.1, 0.1, 0.0, 1.0; n_draws = 0)
        @test_throws ArgumentError abduct_linear_gaussian(reshape([0.5], 1, 1), 0.9, 1.0, 0.1, 0.1, 0.0, 1.0; level = 1.0)
        @test_throws DimensionMismatch abduct_linear_gaussian(zeros(2, 3), 0.9, 1.0, 0.1, 0.1, 0.0, 1.0)
        @test_throws ArgumentError abduct_nonlinear_smc([0.1, 0.2], (x, t, u) -> x + u, (y, x, t) -> 0.0, r -> 0.0)
    end
end
