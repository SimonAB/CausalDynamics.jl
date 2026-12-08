using CausalDynamics
using DataFrames
using Graphs
using Random
using Test

@testset "RxInfer extension" begin
    @test !CausalDynamics.has_rxinfer()

    @test_throws ErrorException CausalDynamics.infer_backdoor_effect(
        DiGraph(2),
        DataFrame(X=[1.0], Y=[1.0]),
        1,
        2,
    )

    # Test target extras install RxInfer; loading activates CausalDynamicsRxInfer
    using RxInfer

    if !CausalDynamics.has_rxinfer()
        @warn "CausalDynamicsRxInfer extension not loaded; skipping RxInfer tests"
    else
        @test CausalDynamics.has_rxinfer()

        Random.seed!(42)
        n = 80
        z = randn(n)
        x = z .+ 0.3 .* randn(n)
        y = 1.5 .* x .+ 0.8 .* z .+ 0.2 .* randn(n)
        data = DataFrame(Z=z, X=x, Y=y)

        g = DiGraph(3)
        add_edge!(g, 1, 2)
        add_edge!(g, 1, 3)
        add_edge!(g, 2, 3)
        names = Dict(1 => :Z, 2 => :X, 3 => :Y)

        result = CausalDynamics.infer_backdoor_effect(g, data, 2, 3; node_names=names, iterations=15)
        @test result.identifiable
        @test result.confounders == [:Z]
        @test result.n == n
        @test result.τ_posterior !== nothing
        @test 0.5 < result.τ_mean < 2.5
        @test result.τ_mean ≈ CausalDynamics.posterior_mean_τ(result.τ_posterior)

        # Empty adjustment set: demeaning still identifies the slope (no-intercept head)
        g0 = DiGraph(2)
        add_edge!(g0, 1, 2)
        Random.seed!(3)
        n0 = 120
        x0 = randn(n0)
        y0 = 2.0 .* x0 .+ 0.25 .* randn(n0)
        r0 = CausalDynamics.infer_backdoor_effect(
            g0, DataFrame(X = x0, Y = y0), 1, 2;
            node_names = Dict(1 => :X, 2 => :Y), iterations = 20,
        )
        @test isempty(r0.confounders)
        @test 1.5 < r0.τ_mean < 2.5

        spec = CausalDynamics.prepare_for_rxinfer(g, 2, 3; node_names=names, data=data)
        ppl_data = CausalDynamics.ppl_data_from_spec(spec)
        @test length(ppl_data.y) == n
        @test ppl_data.n_conf == 1
        @test length(ppl_data.y) == n

        # Rank-deficient Frisch–Waugh when n < number of design columns
        n_small = 4
        @test_throws ArgumentError CausalDynamics.residualise_backdoor(
            randn(n_small),
            randn(n_small),
            [randn(n_small), randn(n_small), randn(n_small), randn(n_small)],
        )

        # Nonlinear Delta-factor state-space backend (GraphPPL v4 syntax).
        n_ssm = 10
        y_ssm = randn(n_ssm)
        a_ssm = zeros(n_ssm)
        c_ssm = zeros(n_ssm)
        r_ssm = zeros(Int, n_ssm)
        state_result = CausalDynamics.infer_bistable_state_space(
            y_ssm, a_ssm, c_ssm, r_ssm; iterations = 3,
        )
        @test state_result.n == n_ssm
        @test length(state_result.state_means) == n_ssm
        @test length(state_result.state_variances) == n_ssm
        @test all(isfinite, state_result.state_means)
        @test all(>(0), state_result.state_variances)
        @test state_result.certificate.backend == :rxinfer
        @test state_result.certificate.factor == :nonlinear_delta
        @test length(state_result.certificate.fingerprint) == 64
        @test_throws ArgumentError CausalDynamics.infer_bistable_state_space(
            randn(3), randn(2), randn(3), randn(3),
        )
        @test_throws ArgumentError CausalDynamics.infer_bistable_state_space(
            randn(3), zeros(3), zeros(3), zeros(3); Δt = 0,
        )

        # Gaussian marginal summary across ExponentialFamily parameterisations
        ext = Base.get_extension(CausalDynamics, :CausalDynamicsRxInfer)
        for marginal in (
            RxInfer.NormalMeanVariance(1.5, 0.25),
            RxInfer.NormalMeanPrecision(1.5, 4.0),
            RxInfer.NormalWeightedMeanPrecision(6.0, 4.0),
        )
            s = ext._normal_marginal_summary(marginal)
            @test s.mean ≈ 1.5
            @test s.variance ≈ 0.25
            @test CausalDynamics.posterior_mean_τ(marginal) ≈ 1.5
            @test CausalDynamics.posterior_mean_τ([marginal]) ≈ 1.5
        end

        # Name-first dispatch for infer_backdoor_effect (Symbol / CausalGraph / GraphSCM)
        g_sym = DiGraph(3)
        add_edge!(g_sym, 1, 2); add_edge!(g_sym, 1, 3); add_edge!(g_sym, 2, 3)
        r_sym = infer_backdoor_effect(g_sym, data, :Z, :Y; node_names = Dict(1 => :Z, 2 => :X, 3 => :Y))
        @test isfinite(r_sym.τ_mean)
        cg_sym = CausalGraph(3)
        add_edge!(cg_sym, 1, 2); add_edge!(cg_sym, 1, 3); add_edge!(cg_sym, 2, 3)
        set_node_prop!(cg_sym, 1, :name, :Z)
        set_node_prop!(cg_sym, 2, :name, :X)
        set_node_prop!(cg_sym, 3, :name, :Y)
        r_cg = infer_backdoor_effect(cg_sym, data, :X, :Y)
        scm_rx = @scm begin
            Z := u
            X := 0.6 * Z + u
            Y := 1.5 * X + 0.8 * Z + u
        end
        r_scm = infer_backdoor_effect(scm_rx, data, :X, :Y)
        @test r_cg.τ_mean ≈ r_scm.τ_mean atol = 1e-10
        @test isfinite(r_scm.τ_mean)
    end
end
