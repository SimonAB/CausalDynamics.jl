using Test
using CausalDynamics
using LinearAlgebra
using StableRNGs
using Statistics

@testset "Issue #39: CounterfactualTrajectoryRollout & simulate_counterfactual_trajectories" begin
    rng = StableRNG(3901)
    baseline = [1.0, 1.5, 2.0, 2.5]

    param_sampler = r -> (; phi = 0.7 + 0.05 * randn(r), beta = -0.5 + 0.08 * randn(r), sigma = 0.2)
    step_fn = (state, arm_val, θ, k, arm_rng) -> θ.phi .* state .+ θ.beta .* arm_val .+ θ.sigma .* randn(arm_rng, length(state))

    roll = simulate_counterfactual_trajectories(
        param_sampler, baseline, [:control => 0.0, :treated => 1.0];
        horizon = 4, step_fn = step_fn, n_draws = 200, reference = :control, rng = rng,
    )

    @test roll isa CounterfactualTrajectoryRollout
    @test roll.interventions == [:control, :treated]
    @test roll.reference === :control
    @test roll.steps == [0, 1, 2, 3, 4]
    @test haskey(roll.trajectories, :control) && haskey(roll.trajectories, :treated)
    @test haskey(roll.contrasts, :treated_vs_control)

    # At k = 0 (baseline), shared baseline means contrast is identically 0
    @test roll.summary.contrast_means[:treated_vs_control][1] == 0.0
    @test roll.summary.contrast_sds[:treated_vs_control][1] == 0.0
    # At k >= 1, treated reduces state relative to control
    @test all(roll.summary.contrast_means[:treated_vs_control][2:end] .< 0.0)
    @test roll.summary.contrast_prob_lt[:treated_vs_control][end] > 0.95

    # Coupled shared-exogenous variance is strictly smaller than uncoupled sum of variances
    v_ctrl = diag(joint_covariance(roll.trajectories[:control]))[end]
    v_trt = diag(joint_covariance(roll.trajectories[:treated]))[end]
    v_diff = diag(joint_covariance(roll.contrasts[:treated_vs_control]))[end]
    @test v_diff < v_ctrl + v_trt
end

@testset "Visit replay and draw provenance" begin
    function replay()
        simulate_counterfactual_trajectories(identity, [0.0], (a = false, b = true);
            horizon = 2, n_draws = 32, rng = StableRNG(7),
            context = (draw_batch = :ignored,),
            step_fn = function (_, arm, θ, k, rng)
                arm && k == 1 && rand(rng)
                return [randn(rng)]
            end)
    end
    first_run, second_run = replay(), replay()
    a, b = first_run.trajectories[:a], first_run.trajectories[:b]
    @test a.rows[:, 2] != b.rows[:, 2]
    @test a.rows[:, 3] == b.rows[:, 3]
    @test a.rows == second_run.trajectories[:a].rows
    @test !first_run.metadata.shared_exogenous_draws
    @test first_run.metadata.innovation_schedule === :step_seed_replay
    @test a.metadata.context.draw_batch == b.metadata.context.draw_batch ==
        first_run.contrasts[:b_vs_a].metadata.context.draw_batch
    @test first_run.metadata.draw_batch != second_run.metadata.draw_batch
end
