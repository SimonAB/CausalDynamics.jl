# SPDX-License-Identifier: MIT
# Generic counterfactual trajectory rollout bridge for discrete-time transition models.

export CounterfactualTrajectoryRollout, simulate_counterfactual_trajectories

"""
    CounterfactualTrajectoryRollout

Result of [`simulate_counterfactual_trajectories`](@ref), storing posterior
trajectory summaries and paired cross-arm contrasts across discrete
steps ``k = 0, 1, \\dots, T``.

# Fields
- `interventions::Vector{Symbol}`: ordered intervention arm labels.
- `reference::Symbol`: reference arm used for cross-arm contrasts.
- `horizon::Int`: number of post-baseline steps ``T``.
- `steps::Vector{Int}`: `collect(0:horizon)`.
- `n_draws::Int`: number of coupled posterior / Monte Carlo draws.
- `level::Float64`: nominal credible/interval level.
- `trajectories::Dict{Symbol, JointUncertainty}`: per-arm trajectory
  `JointUncertainty` (with retained `:draws` rows and shared `context.pairing`,
  directly compatible with `CausalWorkbench.workbench_trajectory_bands`).
- `contrasts::Dict{Symbol, JointUncertainty}`: cross-arm trajectory contrasts
  (`arm - reference`) evaluated on shared parameter draws and replayed step seeds.
- `summary::NamedTuple`: per-arm and contrast means, SDs, interval bounds, and
  directional probabilities `prob_lt` / `prob_gt` at each step ``k``.
- `metadata::NamedTuple`: rollout metadata.
"""
struct CounterfactualTrajectoryRollout
    interventions::Vector{Symbol}
    reference::Symbol
    horizon::Int
    steps::Vector{Int}
    n_draws::Int
    level::Float64
    trajectories::Dict{Symbol, JointUncertainty}
    contrasts::Dict{Symbol, JointUncertainty}
    summary::NamedTuple
    metadata::NamedTuple
end

function _normalise_rollout_interventions(interventions)
    pairs = Pair{Symbol, Any}[]
    if interventions isa AbstractDict
        for (k, v) in interventions
            push!(pairs, Symbol(k) => v)
        end
    elseif interventions isa NamedTuple
        for k in keys(interventions)
            push!(pairs, Symbol(k) => getfield(interventions, k))
        end
    else
        for item in interventions
            if item isa Pair
                push!(pairs, Symbol(item.first) => item.second)
            else
                push!(pairs, Symbol(string(item)) => item)
            end
        end
    end
    !isempty(pairs) || throw(ArgumentError("interventions must be non-empty"))
    labels = [p.first for p in pairs]
    allunique(labels) || throw(ArgumentError("intervention labels must be unique; got $labels"))
    return pairs
end

"""
    simulate_counterfactual_trajectories(param_sampler, baseline_state, interventions;
        horizon::Integer,
        step_fn,
        summary_fn = mean,
        n_draws::Integer = 500,
        reference = nothing,
        level::Real = 0.95,
        rng::AbstractRNG = Random.default_rng(),
        pairing::Symbol = :shared_exogenous_rollout,
        context::NamedTuple = NamedTuple()) -> CounterfactualTrajectoryRollout

Roll a transition model forward over discrete post-intervention steps
``k = 0, 1, \\dots, T`` from a shared `baseline_state` under each intervention
in `interventions`.

For each draw ``s = 1, \\dots, S``:
1. `θ = param_sampler(rng)` samples global/cluster model parameters once,
   shared across all interventions.
2. At each visit, all arms start a fresh RNG from the same visit-specific
   seed. Extra draws in one arm cannot shift later visits. Within a visit,
   callbacks must consume innovations in the same unit and mechanism order
   to couple them. Generic callbacks record only seed replay.
3. Starting from `copy(baseline_state)` at ``k = 0``, `state = step_fn(state, arm_value, θ, k, arm_rng)`
   advances the state and `summary_fn(state)` records the scalar trajectory
   summary at each step.

Returns a [`CounterfactualTrajectoryRollout`](@ref) whose `trajectories` and
`contrasts` are `JointUncertainty` objects with retained `:draws` rows and
a shared `context.draw_batch` unique to this call. The `pairing` symbol labels
the design. Reusing an RNG seed reproduces values and creates a distinct batch.
"""
function simulate_counterfactual_trajectories(
    param_sampler::Function,
    baseline_state,
    interventions;
    horizon::Integer,
    step_fn::Function,
    summary_fn::Function = Statistics.mean,
    n_draws::Integer = 500,
    reference = nothing,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
    pairing::Symbol = :shared_exogenous_rollout,
    context::NamedTuple = NamedTuple(),
    _innovation_schedule::Symbol = :step_seed_replay,
)
    T = Int(horizon)
    T >= 1 || throw(ArgumentError("horizon must be >= 1; got $horizon"))
    S = Int(n_draws)
    S >= 10 || throw(ArgumentError("n_draws must be >= 10; got $n_draws"))
    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) ||
        throw(ArgumentError("level must lie strictly in (0, 1); got $level"))

    arm_pairs = _normalise_rollout_interventions(interventions)
    arm_labels = [p.first for p in arm_pairs]
    ref_sym = reference === nothing ? first(arm_labels) : Symbol(reference)
    ref_sym in arm_labels ||
        throw(ArgumentError("reference :$ref_sym not found in intervention labels $arm_labels"))

    steps = collect(0:T)
    step_labels = [Symbol("t", k) for k in steps]
    n_steps = T + 1
    draw_ids = collect(1:S)

    raw_draws = Dict{Symbol, Matrix{Float64}}(
        lbl => Matrix{Float64}(undef, S, n_steps) for lbl in arm_labels
    )

    visit_seeds = Vector{UInt64}(undef, T)
    for s in 1:S
        θ = param_sampler(rng)
        rand!(rng, visit_seeds)
        for (lbl, arm_val) in arm_pairs
            state = deepcopy(baseline_state)
            raw_draws[lbl][s, 1] = Float64(summary_fn(state))
            for k in 1:T
                arm_rng = Random.Xoshiro(visit_seeds[k])
                state = step_fn(state, arm_val, θ, k, arm_rng)
                raw_draws[lbl][s, k + 1] = Float64(summary_fn(state))
            end
        end
    end

    # Independent of the simulation RNG, even on exact seed replay.
    draw_batch = rand(Random.RandomDevice(), UInt128)
    base_ctx = merge(
        (population = :cohort, unit = :trajectory, conditioning = :posterior_rollout, pairing = pairing),
        context,
        (; pairing, draw_batch, innovation_schedule = _innovation_schedule),
    )

    α = (1.0 - lvl) / 2.0
    trajectories = Dict{Symbol, JointUncertainty}()
    means = Dict{Symbol, Vector{Float64}}()
    sds = Dict{Symbol, Vector{Float64}}()
    lowers = Dict{Symbol, Vector{Float64}}()
    uppers = Dict{Symbol, Vector{Float64}}()

    for lbl in arm_labels
        M = raw_draws[lbl]
        est = vec(Statistics.mean(M; dims = 1))
        sd_v = [Statistics.std(view(M, :, j)) for j in 1:n_steps]
        lo_v = [Statistics.quantile(view(M, :, j), α) for j in 1:n_steps]
        hi_v = [Statistics.quantile(view(M, :, j), 1.0 - α) for j in 1:n_steps]
        trajectories[lbl] = joint_uncertainty(
            step_labels, est;
            kind = :posterior,
            context = base_ctx,
            rows = M,
            source = :draws,
            ids = draw_ids,
            retain = true,
        )
        means[lbl] = est
        sds[lbl] = sd_v
        lowers[lbl] = lo_v
        uppers[lbl] = hi_v
    end

    contrasts = Dict{Symbol, JointUncertainty}()
    contrast_means = Dict{Symbol, Vector{Float64}}()
    contrast_sds = Dict{Symbol, Vector{Float64}}()
    contrast_lowers = Dict{Symbol, Vector{Float64}}()
    contrast_uppers = Dict{Symbol, Vector{Float64}}()
    contrast_prob_lt = Dict{Symbol, Vector{Float64}}()
    contrast_prob_gt = Dict{Symbol, Vector{Float64}}()

    ref_M = raw_draws[ref_sym]
    for lbl in arm_labels
        lbl === ref_sym && continue
        c_key = Symbol(string(lbl), "_vs_", string(ref_sym))
        D = raw_draws[lbl] .- ref_M
        c_est = vec(Statistics.mean(D; dims = 1))
        c_sd = [Statistics.std(view(D, :, j)) for j in 1:n_steps]
        c_lo = [Statistics.quantile(view(D, :, j), α) for j in 1:n_steps]
        c_hi = [Statistics.quantile(view(D, :, j), 1.0 - α) for j in 1:n_steps]
        p_lt = [Statistics.mean(view(D, :, j) .< 0.0) for j in 1:n_steps]
        p_gt = [Statistics.mean(view(D, :, j) .> 0.0) for j in 1:n_steps]
        contrasts[c_key] = joint_uncertainty(
            step_labels, c_est;
            kind = :posterior,
            context = base_ctx,
            rows = D,
            source = :draws,
            ids = draw_ids,
            retain = true,
        )
        contrast_means[c_key] = c_est
        contrast_sds[c_key] = c_sd
        contrast_lowers[c_key] = c_lo
        contrast_uppers[c_key] = c_hi
        contrast_prob_lt[c_key] = p_lt
        contrast_prob_gt[c_key] = p_gt
    end

    summary = (;
        steps = steps,
        means = means,
        sds = sds,
        lowers = lowers,
        uppers = uppers,
        contrast_means = contrast_means,
        contrast_sds = contrast_sds,
        contrast_lowers = contrast_lowers,
        contrast_uppers = contrast_uppers,
        contrast_prob_lt = contrast_prob_lt,
        contrast_prob_gt = contrast_prob_gt,
    )
    metadata = (;
        pairing = pairing,
        shared_parameters = true,
        draw_batch = draw_batch,
        innovation_schedule = _innovation_schedule,
        shared_exogenous_draws = _innovation_schedule === :unit_mechanism,
        n_interventions = length(arm_labels),
    )
    return CounterfactualTrajectoryRollout(
        arm_labels, ref_sym, T, steps, S, lvl,
        trajectories, contrasts, summary, metadata,
    )
end
