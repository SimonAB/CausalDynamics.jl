"""
    RxInfer / GraphPPL integration (optional)

Load `RxInfer`, `GraphPPL` and `DataFrames` to activate the `CausalDynamicsRxInfer` package extension.
Core identification remains in `prepare_for_rxinfer`; inference runs in the extension.
"""

"""
    has_rxinfer() -> Bool

Return `true` when the `CausalDynamicsRxInfer` extension is loaded
(`using RxInfer, GraphPPL, DataFrames`).
"""
function has_rxinfer()
    return !isnothing(Base.get_extension(@__MODULE__, :CausalDynamicsRxInfer))
end

function _require_rxinfer!(f::Symbol)
    ext = Base.get_extension(@__MODULE__, :CausalDynamicsRxInfer)
    ext === nothing && error(
        "RxInfer.jl extension is not loaded. Run: using RxInfer, GraphPPL, DataFrames\n" *
        "Then call CausalDynamics.$f(...). See docs/src/RXINFER_INTEGRATION.md.",
    )
    return ext
end

"""
    infer_backdoor_effect(g, data, X, Y; kwargs...) -> BackdoorInferenceResult

Backdoor-adjusted variational inference for treatment effect `τ` (GraphPPL + RxInfer).

Requires `using RxInfer, GraphPPL, DataFrames` before calling. See extension docstring for arguments.
"""
function infer_backdoor_effect(args...; kwargs...)
    ext = _require_rxinfer!(:infer_backdoor_effect)
    return ext.infer_backdoor_effect(args...; kwargs...)
end

"""
    backdoor_graphppl_model(; n_conf=0)

GraphPPL `@model` generator for the Gaussian backdoor head. Requires
`using RxInfer, GraphPPL, DataFrames`.
"""
function backdoor_graphppl_model(; kwargs...)
    ext = _require_rxinfer!(:backdoor_graphppl_model)
    return ext.backdoor_graphppl_model(; kwargs...)
end

"""
    ppl_data_from_spec(spec; kwargs...) -> NamedTuple

Convert `prepare_for_rxinfer` output to RxInfer data (outcome, treatment, confounder matrix).
Requires `using RxInfer, GraphPPL, DataFrames`.
"""
function ppl_data_from_spec(args...; kwargs...)
    ext = _require_rxinfer!(:ppl_data_from_spec)
    return ext.ppl_data_from_spec(args...; kwargs...)
end

"""
    posterior_mean_τ(τ_posterior) -> Float64

Posterior mean of `τ` from RxInfer marginals. Requires
`using RxInfer, GraphPPL, DataFrames`.
"""
function posterior_mean_τ(args...)
    ext = _require_rxinfer!(:posterior_mean_τ)
    return ext.posterior_mean_τ(args...)
end

"""
    residualise_backdoor(y, x, confounder_cols) -> (y_res, x_res)

Partial out an intercept and confounders from outcome `y` and treatment `x`
(Frisch–Waugh residualisation). Requires `using RxInfer, GraphPPL, DataFrames`.
"""
function residualise_backdoor(args...; kwargs...)
    ext = _require_rxinfer!(:residualise_backdoor)
    return ext.residualise_backdoor(args...; kwargs...)
end

"""
    infer_bistable_state_space(y, a, c, r; kwargs...) -> NonlinearStateSpaceResult

Run optional RxInfer variational inference for the nonlinear bistable state-space
model. The transition is represented as an explicit nonlinear Delta factor and
RxInfer applies local linearisation to pass Gaussian messages. This is an
inference operation only; intervention semantics remain supplied by the caller.
Requires `using RxInfer, GraphPPL, DataFrames`.
"""
function infer_bistable_state_space(args...; kwargs...)
    ext = _require_rxinfer!(:infer_bistable_state_space)
    return ext.infer_bistable_state_space(args...; kwargs...)
end

"""Infer filtering and smoothing moments for a known linear Gaussian state model. Requires `using RxInfer, GraphPPL, DataFrames`."""
function infer_linear_state_space(args...; kwargs...)
    ext = _require_rxinfer!(:infer_linear_state_space)
    return ext.infer_linear_state_space(args...; kwargs...)
end

"""
    infer_nonlinear_state_space(observations; transition, transition_derivative,
        process_variance, observation_variance, initial_mean, initial_variance,
        observation=1.0, observation_offset=0.0, initial_time=0)

Approximate scalar nonlinear state inference with known Gaussian noise and
linear observations. Both deterministic callbacks take `(x,t)`, where the first
represented time is `initial_time`. The derivative is with respect to `x`.
Missing observations omit their likelihood. Requires
`using RxInfer, GraphPPL, DataFrames`.

An extended Kalman filter determines a time-varying linear Gaussian surrogate;
RxInfer sum-product or analytic RTS smoothing supplies its joint moments.
These are approximate nonlinear posterior moments, including cross-time
covariance. A numerically successful fit does not establish approximation
accuracy, identification, or uncertainty about the supplied model parameters.
"""
function infer_nonlinear_state_space(args...; kwargs...)
    ext = _require_rxinfer!(:infer_nonlinear_state_space)
    return ext.infer_nonlinear_state_space(args...; kwargs...)
end

"""Update a filtered state posterior using only new observations. Requires `using RxInfer, GraphPPL, DataFrames`."""
function update_state_posterior(args...; kwargs...)
    ext = _require_rxinfer!(:update_state_posterior)
    return ext.update_state_posterior(args...; kwargs...)
end

"""Return the smoothing cross-covariance of states at two time indices. Requires `using RxInfer, GraphPPL, DataFrames`."""
function state_crosscovariance(args...; kwargs...)
    ext = _require_rxinfer!(:state_crosscovariance)
    return ext.state_crosscovariance(args...; kwargs...)
end

"""Construct the joint smoothing covariance in time-major state order on request. Requires `using RxInfer, GraphPPL, DataFrames`."""
function trajectory_covariance(args...; kwargs...)
    ext = _require_rxinfer!(:trajectory_covariance)
    return ext.trajectory_covariance(args...; kwargs...)
end

export infer_linear_state_space, update_state_posterior, state_crosscovariance, trajectory_covariance
export infer_nonlinear_state_space

export has_rxinfer,
    infer_backdoor_effect,
    backdoor_graphppl_model,
    ppl_data_from_spec,
    posterior_mean_τ,
    residualise_backdoor,
    infer_bistable_state_space
