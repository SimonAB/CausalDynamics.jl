"""
    CausalDynamicsRxInfer

Optional integration: GraphPPL.jl model specification + RxInfer.jl variational inference
for backdoor-adjusted observational models after CausalDynamics identification.
"""
module CausalDynamicsRxInfer

using CausalDynamics: CausalDynamics,
    prepare_for_rxinfer,
    CDMProvenance,
    provenance_fingerprint,
    AbstractGraph,
    CausalGraph,
    Graphs
using DataFrames: DataFrames
using GraphPPL: GraphPPL
using LinearAlgebra: rank
using Statistics: mean, var
using RxInfer: RxInfer, @model, infer, Normal, KeepLast, Linearization

include("linear_state_space.jl")
include("nonlinear_state_space.jl")

export BackdoorInferenceResult,
    NonlinearStateSpaceResult,
    backdoor_graphppl_model,
    infer_backdoor_effect,
    ppl_data_from_spec,
    posterior_mean_τ,
    residualise_backdoor,
    infer_bistable_state_space

"""Result of nonlinear RxInfer state-space inference."""
struct NonlinearStateSpaceResult{T}
    state_posterior::T
    state_means::Vector{Float64}
    state_variances::Vector{Float64}
    n::Int
    iterations::Int
    raw::Any
    certificate::NamedTuple
end

"""
    BackdoorInferenceResult

Result of variational backdoor inference via GraphPPL + RxInfer.

# Fields
- `treatment`, `outcome`: Effect of interest (symbols or indices)
- `confounders`: Adjustment set used
- `identifiable`: Whether a backdoor adjustment set was found
- `τ_posterior`: RxInfer marginal history for `τ` (`NormalWeightedMeanPrecision` per iteration)
- `τ_mean`: Posterior mean of `τ` from the final marginal (use this, not `Statistics.mean` on `τ_posterior`)
- `n`: Number of observations
- `raw`: Full `RxInfer` inference result
"""
struct BackdoorInferenceResult{T}
    treatment::Any
    outcome::Any
    confounders::Vector
    identifiable::Bool
    τ_posterior::T
    τ_mean::Float64
    n::Int
    raw::Any
end

"""
    posterior_mean_τ(τ_posterior) -> Float64

Posterior mean of treatment effect `τ` from an RxInfer Gaussian marginal
(or the last entry of an iteration history). Do not use `Statistics.mean` on the history vector.
"""
function posterior_mean_τ(τ_posterior)
    m = τ_posterior isa AbstractVector && !isempty(τ_posterior) ? τ_posterior[end] : τ_posterior
    return _normal_marginal_summary(m).mean
end

"""
    _column(data, name) -> Vector{Float64}

Extract a numeric column from tabular data for PPL interfaces.
"""
function _column(data, name::Symbol)
    if data isa DataFrames.DataFrame
        col = data[!, name]
    elseif data isa NamedTuple
        col = getproperty(data, name)
    else
        error("Unsupported data type $(typeof(data)). Use DataFrame or NamedTuple.")
    end
    return Vector{Float64}(col)
end

"""
    residualise_backdoor(y, x, confounder_cols) -> (y_res, x_res)

Partial out an intercept and any confounders from outcome and treatment (Frisch–Waugh),
so a conjugate no-intercept RxInfer head on the residualised pair identifies the slope `τ`.
With an empty confounder list this still demeans `(y, x)`.
"""
function residualise_backdoor(y::AbstractVector{<:Real}, x::AbstractVector{<:Real},
    confounder_cols)
    y = Vector{Float64}(y)
    x = Vector{Float64}(x)
    n = length(y)
    cols = collect(AbstractVector{<:Real}, confounder_cols)
    design = isempty(cols) ? ones(n, 1) : hcat(ones(n), cols...)
    if rank(design) < size(design, 2)
        throw(ArgumentError(
            "Frisch–Waugh design is rank deficient ($(rank(design)) < $(size(design, 2))) " *
            "for n=$n; reduce confounders or increase sample size",
        ))
    end
    β_y = design \ y
    β_x = design \ x
    return y .- design * β_y, x .- design * β_x
end

"""Nonlinear bistable drift used by the RxInfer Delta factor."""
function bistable_transition(x, a, c, r, Δt)
    return x + Δt * (x - x^3 + a - 0.55 * c - 0.65 * r)
end

# GraphPPL model with an explicit nonlinear transition factor.  The model
# macro emits several generated methods, so documenting the public wrapper
# below avoids attaching a docstring to the generated expression.
@model function bistable_state_space_model(y, a, c, r, Δt, process_variance, observation_variance)
    x[1] ~ Normal(mean = 0.65, var = 1.0)
    for t in 1:(length(y) - 1)
        μ[t] ~ bistable_transition(x[t], a[t], c[t], r[t], Δt)
        x[t + 1] ~ Normal(mean = μ[t], var = process_variance * Δt)
    end
    for t in eachindex(y)
        y[t] ~ Normal(mean = x[t], var = observation_variance)
    end
end

"""Select the transition approximation using the installed RxInfer interface."""
function transition_inference_options()
    # GraphPPL constructs the same specification for RxInfer's old `meta`
    # and new `algorithm` keyword. The method alone avoids removed DeltaMeta.
    specification = GraphPPL.@meta begin
        bistable_transition() -> Linearization()
    end
    return isdefined(RxInfer, :DeltaApproximation) ?
        (; algorithm = specification) : (; meta = specification)
end

"""Return the mean and variance encoded by a Gaussian RxInfer marginal."""
function _normal_marginal_summary(marginal)
    if hasproperty(marginal, :μ) && hasproperty(marginal, :v)
        return (mean = Float64(marginal.μ), variance = Float64(marginal.v))
    elseif hasproperty(marginal, :μ) && hasproperty(marginal, :w)
        return (mean = Float64(marginal.μ), variance = inv(Float64(marginal.w)))
    elseif hasproperty(marginal, :xi) && hasproperty(marginal, :w)
        precision = Float64(marginal.w)
        return (mean = Float64(marginal.xi / precision), variance = inv(precision))
    else
        return (mean = Float64(mean(marginal)), variance = Float64(var(marginal)))
    end
end

"""Create semantic provenance for one nonlinear RxInfer fit."""
function _rxinfer_certificate(Δt, process_variance, observation_variance, iterations)
    provenance = CDMProvenance(
        graph = "X_t,A_t,C_t,R_t -> X_{t+1}; X_t -> Y_t",
        mechanisms = "Euler transition with cubic bistable drift",
        observation = "Y_t = X_t + Normal(0, observation_variance)",
        policy = "actions and covariates supplied by caller",
        exogenous = "Gaussian process and observation noise",
        intervention = "none; latent-state inference only",
        scale_map = "unit-level latent trajectory",
        numerical = "Δt=$(Float64(Δt)), iterations=$(iterations)",
        coupling = "single-world variational posterior",
        estimand = "latent state posterior",
        identification = "not a causal identification operation",
        estimator = "RxInfer Delta factor with Linearization",
        positivity = "not applicable",
        sensitivity = "process_variance=$(Float64(process_variance)), observation_variance=$(Float64(observation_variance))",
    )
    return (
        backend = :rxinfer,
        factor = :nonlinear_delta,
        method = :linearization,
        fingerprint = provenance_fingerprint(provenance),
    )
end

"""
    infer_bistable_state_space(y, a, c, r; Δt, process_variance,
        observation_variance, iterations, showprogress)

Fit the nonlinear bistable state-space model with RxInfer. The model uses a
Gaussian variational family and local linearisation of the nonlinear drift.
"""
function infer_bistable_state_space(
    y::AbstractVector{<:Real},
    a::AbstractVector{<:Real},
    c::AbstractVector{<:Real},
    r::AbstractVector{<:Real};
    Δt::Real = 0.08,
    process_variance::Real = 0.18^2,
    observation_variance::Real = 0.30^2,
    iterations::Int = 20,
    showprogress::Bool = false,
    kwargs...,
)
    n = length(y)
    n ≥ 2 || throw(ArgumentError("at least two observations are required"))
    all(length(v) == n for v in (a, c, r)) || throw(ArgumentError(
        "y, a, c and r must have equal lengths",
    ))
    Δt > 0 || throw(ArgumentError("Δt must be positive"))
    process_variance > 0 || throw(ArgumentError("process_variance must be positive"))
    observation_variance > 0 || throw(ArgumentError("observation_variance must be positive"))
    iterations ≥ 1 || throw(ArgumentError("iterations must be at least one"))
    raw = infer(
        ; transition_inference_options()...,
        model = bistable_state_space_model(
            Δt = Float64(Δt),
            process_variance = Float64(process_variance),
            observation_variance = Float64(observation_variance),
        ),
        # The transition factor is defined for t = 1:(n - 1); passing only
        # those covariate entries keeps GraphPPL datavar sizes explicit.
        data = (
            y = Float64.(y),
            a = Float64.(a[1:(n - 1)]),
            c = Float64.(c[1:(n - 1)]),
            r = Float64.(r[1:(n - 1)]),
        ),
        iterations = iterations,
        showprogress = showprogress,
        returnvars = (x = KeepLast(),),
        kwargs...,
    )
    posterior = raw.posteriors[:x]
    summaries = _normal_marginal_summary.(posterior)
    return NonlinearStateSpaceResult(
        posterior,
        [summary.mean for summary in summaries],
        [summary.variance for summary in summaries],
        n,
        iterations,
        raw,
        _rxinfer_certificate(Δt, process_variance, observation_variance, iterations),
    )
end

"""
    ppl_data_from_spec(spec; residualise=true) -> NamedTuple

Build RxInfer data from `prepare_for_rxinfer` output. By default, an intercept and any
confounders are partialled out in Julia; the GraphPPL head estimates `τ` on residualised `(y, x)`.
"""
function ppl_data_from_spec(spec; residualise::Bool=true)
    data = spec.data
    data === nothing && error("No data attached. Pass `data=` to prepare_for_rxinfer.")
    y = _column(data, spec.outcome)
    x = _column(data, spec.treatment)
    n = length(y)
    conf_cols = [_column(data, c) for c in spec.confounders]
    if residualise
        y, x = residualise_backdoor(y, x, conf_cols)
    end
    return (y=y, x=x, n_conf=length(conf_cols), n_obs=n)
end

# Conjugate Gaussian head for residualised (Y, X) — matches RxInfer's supported factorisation.
@model function backdoor_gaussian_ate(y, x, n_obs)
    τ ~ Normal(mean=0.0, var=10.0)
    for i in 1:n_obs
        y[i] ~ Normal(mean=τ * x[i], var=1.0)
    end
end

"""
    backdoor_graphppl_model(; n_conf=0)

Return the GraphPPL model generator for the backdoor Gaussian ATE head on
(possibly residualised) outcome and treatment vectors.
"""
backdoor_graphppl_model(; n_conf::Int=0) = backdoor_gaussian_ate()

"""
    infer_backdoor_effect(
        g, data, X, Y;
        node_names=nothing,
        iterations=25,
        showprogress=false,
        warn_not_identifiable=true,
        kwargs...
    ) -> BackdoorInferenceResult

Identify a backdoor adjustment set with CausalDynamics, partial out confounders (Frisch–Waugh),
fit a conjugate GraphPPL Gaussian head on residualised `(y, x)`, and run RxInfer VI for `τ`.

Requires `using RxInfer` (loads this extension).

# Arguments
- `g`: `DiGraph` or `CausalGraph`
- `data`: `DataFrame` or `NamedTuple` with treatment, outcome, and confounder columns
- `X`, `Y`: Treatment and outcome node indices
- `node_names`: Optional `Dict{Int,Symbol}` for column names
- `iterations`: RxInfer VI iterations
- `warn_not_identifiable`: Warn when no backdoor set is found

# Example

```julia
using CausalDynamics, RxInfer, Graphs, DataFrames, Random

g = DiGraph(3)
add_edge!(g, 1, 2)
add_edge!(g, 1, 3)
add_edge!(g, 2, 3)
names = Dict(1 => :Z, 2 => :X, 3 => :Y)
data = DataFrame(Z=randn(100), X=randn(100), Y=randn(100))

result = infer_backdoor_effect(g, data, 2, 3; node_names=names)
result.τ_mean   # or posterior_mean_τ(result.τ_posterior)
```
"""
function infer_backdoor_effect(
    g::AbstractGraph,
    data,
    X::Int,
    Y::Int;
    node_names=nothing,
    iterations::Int=25,
    showprogress::Bool=false,
    warn_not_identifiable::Bool=true,
    kwargs...,
)
    spec = prepare_for_rxinfer(g, X, Y; node_names=node_names, data=data)
    if warn_not_identifiable && !spec.is_identifiable
        @warn "No backdoor adjustment set found for $(spec.treatment) → $(spec.outcome). " *
              "Proceeding with empty adjustment; effect may be biased."
    end
    ppl_data = ppl_data_from_spec(spec; residualise=true)
    n_obs = ppl_data.n_obs
    model = backdoor_gaussian_ate(n_obs=n_obs)
    infer_data = (y=ppl_data.y, x=ppl_data.x)
    raw = infer(;
        model=model,
        data=infer_data,
        iterations=iterations,
        showprogress=showprogress,
        returnvars=(τ=KeepLast(),),
        kwargs...,
    )
    τ_posterior = raw.posteriors[:τ]
    τ_mean = posterior_mean_τ(τ_posterior)
    return BackdoorInferenceResult(
        spec.treatment,
        spec.outcome,
        spec.confounders,
        spec.is_identifiable,
        τ_posterior,
        τ_mean,
        ppl_data.n_obs,
        raw,
    )
end

function infer_backdoor_effect(g::CausalGraph, data, X::Int, Y::Int; node_names=nothing, kwargs...)
    names = CausalDynamics._resolve_node_names(g, node_names)
    return infer_backdoor_effect(g.graph, data, X, Y; node_names=names, kwargs...)
end

function infer_backdoor_effect(g::CausalGraph, X::Int, Y::Int; node_names=nothing, kwargs...)
    data = CausalDynamics.get_data(g)
    data === nothing && error("CausalGraph has no attached data. Pass `data` explicitly.")
    names = CausalDynamics._resolve_node_names(g, node_names)
    return infer_backdoor_effect(g.graph, data, X, Y; node_names=names, kwargs...)
end

function infer_backdoor_effect(
    g::AbstractGraph,
    data,
    X::Symbol,
    Y::Symbol;
    node_names=nothing,
    kwargs...,
)
    names = CausalDynamics._resolve_node_names(g, node_names)
    xi = CausalDynamics._node_index(g, X, names)
    yi = CausalDynamics._node_index(g, Y, names)
    base_graph = g isa CausalGraph ? g.graph : g
    return infer_backdoor_effect(base_graph, data, xi, yi; node_names=names, kwargs...)
end

function infer_backdoor_effect(g::CausalGraph, X::Symbol, Y::Symbol; node_names=nothing, kwargs...)
    data = CausalDynamics.get_data(g)
    data === nothing && error("CausalGraph has no attached data. Pass `data` explicitly.")
    return infer_backdoor_effect(g, data, X, Y; node_names=node_names, kwargs...)
end

function infer_backdoor_effect(
    scm::CausalDynamics.GraphSCM,
    data,
    X::Symbol,
    Y::Symbol;
    kwargs...,
)
    names = Dict(i => name for (i, name) in enumerate(scm.names))
    return infer_backdoor_effect(scm.graph, data, X, Y; node_names=names, kwargs...)
end

end # module
