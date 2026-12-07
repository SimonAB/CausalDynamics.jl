# RxInfer and GraphPPL integration

`CausalDynamics.jl` handles **identification** (backdoor adjustment sets,
`prepare_for_rxinfer`). **GraphPPL.jl** specifies the observational generative
head; **RxInfer.jl** runs variational message-passing inference.

The same optional extension (`CausalDynamicsRxInfer`) also provides state-space
filtering and smoothing:

- **[Exact linear Gaussian states](linear_bayesian_states.md)** — exact RxInfer / analytic Kalman–RTS filtering, smoothing, continuation, and trajectory covariance (`infer_linear_state_space`, `update_state_posterior`, `state_crosscovariance`, `trajectory_covariance`).
- **[Known-noise nonlinear states](nonlinear_states.md)** — experimental scalar EKF/ERTS surrogate smoothing and timed continuation (`infer_nonlinear_state_space`).
- **[Nonlinear bistable state-space inference](#nonlinear-bistable-state-space-inference-experimental)** — experimental Delta-factor benchmark (`infer_bistable_state_space`).

Load the extension first:

```julia
using CausalDynamics
using RxInfer, GraphPPL, DataFrames   # activates CausalDynamicsRxInfer
```

## Workflow (backdoor variational inference)

1. Build a DAG and attach tabular data (`DataFrame` or `NamedTuple`).
2. `prepare_for_rxinfer(g, X, Y; node_names=...)` — confounders and identifiability flag.
3. `infer_backdoor_effect(g, data, X, Y; ...)` — Frisch–Waugh partialing in Julia, then a conjugate GraphPPL head and variational inference for `τ`.

Confounders in the identified adjustment set are **partialled out** of outcome
and treatment (`residualise_backdoor`) so the RxInfer head is a single conjugate
slope `τ` on residualised `(y, x)`. A full multi-coefficient GraphPPL regression
with latent `β` vectors is reserved for a later release (non-conjugate without
custom initialisation).

**Hierarchical Bayesian heads** (random intercepts / partial pooling on
residualised ATE) belong in **application** GraphPPL models or optional demos —
not in `CausalDynamics` core and not as a substitute for [`identify`](@ref) or
`CausalTargeted` MSM / LMTP. Generative nesting uses [`RandomEffectSpec`](@ref) /
[`simulate_hierarchical_intercept_ate`](@ref); see
[Hierarchical / nested units](hierarchy.md).

```julia
using CausalDynamics, DAGMakie, RxInfer, GraphPPL, DataFrames, Random

model = @dag begin
    Z → X → Y
    Z → Y
    exposure = X
    outcome = Y
end
(; graph, id_to_idx) = derive_graph(model)
names = Dict(idx => Symbol(id.value) for (id, idx) in id_to_idx)
data = DataFrame(Z = randn(100), X = randn(100), Y = randn(100))

result = infer_backdoor_effect(
    graph, data, id_to_idx[NodeID("X")], id_to_idx[NodeID("Y")];
    node_names = names,
)
result.τ_mean   # posterior mean; do not use Statistics.mean(result.τ_posterior)
```

See `examples/rxinfer_backdoor.jl` in the package root.

## State-space inference

For known linear Gaussian transitions and observations (including missing
observations and rank-deficient observation matrices), start with
[Exact linear Gaussian states](linear_bayesian_states.md). For scalar nonlinear
transitions with known noise variances and linear observations, see
[Known-noise nonlinear states](nonlinear_states.md).

## Nonlinear bistable state-space inference (experimental)

The extension also provides `infer_bistable_state_space`, an experimental
nonlinear state-space model for the CDCS bistable benchmark. Its transition is
represented as a GraphPPL Delta factor:

```julia
μ[t] ~ bistable_transition(x[t], a[t], c[t], r[t], Δt) where {
    algorithm = Linearization()
}
```

This is the RxInfer 6 notation. The extension selects the same linearisation
through `meta` on RxInfer 4 and 5, so callers use the same package API across
these versions. See the [RxInfer migration guide](https://github.com/ReactiveBayes/RxInfer.jl/blob/main/docs/src/manuals/migration/v5-to-v6.md).

RxInfer therefore performs Gaussian variational message passing with local
linearisation of the cubic drift; this is a nonlinear factor rather than a
pre-filtered observed proxy. The result exposes posterior state means and
variances through `state_means` and `state_variances`.

```julia
result = infer_bistable_state_space(y, a, c, r; iterations = 20)
result.state_means
result.state_variances
```

The method estimates latent states conditional on declared transition and noise
parameters. It does not by itself identify interventions, learn regime
mechanisms, or establish causal validity. Compare its posterior predictive and
interventional rollouts with the particle-filter reference before making policy
claims.

### Choosing an inference backend

Use the RxInfer backend when the transition and observation factors admit a
smooth local linearisation and fast repeated posterior updates matter. Use the
Laplace or assumed-density filter for a lightweight baseline, particle filtering
when the posterior is strongly non-Gaussian or multimodal, and Turing/NUTS when
joint parameter uncertainty or a richer likelihood is the primary target. The
certificate returned by `infer_bistable_state_space` records the backend,
factor type, linearisation method, and numerical settings so these choices
remain auditable.

## API

| Function | Role |
|----------|------|
| `has_rxinfer()` | Extension loaded? |
| `prepare_for_rxinfer` | Identification bridge (always available) |
| `residualise_backdoor` | Frisch–Waugh partialing of `(y, x)` on confounders |
| `backdoor_graphppl_model` | GraphPPL `@model` generator (`backdoor_gaussian_ate`) |
| `ppl_data_from_spec` | Tabular → residualised RxInfer data tuple |
| `infer_backdoor_effect` | Full identify + partial + infer pipeline |
| `posterior_mean_τ` | Scalar mean from `τ_posterior` marginals |
| `infer_linear_state_space` | Exact linear Gaussian filtering and smoothing ([guide](linear_bayesian_states.md)) |
| `infer_nonlinear_state_space` | Experimental scalar EKF/ERTS surrogate smoothing ([guide](nonlinear_states.md)) |
| `update_state_posterior` | Incremental filtering/smoothing continuation from new observations |
| `state_crosscovariance` | Smoothing cross-covariance between two state occasions |
| `trajectory_covariance` | Joint smoothing covariance in time-major order |
| `infer_bistable_state_space` | Experimental Delta-factor bistable state-space benchmark |

Docstrings live on the [Integrations API](api/integration.md) page.

## Dependencies

Optional weak dependencies: `GraphPPL`, `RxInfer`, `DataFrames`. They are
**not** required for core `CausalDynamics`.

On Julia 1.13, `CausalTargeted` + `CausalDynamics` resolve with RxInfer 4, 5,
and 6 under the package compat bounds; the CDCS book environment has resolved
and tested RxInfer 6. Julia 1.12 remains supported by the package compat bounds.
**PrettyTables** enters only transitively (via `DataFrames` / MLJ) at **2.x**,
matching RxInfer’s weak `PrettyTablesExt`. Neither owned package pins
PrettyTables.

The CDCS book environment lists `RxInfer` explicitly and is the reference
unified stack for stress notebooks
([CausalTargeted stress validation](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/src/stress_validation.md)).

If `Pkg.resolve()` fails in an older or heavily pinned application environment,
check for stale `Manifest.toml` pins (such as `PrettyTables` 1.x) or cap
`Graphs` at `1.13` if RxInfer 5.x clashes with `DataStructures` 0.19.

## Further reading

- [Exact linear Gaussian states](linear_bayesian_states.md)
- [Known-noise nonlinear states](nonlinear_states.md)
- [Integrations API](api/integration.md)
- [Integration overview](integration.md)
- [RxInfer docs](https://docs.rxinfer.com/stable/)
- [GraphPPL docs](https://reactivebayes.github.io/GraphPPL.jl/stable/)
