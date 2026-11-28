# Integration API

Functions and specs for integrating CausalDynamics.jl with TMLE.jl, RxInfer /
GraphPPL, Associations.jl, SciML / OrdinaryDiffEq, Interventional Embedding
Entropy (IEE), and ODE parent discovery (CausalKinetiX).

## TMLE

```@docs
prepare_for_tmle
estimate_effect
get_tmle_confounders
```

## RxInfer / GraphPPL (optional)

Requires `using RxInfer, GraphPPL, DataFrames` to load the `CausalDynamicsRxInfer` extension.

```@docs
prepare_for_rxinfer
has_rxinfer
infer_backdoor_effect
posterior_mean_τ
backdoor_graphppl_model
ppl_data_from_spec
residualise_backdoor
prepare_for_turing
get_data_for_ppl
```

## State-space inference (RxInfer)

Requires `using RxInfer, GraphPPL, DataFrames` to load the
`CausalDynamicsRxInfer` extension. See [Exact linear Gaussian states](../linear_bayesian_states.md),
[Known-noise nonlinear states](../nonlinear_states.md), and
[RxInfer & state-space](../RXINFER_INTEGRATION.md) for modelling assumptions
and validation notes.

```@docs
infer_linear_state_space
update_state_posterior
state_crosscovariance
trajectory_covariance
infer_nonlinear_state_space
infer_bistable_state_space
```

## Associations.jl (optional)

Requires `using Associations` to load the `CausalDynamicsAssociationsExt` extension.

```@docs
has_associations
prepare_from_discovery
cpdag_to_dag
oce_parents_to_temporal_spec
digraph_with_names
infer_pc_graph
infer_pc_digraph
infer_oce_parents
infer_oce_temporal_spec
discover_and_prepare
DiscoveryGraphMetadata
delay_embed_cause
delay_embed_effect
```

## SciML / OrdinaryDiffEq (optional)

Requires `using OrdinaryDiffEq` to load `CausalDynamicsSciMLExt` for `solve_cdm`.
The types and façade functions below are always exported from core.

```@docs
AbstractCausalIntervention
AbstractContinuousIntervention
ContinuousCDMSpec
continuous_cdm_graph
state_index_map
with_parents
ranked_variables_to_parents
has_sciml
has_sciml_sensitivity
has_data_interpolations
ode_problem_cdm
solve_cdm
terminal_state
state_series
ContinuousEffectFunctional
evaluate_functional
interventional_rhs
intervention_callback
apply_initial_conditions!
continuous_interventions
ContinuousInterventionSet
DoPin
DoInitialCondition
DoForce
DoRhs
do_pin
do_ic
do_force
do_rhs
forward_sensitivity_cdm
```

## Interventional Embedding Entropy (IEE)

Julia port of the smsxiaomayi/IEE reference algorithm (Shi et al.). Prefer
`mi = :auto` (Associations KSG1 when loaded); use `:reference` for MATLAB
concordance.

```@docs
interventional_embedding_entropy
iee_score_matrix
iee_to_temporal_spec
infer_iee_temporal_spec
```

## ODE parent discovery

Leave-one-environment ranking for continuous-CDM parent sets (CausalKinetiX
reference method). Load `DataInterpolations` for cubic-spline derivatives.

```@docs
ODEParentRanking
infer_ode_parents
score_ode_parent_sets
aggregate_parent_inclusion
ode_parent_ranking_to_continuous_spec
candidate_parent_sets
finite_difference_derivative
```
