# Identification Algorithms

```@meta
CurrentModule = CausalDynamics
```

Backdoor and frontdoor adjustment criteria delegate to
[CausalInference.jl](https://github.com/mschauer/CausalInference.jl) `gensearch`.
Backdoor listing implements the complete adjustment framework of van der Zander,
Liśkiewicz, and Textor (2019, [arXiv:1803.00116](https://arxiv.org/abs/1803.00116));
frontdoor find/min/list implements the linear-time criterion of Wienöbst, van der
Zander, and Liśkiewicz (2024, [arXiv:2211.16468](https://arxiv.org/abs/2211.16468)).
Typed `identify` / `CausalQuery` follow Pearl (2009) and Shpitser & Pearl (2006).
See [References](../references.md#adjustment-set-algorithms-causalinference--gensearch).

For singleton mediators, prefer [`find_frontdoor_mediators`](@ref) over
[`list_frontdoor_adjustment_sets`](@ref): the latter can materialise exponentially
many sets on dense graphs.

## Queries and certificates

```@docs
CausalQuery
TotalEffectQuery
MediationQuery
TemporalEffectQuery
InterventionalPolicyQuery
TransportQuery
identify
IdentificationResult
IdentificationError
MissingnessSpec
MissingnessCertificate
certify_missingness
graph_fingerprint
identification_report
temporal_adjustment_columns
adjustment_columns
query_panel_columns
OutcomeKind
NodeOutcomeSpec
identification_support
```

## Panel planning and compatibility

CausalDynamics owns structural identification and supplies the panel columns
and empirical support used in estimator planning. For new analyses, use
`CausalTargeted.plan_targeted_estimation` and pass the returned plan to
`CausalTargeted.run_estimation_plan`. The runner also accepts plans from the
legacy CausalDynamics entry points below. See the [CausalTargeted API overview](https://simonab.github.io/CausalTargeted.jl/dev/api/).

```@docs
EstimationPlan
plan_targeted_estimation
plan_session_estimation(::TemporalUnrolling, ::TemporalEffectQuery, ::Integer, ::Any)
session_slice
```

The functions below form the qualified implementation interface used by
CausalTargeted.

```@docs
CausalDynamics.resolve_panel_query
CausalDynamics.panel_query_support
```

## Adjustment and instruments

```@docs
backdoor_adjustment_set
is_backdoor_adjustable
frontdoor_adjustment_set
find_frontdoor_adjustment_set
find_min_frontdoor_adjustment_set
list_frontdoor_adjustment_sets
find_frontdoor_mediators
find_path_mediators
find_minimal_mediator_sets
MinimalMediatorSets
intercepts_all_directed_paths
find_instruments
is_valid_instrument
find_all_adjustment_sets
CausalDynamics.is_valid_adjustment_set
minimal_adjustment_set
```

## Boosted control functions

The reference implementation of boosted control functions fits the linear
SIMDG/control-function construction described by Gnecco et al. (2026). It is
intended for prediction under shifts induced by exogenous variables, not as a
replacement for graph-based causal effect identification.

```@docs
BoostedControlFunctionFit
boosted_control_function
predict
```

## Column resolvers

Map graph node labels to data columns after identification.

```@docs
ColumnResolver
IdentityColumnResolver
DictColumnResolver
resolve_columns
resolve_identification_columns
```
