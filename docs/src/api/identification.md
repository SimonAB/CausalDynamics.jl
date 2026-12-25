# Identification Algorithms

```@meta
CurrentModule = CausalDynamics
```

CausalDynamics tests separation by [Bayes-ball](https://arxiv.org/abs/1301.7412).
It searches a DAG directly, including a temporally unrolled DAG. For a single
backdoor set, the search removes redundant parents of the exposure.
For frontdoor adjustment it repeatedly discards candidates with open
backdoor paths, then checks interception of all directed paths. The repeated
passes can cost more than the linear-time algorithm cited below.
The full enumeration routines prune infeasible branches and can return
exponentially many sets. A minimal set need not be unique.
The graphical criteria originate with [Pearl (1995)](https://doi.org/10.1093/biomet/82.4.669).
The backdoor routines draw on the search framework of
[van der Zander, Liśkiewicz & Textor (2019)](https://doi.org/10.1016/j.artint.2018.12.006).
For an alternative frontdoor algorithm see
[Wienöbst, van der Zander & Liśkiewicz (2024)](https://doi.org/10.1609/aaai.v38i18.30043).
See [References](../references.md) for full citations and open copies.

For singleton mediators, prefer [`find_frontdoor_mediators`](@ref) over
[`list_frontdoor_adjustment_sets`](@ref): the latter can materialise exponentially
many sets on dense graphs.

## Queries and certificates

### Total-effect queries on a static DAG

`identify(g, TotalEffectQuery(treatment, outcome); node_names=nothing,
missingness=nothing)` searches for a backdoor adjustment set. The query takes
the treatment first and the outcome second. Use two `Int` vertex indices in
`1:nv(g)` or two `Symbol` labels. Encode your proposed causal structure in a
directed acyclic graph, such as a `Graphs.SimpleDiGraph`.
Additional strategies, such as frontdoor identification, have separate entry
points on this page.

| Keyword | Accepted values and effect |
| :-- | :-- |
| `node_names` | A vector in vertex order with one name per vertex, or a dictionary from integer vertices to names. Names are converted to `Symbol`. Pass unique names covering every vertex. Graph metadata is unused for label resolution. |
| `missingness` | `nothing` or a [`MissingnessSpec`](@ref). When supplied, it produces a separate certificate in `result.missingness`. The backdoor search and its status are unchanged. |

With `node_names=nothing`, integer queries return adjustment indices in
ascending vertex order. With names supplied, integer and symbol queries
both return symbols in that same vertex order. A partial name map drops
unnamed members from the returned vector without altering the search or
its status. Supply a complete map even if the query names only two nodes.

### Reading a backdoor certificate

[`backdoor_adjustment_set`](@ref) takes integer vertices and returns one
inclusion-minimal set, meaning that no proper subset of the returned set
satisfies the criterion. Multiple minimal sets may exist. The search
excludes the treatment, outcome and treatment descendants. It treats every
remaining graph vertex as eligible, including vertices that represent
unmeasured variables. Verify that the returned adjustment variables are
available in the intended data and that the intervention contrast has
adequate support.

| Search outcome | `backdoor_adjustment_set` | `identify` result |
| :-- | :-- | :-- |
| Adjustment variables required | Nonempty `Set{Int}` | `identifiable == true`, `identification_status == :identified`, and `adjustment` lists the selected vertices with complete labelling |
| No adjustment variables required | Empty `Set{Int}` | `identifiable == true`, `identification_status == :identified`, and `adjustment` is empty |
| Search finds no backdoor set | `nothing` | `identifiable == false`, `identification_status == :not_identified_by_procedure`, and `adjustment` is empty |

Read the status alongside `adjustment`. A negative search result answers
only the backdoor question. The returned strategy is always `:backdoor`,
and `assumptions` records `:no_unmeasured_confounding` and `:correct_graph`
as assumptions. The `graph_hash` records the vertex count and directed edge
set. Record the vertex labels and observation assumptions separately for
reproducibility.

For example, consider a graph with only ``Y \rightarrow A``. Querying the
effect of ``A`` on ``Y`` gives an unsuccessful backdoor search because there
is a direct edge into ``A`` from the outcome. The same graph implies zero
effect of ``A`` on ``Y`` by the absence of a directed causal path.

```@example adjustment-status
using CausalDynamics, Graphs

g = DiGraph(2)
add_edge!(g, 2, 1) # Y → A
names = [:A, :Y]
effect_of_a = identify(g, TotalEffectQuery(:A, :Y); node_names = names)
effect_of_y = identify(g, TotalEffectQuery(:Y, :A); node_names = names)

@assert isempty(effect_of_a.adjustment) && isempty(effect_of_y.adjustment)
@assert effect_of_a.identification_status == :not_identified_by_procedure
@assert effect_of_y.identification_status == :identified
(effect_of_a.identification_status, effect_of_y.identification_status)
```

An undirected or cyclic graph, an out-of-range index, or an unknown
symbol in a supplied name map raises `ArgumentError`. A symbol query with
no name map raises `MethodError`. These input errors occur before a
certificate is returned.

Use [`identification_report`](@ref) to inspect enumerated backdoor sets.
Its `minimal` column marks the particular set chosen by
`backdoor_adjustment_set`. Other enumerated sets may also be
inclusion-minimal. See the [adjustment guide](../adjustment.md) for the
identification argument and the [worked tutorial](../tutorial-adjustment.md)
for an example of interpreting the certificate.

On a [`CausalGraph`](@ref) with bidirected `↔` edges added via
[`add_bidirected_edge!`](@ref), `identify(cg, ...)` automatically routes to
[`shpitser_pearl_id`](@ref) instead of backdoor search. For temporal models,
[`certify_selection`](@ref) and [`find_selection_adjustment`](@ref) also
dispatch directly on [`TemporalUnrolling`](@ref), resolving `(Symbol, Int)`
tuples, `Symbol` labels, `SelectionSpec`, and `MissingnessSpec` (in
`certify_selection`).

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
SelectionSpec
SelectionCertificate
certify_selection
find_selection_adjustment
AbstractCausalCertificate
is_certified
pch_level
stratum_role
certificate_status
certificate_assumptions
audit_certificate_chain
graph_fingerprint
identification_report
temporal_adjustment_columns
adjustment_columns
query_panel_columns
OutcomeKind
NodeOutcomeSpec
identification_support
```

## Panel bridge and support

CausalDynamics owns structural identification and supplies the wide-panel column
mapping and empirical support facts consumed by downstream planners. Use
`CausalTargeted.plan_targeted_estimation` and `CausalTargeted.plan_session_estimation`
to construct an `EstimationPlan` and pass it to `CausalTargeted.run_estimation_plan`.
See the [CausalTargeted API overview](https://simonab.github.io/CausalTargeted.jl/dev/api/).

```@docs
session_slice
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
