# Changelog

All notable changes to CausalDynamics.jl will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.10.10] - 2026-12-30

### Changed

- Bind `treatment::Union{Nothing, Symbol}` and `outcome::Union{Nothing, Symbol}` onto `SelectionCertificate` (populated by `certify_selection`, with a backward-compatible 6-argument constructor) so downstream planners verify query agreement before estimation.

## [0.10.9] - 2026-12-30

- Support GraphPPL 5 with RxInfer 6.4 alongside the earlier GraphPPL 4 integration.
- Use m-separation for mixed graphs and expand bidirected confounding before selection surgery. Propagate reachability in reverse topological order.
- Retain the estimator's centring convention for joint influences. Distinguish trajectory batches and replay visit-specific seeds across intervention arms.

## [0.10.8] - 2026-12-26

### Added

- Generic counterfactual trajectory rollout bridge (`src/cdm/trajectory_rollout.jl`): `CounterfactualTrajectoryRollout` and `simulate_counterfactual_trajectories`, rolling fitted or parametric transition models forward over discrete steps ``k = 0, \dots, T`` under shared parameter and exogenous draws across interventions, returning `JointUncertainty` trajectories (with retained `:draws` rows and shared `context.pairing`) and cross-arm contrasts (#39).

## [0.10.7] - 2026-12-25

### Added

- Sparse-matrix DAG reduction operators (`src/graphs/reduction.jl`): `latent_project` (Verma–Pearl latent projection onto kept nodes or a query keep set), `query_keep_set`, `contract_groups` (quotient contraction with mutual feedback and cycle detection, plus `allow_cycles`), and visual-only `transitive_reduction`, with `CausalGraph` and `TemporalUnrolling` support.
- `CausalDynamicsDAGMakieExt` reduction plotting dispatch (`_dagplot_reduced` / `DAGMakie.dagplot_reduced` when defined in `DAGMakie`) rendering projected or contracted mixed graphs with an explicit visual-only subtitle warning when `transitive_reduction = true`.

## [0.10.6] - 2026-12-25

### Added

- `certify_selection` and `find_selection_adjustment` dispatch on `TemporalUnrolling`, resolving `(Symbol, Int)` tuples, `Symbol` node labels, `SelectionSpec`, and `MissingnessSpec` (in `certify_selection`).
- Native bidirected `↔` edge support on `CausalGraph` via `add_bidirected_edge!` and `bidirected_edges`, with automatic Shpitser–Pearl `ID` routing in `identify(::CausalGraph, ...)`.
- `:mc` alias for `:monte_carlo` in `propagate_uncertainty`.

## [0.10.5] - 2026-12-23

### Fixed

- Name-first methods on a DAGMakie `DAGState` no longer ignore bidirected (`↔`) arcs or the `latent` role. Previously `identify` could report a confounded effect as identified, or propose adjusting for a latent variable. Total effects now use a measured backdoor set or the Shpitser–Pearl ID algorithm; adjustment, selection and missingness checks exclude latent variables. Routes that cannot represent unmeasured variables (including mediation and transport queries, `infer_backdoor_effect`, and some figures) now throw `ArgumentError`, as do states with undirected edges.

## [0.10.4] - 2026-12-23

### Added

- Extended `propagate_uncertainty` with `:second_order` (Hessian curvature correction), `:unscented` (scaled sigma-point transform), `:quadrature` (tensor-product Gauss–Hermite with `max_dim` guard), and budgeted `:monte_carlo` (`relative_mcse`, `abs_tol`, `max_draws`, `stopping_criterion_met`, and `budget_exhausted` diagnostics).
- Added content-addressed caching and transitive descendant invalidation via `uncertainty_cache_key`, `UncertaintyCache`, `cache_get!`, and `invalidate!`, documented in `docs/src/variance.md`.

## [0.10.3] - 2026-12-22

### Added

- Joint covariance and labelled contrasts for analytical results, paired bootstrap replicates, unscaled influence contributions and equal-weight draws. The variance guide distinguishes sampling, posterior, predictive and Monte Carlo variation.

## [0.10.2] - 2026-12-16

### Added

- Semi-Markovian identification via the Shpitser–Pearl `ID` algorithm (`shpitser_pearl_id`, `is_identifiable`, `identify_formula`) with c-component factorisation and hedge witnesses.
- `FrontdoorQuery`, conditional `InstrumentalVariableQuery`, and `ProximalQuery` identification routes wired into `identify`, alongside Bareinboim–Pearl $S$-admissibility transport certification (`certify_transport`) and polynomial selection separator search.
- Stochastic L3 abduction for noisy observations (`abduct_linear_gaussian` via Carter–Kohn FFBS and `abduct_nonlinear_smc` via FFBSi), multivariate nonlinear UKF filtering/smoothing (`ukf_filter_smooth`), and practical identifiability diagnostics (`fisher_information_sensitivity`, `profile_likelihood_grid`).
- Role-coded `plot_identification_result` and `dagplot_hierarchical` support in `CausalDynamicsDAGMakieExt`.
- New Documenter guides for hidden causes (`docs/src/hidden-causes.md`) and noisy dynamics (`docs/src/noisy-dynamics.md`).

### Changed

- Reduced allocations in Fisher information sensitivity and Boolean identification checks.

## [0.10.1] - 2026-12-15

### Changed

- Widen `[weakdeps]` compat bounds for `SciMLBase` (`"2.155, 3"`) and `JumpProcesses` (`"9.29, 10"`).
- Add primary scholarly citations to identification and discovery docstrings.

## [0.10.0] - 2026-12-14

### Added

- Experimental nonlinear path mechanisms, history and jump simulation, common-input replay and optional SciML problems.
- Path marginalisation, interval and sampled views, direct σ-separation and independent acyclification.
- Conditional path-level rule checks, bounded formula search and independent replay with explicit assumptions.

## [0.9.1] - 2026-12-12

### Added

- Compare process, split and visit graphs for linear diffusions with `diffusion_graphs`.
- Compute exact linear Gaussian transitions, including piecewise inputs, initial resets and constant path interventions, and compose successive windows.

## [0.9.0] - 2026-12-12

### Added

- Identify temporal effects directly from lag templates via
  `identify(::TemporalDAGSpec, ::TemporalEffectQuery; horizon)` and
  `temporal_backdoor_adjustment_nodes(spec, query; horizon)`. Restrict
  backdoor search to the endpoints and their ancestors and stream graph
  fingerprints.
- Native Bayes-ball and backdoor and frontdoor searches on Graphs.jl DAGs.
  Add `m_separated` for directed mixed graphs with bidirected edges.
  CausalInference now runs separately for differential testing.

### Changed

- Require Julia 1.13 and RxInfer 6 for the optional RxInfer extension.
- Drop CausalInference as a hard dependency; core identification uses
  Graphs.jl only.

- Experimental scalar known-noise nonlinear state filtering/smoothing,
  joint covariance for one local Gaussian surrogate, and timed continuation.
  The affine limit has an independent Gaussian oracle; nonlinear approximation
  errors use a separately refined grid reference.
- Stress validation sweeps sine amplitude against the independent grid
  reference, alongside missing observations and the retained two-well failure
  case, and records where the local Gaussian surrogate stays reliable.

## [0.8.3] - 2026-12-08

### Added

- **Name-first `infer_backdoor_effect` dispatch:** added `Symbol`,
  `CausalGraph`, `GraphSCM` (`@scm`), and `DAGMakie.DAGState` (`@dag`) methods
  for `infer_backdoor_effect` across `CausalDynamicsRxInfer` and
  `CausalDynamicsDAGMakieExt`.

## [0.8.2] - 2026-12-07

### Added

- **Name-first dispatch for `CausalGraph`, `GraphSCM` (`@scm`), and
  `DAGMakie.DAGState` (`@dag`):** `identify` (including 1-arg
  `identify(::DAGState)` and `TransportQuery`), `certify_selection`,
  `find_selection_adjustment`, `certify_missingness`, `find_path_mediators`,
  and `find_minimal_mediator_sets` now accept named graphs directly without
  manual integer `DiGraph` / `node_names` maps.
- Modernised doc examples across `orientation.md`, `getting-started.md`,
  `examples.md`, `missingness.md`, and integration guides to `@dag` / `@scm`.

## [0.8.1] - 2026-12-07

### Added

- **Uniform certificate trait layer (`AbstractCausalCertificate`):**
  `IdentificationResult`, `MissingnessCertificate`, `SelectionCertificate`,
  `RepresentationCertificate`, and `ConstraintCertificate` now subtype
  `AbstractCausalCertificate` with non-breaking traits (`is_certified`,
  `pch_level`, `stratum_role`, `certificate_status`, `certificate_assumptions`)
  and `audit_certificate_chain`.
- **Strata-organised docs:** added `docs/src/api.md` grouped under Structural,
  Dynamical, and Observable bridges & integrations, plus `Role in the CDCS
  strata` orientation scaffolding in `docs/src/orientation.md`.

## [0.8.0] - 2026-12-07

### Added

- **Selection-node recoverability (`SelectionSpec`, `SelectionCertificate`,
  `certify_selection`, `find_selection_adjustment`):** graphical selection-bias
  recoverability checks and adjustment-set search under explicit selection
  mechanisms.
- **Irregular-transition panel bridge (`TransitionPanelSpec`,
  `build_transition_rows`, `transition_adjustment_columns`):** constructs
  transition-level rows for irregularly spaced longitudinal panels and maps
  adjustment sets to transition columns.
- **Observed temporal windows & baseline/transition edges (#33):**
  `TemporalDAGSpec` supports `baseline_edges` and `transition_edges`, and
  `unroll_temporal_dag` supports explicit observed windows (`start_time`,
  `times`) while preserving `FromOnsetSupport` single nodes and surfacing
  causally relevant `unmeasured_prebaseline` states on `TemporalUnrolling`.

## [0.7.1] - 2026-12-06

### Changed

- `@scm` compiles structural equations as caller-scope closures at macro-expansion
  time (removing runtime `Core.eval` and `Base.invokelatest`), supporting local
  variables/functions, dot-calls (`sin.(X)`), keyword arguments, and local bindings.
- `simulate_scm` and `DataFrames.rand(scm, n)` precompute topological order and
  parent lists once per batch, use small-arity node evaluation, and populate typed
  `DataFrame` columns directly.
- Unified `intervene` across `Do`, `Pair`, `DoIntervention`, and typed
  interventions with single-copy multi-target surgery and multiple-dispatch node
  resolution; removed duplicated helpers and redundant `derive_graph` calls in
  `CausalDynamicsDAGMakieExt`.

## [0.7.0] - 2026-12-05

### Added

- Pearl-style `@scm` authoring and a shared named intervention token `Do`
  (`intervene(scm, Do(:X => x))`, named `d_separated` / `backdoor_adjustment_set`,
  `rand(scm, n)` via the DataFrames extension, named `compute_counterfactual`).
  Integer-indexed `GraphSCM` / `do_intervention` remain the low-level path.
- CausalDynamics↔DAGMakie extension helpers for `Do` plot comparisons,
  GraphSCM/DAGState Symbol queries, and Quarto-friendly `dagfigure_*` wiring.

### Fixed

- `simulate_scm` calls structural equations via `invokelatest` so `@scm`-compiled
  functions work in the same world age (scripts that sample immediately).

### Changed

- Widened `DAGMakie` compat to include `0.4`.

## [0.6.0] - 2026-12-03

### Breaking

- Retired legacy `EstimationPlan`, `plan_targeted_estimation`, and
  `plan_session_estimation` from `CausalDynamics` (moved to `CausalTargeted`
  `0.6.0`). `CausalDynamics` retains structural panel resolution
  (`CausalDynamics.resolve_panel_query`, `CausalDynamics.panel_query_support`,
  `identification_support`, `session_slice`, `temporal_adjustment_columns`,
  `query_panel_columns`, `OutcomeKind`, `NodeOutcomeSpec`).
- Removed the deprecated `backend` keyword alias from
  `interventional_embedding_entropy` (use `mi`).

### Performance

- Eliminated `Core.Box` in path DFS, switched IV checking to O(V+E) BFS,
  preallocated IEE k-NN buffers, parameterised `interval` on `ReplacePolicy`
  and `ReplaceMechanism`, and added a `PrecompileTools` workload.

### Changed

- Widened `DAGMakie` compat to include `0.3`.

## [0.5.2] - 2026-11-28

### Fixed

- Changed default `skip` in `temporal_adjustment_columns`, `resolve_panel_query`,
  and `plan_targeted_estimation` (`src/identification/panel_bridge.jl`) from
  `[:sex]` to `Symbol[]` so no column is silently omitted by default; added
  regression tests in `test/test_panel_bridge.jl`.
- Replaced silent-pass `try ... catch` blocks in `test/test_best_practices.jl`
  with explicit `@test_throws` and surgery assertions.
- Untracked `Manifest.toml` from git (already listed in `.gitignore`).
- Removed duplicate exports of `certificate_dict` and `AbstractIntervention`,
  completed standalone docstrings and Documenter API `@docs` listings, updated
  RxInfer extension docstrings to specify `using RxInfer, GraphPPL, DataFrames`,
  and aligned British spelling and `BOUNDARIES.md` headings.

### Added

- Added `Aqua.jl` package quality tests (`test/test_aqua.jl`), Julia `1.12` to
  the main CI test matrix, and a `core-only` CI job (`test/run_core_tests.jl`)
  verifying core tests pass with all optional extensions unloaded.
- Updated `.github/workflows/CompatHelper.yml` to `julia-actions/setup-julia@v3`.

## [0.5.1] - 2026-11-13

- Add exact known-parameter linear Gaussian state inference, incremental updates
  and joint trajectory covariance. Complete full-rank observations use RxInfer;
  missing or partially observed states use an explicit analytic Kalman/RTS path.
- Correct extension activation guidance to include GraphPPL and DataFrames.
- Reject initial-prior overrides in continuation calls instead of silently
  discarding them; continuation uses the previous filtering posterior.

## [0.5.0] - 2026-11-08

### Changed

- Preserve semantic fingerprints and identification status when resolving
  graph nodes to data columns.
- Share graph traversal helpers and delegate reachability and cycle detection
  to Graphs.jl. Remove the unused symbolic-utilities placeholder.

- Support RxInfer 6 alongside 4 and 5. Select the nonlinear transition's
  linearisation through `algorithm` on RxInfer 6 and `meta` on earlier versions,
  without using the removed `DeltaMeta` constructor.
- Require DAGMakie 0.1.11 or later for the temporal plotting extension API.
- Unit tests: drop duplicate FromOnset planner clones; expand clarity surface
  for `GlobalSupport`, removed unrolling-free `query_panel_columns`, and
  `unit_level` refusal; assert `(var, nothing)` on single-node ID certificates.
- Slim `test_best_practices` to unique error-message checks; thin frontdoor
  textbook duplicates vs `test_frontdoor_ci.jl`; gate representation stress
  behind `UNIT_STRESS=1`.

### Breaking

- Renamed `enduring_node` → `single_node` (reused temporal node index).
- Removed `unit_level` panel-bridge override and the unrolling-free
  `query_panel_columns(query; …)` entry point. Declare
  `temporal_support = FromOnsetSupport(…)` (or other single-node supports) on
  the DAG instead.
- Unexported experimental `Hypergraph` helpers and constructor-only
  `normalise_*` validators; qualify as `CausalDynamics.…` when needed.

### Added

- Experimental relational grounding from declared schemas and skeletons to
  ordinary directed graphs, with entity-instance-attribute node labels.
- Unit tests for the clarity surface (`test_clarity_surface.jl`):
  `single_node` export diet, refusal of `unit_level=`, and FromOnset vs
  pointwise panel columns.
- Getting-started walk-through for from-onset attributes vs
  `:interval_summary` glyphs (`ReferentSpec` + `dagplot_temporal`).
- Index links to [BOUNDARIES.md](BOUNDARIES.md) and shared design principles.
- **Orthogonal temporal semantics:** typed `TemporalSupport`
  (`PointwiseSupport`, `PointSupport`, `IntervalSupport`, `FromOnsetSupport`,
  `GlobalSupport`), `value_representation`, `ReferentSpec` (carrying
  `identity_criterion` and optional `ontological_character`), `graph_kind`
  (`TimeUnrolledGraph`, `ProcessGraph`, `SemanticGraph`),
  `LaggedEdge.relation_kind`, `causal_projection`, and `semantic_fingerprint`.
  Node multiplicity follows support and graph kind; referent identity never
  collapses nodes and ontology is never inferred from construction.
- **`TemporalNodeSpec` ([#29](https://github.com/SimonAB/CausalDynamics.jl/issues/29)):**
  `TemporalNodeSpec(name; temporal_support, value_representation, referent,
  causal_role)` and `TemporalDAGSpec(; entity, nodes, edges, graph_kind)`; the
  all-pointwise `TemporalDAGSpec(variables, edges)` shorthand is retained.
  `referent_id = :x` is shorthand for `referent = ReferentSpec(:x)`; identity
  and ontology are declared on the referent, not the node. Derived read-only
  properties `onset_time`, `referent_id`, `identity_criterion`,
  `ontological_character`. Unrolling keeps one node per single-support
  variable; panel helpers map such symbols to bare columns without
  `unit_level`. Plotting is `DAGMakie.dagplot_temporal(unrolling)` (extension
  method; CausalDynamics exports no separate binding).
- **Temporal edge provenance:** `temporal_edge_role` / `temporal_edge_records`.
  A declared non-causal `relation_kind` is reported as is; causal-influence
  edges carry a construction label (`:onset_assignment`,
  `:recurrent_influence`, `:pointwise_influence`, `:causal_influence`).
  `causal_projection` keeps every causal edge regardless of support pattern;
  only declared `:constitutive_*`, `:participation`, `:measurement`, … edges
  become constraints.
- **Structural constraint declarations:** `StructuralConstraintSpec` and
  `constraint_certificate` record auditable invariance, feasibility, viability,
  and cross-embodiment claims without adding graph nodes or causal parents.
- **Intervention gates:** `assert_interval_summary_do!`, `assert_feasibility!`,
  and `validate_intervention_semantics` refuse scalar ``do`` on interval
  summaries and wire `:feasibility` constraints into `simulate_panel`.
  Exceptions are licensed only by an `InterventionJustification(kind, targets,
  note; source)` naming the target (macro-intervention kinds
  `:trajectory_generator`, `:admissible_trajectory_distribution`,
  `:certificate_note`; feasibility kind `:physical_justification`).
- **Policy information set ``ℋ_t``:** optional `information_set` on `Policy`,
  derivable from an `ObservationBridge` whose `availability` records when a
  measured quantity enters the decision set (`policy_information_set(policy,
  t)`); rules that read outside ``ℋ_t`` fail loudly.
- **Identification status:** `IdentificationResult.identification_status`
  (`IDENTIFICATION_STATUSES`) refines `identifiable::Bool`; optional
  `semantic_fingerprint`. Temporal `identify` uses the causal projection and
  returns `:unsupported_model_class` for non-time-unrolled `graph_kind`.

### Changed

- `GlobalSupport` documents a no-finite-window clock property only; it is not
  unspecified support and not time invariance of a mechanism.
- `parse_temporal_support(:from_onset)` requires an explicit onset; write
  `FromOnsetSupport(t₀)`. There is no default onset.
- `check_occasion_resolution` → `check_time_resolution` (deprecated alias
  kept); `session_slice(...; rename_session)` replaces `rename_occasion`
  (deprecated). Docstrings no longer use "occasion" for a time index.
- DAGMakie extension passes `onset_times`, `temporal_supports`,
  `value_representations`, and `graph_kind` into `dagplot_temporal`.
- [Terminology](docs/src/terminology.md), [Getting Started](docs/src/getting-started.md),
  [Scope](docs/src/scope.md), and [Time-indexed graphs](docs/src/api/time_graphs.md)
  retargeted to typed `temporal_support` / `value_representation` /
  `ReferentSpec` / `graph_kind`.

### Fixed

- Enduring panel-bridge test checks the confounder `:site` in the adjustment
  set, not the treatment `:pasture`.
- Time-graph Documenter examples import `Graphs` and share the named `@example`
  module so `nv` / `temporal_edge_records` resolve.
- Docstrings for typed interventions, `FiniteLaw`, and `CausalAbstractionSpec`
  so `checkdocs` and `@ref` succeed.
- Declare `Statistics = "1"` in `[compat]` so Julia 1.13 loads the stdlib as a
  real dependency.
- BCF `predict` is no longer exported (call `CausalDynamics.predict`); avoids
  StatsAPI / GLM / Associations name clashes in tests and downstream packages.

## [0.4.6] - 2026-08-30

### Added

- **Missingness in planner ([#26](https://github.com/SimonAB/CausalDynamics.jl/issues/26)):**
  `EstimationPlan` carries `missingness_note`, `capture_conditioned`, and
  `:structural_skip` estimability when the outcome (or hurdle presence) column
  is absent from the panel.

## [0.4.5] - 2026-08-30

### Added

- **Session-slice planner ([#25](https://github.com/SimonAB/CausalDynamics.jl/issues/25)):**
  `plan_session_estimation` and `session_slice` (DataFrames extension) for
  long-capture → single-occasion estimation hand-off.

## [0.4.4] - 2026-08-30

### Added

- **`EstimationPlan.family_outcome` ([#24](https://github.com/SimonAB/CausalDynamics.jl/issues/24)):**
  `OutcomeKind.binary` → `:binomial`; `count_outcome` → `:negbin` / `:poisson`
  (`count_family` kw).

## [0.4.3] - 2026-08-30

### Added

- **`EstimationPlan` empirical support:** `plan_targeted_estimation(...; data=, min_n=)`
  sets `min_complete_n` and `estimability` via [`identification_support`](@ref)
  ([#18](https://github.com/SimonAB/CausalDynamics.jl/issues/18)).
- **`check_occasion_resolution`:** warn when query occasions differ from measured
  occasions in wide panels ([#17](https://github.com/SimonAB/CausalDynamics.jl/issues/17)).

## [0.4.2] - 2026-08-30

### Added

- **Panel bridge:** `temporal_adjustment_columns`, `adjustment_columns`,
  `query_panel_columns`, `EstimationPlan`, and `plan_targeted_estimation` map
  temporal identification certificates to wide-panel column names and a default
  CausalTargeted engine choice ([#15](https://github.com/SimonAB/CausalDynamics.jl/issues/15),
  [#19](https://github.com/SimonAB/CausalDynamics.jl/issues/19)).

- **OutcomeKind planner:** `OutcomeKind`, `NodeOutcomeSpec`, and
  `outcome_specs` on `plan_targeted_estimation` route hurdle nodes to
  `:two_part_discrete_lmtp` with `presence_col` / `intensity_col` for
  CausalTargeted two-part LMTP ([#22](https://github.com/SimonAB/CausalDynamics.jl/issues/22)).

- **Hierarchical nesting (Phase 1–2):** `RandomEffectSpec`, `assign_cluster_ids`,
  `draw_nested_effects`, `add_nested_effects!`, `simulate_hierarchical_panel`,
  and synthetic `simulate_hierarchical_intercept_ate`. Hierarchical DAG unroll
  via `HierarchicalNestingSpec`, `unroll_hierarchical_dag`,
  `hierarchical_node` / `hierarchical_node_names`, and
  `attach_hierarchy_assumptions`. Coverage: `test/test_hierarchy.jl`. Docs:
  [hierarchy.md](docs/src/hierarchy.md). Application MixedModels concordance:
  `examples/hierarchical_mixedmodels_concordance.md`. LMM fitting remains
  deferred (BOUNDARIES). Stress:
  [`docs/stress/hierarchy_stress.qmd`](docs/stress/hierarchy_stress.qmd);
  Documenter [stress_hierarchy.md](docs/src/stress_hierarchy.md); getting-started
  §6 nested units.

- **Missingness contract (Phase 1):** `ObservationMask`, `observation_mask`,
  `miss_rates`, `apply_observation_mask`, and `require_complete_values`.
  `pack_parent_vector` refuses `Missing` rather than coercing to `Float64`.
  Coverage: `test/test_missingness_contract.jl`. BOUNDARIES document
  Structural masks vs Observable policies.
- **Missingness certificates (Phase 3):** `MissingnessSpec`,
  `MissingnessCertificate`, `certify_missingness`, and
  `identify(...; missingness=)` attaching `result.missingness` (MCAR/MAR/MNAR).
  Causal `identifiable` stays separate from missingness ID. Coverage:
  `test/test_missingness_id.jl`.
- **Dynamical incompleteness (Phase 5):** `apply_missingness_mechanism`,
  `simulate_incomplete_panel`, and `require_complete_matrix` so
  `encode_to_panel` refuses `Missing` assays. Coverage:
  `test/test_missingness_dynamical.jl`; Deep SCM stress encode guard.
- **Missingness edge suite:** `test/test_missingness_edge_cases.jl` (MCAR extremes,
  multi-response joint mask, MNAR certificate separation, mechanism guards).
- **Documentation:** narrative [Missingness](docs/src/missingness.md) page
  (masks, certificates, generative mechanisms, hand-off to estimation).
- **Representation bridge:** `RepresentationSpec`, `encode_to_panel`, and
  `representation_certificate` compress high-dim inputs (spectra, images) to
  low-dim code columns for identification and estimation. No Flux/Lux hard
  dependency; encoders are user callables. Optional DataFrames method when the
  weakdep is loaded.
  Coverage: `test/test_representation.jl` (units, edges, large-panel stress,
  Monte Carlo oracle recovery); CausalMediation
  `test/test_representation_bridge.jl` (codes → one-step mediation).
- **Deep mechanisms (Phase 2a):** `MechanismSpec` / `MechanismLibrary` with Lux
  weakdep (`CausalDynamicsLuxExt`): parent-constrained MLP residuals,
  `build_ode_rhs`, `graphscm_with_mechanisms`, thin `train_mechanisms!`.
  Examples `mechanism_ude.jl` / `mechanism_scm.jl`.
- **Generative L3 (Phase 2b):** `:generative` additive-noise mechanisms with
  `abduce_noise` / `mechanism_counterfactual` (example
  `mechanism_counterfactual.jl`). Non-additive image DeepSCM encoders deferred.
  Coverage: `test/test_mechanism.jl` (construction, register edges, certificates,
  façades, pack, many-node stress); `test/test_mechanism_lux.jl` (attach, ODE/`do`,
  GraphSCM, scalar and multi-dim L3 round-trips, multi-node train, Phase 1 hand-off).
  Application stress: `docs/stress/deep_scm_stress.qmd` (+ CausalTargeted
  `deep_scm_estimation_stress.qmd` for mediation/LMTP on codes).
- Integer-coded factor recode via `Policy` (`2 → 1` on `A_t`): shared-`U`
  counterfactual mean matches the structural recode (CDMPanel stays `Float64`).

### Changed

- Document deferred Deep SCM items (UniversalDiffEq hard dep, Flux-in-core,
  non-additive image DeepSCM, full MIRS) in BOUNDARIES / DESIGN / scope /
  SCIML_INTEGRATION; stress notebooks and SciML recipes describe the shipped tip.
- Documenter: include `IdentificationError` in the identification API page
  (`checkdocs = :exports`).
- Getting-started SCM math uses `\to` (not `\\to`)
  ([#10](https://github.com/SimonAB/CausalDynamics.jl/issues/10)).

### Changed

- Docs/CI use CausalInference from General (≥0.19.4); GraphMakie 0.6 co-install
  no longer requires the SimonAB `cdcs-fork` path.
- Frontdoor docstrings link to CausalInference docs (plain URLs) instead of
  unresolved Documenter `@ref`s across packages.
- Frontdoor identification delegates to `CausalInference.find_frontdoor_adjustment`
  (Wienöbst et al. 2024; CausalInference `gensearch`) instead of the prior reachability/backdoor
  shortcut. New exports: `find_frontdoor_adjustment_set`,
  `find_min_frontdoor_adjustment_set`, `list_frontdoor_adjustment_sets`.
- `find_frontdoor_mediators` validates singleton candidates directly instead of
  listing all frontdoor sets (large speedup on dense graphs).

### Added

- `CDMPanel`, `panel_column_name`, `trajectory_wide_row`, and `simulate_panel`
  for wide observational panels (baseline / timed / terminal columns) for
  hand-off to CausalTargeted sequential LMTP.
- Observation bridge helpers in `src/cdm/observation.jl`.
- `TransportQuery` identification hooks and SciML / DataFrames extension touch-ups.

## [0.4.0] - 2026-08-05

### Breaking

- `IdentificationResult` gains a `moc` field (intermediate confounders) between
  `mediators` and `strategy`. Positional constructors must pass `moc` (use
  `Vector{T}()` when unused). The keyword constructor defaults `moc` to empty.

### Added

- `MediationQuery` fields `moc` and `effect_kind` (`:natural`, `:interventional`,
  `:organic`, `:recanting_twin`).
- `identify` for mediation: natural effects throw `IdentificationError` under
  recanting / intermediate confounding; interventional / organic / RT return
  adjustment, mediators, and suggested `moc`.
- `IdentificationError` exception type.

## [0.3.16] - 2026-08-04

### Changed

- `find_minimal_mediator_sets` returns `MinimalMediatorSets` with
  `.sets` and `.status` (`:ok`, `:no_path`, `:uncuttable_direct_edge`,
  `:uncuttable`) instead of a bare `Vector{Set}`. Sets are sorted stably by
  `(length, sorted members)`. The result iterates over `.sets`.

### Added

- `intercepts_all_directed_paths(g, treatment, outcome, S)`: predicate for the
  same path-cut criterion used by `find_minimal_mediator_sets`.

## [0.3.15] - 2026-08-04

### Added

- `find_minimal_mediator_sets(g, treatment, outcome)`: inclusion-minimal mediator
  sets that intercept every directed treatment→outcome path. See issue #4.

## [0.3.14] - 2026-08-04

### Added

- `find_path_mediators(g, treatment, outcome)`: structural mediator candidates
  (nodes on a proper directed treatment→outcome path). Distinct from
  `find_frontdoor_mediators` (frontdoor criterion). See issue #3.

## [0.3.13] - 2026-07-31

### Added

- `dagplot_temporal` (DAGMakie extension): plot a `TemporalUnrolling` with
  time-indexed layout and `var[t]` labels.

## [0.3.12] - 2026-07-31

### Changed

- Rename parent-discovery APIs to ODE language: `infer_ode_parents`,
  `ODEParentRanking`, `ode_parent_ranking_to_continuous_spec`,
  `score_ode_parent_sets` (was `infer_invariant_parents` / …). Cross-environment
  mechanism stability is described in prose/docstrings, not in the API stem.

## [0.3.11] - 2026-07-31

### Changed

- Prefer ordinary dynamical language in APIs: `infer_invariant_parents`,
  `InvariantParentRanking`, `invariant_ranking_to_continuous_spec` (was
  `infer_kinetic_parents` / `KineticParentRanking` / …). “Kinetic” remains only
  as a Peters / CausalKinetiX citation gloss.

## [0.3.10] - 2026-07-31

### Changed

- Renamed kinetic discovery API to CDCS conventions (CausalKinetiX remains a
  literature reference only):
  - `infer_kinetic_parents` / `KineticParentRanking` /
    `kinetic_ranking_to_continuous_spec` / `score_kinetic_parent_sets`
  - Extension `CausalDynamicsDataInterpolationsExt` (was `…CausalKinetiXExt`)
- IEE keyword `backend` → `mi` (`:auto`, `:associations`, `:reference`)

## [0.3.9] - 2026-07-31

### Added

- `with_parents` / `ranked_variables_to_parents` for kinetic parent maps on
  [`ContinuousCDMSpec`](@ref).
- Associations-backed IEE (`backend = :associations` / `:auto`) via KSG1;
  keep `backend = :reference` for MATLAB concordance.
- CausalKinetiX v0: leave-one-environment OLS derivative scores, variable
  ranking, `causalkinetix_to_continuous_spec` (DataInterpolations extension for
  cubic-spline derivatives).
- `forward_sensitivity_cdm` via SciMLSensitivity package extension.

## [0.3.8] - 2026-07-31

### Added

- `ContinuousCDMSpec` optional `parents` and `continuous_cdm_graph` for causal
  kinetic parent sets on continuous CDMs.
- Interventional Embedding Entropy (IEE) Julia port with concordance tests
  against the smsxiaomayi/IEE MATLAB reference (`test/reference_iee_matlab.jl`).
- Unified continuous interventions: `do_pin`, `do_ic`, `do_force`, `do_rhs`
  with SciML-native hard-pin callbacks.

### Changed

- Documentation: `METHODS_ADOPTION.md`, SciML/Associations notes for Peters /
  Shi / CausalKinetiX adoption map.

## [0.3.4] - 2026-07-29

### Fixed

- `node_names` for `identify` / `prepare_for_tmle` now accepts a **vector** of
  names (index `i` → node `i`) as well as `Dict{Int,Symbol}`; previously a
  vector raised `MethodError` on `haskey`.
- `examples/sciml_cdm_recipe.jl`: load `OrdinaryDiffEq` at top level (Julia
  forbids `using` inside `main`).
- Do not export `has_path` (name clash with `Graphs.has_path`); document as
  `CausalDynamics.has_path`.

### Changed

- Documentation build: SciML API `@docs`, graph path helpers, scope/DESIGN links.

## [0.3.3] - 2026-07-29

### Changed

- `DoSequence` stores typed `AbstractDoAssignment` values
  (`ConstantAssignment`, `SeriesAssignment`, `TimedAssignment`) instead of
  bare `Any`.
- `Policy` rules are `Dict{Symbol, Function}`.
- `CDMTrajectory` series/noise are `Dict{Symbol, Vector{<:Real}}`.

## [0.3.2] - 2026-07-29

### Changed

- Documented **`Hypergraph`** and **`SymbolicSCM`** as experimental / quarantined
  (outside the `identify` pipeline); package blurb no longer markets Hypergraph
  as a primary feature.

## [0.3.1] - 2026-07-29

### Fixed

- **Associations.jl** is only a weak dependency (with DataFrames) for
  `CausalDynamicsAssociationsExt`. It was incorrectly listed under hard `[deps]`
  while the changelog already described it as optional.

## [0.3.0] - 2026-07-27

### Added

- Optional **Associations.jl** weakdep extension (`CausalDynamicsAssociationsExt`):
  `infer_pc_graph`, `infer_oce_temporal_spec`, `discover_and_prepare`
- Core discovery bridge (no Associations required): `prepare_from_discovery`,
  `oce_parents_to_temporal_spec`, `cpdag_to_dag`, `digraph_with_names`
- [Associations integration](docs/src/ASSOCIATIONS_INTEGRATION.md);
  `examples/discovery_to_identification.jl`
- CDCS book Ch. 05b executable PC and OCE examples

## [0.2.0] - 2026-07-23

### Added

- `DiscreteTimeCDM`, `DoSequence`, `simulate`, and shared-`U` `counterfactual` for
  discrete-time Causal Dynamical Models ([docs](docs/src/api/cdm.md))
- Soft interventions: `Policy` / `policy` state-dependent assignment rules, with a
  state-aware `intervention_value` method
- `g_computation` Monte Carlo interventional means (`GComputationResult`)
- Time-indexed identification: `TemporalDAGSpec`, `unroll_temporal_dag`,
  `temporal_backdoor_adjustment_set` ([docs](docs/src/api/time_graphs.md))
- SciML composition recipes ([docs](docs/src/SCIML_INTEGRATION.md));
  `examples/sciml_cdm_recipe.jl`
- Scope / architecture page documenting what is in core vs deferred
- Registration checklist in `REGISTRATION.md`

### Fixed

- `attach_data!(g, data; node_names=...)` now registers names as node properties,
  so `get_node_names`, TMLE, and PPL bridges see them (previously only a
  graph-level property was written and readers silently saw no names)

### Changed

- Dropped local monorepo `[sources]` for General registration
- Default `Pkg.test` no longer pulls DAGMakie/CairoMakie (registry CausalInference
  GraphMakie 0.5 weakdep conflicts with DAGMakie 0.1.1); extension covered in CDCS

## [0.1.0] - 2026-07-20

### Added

- Core graph operations: d-separation, paths, sets, hypergraphs, `CausalGraph`
- Identification: backdoor, frontdoor, instruments, adjustment sets
- `GraphSCM`, `do(·)` interventions, counterfactual simulation with shared `U`
- Optional `CausalDynamicsDAGMakieExt` plotting (`plot_causal_graph`, `plot_backdoor_paths`, …)
- Optional `CausalDynamicsRxInfer` extension (GraphPPL + RxInfer + DataFrames)
- CI, Documentation, TagBot, and CompatHelper workflows (Julia 1.12)

### Changed

- Lean core dependencies: hard dep is Graphs only; Documenter, RxInfer, DataFrames, and SciML stacks demoted or removed from load path
- Visualisation no longer uses fragile `Main.isdefined(GraphMakie)` checks

### Removed

- Process / Whiteheadian terminology page from package docs (book-only)
- Public exports of unimplemented stubs (`is_identifiable`, `identify_formula`, `create_symbolic_scm`)
