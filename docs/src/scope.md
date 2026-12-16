# Scope and architecture

CausalDynamics.jl implements Pearl-style identification and executable structural
models for **Causal Dynamical Models (CDMs)**, including time-indexed simulation,
`do(·)`, and shared-`U` counterfactual trajectories.

The [CDCS book](https://simonab.github.io/causal-dynamics-book/) uses these
exported APIs in narrative chapters. Identification and estimation names stay
Pearl/SciML. Temporal identity may use the closed lexicon in
[Terminology](terminology.md) (`temporal_support`, `value_representation`,
`referent_id`, `graph_kind`, `relation_kind`, onset, replacement, deployment).
Whitehead glossary terms live in the book
([Concept Reference](https://simonab.github.io/causal-dynamics-book/concept-reference-tables.html)).

## What is in core

| Layer | Role | Typical API |
|-------|------|-------------|
| Graphs | DAG validation, ancestral sets, paths | `is_dag`, `get_ancestors`, `find_backdoor_paths` |
| Hidden common causes | [Identification in acyclic mixed graphs](hidden-causes.md) | `identify_formula`, `is_identifiable` |
| Noisy measurements | [State smoothing, replay and parameter sensitivity](noisy-dynamics.md) | `abduct_linear_gaussian`, `abduct_nonlinear_smc`, `ukf_filter_smooth`, `fisher_information_sensitivity` |
| Identification | Criteria for adjustment / instruments | `d_separated`, `backdoor_adjustment_set`, frontdoor, IV |
| Static SCM | One-shot settlement given `U` | `GraphSCM`, `DoIntervention`, `simulate_scm`, `compute_counterfactual` |
| Discrete-time CDM | Trajectories over occasions | `DiscreteTimeCDM`, `DoSequence`, `simulate`, `counterfactual` |
| Observational panels | Wide tables for sequential estimation | `CDMPanel`, `simulate_panel`, `panel_column_name` |
| Hierarchical nesting | Cluster→unit exogenous draws; plate unroll for ID | `RandomEffectSpec`, `simulate_hierarchical_panel`, `unroll_hierarchical_dag`, `attach_hierarchy_assumptions` |
| Relational grounding | Entity/relation schemas grounded to ordinary causal graphs | `RelationalSchema`, `RelationalSkeleton`, `RelationalParent`, `ground_relational_graph` |
| Latent → observed bridge | Filter/smoother outputs → panel columns | `ObservationBridge`, `panel_from_latent_series`, `simulate_observed_panel` |
| Representation bridge | High-dim tensor → low-dim codes for ID/estimation | `RepresentationSpec`, `encode_to_panel`, `representation_certificate` |
| Structural constraints | Auditable declared invariance, feasibility, viability, or cross-embodiment claim | `StructuralConstraintSpec`, `constraint_certificate` |
| Deep mechanisms | Parent-constrained Lux ``f_i`` / ODE residuals | `MechanismSpec`, `MechanismLibrary`, `build_ode_rhs`, `train_mechanisms!` (Lux weakdep) |
| Generative L3 | Additive-noise abduction on codes | `abduce_noise`, `mechanism_counterfactual` (`:generative`) |
| Soft interventions | State-dependent treatment rules | `Policy`, `policy` |
| Interventional means | Monte Carlo g-computation (discrete) | `g_computation` on `DiscreteTimeCDM` |
| Continuous functionals | Monte Carlo g-computation (SciML) | `ContinuousEffectFunctional`, `g_computation` on `ContinuousCDMSpec` |
| Time-indexed ID | Unrolled lag DAGs; support-driven node multiplicity; direct lag-template identification | `TemporalNodeSpec`, `TemporalDAGSpec`, `unroll_temporal_dag`, `causal_projection`, `identify(spec, query; horizon)`, `temporal_backdoor_adjustment_set` / `temporal_backdoor_adjustment_nodes` |
| Transport ID | Domain adjustment or a search for S-admissibility | `TransportQuery`, `certify_transport` |

**Core dependencies** are Graphs, PrecompileTools and Julia standard libraries. IV, path enumeration, SCM/CDM simulation, and estimation bridges are owned here.

## What is optional

- **DAGMakie.jl** — weakdep plotting (`plot_causal_graph`, …)
- **Associations.jl** — weakdep discovery bridge (PC, OCE → identification; IEE via `Associations`); see [Associations integration](ASSOCIATIONS_INTEGRATION.md)
- **RxInfer / GraphPPL / DataFrames** — weakdep variational backdoor head and known-parameter linear Gaussian state inference (see [RxInfer integration](RXINFER_INTEGRATION.md)); `DataFrame(::CDMPanel)` via `CausalDynamicsDataFramesExt`
- **Lux** (`Lux`, `ComponentArrays`, `Optimization`, `OptimizationOptimisers`) — weakdep for deep parent-constrained `MechanismSpec` neural residuals (`train_mechanisms!`, `graphscm_with_mechanisms`)
- **SciML** (`OrdinaryDiffEq`, `DataInterpolations`, `SciMLSensitivity`) — weakdep continuous-time `ContinuousCDMSpec` g-computation, ODE parent ranking, and forward local sensitivity; see [SciML recipes](SCIML_INTEGRATION.md)
- **TMLE.jl** — workflow helpers when the package is loaded (`prepare_for_tmle`)
- **CausalTargeted.jl** — sequential LMTP consumes `simulate_panel` wide tables + temporal `IdentificationResult` (`plan_targeted_estimation`)
- **CausalWorkbench.jl** — interactive browser workbench extending `DAGMakie.dag_studio(spec::TemporalDAGSpec)` with temporal unrolling, shared-`U` simulation, data falsification, certified LMTP, Quarto widgets, Tailscale rooms, and MCP

## What is *not* in core

| Concern | Where it lives |
|---------|----------------|
| LMM / MixedModels fitting | Application repos (or RxInfer hierarchical demos); see `examples/hierarchical_mixedmodels_concordance.md` |
| Discovery algorithms (PC, OCE, CCM, …) | [Associations.jl](https://juliadynamics.github.io/Associations.jl/stable/) (optional weakdep bridge) |
| ODE/SDE/UDE solvers | SciML (`OrdinaryDiffEq`, `UniversalDiffEq`, …); CausalDynamics supplies structure and `do` semantics |
| DeepSCM / non-additive image L3 encoders | Deferred; Phase 2b is additive-noise `:generative` on codes |
| UniversalDiffEq hard dependency | Deferred; optional advanced trainer only ([SCIML recipes](SCIML_INTEGRATION.md)) |
| Flux-in-core | Deferred; Flux via MLJFlux / application encoders; Lux for mechanisms |
| Full MIRS / Twins cohort fixtures | Deferred; synthetic spectra in `docs/stress/` |
| Relational identification across unseen skeletons | Grounding prototype only; mechanism invariance and transport assumptions remain caller-specified |
| Process metaphysics vocabulary | CDCS book prose, not package exports |

## Experimental (exported, quarantined)

| API | Status |
|-----|--------|
| `Hypergraph` | Higher-order edges; **not** used by `identify` or CDM simulation |
| Relational grounding | Schema/skeleton expansion only; **not** relational identification or estimation |
| `SymbolicSCM` | ModelingToolkit placeholder (`system::Any`); use `GraphSCM` for executable SCMs |

## Façade vs own code

- **Graphical criteria** use native traversal and adjustment search. The separate reference suite compares results against CausalInference.
- **Own code:** instruments, path finding, ancestral sets, `GraphSCM`, `DiscreteTimeCDM`, TMLE/RxInfer/DAGMakie/Associations bridges.

## Version narrative

- **0.1** — static graphs, identification façades, `GraphSCM`
- **0.2** — `DiscreteTimeCDM` trajectories (book Ch. 28); time-indexed unrolling
- **0.3** — Associations.jl discovery bridge; `prepare_from_discovery`, OCE → `TemporalDAGSpec`, `MinimalMediatorSets`
- **0.4** — mediation `moc` and `effect_kind`, wide `CDMPanel` / `simulate_panel`, `ObservationBridge`, `TransportQuery`, hierarchical nesting (`RandomEffectSpec`, `unroll_hierarchical_dag`), missingness masks and certificates (`ObservationMask`, `MissingnessSpec`), representation bridge (`RepresentationSpec`), Lux `MechanismSpec` + `:generative` L3 counterfactuals, `OutcomeKind` / `session_slice`
- **0.5** — orthogonal temporal semantics (`TemporalSupport`, `FromOnsetSupport`, `ReferentSpec`, `graph_kind`, `causal_projection`), `StructuralConstraintSpec`, `InterventionJustification`, policy `information_set`, experimental relational grounding, RxInfer 4–6 support, and (`0.5.1`) exact known-parameter linear Gaussian filtering, smoothing, and joint trajectory covariance
- **0.8** — selection recoverability, transition-panel bridges, name-first `@dag` / `@scm` identification, uniform certificate traits
- **0.9** — native Graphs.jl Bayes-ball / adjustment search (`m_separated`), direct temporal identification from lag templates, Julia 1.13 and RxInfer 6 only; CausalInference retained as an independent reference suite

## See also

- [Getting Started](getting-started.md)
- [SCM API](api/scm.md)
- [CDM API](api/cdm.md)
- [Integration](integration.md)
- [References](references.md)
- [Design principles](https://github.com/SimonAB/CausalDynamics.jl/blob/main/DESIGN.md)
- Estimation citations: [CausalTargeted methods](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/src/methods.md)
