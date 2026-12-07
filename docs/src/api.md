# API Reference

```@meta
CurrentModule = CausalDynamics
```

Public symbols in `CausalDynamics.jl` are organised across three strata —
**Structural**, **Dynamical**, and **Observable bridges & integrations** —
mirroring the CDCS architecture in
[CDCS design principles](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md#strata--pch--packages)
and the [CDCS book](https://simonab.github.io/causal-dynamics-book/).

## Structural

Graphs, identification criteria, certificates across L1–L3, and hierarchical/relational grounding:

- [Graph operations](api/graphs.md) — [`CausalGraph`](@ref), [`d_separated`](@ref), [`markov_boundary`](@ref), `CausalDynamics.find_backdoor_paths`, `CausalDynamics.find_directed_paths`, [`validate_causal_graph`](@ref), and module overview.
- [Identification](api/identification.md) — [`identify`](@ref), [`IdentificationResult`](@ref), [`AbstractCausalCertificate`](@ref), [`TotalEffectQuery`](@ref), [`MediationQuery`](@ref), [`TemporalEffectQuery`](@ref), [`TransportQuery`](@ref), [`MissingnessSpec`](@ref), [`SelectionSpec`](@ref), and backdoor/frontdoor/IV routines.
- [Hierarchy & relational grounding](api/hierarchy.md) — [`RandomEffectSpec`](@ref), [`unroll_hierarchical_dag`](@ref), [`RelationalSchema`](@ref), and [`ground_relational_graph`](@ref).

## Dynamical

Executable structural equations, discrete-time CDMs, temporal unrolling, and learned/symbolic mechanisms:

- [Structural causal models](api/scm.md) — [`@scm`](@ref), [`GraphSCM`](@ref), [`Do`](@ref), [`intervene`](@ref), [`simulate_scm`](@ref), and [`compute_counterfactual`](@ref).
- [Discrete-time CDMs](api/cdm.md) — [`DiscreteTimeCDM`](@ref), [`DoSequence`](@ref), [`Policy`](@ref), [`simulate`](@ref), [`counterfactual`](@ref), and [`g_computation`](@ref).
- [Time-indexed graphs](api/time_graphs.md) — [`TemporalDAGSpec`](@ref), [`TemporalNodeSpec`](@ref), [`unroll_temporal_dag`](@ref), [`causal_projection`](@ref), and [`temporal_backdoor_adjustment_set`](@ref).
- [Mechanisms, representations & contracts](api/mechanisms_contracts.md) — [`MechanismSpec`](@ref), [`MechanismLibrary`](@ref), [`abduce_noise`](@ref), [`mechanism_counterfactual`](@ref), [`InterventionDescriptor`](@ref), [`CausalAbstractionSpec`](@ref), and [`StructuralConstraintSpec`](@ref).

## Observable bridges & integrations

Typed hand-offs from latent/dynamical trajectories to wide panels, selection/missingness/representation bridges, and optional ecosystem extensions:

- [Panels, observation & masks](api/panels.md) — [`CDMPanel`](@ref), [`simulate_panel`](@ref), [`TransitionPanelSpec`](@ref), [`ObservationBridge`](@ref), [`panel_from_latent_series`](@ref), [`ObservationMask`](@ref), and [`apply_missingness_mechanism`](@ref).
- [Representation, selection & missingness bridges](api/mechanisms_contracts.md) — [`RepresentationSpec`](@ref) and [`encode_to_panel`](@ref), paired with [`MissingnessSpec`](@ref) / [`certify_missingness`](@ref) and [`SelectionSpec`](@ref) / [`certify_selection`](@ref) in [Identification](api/identification.md).
- [Integrations API](api/integration.md) — SciML / OrdinaryDiffEq ([`ContinuousCDMSpec`](@ref), [`solve_cdm`](@ref)), RxInfer / GraphPPL ([`infer_backdoor_effect`](@ref), [`infer_linear_state_space`](@ref)), Associations.jl ([`infer_pc_graph`](@ref), [`oce_parents_to_temporal_spec`](@ref)), and TMLE.jl ([`prepare_for_tmle`](@ref)).
- [Utilities & plotting](api/utils.md) — [`stable_hash64`](@ref), [`stable_seed`](@ref), [`plot_causal_graph`](@ref), and [`plot_identification_result`](@ref).
