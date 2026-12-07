"""
    CausalDynamics

Provide causal graph operations and identification for structural and
discrete-time dynamical models (CDMs), including a lightweight SCM layer.

Core exports cover d-separation and paths; backdoor, frontdoor, and
instrumental-variable criteria; `GraphSCM` simulation with `do(·)`; and
`DiscreteTimeCDM` trajectories with shared-`U` counterfactuals. Identification
façades wrap [CausalInference.jl](https://github.com/mschauer/CausalInference.jl).
Optional extensions load [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl)
plotting and RxInfer / GraphPPL backdoor inference.

Experimental (not exported; qualify as `CausalDynamics.…`): `Hypergraph` for
higher-order edges; symbolic do-calculus stubs; constructor-only `normalise_*`
validators. Prefer DAGMakie for figures. `CausalTargeted.plan_targeted_estimation`
is the canonical estimator planner; CausalDynamics supplies structural
identification, wide-panel column mapping, and empirical support facts.

# Examples

```julia
using CausalDynamics
using Graphs

g = DiGraph(4)
add_edge!(g, 1, 2)  # X → Y
add_edge!(g, 3, 1)  # Z → X
add_edge!(g, 3, 2)  # Z → Y

d_separated(g, 1, 2, [3])  # false: direct X → Y path remains open
backdoor_adjustment_set(g, 1, 2)  # Set([3])
```

# References

- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*
- Shpitser, I., & Pearl, J. (2006). Identification of joint interventional distributions
"""
module CausalDynamics

using Graphs
using CausalInference
using LinearAlgebra
using Random
using SHA
using Statistics

include("utils/stable_hash.jl")

# Re-export commonly used types from Graphs.jl
import Graphs: DiGraph, SimpleDiGraph, inneighbors, outneighbors, vertices, add_edge!, has_edge
export DiGraph, SimpleDiGraph

# Shared intervention hierarchy (SCM / discrete CDM / continuous CDM)
include("interventions/abstract.jl")
include("interventions/algebra.jl")
include("cdm/provenance.jl")

# Graph operations (order matters - d_separation needs sets, paths needs d_separation)
include("graphs/validation.jl")
include("graphs/sets.jl")
include("graphs/d_separation.jl")  # d_separation needs sets
include("graphs/paths.jl")  # paths needs d_separation
include("graphs/hypergraph.jl")  # hypergraph for higher-order interactions
include("graphs/causal_graph.jl")  # CausalGraph with properties
include("cdm/variable_semantics.jl")
include("cdm/relational.jl")
include("graphs/time_indexed.jl")  # unrolled lag DAGs for discrete-time ID

# Identification algorithms
include("identification/queries.jl")
include("identification/missingness_id.jl")
include("identification/result.jl")
include("identification/resolver.jl")
include("identification/backdoor.jl")
include("identification/frontdoor.jl")
include("identification/instruments.jl")
include("identification/boosted_control_functions.jl")
include("identification/adjustment.jl")
include("identification/do_calculus.jl")
include("identification/identify.jl")
include("identification/selection_id.jl")
include("identification/transport.jl")
include("identification/path_mediators.jl")
include("identification/report.jl")

# SCM framework
include("scm/scm.jl")
include("scm/symbolic_scm.jl")
include("scm/interventions.jl")
include("scm/counterfactuals.jl")
include("scm/authoring.jl")
include("scm/named_api.jl")

# Discrete-time Causal Dynamical Models
include("cdm/discrete_cdm.jl")
include("cdm/panel.jl")
include("identification/panel_bridge.jl")
include("cdm/transition_panel.jl")
include("cdm/hierarchy.jl")
include("cdm/missingness.jl")
include("cdm/observation.jl")
include("cdm/representation.jl")

# Utilities
include("utils/graph_utils.jl")
include("utils/visualization.jl")

# Integration with other packages
include("integration/tmle.jl")
include("integration/ppl.jl")
include("integration/rxinfer.jl")
include("integration/discovery.jl")
include("integration/iee.jl")
include("integration/ode_parents.jl")
include("integration/sciml.jl")
include("cdm/mechanism.jl")
include("interventions/contracts.jl")
include("cdm/causal_abstraction.jl")
include("cdm/structural_constraints.jl")
include("cdm/certificate.jl")

using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    @compile_workload begin
        _g = CausalGraph(3)
        add_edge!(_g, 1, 2)
        add_edge!(_g, 1, 3)
        add_edge!(_g, 2, 3)
        backdoor_adjustment_set(_g, 2, 3)
        find_instruments(_g, 2, 3)
        identify(_g, TotalEffectQuery(2, 3))

        _spec = TemporalDAGSpec(;
            nodes = [
                TemporalNodeSpec(:A; temporal_support = PointwiseSupport()),
                TemporalNodeSpec(:Y; temporal_support = PointwiseSupport()),
            ],
            edges = [LaggedEdge(:A, :Y, 0), LaggedEdge(:Y, :A, 1)],
        )
        _u = unroll_temporal_dag(_spec, 2)
        causal_projection(_u)
    end
end

end # module
