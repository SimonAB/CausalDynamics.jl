"""
    CausalDynamics

Provide graphical identification, structural causal models and discrete-time
causal dynamics in Julia.

Named `@scm` assignments specify executable mechanisms. [`intervene`](@ref)
with [`Do`](@ref) replaces assignments for interventional simulation;
[`compute_counterfactual`](@ref) compares alternatives under shared exogenous
inputs. [`DiscreteTimeCDM`](@ref) represents discrete-time trajectories.
Graph operations and identification certificates are also available without
specifying mechanisms. Native graph traversals operate on Graphs.jl DAGs.

# Examples

Declare a confounder `Z`, an exposure `X` and an outcome `Y`, with an independent
exogenous input `u` for each assignment:

```julia
using CausalDynamics

scm = @scm begin
    Z := u
    X := 0.5Z + u
    Y := 0.3Z + 0.8X + u
end

d_separated(scm, :X, :Y, [:Z])       # false: X → Y remains open
backdoor_adjustment_set(scm, :X, :Y) # Set([:Z])
```

DAGMakie's `@dag` provides structure-only authoring and figures through an
optional extension. CausalTargeted owns estimation planning and fitting;
CausalDynamics supplies structural identification, panel-column mapping and
empirical support checks.

# References

- Pearl, J. (1995). Causal diagrams for empirical research. *Biometrika*,
  *82*(4), 669–688. [doi:10.1093/biomet/82.4.669](https://doi.org/10.1093/biomet/82.4.669).
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.).
- Shpitser, I., & Pearl, J. (2006). Identification of joint interventional
  distributions in recursive semi-Markovian causal models. *AAAI*.
"""
module CausalDynamics

using Graphs
using LinearAlgebra
using Random
using SHA
using SparseArrays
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
include("graphs/math_notation.jl") # Opt-in Unicode edge/independence sugar (→, ↔, ⫫)
include("cdm/variable_semantics.jl")
include("cdm/relational.jl")
include("graphs/time_indexed.jl")  # unrolled lag DAGs for discrete-time ID
include("graphs/diffusion.jl")
include("graphs/path_graph.jl")

# Identification algorithms
include("identification/queries.jl")
include("identification/certificate_protocol.jl")
include("identification/path_evidence.jl")
include("graphs/sigma.jl")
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
include("identification/frontdoor_iv_queries.jl")
include("identification/shpitser_pearl_id.jl")
include("identification/proximal.jl")
include("identification/direct_temporal.jl")
include("identification/selection_id.jl")
include("identification/transport.jl")
include("identification/path_mediators.jl")
include("identification/report.jl")
include("graphs/reduction.jl")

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
include("cdm/abduction.jl")
include("cdm/joint_uncertainty.jl")
include("cdm/trajectory_rollout.jl")
include("cdm/nonlinear_ukf.jl")
include("cdm/identifiability.jl")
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
include("cdm/linear_sde.jl")
include("cdm/dscm.jl")
include("cdm/path_transforms.jl")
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
