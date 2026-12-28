# Graph Operations

```@meta
CurrentModule = CausalDynamics
```

Core graph operations accept plain `Graphs.SimpleDiGraph` objects as well as
[`CausalGraph`](@ref) metadata wrappers.

Names also exported by DAGMakie (`find_backdoor_paths`, `find_directed_paths`,
`is_dag`) are written fully qualified so the docs build resolves them
unambiguously when the plotting extension is loaded.

## Symbolic graph notation

A bidirected edge can represent dependence induced by an unmeasured common
cause. On a `CausalGraph`, both named and indexed independence queries use
m-separation. For example, after projecting out a shared cause of recapture
and burden, the two variables remain associated in the graph.

```@example mixed_notation
using CausalDynamics
g = CausalGraph([:capture, :burden], [:capture ↔ :burden])
@assert !(:capture ⫫ :burden)(g)
@assert !⫫(g, 1, 2)
```

```@docs
DirectedEdgeSpec
BidirectedEdgeSpec
IndependenceStatement
CausalDynamics.:→
CausalDynamics.:↔
CausalDynamics.:⫫
```

## Paths and ancestry

```@docs
d_separated
m_separated
get_ancestors
get_descendants
get_parents
get_children
markov_boundary
CausalDynamics.find_backdoor_paths
CausalDynamics.find_directed_paths
nodes_on_directed_paths
CausalDynamics.has_path
CausalDynamics.is_dag
validate_causal_graph
```

## CausalGraph metadata

Optional property bag and attached data on a causal graph wrapper. `CausalGraph`
also stores bidirected `↔` confounding arcs via [`add_bidirected_edge!`](@ref)
and [`bidirected_edges`](@ref); when bidirected edges are present,
[`identify`](@ref) on a `CausalGraph` automatically routes to
[`shpitser_pearl_id`](@ref).

```@docs
CausalGraph
create_causal_graph
attach_data!
get_data
has_data
get_node_names
get_node_name
get_prop
set_prop!
has_prop
delete_prop!
get_node_prop
set_node_prop!
has_node_prop
delete_node_prop!
get_edge_prop
set_edge_prop!
has_edge_prop
delete_edge_prop!
add_bidirected_edge!
bidirected_edges
```

## Hypergraphs

Higher-order edges are **experimental** and not exported. Qualify as
`CausalDynamics.Hypergraph`, `CausalDynamics.add_hyperedge!`, and related
helpers. They are outside the `identify` / GraphSCM / CDM path.

## Graph reduction and projection

Sparse-matrix reduction operators for Verma–Pearl latent projection, query-focused
node selection, quotient contraction, and visual-only transitive reduction.

```@docs
latent_project
query_keep_set
contract_groups
transitive_reduction
```

## Module overview

```@docs
CausalDynamics
```
