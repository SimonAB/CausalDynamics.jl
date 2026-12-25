# Hidden common causes

Suppose treatment affects a measured immune response, which affects later
parasite burden. An unmeasured host characteristic influences both treatment
and burden. Can the treatment effect be recovered from the measured variables?

Represent the directed mechanisms with a DAG. A pair in the second argument
denotes a bidirected edge between observed vertices in the latent projection.
In the example, vertex 2 intercepts the only directed path from 1 to 3.

```@example hidden_causes
using Graphs, CausalDynamics
g = path_digraph(3)
hidden = [(1, 3)]
names = [:treatment, :response, :burden]
id = identify_formula(g, hidden, :treatment, :burden; node_names = names)
@assert id.identifiable
id.formula_string
```

Now suppose treatment also acts on burden directly. The mediator no longer
intercepts every causal path. Failure of the frontdoor criterion alone would
leave the general question open. Here the ID recursion also fails.

```@example hidden_causes
add_edge!(g, 1, 3)
blocked = identify_formula(g, hidden, 1, 3)
@assert blocked.identification_status == :proved_nonidentifiable
blocked.hedge
```

The two vertex sets record the nested districts at the failure step of
[Shpitser and Pearl (2006), Figure 3](https://aaai.org/Papers/AAAI/2006/AAAI06-191.pdf).
They locate the obstruction in the supplied graph. The function does not
construct the two observationally indistinguishable causal models. Its
conclusion concerns nonparametric identification from the observational
law under this graph. Additional measurements or experimental data can
change the question.

Use `is_identifiable` to screen graphs without constructing or printing
formulas. Use `identify_formula` to inspect the derivation's result.
A `PathGraph` must have an acyclic directed part for these methods. A
[`CausalGraph`](@ref) can also carry native bidirected `↔` edges via
[`add_bidirected_edge!`](@ref) and [`bidirected_edges`](@ref), and
`identify(::CausalGraph, ...)` automatically routes to `shpitser_pearl_id` when
bidirected edges are present. For feedback and path-level interventions see
[Path-level reasoning](path-calculus.md).

```@docs
is_identifiable
identify_formula
shpitser_pearl_id
c_components
format_id_formula
IDResult
IDFormula
IDOne
IDProbability
IDProduct
IDSum
IDRatio
```

## Diagrams authored with `@dag`

With DAGMakie loaded, name-first methods on a `DAGState` read `↔` arcs and latent
nodes (the `latent` role or the `Latent` node type):

```julia
using CausalDynamics, DAGMakie

frontdoor = @dag begin
    A → M → Y
    A ↔ Y
    exposure = A
    outcome = Y
end

identify(frontdoor).strategy           # :shpitser_pearl_id
backdoor_adjustment_set(frontdoor)     # nothing
```

A total effect uses a backdoor set of measured variables when one exists, and the
ID algorithm otherwise. An ID result has an empty `adjustment`: read `strategy`
before choosing an estimator, because an unadjusted contrast is not the estimand.
Front-door and instrumental-variable queries need named, measured mediators or an
instrument. Proximal queries need every latent node listed in the query. Mediation
and transport queries, and `infer_backdoor_effect`, throw `ArgumentError`.
`derive_graph` alone keeps directed edges only and records no latent nodes.

## What a successful query establishes

Choose the query to match the data and assumptions available. These checks
have different implications for estimation.

| Query | What to check before using the result |
|---|---|
| `FrontdoorQuery` | Verify that every nominated mediator is measured and that the graph represents common causes relevant to both stages. |
| `InstrumentalVariableQuery` | A graphical candidate still needs empirical relevance and an effect model. Exclusion alone does not identify a population mean effect. |
| `ProximalQuery` | Inspect the two negative-control independences and relevance flags. Justify existence of a bridge, completeness and overlap separately. See [Miao et al. (2018)](https://doi.org/10.1093/biomet/asy038). |
| `certify_transport` | Declare the selection nodes and confirm that the required covariate distribution is available in the target. Failure of this search leaves other transport formulas open. |

```@docs
FrontdoorQuery
InstrumentalVariableQuery
ProximalQuery
proximal_condition_status
certify_transport
```
