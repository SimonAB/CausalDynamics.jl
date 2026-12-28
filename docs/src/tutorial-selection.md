# Recover an effect when outcomes are selectively observed

```@meta
CurrentModule = CausalDynamics
```

The [survival tutorial](tutorial-adjustment.md) assumes that survival is known
for every enrolled animal. Now suppose a later health score is recorded only
for animals examined at follow-up. The target remains the enrolled population,
rather than the subset examined. Whether the observed scores support that target
depends on why animals were examined.

## Distinguish confounding from selection

Let ``A`` denote baseline treatment, ``W`` baseline condition, ``Y`` a later
health score and ``S=1`` examination at follow-up. Suppose condition affects
treatment, health and examination, and treatment also affects examination.
Selection can bias comparisons even after the original treatment-confounding
question has been considered. See [Hernán, Hernández-Díaz & Robins
(2004)](https://doi.org/10.1097/01.ede.0000135174.63482.43).

```@example selection-tutorial
using CausalDynamics, DAGMakie, Graphs
nothing # hide
```

```@example selection-tutorial
study = @dag begin
    W → A
    W → Y
    A → Y
    A → S
    W → S
    exposure = A
    outcome = Y
end
(; graph, id_to_idx) = derive_graph(study)
g = graph
names = Dict(index => Symbol(id.value) for (id, index) in id_to_idx)
Y, S = (id_to_idx[NodeID(name)] for name in ("Y", "S"))
adjustment = find_selection_adjustment(g, names, :A, :Y, [:S])
@assert adjustment == [:W]
certificate = certify_selection(g, names, :A, :Y, SelectionSpec(:S);
    adjustment)
@assert certificate.status == :recoverable_adjusted
(status = certificate.status, adjustment = certificate.adjustment_set)
```

The search checks both backdoor adjustment and the package's selection
criterion. The latter asks whether ``Y`` and ``S`` are d-separated given
``A,W`` in the intervention graph, where incoming arrows to ``A`` are removed.
On a `CausalGraph` with bidirected edges, each arc is expanded to a distinct
latent common parent before surgery, so projected mixed graphs retain their
selection dependence. The symbolic adjustment candidates remain the represented
vertices; latent parents introduced by expansion are never eligible adjustments.
`certify_selection` checks this selection criterion for a supplied set; it is
not a substitute for separately checking treatment confounding.

Here condition must be recorded for all enrolled animals, including those
without an outcome. Under the stated graph and appropriate support, outcomes
among examined animals can inform the conditional outcome distribution at each
``A,W``. Recovering the enrolled-population mean also needs that population's
covariate distribution. A table containing only examined animals does not by
itself provide all of this information.

## Change the observation mechanism

Suppose health itself affects examination: sick animals are more likely to be
examined, even among animals with the same treatment and baseline condition.

```@example selection-tutorial
outcome_selected = copy(g)
add_edge!(outcome_selected, Y, S)
failed = certify_selection(outcome_selected, names, :A, :Y, [:S]; adjustment)
@assert !failed.recoverable
@assert find_selection_adjustment(outcome_selected, names, :A, :Y, [:S]) === nothing
(status = failed.status, explanation = failed.note)
```

The direct ``Y → S`` link remains. Baseline condition cannot block it. This
fails the implemented adjustment-based criterion; it does not establish that
recovery is impossible under every additional design, dataset or identifying
assumption. In particular, relabelling this mechanism as missing at random
would not justify an inverse-probability analysis.

## Decide what an estimation dataset must retain

For the first graph, retain one row per enrolled animal, observed ``A,W`` and
`missing` for an unobserved ``Y``. An estimator can then model the probability
of observation and account for selection under the declared assumptions.
Positivity requires a nonzero chance of observing outcomes in the treatment
and condition strata relevant to the target. Neither a graphical certificate
nor weighting repairs strata in which outcomes are never observed.

Continue with the [CausalTargeted selection example](https://simonab.github.io/CausalTargeted.jl/dev/tutorial-observation/)
for a synthetic analysis using this graph. The [identification API](api/identification.md)
defines certificate fields; [Missingness](missingness.md) covers the related
observation declarations.

## Inspect the same assumptions in Studio

After loading Bonito, `dag_studio(study)` opens the same authored graph.
Change the conditioning set and compare the open paths before and after adding
`Y → S`. This is an inspection of the proposed assumptions; Studio's ordinary
total-effect display does not replace the selection certificate above.

```julia
using Bonito
server = dag_studio(study)
# After inspecting the model:
close(server)
```

The graph already has treatment and outcome roles. Adding CausalWorkbench is
useful for temporal models and executable mechanisms, as shown in its
[temporal tutorial](https://simonab.github.io/CausalWorkbench.jl/dev/tutorial-temporal/).
A selection model alone does not supply mechanisms for a trajectory widget.
