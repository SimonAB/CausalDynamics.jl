# From a causal graph to an adjusted survival contrast

```@meta
CurrentModule = CausalDynamics
```

How would lowering baseline parasite burden affect 30-day survival? This example chooses adjustment variables from a causal graph, compares crude
and age-standardised survival, then revisits the conclusion when a common cause
goes unmeasured.

## Define the causal question

We enrol a cohort at baseline and ascertain survival through day 30 for every
animal, independently of whether it is recaptured. The estimand is the difference
in survival probability if all enrolled animals had their baseline burden set to
a specified low level versus a specified high level. Subsequent burden and immune
response develop naturally, so the contrast includes the pathway through the
immune response.

The data are synthetic. In a study, specify what setting each level means in
practice. A treatment that also affects survival through another route answers a
different causal question.

## Identify an adjustment set

### Draw the causal graph

Age class `W` is recorded before exposure. It affects baseline burden `A`, the
subsequent immune marker `M` and survival `Y`. Burden affects survival directly
and through the immune marker. Live capture `C` occurs at the end of follow-up
and depends on survival status and burden.

To follow along in Julia, install CausalDynamics, DAGMakie and Graphs in your project.

```julia
using Pkg
Pkg.add(["CausalDynamics", "DAGMakie", "Graphs"])
```

```@example tutorial-adjustment
using CausalDynamics, DAGMakie, Graphs
nothing # hide
```

```@example tutorial-adjustment
study = @dag begin
    W → A
    W → M
    W → Y
    A → M → Y
    A → Y
    A → C
    Y → C
    exposure = A
    outcome = Y
end
nothing # hide
```

```@example tutorial-adjustment
using CairoMakie # hide
(; graph, id_to_idx) = derive_graph(study) # hide
g = graph # hide
names = Dict(index => Symbol(id.value) for (id, index) in id_to_idx) # hide
W, A, M, Y, C = (id_to_idx[NodeID(name)] for name in ("W", "A", "M", "Y", "C")) # hide
for (name, position) in zip(("W", "A", "M", "Y", "C"), # hide
        ((2.0, 2.6), (0.0, 0.0), (2.0, 0.95), (4.0, 0.0), (2.0, -1.3))) # hide
    apply_command!(study, MoveNode(NodeID(name), position)) # hide
end # hide
fig, _, _ = dagplot(study; # hide
    label_position = :inner, # hide
    figure_size = (500, 340), node_size = 31, arrow_size = 8, # hide
) # hide
fig # hide
```

### Explore what conditioning changes

In the graph above, which variables would you condition on? Try age first. Then
add the immune marker or capture to see how each changes the selected paths.
The adjustment verdict uses the whole graph.

```@setup tutorial-adjustment
paths = [
    [(W, A), (W, Y)],
    [(A, M), (M, Y)],
    [(A, C), (Y, C)],
]
path_graphs = map(paths) do edges
    path_graph = DiGraph(nv(g))
    for (from, to) in edges
        @assert has_edge(g, from, to)
        add_edge!(path_graph, from, to)
    end
    path_graph
end
controls = (W, M, C)
adjustment_choices = [Set(controls[i] for i in 1:3 if isodd(mask >> (i - 1)))
                      for mask in 0:7]
valid = [is_valid_adjustment_set(g, A, Y, choice) for choice in adjustment_choices]
@assert findall(valid) == [2]
path_open = [[!d_separated(path_graph, A, Y, choice) for path_graph in path_graphs]
             for choice in adjustment_choices]
@assert path_open[1] == [true, true, false]
@assert path_open[2] == [false, true, false]
@assert path_open[4] == [false, false, false]
@assert path_open[6] == [false, true, true]
valid_json = "[" * join(valid, ",") * "]"
paths_json = "[" * join(("[" * join(state, ",") * "]" for state in path_open), ",") * "]"

html = """
<div id="adjustment-explorer" data-valid='$valid_json' data-paths='$paths_json'>
  <fieldset hidden>
    <legend><strong>Condition on</strong></legend>
    <label><input type="checkbox" value="1"> Age (W)</label> &ensp;
    <label><input type="checkbox" value="2"> Immune marker (M)</label> &ensp;
    <label><input type="checkbox" value="4"> Capture (C)</label>
  </fieldset>
  <noscript><p>You can follow the adjustment argument below with JavaScript disabled.</p></noscript>
  <p role="status" hidden></p>
  <table hidden>
    <thead><tr><th scope="col">Selected path</th><th scope="col">Role</th><th scope="col">Status</th></tr></thead>
    <tbody>
      <tr><th scope="row">A ← W → Y</th><td>Confounding</td><td data-path></td></tr>
      <tr><th scope="row">A → M → Y</th><td>Mediated effect</td><td data-path></td></tr>
      <tr><th scope="row">A → C ← Y</th><td>Selection through capture</td><td data-path></td></tr>
    </tbody>
  </table>
</div>
<script>
(() => {
  const explorer = document.getElementById('adjustment-explorer');
  const controls = explorer.querySelectorAll('input');
  const statuses = explorer.querySelectorAll('[data-path]');
  const verdict = explorer.querySelector('[role="status"]');
  const valid = JSON.parse(explorer.dataset.valid);
  const paths = JSON.parse(explorer.dataset.paths);

  function render() {
    const choice = Array.from(controls).reduce((mask, control) =>
      mask + (control.checked ? Number(control.value) : 0), 0);
    statuses.forEach((cell, i) => { cell.textContent = paths[choice][i] ? 'Open' : 'Blocked'; });
    verdict.textContent = valid[choice] ? 'Valid adjustment set for the total effect.' :
      'Invalid adjustment set for the total effect.';
  }

  render();
  explorer.querySelectorAll('[hidden]').forEach(element => { element.hidden = false; });
  explorer.addEventListener('change', render);
})();
</script>
"""
```

```@example tutorial-adjustment
Base.HTML(html) # hide
```

### Check the adjustment set in Julia

`@dag` keeps the scientific declaration readable. `derive_graph` supplies the
directed graph and its identity-to-index map for the certificate API. Build the
name map from those identities rather than assuming a vertex order.


```@example tutorial-adjustment
# Named queries work directly on the authored state.
@assert backdoor_adjustment_set(study) == Set([:W])
@assert !d_separated(study, :A, :Y, [:W])
# The certificate API takes a graph and a name map.
(; graph, id_to_idx) = derive_graph(study)
g = graph
names = Dict(index => Symbol(id.value) for (id, index) in id_to_idx)
query = TotalEffectQuery(:A, :Y)
result = identify(g, query; node_names = names)

@assert result.identifiable && result.strategy == :backdoor
@assert result.adjustment == [:W]
result.adjustment
```

Adjust for age. It blocks paths such as `A ← W → Y`, which otherwise mix the
effect of burden with differences in the ages of the animals. Including `M` in
the adjustment set would block part of the total effect. Conditioning on `C`
would open the collider path `A → C ← Y`. Restricting the cohort to animals
caught alive at the end would also leave out every animal that died.
[Pearl (1995)](https://doi.org/10.1093/biomet/82.4.669) ·
[Cinelli, Forney & Pearl (2024)](https://doi.org/10.1177/00491241221099552)

## Estimate the survival contrast

### Start with the crude comparison

First pool the age classes within each burden level. Adults have higher survival
within either level and make up a larger share of the high-burden group.

```@example tutorial-adjustment
# Rows are juvenile and adult. Columns are low and high burden.
enrolled = [40 10; 10 40]
survived = [24 5; 9 32]
crude = vec(sum(survived; dims = 1) ./ sum(enrolled; dims = 1))

@assert crude ≈ [0.66, 0.74]
crude
```

Crude survival is 66% at low burden and 74% at high burden, a difference of
**−8 percentage points**.

### Standardise to a common age distribution

Calculate survival at low and high burden within each age class. Then average
each set of proportions using the age distribution of **all** enrolled animals.
This calculation needs observations at both burden levels in each age class.
The [adjustment guide](adjustment.md) derives the formula and states the
assumptions for its causal interpretation.

```@example tutorial-adjustment
age_weights = vec(sum(enrolled; dims = 2)) ./ sum(enrolled)
within_age = survived ./ enrolled
standardised = vec(sum(age_weights .* within_age; dims = 1))

@assert standardised ≈ [0.75, 0.65]
standardised
```

The age-standardised survival risks are 75% at low burden and 65% at high
burden, an estimated benefit of **10 percentage points** for low burden under
the assumed model. Using the same age weights at both burden levels reverses the
sign of the comparison in this synthetic cohort.

## Reassess the causal conclusion

### Add an unmeasured common cause

Suppose baseline condition `U` affects both parasite burden and survival, and
the study did not measure it. Add `U` to the model explicitly.

```@example tutorial-adjustment
g_hidden = copy(g)
add_vertex!(g_hidden)
U = nv(g_hidden)
add_edge!(g_hidden, U, A)
add_edge!(g_hidden, U, Y)

with_condition = identify(g_hidden, query; node_names = merge(names, Dict(U => :U)))
@assert with_condition.identifiable && with_condition.adjustment == [:W, :U]
@assert !CausalDynamics.is_valid_adjustment_set(g_hidden, A, Y, Set([W]))
with_condition.adjustment
```

This call searches among the graph's vertices, so it returns the set it would
use **if both variables were measured**. The study can supply age alone, which
leaves `A ← U → Y` open. The age-standardised contrast thus loses its causal
interpretation under this revised model. The scope of this call is backdoor
adjustment. For other strategies and what the result fields certify, see the
[identification reference](api/identification.md) and the
[worked frontdoor example](examples.md#Frontdoor-Criterion).

## Continue with a related analysis

When follow-up changes what is observed, consider [selective outcome observation](tutorial-selection.md)
and [irregular visit intervals](tutorial-transitions.md) before choosing an estimator.


- To reproduce and revise the causal figure, use [DAGMakie’s causal-diagram tutorial](https://simonab.github.io/DAGMakie.jl/dev/tutorial-causal-diagrams/).
- To estimate the effect of a policy that changes naturally occurring exposure, use the [CausalTargeted policy tutorial](https://simonab.github.io/CausalTargeted.jl/dev/tutorial-policy/).
- To ask how an effect operates through a mediator, use the [CausalMediation tutorial](https://simonab.github.io/CausalMediation.jl/dev/tutorial-mediation/).
- To model treatment and carry-over over several occasions, use [CausalWorkbench’s temporal tutorial](https://simonab.github.io/CausalWorkbench.jl/dev/tutorial-temporal/).
