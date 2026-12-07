# Examples

For a step-by-step introduction to d-separation, backdoor adjustment, mediation
diagrams, and basic `GraphSCM` simulation on the three-node confounding graph,
start with [Getting Started](getting-started.md). The examples below cover
frontdoor adjustment, instrumental variables, cross-site transportability,
collider counterfactuals, and discrete-time dynamical trajectories.

## Identification

### Frontdoor Criterion

```@example examples-frontdoor
using CausalDynamics, DAGMakie, CairoMakie
nothing # hide
```

```@example examples-frontdoor
# Frontdoor example: U → X → M → Y, U → Y
model_fd = @dag begin
    U → X → M → Y
    U → Y
    exposure = X
    outcome = Y
    latent = U
end
(; graph, id_to_idx) = derive_graph(model_fd)
x_fd, y_fd = id_to_idx[NodeID("X")], id_to_idx[NodeID("Y")]

# Find frontdoor mediator sets (each set is a valid Z)
mediator_sets = find_frontdoor_mediators(graph, x_fd, y_fd)  # [Set([3])]
mediator_nodes = reduce(union, mediator_sets; init = Set{Int}())

fig = plot_causal_graph(
    graph;
    node_labels = ["U", "X", "M", "Y"],
    highlight_nodes = mediator_nodes,
)
fig
```

### Instrumental variables (unmeasured confounding)

When an unmeasured confounder `U` affects both exposure `A` and outcome `Y`,
no backdoor adjustment set over the observed variables exists. A variable `Z`
that shifts `A` without directly affecting `Y` (such as randomised treatment
encouragement or a Mendelian genetic variant) is a valid **instrumental
variable** (Pearl, 2009; Imbens & Rubin, 2015).

```@example examples-iv
using CausalDynamics, DAGMakie
nothing # hide
```

```@example examples-iv
# Z (encouragement), U (unmeasured quality), A (parasite load), Y (survival)
model_iv = @dag begin
    Z → A → Y
    U → A
    U → Y
    exposure = A
    outcome = Y
    latent = U
end
(; graph, id_to_idx) = derive_graph(model_iv)
z, u, a, y = (id_to_idx[NodeID(name)] for name in ("Z", "U", "A", "Y"))

(
    instruments = find_instruments(graph, a, y),
    z_is_valid = is_valid_instrument(graph, z, a, y),
    u_is_valid = is_valid_instrument(graph, u, a, y),
)
```

### Cross-site transportability (`TransportQuery`)

To transport a causal effect from one study site or population to another when
covariate distributions differ across sites (marked by a domain variable `S`
affecting `W`), use [`TransportQuery`](@ref) (Bareinboim & Pearl, 2016):

```@example examples-transport
using CausalDynamics, DAGMakie
nothing # hide
```

```@example examples-transport
# S (site / selection), W (age), A (exposure), Y (survival)
g_tr = @dag begin
    S → W → A → Y
    W → Y
    exposure = A
    outcome = Y
end

id_tr = identify(
    g_tr,
    TransportQuery(:A, :Y, [:S]; source = :site_a, target = :site_b),
)
(identifiable = id_tr.identifiable, strategy = id_tr.strategy, adjust = id_tr.adjustment)
```

## SCM Framework

### Static `GraphSCM`, colliders, and counterfactuals

A [`GraphSCM`](@ref) binds structural equations to a DAG so you can simulate
data under observational conditions or interventions and compute individual
counterfactuals holding exogenous noise `U` constant (Pearl, 2009; Cinelli,
Forney & Pearl, 2024). Prefer [`@scm`](@ref) and [`Do`](@ref) for named
assignments; use DAGMakie `@dag` only when you need structure without mechanisms.

```@example examples-scm
using CausalDynamics

# W (age), A (infection), Y (survival score), C (trap capture, collider)
scm = @scm begin
    W := u
    A := 0.5W + u
    Y := -1.2A + 0.8W + u
    C := 0.6A - 0.5Y + u
end

# Confirm C is excluded from the backdoor adjustment set for A → Y
adj = backdoor_adjustment_set(scm, :A, :Y)

# Individual counterfactual: what if this animal's infection A were set to 0.0?
# U is exogenous noise (abduced), not the observed outcomes.
U = (W = 1.0, A = 0.8, Y = -0.2, C = 0.1)
cf = compute_counterfactual(scm, Do(:A => 0.0), U)
(
    adjust_nodes = adj,
    factual_A = round(cf.factual[:A]; digits = 2),
    factual_Y = round(cf.factual[:Y]; digits = 2),
    cf_Y_under_do0 = round(cf.counterfactual[:Y]; digits = 2),
)
```

## Discrete-time CDM

### Trajectories, counterfactuals, policies, and g-computation

A [`DiscreteTimeCDM`](@ref) models systems whose state evolves across discrete
occasions with feedback (Robins, 1986; Hernán & Robins, 2020). Note the time-index
convention: unrolled [`TemporalDAGSpec`](@ref) graphs use ``t = 0:T`` (with
``t = 0`` as baseline), whereas `DiscreteTimeCDM` trajectories and
[`simulate_panel`](@ref) use Julia 1-based indexing ``t = 1:T``. Beyond
predetermined [`DoSequence`](@ref) interventions, [`policy`](@ref) defines a
**state-dependent** rule (for example, treating an animal only when its load
exceeds a threshold) and [`g_computation`](@ref) estimates the resulting
interventional mean by Monte Carlo.

```@example examples-cdm
using CausalDynamics, Random

cdm = DiscreteTimeCDM(
    [:load, :treat, :cond];
    initialise = (rng) -> (load = 1.0, treat = 0.0, cond = 0.0),
    sample_noise = (rng, state, t) -> (
        u_l = 0.3 * randn(rng),
        u_t = 0.2 * randn(rng),
        u_c = 0.3 * randn(rng),
    ),
    step = (state, t, noise, intervention) -> begin
        nat_treat = state.load > 1.2 ? 1.0 : 0.0
        treat = intervention_value(intervention, :treat, t, nat_treat, state)
        load = max(0.0, 0.8 * state.load - 0.5 * treat + 0.4 + noise.u_l)
        cond = 0.6 * state.cond - 0.4 * load + noise.u_c
        (load = load, treat = treat, cond = cond)
    end,
)

T = 6
factual = simulate(cdm, T; rng = Random.Xoshiro(1))
cf = counterfactual(cdm, factual.noise; intervention = do_sequence(:treat, fill(1.0, T)))

# Compare never-treat vs threshold policy via Monte Carlo g-computation
pol_never = do_sequence(:treat, fill(0.0, T))
pol_thresh = policy(:treat, (state, t) -> state.load > 0.8 ? 1.0 : 0.0)

g_never = g_computation(cdm, T, :cond; intervention = pol_never, n = 200, rng = Random.Xoshiro(2))
g_thresh = g_computation(cdm, T, :cond; intervention = pol_thresh, n = 200, rng = Random.Xoshiro(2))

(
    factual_end_cond = round(factual.series[:cond][end]; digits = 2),
    cf_always_treat = round(cf.series[:cond][end]; digits = 2),
    mean_never_treat = round(g_never.mean; digits = 2),
    mean_threshold_policy = round(g_thresh.mean; digits = 2),
)
```

### Latent-to-observed bridge (`ObservationBridge`)

When a biological state (such as true parasite burden `load`) is measured
indirectly or with delay (for example, a lab assay `assay` reported one step
later), [`ObservationBridge`](@ref) maps latent trajectories onto observed panel
columns and tracks decision-time availability (`available_at`):

```@example examples-cdm
bridge = ObservationBridge(
    Dict(:load => :assay, :treat => :treat, :cond => :cond);
    measure = (st, t) -> (assay = round(st.load; digits = 2), treat = st.treat, cond = st.cond),
    availability = Dict(:assay => 2, :treat => 1, :cond => 1),
)

panel = simulate_observed_panel(
    cdm, 20, 3;
    bridge = bridge,
    timed = [:assay, :treat],
    terminal = [:cond],
    rng = Random.Xoshiro(3),
)

(
    assay_avail_t1 = available_at(bridge, :assay, 1),
    assay_avail_t2 = available_at(bridge, :assay, 2),
    panel_columns = panel.column_order,
)
```

The CDCS book Chapter 28 works the confounded protein / treatment example with this API.

For more examples, see the package's `examples/` directory, [Getting Started](getting-started.md),
[Hierarchical / nested units](hierarchy.md), [Missingness](missingness.md), and
[References](references.md).
For DAG layout and theming beyond these façades, see
[DAGMakie.jl](https://simonab.github.io/DAGMakie.jl/dev/).
