# CausalDynamics.jl

```@meta
CurrentModule = CausalDynamics
```

```@raw html
<div class="cdcs-suite-banner">
  <div class="cdcs-suite-top">
    <span class="cdcs-suite-kicker">CDCS Suite · Julia General Registry</span>
    <div class="cdcs-badges">
      <span class="cdcs-badge cdcs-badge-structural">Structural</span>
      <span class="cdcs-badge cdcs-badge-dynamical">Dynamical</span>
    </div>
  </div>
  <p><strong>CausalDynamics.jl</strong> is part of the <a href="https://simonab.github.io/cdcs/">CDCS</a> suite of Julia packages for causal inference in dynamical and complex systems. It owns causal graphs, identification certificates, structural equations, and discrete- or continuous-time dynamical counterfactuals.</p>
  <div class="cdcs-suite-links">
    <a class="cdcs-suite-portal" href="https://simonab.github.io/cdcs/">CDCS Portal →</a>
    <a href="https://simonab.github.io/CausalTargeted.jl/dev/">CausalTargeted.jl</a>
    <a href="https://simonab.github.io/CausalMediation.jl/dev/">CausalMediation.jl</a>
    <a href="https://simonab.github.io/DAGMakie.jl/dev/">DAGMakie.jl</a>
    <a href="https://simonab.github.io/CausalWorkbench.jl/dev/">CausalWorkbench.jl</a>
    <a href="https://simonab.github.io/causal-dynamics-book/">CDCS Book</a>
  </div>
</div>

<div class="cdcs-install-box">
  <div class="cdcs-install-header"><span>Julia REPL · Install</span><span>Julia 1.13+</span></div>
  <pre><code>using Pkg; Pkg.add("CausalDynamics")</code></pre>
</div>
```

Given a diagram of how variables in a biological or dynamical system influence
one another, CausalDynamics checks whether a causal effect can be identified
from observational or experimental data, determines which covariates to adjust
for (and which to exclude), and simulates interventions and counterfactual
trajectories.

```@raw html
<div class="cdcs-card-grid">
  <div class="cdcs-card">
    <span class="cdcs-card-kicker">Orientation</span>
    <div class="cdcs-card-title">Choosing an approach</div>
```

Match a biological question, estimand, and data structure to the right package and API.

[Choosing an approach →](orientation.md)

```@raw html
  </div>
  <div class="cdcs-card">
    <span class="cdcs-card-kicker">First Analysis</span>
    <div class="cdcs-card-title">Parasite load and survival</div>
```

Specify an intervention, certify adjustment, and interpret an age-standardised survival contrast.

[Start the tutorial →](tutorial-adjustment.md)

```@raw html
  </div>
  <div class="cdcs-card">
    <span class="cdcs-card-kicker">Reference</span>
    <div class="cdcs-card-title">Identification &amp; API</div>
```

Consult the [adjustment guide](adjustment.md) for derivations and the [identification specification](api/identification.md) for the API contract.

```@raw html
  </div>
</div>
```

CausalDynamics provides causal graph operations and identification for structural
and discrete-time dynamical models (CDMs). Identification and estimation names
follow Pearl-style conventions (`d_separated`, `backdoor_adjustment_set`,
`@scm`, `Do` / `intervene`, `DiscreteTimeCDM`, …), implementing Pearl (2009) and
related graphical criteria. CausalDynamics searches for backdoor and frontdoor sets directly on Graphs.jl DAGs.
Temporal identity may use the closed lexicon on [Terminology](terminology.md).
See [Scope](scope.md) for what is in core versus deferred. DOIs:
[References](references.md).

The package covers d-separation and path finding; backdoor, frontdoor, and
instrumental-variable criteria; named `@scm` / `GraphSCM` simulation with
`intervene(scm, Do(:X => x))` and shared-`U` counterfactuals; discrete-time CDMs
(`DoSequence`, trajectory simulation); soft interventions and g-computation; and
time-indexed identification via unrolled lag DAGs. Optional extensions load
DAGMakie plotting, RxInfer / GraphPPL backdoor inference, and Associations.jl
discovery bridges.

## Compared with R and Python

CausalDynamics covers classical graphical identification (like `dagitty` and
`DoWhy`), and pairs typed [`IdentificationResult`](@ref) certificates directly
with discrete-time CDMs, temporal unrolling, and SciML continuous-time models in
Julia. Choose CausalDynamics when certificates and trajectories should feed
Julia estimation and plotting; prefer `dagitty` or `DoWhy` for GUI-first or
existing Python four-step workflows. See [Comparison](comparison.md) and
[ECOSYSTEM_COMPARISON.md](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/ECOSYSTEM_COMPARISON.md).

## Tutorial sequence

Begin with [adjustment and survival](tutorial-adjustment.md), then examine
[selective outcome observation](tutorial-selection.md) and
[irregular follow-up](tutorial-transitions.md). These examples distinguish the
causal question, the observation process and the records supplied to estimation.

## Quick start

A common cause `Z` affects both exposure `X` and outcome `Y`. Declare those
assumptions by name, then ask which variable blocks the backdoor path.

```@example home
using CausalDynamics, DAGMakie, CairoMakie
nothing # hide
```

```@example home
model = @dag begin
    Z → X
    Z → Y
    X → Y
    exposure = X
    outcome = Y
end

adjustment = backdoor_adjustment_set(model)
@assert adjustment == Set([:Z])
@assert !d_separated(model, :X, :Y, [:Z])
(adjustment = adjustment, separated = d_separated(model, :X, :Y, [:Z]))
```

Plot the same model and highlight its adjustment set:

```@example home
dagfigure_backdoor(model; label_position = :inner)
```

Adjusting for `Z` blocks the backdoor path `X ← Z → Y`, while leaving the
direct causal path `X → Y` open. A valid backdoor adjustment set does not
imply d-separation of `X` and `Y` in the original DAG.

DAG figures use [DAGMakie.jl](https://simonab.github.io/DAGMakie.jl/dev/);
CausalDynamics supplies the identification sets that the plot helpers consume.
The `@dag` declaration specifies structure. For executable mechanisms,
interventions and counterfactuals, use [`@scm` and `Do`](api/scm.md).

## Installation

```julia
using Pkg
Pkg.add("CausalDynamics")
```

For the quick-start figure, also install `DAGMakie` and `CairoMakie`:

```julia
Pkg.add(["DAGMakie", "CairoMakie"])
```

See [REGISTRATION.md](https://github.com/SimonAB/CausalDynamics.jl/blob/main/REGISTRATION.md) for newer versions still awaiting registry publication.

## Documentation

- **Guides:** [Choosing an approach](orientation.md) · [Getting Started](getting-started.md) · [Examples](examples.md) · [Scope](scope.md) · [Terminology](terminology.md) · [Comparison](comparison.md)
- **Domains & integrations:** [Hierarchical / nested units](hierarchy.md) · [Missingness](missingness.md) · [Integration](integration.md) · [Stress validation](stress.md) · [API](api/graphs.md)
- **Design:** [DESIGN.md](https://github.com/SimonAB/CausalDynamics.jl/blob/main/DESIGN.md) · [BOUNDARIES.md](https://github.com/SimonAB/CausalDynamics.jl/blob/main/BOUNDARIES.md) · [ecosystem principles](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md)
- [References](references.md) — Pearl, g-methods, discovery, dynamical & temporal ID (DOIs / BibTeX keys)
- Estimation layer: [CausalTargeted.jl references](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/src/references.md)
- Narrative companion: [CDCS Book](https://simonab.github.io/causal-dynamics-book/)
