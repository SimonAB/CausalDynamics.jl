# SCM Framework

Structural Causal Models (SCMs) encode a causal graph together with deterministic
structural equations ``X_i = f_i(\mathrm{Pa}(X_i), U_i)`` over endogenous nodes
and unmodelled exogenous noise `U`. Prefer [`@scm`](@ref) to author a named
[`GraphSCM`](@ref), [`simulate_scm`](@ref) / `rand` for forward simulation,
[`intervene`](@ref) with [`Do`](@ref) for graph surgery, and
[`compute_counterfactual`](@ref) for factual versus counterfactual outcomes under
shared exogenous draws. Low-level [`do_intervention`](@ref) /
[`apply_intervention`](@ref) remain available. Note that [`SymbolicSCM`](@ref)
is **experimental** (a placeholder for future ModelingToolkit integration).

For mechanism-backed SCMs (`graphscm_with_mechanisms`), L3 noise abduction, and
typed interventions such as `SetState`, see
[Mechanisms, representations & contracts](mechanisms_contracts.md).

## Authoring with `@scm`

Prefer [`@scm`](@ref) whenever the model must be **executable**: simulation,
`do(·)`, and shared-`U` counterfactuals. Prefer DAGMakie
[`@dag`](https://simonab.github.io/DAGMakie.jl/dev/guide/authoring/) when you
only need structure (identification, query roles, DAGitty / tldraw interchange).

| Need | Prefer | Object |
|------|--------|--------|
| Structure only (arrows, roles, identification plots) | DAGMakie `@dag` | `DAGState` |
| Structure + mechanisms (simulate / intervene / CF) | **`@scm`** (this package) | named `GraphSCM` |

```julia
using CausalDynamics, DAGMakie, CairoMakie, DataFrames

scm = @scm begin
    Z := u
    X := Z + u
    Y := 2X + Z + u
end

d_separated(scm, :X, :Y, :Z)
backdoor_adjustment_set(scm, :X, :Y)
df = rand(scm, 500)                    # DataFrame of i.i.d. draws
scm_do = intervene(scm, Do(:X => 2.0))  # shared Do token; `do` is a Julia keyword
dagfigure(scm)                         # Quarto-friendly Figure
```

Integer-keyed `Dict{Int, Function}` constructors remain supported for
low-level work; `@scm` is the preferred teaching and notebook path because
parents and exogenous draws are named, and structural assignments compile
directly into typed Julia closures for fast `simulate_scm` and `rand(rng, scm)`
sampling.

```@docs
@scm
Do
intervene
```

## Equations and counterfactuals

```@docs
AbstractSCM
GraphSCM
variable_index
SymbolicSCM
simulate_scm
compute_counterfactual
```

## Interventions

```@docs
DoIntervention
apply_intervention
do_intervention
counterfactual_graph
```
