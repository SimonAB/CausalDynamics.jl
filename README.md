# CausalDynamics.jl

[![Build Status](https://github.com/SimonAB/CausalDynamics.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/SimonAB/CausalDynamics.jl/actions/workflows/CI.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21703325.svg)](https://doi.org/10.5281/zenodo.21703325)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://simonab.github.io/CausalDynamics.jl/dev/)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/invenia/BlueStyle)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Part of the [Causal Dynamics of Complex Systems (CDCS)](https://simonab.github.io/cdcs/) Julia package ecosystem. An early draft of [*Causal Dynamics of Complex Systems*](https://simonab.github.io/causal-dynamics-book/) uses the packages as a pedagogical implementation.

CausalDynamics brings together published methods for causal identification and structural modelling. The algorithms are implemented directly in Julia from their mathematical specifications. See [Related literature and software](#related-literature-and-software) for the original papers and companion tools.

CausalDynamics provides causal graph operations and identification for structural
and discrete-time dynamical models (CDMs): d-separation, backdoor / frontdoor /
IV criteria, `GraphSCM` simulation, `do(·)` interventions, and counterfactuals.
Optional DAG figures via [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl);
optional variational backdoor inference via RxInfer / GraphPPL.

**Design principles:** [DESIGN.md](DESIGN.md) · [BOUNDARIES.md](BOUNDARIES.md) ·
[ecosystem](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md)

> On the Julia **General** registry (`Pkg.add("CausalDynamics")`). Requires Julia **1.13+**.
> Registry tracking: [REGISTRATION.md](REGISTRATION.md).

## Installation

```julia
using Pkg
Pkg.add("CausalDynamics")
using CausalDynamics
```

Version **0.5.1** is registered in General and adds exact known-parameter
linear Gaussian filtering, smoothing and joint trajectory covariance.
API changes are listed
in [CHANGELOG.md](CHANGELOG.md); install compatible CDCS package versions when
following the current examples.

Development tip of `main`:

```julia
Pkg.add(url="https://github.com/SimonAB/CausalDynamics.jl.git")
```

From a local clone:

```julia
Pkg.develop(path="path/to/CausalDynamics.jl")
```

Optional DAG plots ([DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl) on General):

```julia
Pkg.add("DAGMakie")
using DAGMakie, CairoMakie
```

Book authoring uses registry GraphMakie 0.6.6; DAGMakie owns causal-specific
label alignment and related figure behaviour.

## Quick start

Confounding graph $Z \to X$, $Z \to Y$, $X \to Y$; adjust for $Z$:

```julia
using CausalDynamics, Graphs

g = DiGraph(3)
add_edge!(g, 1, 2)  # Z → X
add_edge!(g, 1, 3)  # Z → Y
add_edge!(g, 2, 3)  # X → Y

d_separated(g, 2, 3, [1])                  # false: X → Y remains open
adj_set = backdoor_adjustment_set(g, 2, 3)   # Set([1]) = {Z}
```

Conditioning on `Z` blocks the backdoor path `X ← Z → Y`, but not the direct
causal path `X → Y`. Therefore, `Z` is a valid backdoor adjustment set even
though `X` and `Y` are not d-separated given `Z`.

Plot with DAGMakie (after `using DAGMakie`):

```julia
using DAGMakie, CairoMakie
fig = plot_backdoor_paths(g, 2, 3; node_labels = ["Z", "X", "Y"])
```

SCM intervention sketch (prefer `@scm` for named structure + mechanisms;
use DAGMakie `@dag` when you only need the graph for identification):

```julia
scm = @scm begin
    Z := u
    X := Z + u
    Y := 2X + Z + u
end
U = Dict(:Z => 1.0, :X => 0.5, :Y => -0.3)
factual = simulate_scm(scm, U)
intervened = simulate_scm(intervene(scm, Do(:X => 10.0)), U)
```

## Ecosystem

| Package | Role |
|---------|------|
| **CausalDynamics** | Graphs, identification, `GraphSCM` / discrete-time CDMs |
| [CausalTargeted.jl](https://github.com/SimonAB/CausalTargeted.jl) | Cross-fitted LMTP, MSM, DiD, and Bayesian g-computation |
| [CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl) | Interventional, natural, organic, and controlled direct mediation |
| [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl) | DAG figures and interactive browser DAG Studio (`dag_studio`) |
| [CausalWorkbench.jl](https://github.com/SimonAB/CausalWorkbench.jl) | Interactive browser workbench extending `dag_studio` with temporal unrolling, shared-`U` simulation, data falsification, certified LMTP, Quarto widgets, Tailscale rooms, and MCP |
| Application repos | Cohort data, registries, concordance (thin) |

### Compared with R and Python

| Need | This package | Familiar elsewhere |
|------|--------------|--------------------|
| d-separation / backdoor / frontdoor / IV | Yes | dagitty, DoWhy |
| Typed `identify` → certificate | **Unique** (`IdentificationResult`) | Partial |
| Discrete-time CDM + shared-`U` trajectories | **Unique** | Rare |
| Temporal unroll / SciML continuous CDM | **Unique** | Partial / custom |

**Choose this** when you want identification and dynamical simulation to share types with Julia estimation and Makie figures. **Prefer dagitty / DoWhy** for GUI-first or existing Python four-step pipelines.

Full matrices: [ECOSYSTEM_COMPARISON.md](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/ECOSYSTEM_COMPARISON.md) ·
[Documenter comparison](https://simonab.github.io/CausalDynamics.jl/dev/comparison/).

## Temporal adjustment

For a single effect, `identify(spec, query; horizon = T)` accepts a
`TemporalDAGSpec` and a `TemporalEffectQuery`. It constructs only the
ancestral graph needed for adjustment and streams the full graph digest.
Use `temporal_backdoor_adjustment_nodes(spec, query; horizon = T)` for
adjustment alone. Reuse an existing unrolling for repeated queries.
See the [worked example](https://simonab.github.io/CausalDynamics.jl/dev/api/time_graphs/#Direct-temporal-identification).

## Testing and validation

CI runs `Pkg.test()` on Julia **1.13** (macOS and Ubuntu), with focused state
inference checks on Julia **1.13** and RxInfer **6**. Package `test/`
is the merge gate; Quarto stress notebooks are pre-ship / methods probes (see
[STRESS.md](STRESS.md)). Default `Pkg.test` is contract-focused; set
`UNIT_STRESS=1` to also run large-panel / Monte Carlo representation recovery
in `test/test_representation.jl`.

| Guardrail | What we exercise | Where |
|-----------|------------------|-------|
| **Unit / API** | d-separation, backdoor / frontdoor / IV, typed `identify`, SCM / discrete-time CDM, observation masks, Structural / Dynamical missingness, `RepresentationSpec`, mechanisms (static / ODE / generative), policies, transport queries, temporal unrolling | `test/` |
| **Synthetic recovery** | SCM intervention vs factual, OLS slope checks, linear representation oracle, Lux mechanism training, incomplete panels | `test/test_scm.jl`, `test/test_representation.jl`, `test/test_mechanism*.jl`, `test/test_cdm.jl` |
| **Integration / extensions** | TMLE bridge, native frontdoor, SciML ODE parents, RxInfer (optional), Associations / PC discovery, Lux weakdep | `test/test_integration.jl`, `test/test_frontdoor_ci.jl`, `test/test_sciml.jl`, `test/test_rxinfer.jl`, `test/test_discovery.jl` |
| **Reference concordance** | Interventional embedding entropy vs MATLAB reference port | `test/test_iee.jl`, `test/reference_iee_matlab.jl` |
| **Edge / contract tests** | Invalid inputs, MNAR refusal, certificate separation, dense frontdoor graphs | `test/test_missingness_*.jl`, `test/test_clarity_surface.jl` |
| **Opt-in unit stress** | Large $n\times p$ encode and Monte Carlo oracle rates (`UNIT_STRESS=1`) | `test/test_representation.jl` |
| **Stress (pre-ship)** | Wide panels, Lux 1D-CNN encoder stub, ODE residuals under `do`, generative L3 abduction | [docs/stress/deep_scm_stress.qmd](docs/stress/deep_scm_stress.qmd) |
| **Estimation hand-off** | Codes → LMTP / mediation / missing $Y$ (sibling notebook) | [CausalTargeted deep SCM estimation stress](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/stress/deep_scm_estimation_stress.qmd) |

If you have a scenario that should be harder to pass (tighter oracle bounds, messier missingness, larger real cohorts), please open an issue — we welcome stress cases that expose gaps before users do.

## Reproducible case studies

Each case study verifies numerical parity against an upstream reference implementation on identical inputs, reports warmed in-memory benchmarks on arm64, and embeds the system in a `DiscreteTimeCDM` for counterfactual evaluation. Full details, figures, and scripts are on the [Case Studies](https://simonab.github.io/CausalDynamics.jl/dev/showcases/) page ([`docs/src/showcases.md`](docs/src/showcases.md)).

| Study | Parity & benchmark (arm64) | Dynamical extension (`DiscreteTimeCDM`) | Details |
|---|---|---|---|
| **Sugihara et al. (2012)**, *Science* ([doi:10.1126/science.1227079](https://doi.org/10.1126/science.1227079)) | Max `\|C++ − Julia\|` `5.27e-16` (seq.) and `5.55e-17` (random) vs `cppEDM` v1.15.4; `2.59–2.87×` faster (1 thread) | Matched `n = 320` direct-coupling vs shared-driver models (factual `\|Δ\| ≤ 4.44e-16`; identical Granger & CCM) diverge under `do(X_160 += 1)` (`0.560` vs `0.000` lag-1) | [Case Studies](https://simonab.github.io/CausalDynamics.jl/dev/showcases/#sugihara) |
| **Miguel & Kremer (2004)**, *Econometrica* ([doi:10.1111/j.1468-0262.2004.00481.x](https://doi.org/10.1111/j.1468-0262.2004.00481.x)); audit Aiken et al. (2015) ([doi:10.1093/ije/dyv127](https://doi.org/10.1093/ije/dyv127)) | Max `\|R − Julia\|` `1.45e-13` (coef) / `1.27e-14` (WCB SE) on `N = 56,496` Table IX; `2.53×` WLS+HC1, `23.85×` (1t) / `29.56×` (20t) 999-draw WCB vs R 4.6.1 | 5-year, 2,000-draw paired trajectories: single pulse rebounds `+9.66 pp` by Year 5; coordinated biannual MDA cuts prevalence `−39.42 pp` vs `−7.41 pp` local annual | [Case Studies](https://simonab.github.io/CausalDynamics.jl/dev/showcases/#miguel-kremer) |
| **NHEFS (Hernán & Robins)** | IPW / g-formula parity vs R on complete cases (`N = 1,566`) to `2.94e-13` (in CausalTargeted showcase) | Annual cessation–weight CDM: sustained quit `+3.50` kg vs continue by year 11; pulse retains `+0.32` kg | [Case Studies](https://simonab.github.io/CausalDynamics.jl/dev/showcases/#nhefs) |
| **Cinelli, Forney & Pearl (2024)** | `18 / 18` good/bad-control certificates match expected status, Z-validity, and diagnostics | Front-door smoke–tar–cancer sketch identified (`strategy = frontdoor`) | [Case Studies](https://simonab.github.io/CausalDynamics.jl/dev/showcases/#cinelli) |

## Integrations

Shipped in **0.5.1**, the RxInfer integration includes exact known-parameter
linear Gaussian filtering, smoothing, sequential updates and cross-time
covariance, recording whether Gaussian messages or analytic Kalman/RTS
calculations were used. See [linear state inference](docs/src/linear_bayesian_states.md)
and the [validation report](docs/LINEAR_STATE_VALIDATION.md).

The development API also provides experimental scalar nonlinear filtering and
smoothing with known noise and one joint local Gaussian approximation. It
supports missing observations and timed continuation; it is not part of the
registered 0.5.1 release. See [the nonlinear guide](docs/src/nonlinear_states.md)
and [validation](docs/NONLINEAR_STATE_VALIDATION.md), including a two-well case
where the Gaussian covariance is substantially inaccurate.

- **[TMLE.jl](https://github.com/TARGENE/TMLE.jl)** — identify adjustment sets, then estimate CM / ATE / AIE (`prepare_for_tmle`)
- **[RxInfer](https://github.com/ReactiveBayes/RxInfer.jl) / [GraphPPL](https://github.com/ReactiveBayes/GraphPPL.jl)** — optional extension for variational backdoor heads (RxInfer 6)
- **[DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl)** — optional extension for DAG figures (`plot_causal_graph`, `plot_backdoor_paths`, …)
- **[Associations.jl](https://github.com/JuliaDynamics/Associations.jl)** — optional PC / OCE discovery bridge
- **Representation bridge** — `RepresentationSpec` / `encode_to_panel` compress high-dim tensors (spectra, images) to low-dim **code** columns for identification and estimation (no Flux/Lux hard dependency; user-supplied encoder). Example: `examples/representation_bridge.jl`.
- **Deep mechanisms** — `MechanismSpec` / Lux weakdep for parent-constrained $f_i$ and ODE residuals (`examples/mechanism_ude.jl`, `examples/mechanism_scm.jl`).
- **Generative L3** — `:generative` additive-noise abduction / counterfactuals on codes (`examples/mechanism_counterfactual.jl`).

## Related packages

| Package | Role |
|---------|------|
| [TMLE.jl](https://github.com/TARGENE/TMLE.jl) | Point-treatment TMLE / OSE / C-TMLE (CM, ATE, AIE) |
| [CausalTargeted.jl](https://github.com/SimonAB/CausalTargeted.jl) | Continuous MTP / LMTP, MSM, DiD, and Bayesian g-computation |
| [CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl) | Interventional, natural, organic, and controlled direct mediation |
| [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl) | DAG figures and interactive browser DAG Studio (`dag_studio`) |
| [CausalWorkbench.jl](https://github.com/SimonAB/CausalWorkbench.jl) | Interactive browser workbench extending `dag_studio` for temporal unrolling, simulation, falsification, and shared rooms |
| [CausalTables.jl](https://github.com/salbalkus/CausalTables.jl) | SCM-aware tables; often paired with TMLE.jl |
| [CausalInference.jl](https://github.com/mschauer/CausalInference.jl) | Structure learning and classical graphical criteria |

## Documentation

Certificates use the versioned `cdcs.certificate.v2` schema. Semantic identity
(graph, mechanisms, observation, intervention, estimand and identification) is
kept separate from runtime metadata such as Julia version, threads and solver
details. Use `certificate_envelope` when passing `CDMProvenance` between
packages.

- [Documenter site](https://simonab.github.io/CausalDynamics.jl/dev/) (API, examples, live DAGMakie figures)
- [References](https://simonab.github.io/CausalDynamics.jl/dev/references/) — DOIs / BibTeX keys
- [Deep SCM stress](STRESS.md) — Quarto ([qmd](docs/stress/deep_scm_stress.qmd)); encode / CNN stub / mechanisms / L3; [Documenter](https://simonab.github.io/CausalDynamics.jl/dev/stress/)
- [Stack stress (Targeted)](https://github.com/SimonAB/CausalTargeted.jl/blob/main/STRESS.md) — estimation path ([qmd](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/stress/stress_validation.qmd)); [Documenter](https://simonab.github.io/CausalTargeted.jl/dev/stress_validation/)
- [CDCS book](https://simonab.github.io/causal-dynamics-book/) — narrative companion

Full bibliography: [docs/src/references.md](docs/src/references.md).
Estimation-layer citations live in
[CausalTargeted.jl](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/src/references.md).

## Acknowledgements

Developed in the [CDCS Julia package set](https://github.com/SimonAB/causal-dynamics-book/tree/main/packages).
Maintainer: [Simon A. Babayan](https://orcid.org/0000-0002-4949-1117).

Native graphical identification uses Graphs.jl. The reference tests compare
separation and adjustment against [CausalInference.jl](https://github.com/mschauer/CausalInference.jl),
which also supplied the original frontdoor regression fixtures.
Optional discovery and estimation bridges reuse
[Associations.jl](https://github.com/JuliaDynamics/Associations.jl) and
[TMLE.jl](https://github.com/TARGENE/TMLE.jl). Closest R companions for
graphical modelling are [dagitty](https://cran.r-project.org/package=dagitty)
and [ggdag](https://cran.r-project.org/package=ggdag).

## Related literature and software

This package provides Julia-native implementations of the following papers
(full list in [docs/src/references.md](docs/src/references.md)):

- Pearl (2009). *Causality* (2nd ed.). Cambridge University Press — d-separation, `do(·)`, adjustment
- Shpitser & Pearl (2006). Identification of joint interventional distributions. *AAAI*
- van der Zander, Liśkiewicz & Textor (2019). Separators and adjustment sets. *Artificial Intelligence*. [arXiv:1803.00116](https://arxiv.org/abs/1803.00116) — ancestral separators
- Wienöbst, van der Zander & Liśkiewicz (2024). Linear-time front-door adjustment. *AAAI*. [arXiv:2211.16468](https://arxiv.org/abs/2211.16468)
- Pearl (2001); Robins & Greenland (1992); VanderWeele (2015). Mediation identification (`MediationQuery`)

Related software: [CausalInference.jl](https://github.com/mschauer/CausalInference.jl),
[Graphs.jl](https://github.com/JuliaGraphs/Graphs.jl),
[DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl),
[CausalTargeted.jl](https://github.com/SimonAB/CausalTargeted.jl),
[CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl),
R [dagitty](https://cran.r-project.org/package=dagitty) /
[ggdag](https://cran.r-project.org/package=ggdag).

## License

MIT License — see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff) or:

```bibtex
@software{causaldynamics2026,
  author = {Babayan, Simon A.},
  title  = {CausalDynamics.jl: Causal graph operations and identification for CDMs},
  year   = {2026},
  doi    = {10.5281/zenodo.21703325},
  url    = {https://github.com/SimonAB/CausalDynamics.jl}
}
```
