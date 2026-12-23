## Registration status

Version **0.10.5** is prepared for General registration. Name-first methods on a
DAGMakie `DAGState` now respect `↔` arcs and latent nodes; earlier releases
ignore both.

Version **0.10.0** is prepared for General registration. See the
[release notes](CHANGELOG.md) for the changes and supported versions.

Version **0.9.1** is prepared on `main` for General registration. It adds
`diffusion_graphs` and exact linear Gaussian SDE transitions (piecewise inputs,
initial resets, constant path interventions, and successive windows).

Version **0.9.0** is on General
([#180122](https://github.com/JuliaRegistries/General/pull/180122), merged
2026-12-12) at commit `b2f7e5c`. It ships native Graphs.jl identification,
direct temporal `identify` from lag templates, Julia 1.13 / RxInfer 6
requirements, and drops CausalInference as a hard dependency.

Version **0.5.2** was prepared earlier on `main` and superseded by later tip
releases before a dedicated General registration of that patch.

Version **0.5.1** is on General ([#176025](https://github.com/JuliaRegistries/General/pull/176025),
merged 2026-11-13; tree `af8a72ab0fff4c35748b1e4f0fbd5047f1a93744`)
and identified by tag [`v0.5.1`](https://github.com/SimonAB/CausalDynamics.jl/releases/tag/v0.5.1)
at commit `6bc8058`. It adds exact known-parameter linear Gaussian state
inference and joint trajectory covariance. Experimental nonlinear inference
on the development tip is not part of this registered release.

Source release **0.5.0** is on General ([#175631](https://github.com/JuliaRegistries/General/pull/175631), merged 2026-11-10; tree `a8ec7e36ff0846661452fe340a2ee98d4ce62a2c`) and identified by tag `v0.5.0`.

CausalDynamics.jl is on the Julia **General** registry.

Install: `Pkg.add("CausalDynamics")`. The development branch requires Julia **1.13+**.

| Version | Status |
|---------|--------|
| **0.5.2** | Prepared on `main` (pending General registration) |
| **0.5.1** | On General ([#176025](https://github.com/JuliaRegistries/General/pull/176025), merged 2026-11-13); tagged `v0.5.1` |
| **0.5.0** | On General ([#175631](https://github.com/JuliaRegistries/General/pull/175631), merged 2026-11-10); TagBot tagged `v0.5.0` |
| **0.3.16** | On General ([#163619](https://github.com/JuliaRegistries/General/pull/163619)) |
| **0.4.0** | On General ([#163649](https://github.com/JuliaRegistries/General/pull/163649), merged 2026-08-05) |
| **0.4.7** | On General (tree `501f55ee96f4098690befdca0d6240999df6ee90`); TagBot tagged `v0.4.7` |
| **0.4.6** | On General ([#166644](https://github.com/JuliaRegistries/General/pull/166644), merged 2026-08-31) — `family_outcome`, session slice, missingness `:structural_skip` |
| **0.4.5** | Shipped in 0.4.6 tip (session-slice planner) |
| **0.4.4** | Shipped in 0.4.6 tip (`EstimationPlan.family_outcome`) |
| **0.4.3** | On General — panel bridge, OutcomeKind, empirical EstimationPlan, occasion resolution |
| **0.4.2** | Skipped on General |
| **0.4.1** | On General ([#163720](https://github.com/JuliaRegistries/General/pull/163720), merged 2026-08-06) |

Version **0.5.0** is registered and tagged. It includes the orthogonal temporal
semantics, API changes listed in the changelog, and RxInfer 6 compatibility.

TagBot uses the repository-scoped `DOCUMENTER_KEY` deploy key to push tags.
GitHub rejected automatic 0.5.1 release publication because its default Actions
token lacked workflow permission; the release was published with the
authenticated maintainer account. Releases containing workflow changes may
require a suitably scoped release credential or maintainer publication.

## 0.4.7 register steps

Registration is complete; [General](https://github.com/JuliaRegistries/General/blob/master/C/CausalDynamics/Versions.toml)
contains **0.4.7**, and TagBot tagged `v0.4.7` at `b53d8f1`.

## 0.4.6 register steps

1. Push `main` with `version = "0.4.6"`
2. Comment `@JuliaRegistrator register` on [issue #7](https://github.com/SimonAB/CausalDynamics.jl/issues/7)
3. General AutoMerge — done ([#166644](https://github.com/JuliaRegistries/General/pull/166644)); TagBot tagged `v0.4.6`

## 0.4.3 register steps

1. Push `main` with `version = "0.4.3"` — done (`cc36948`, doc fix `c421371`)
2. Comment `@JuliaRegistrator register` — done (issue #7)
3. General AutoMerge — pending

## 0.4.2 register steps

1. Push `main` with `version = "0.4.2"` — done (`e0af719`)
2. Comment `@JuliaRegistrator register` — done ([issue #7](https://github.com/SimonAB/CausalDynamics.jl/issues/7#issuecomment-5414845977))
3. General AutoMerge — pending

## 0.4.1 register steps

1. Push `main` with `version = "0.4.1"` — done (`01f7c38`)
2. Comment `@JuliaRegistrator register` — done ([issue #7](https://github.com/SimonAB/CausalDynamics.jl/issues/7))
3. General AutoMerge — **merged** ([#163720](https://github.com/JuliaRegistries/General/pull/163720)); TagBot tagged `v0.4.1`

## Prerequisites

1. **DAGMakie on General** — `0.1.11` is registered; required by the
   temporal plotting extension (`dagplot_temporal`).
2. **CausalInference on General** — independent reference for the graph comparison job only.
3. **Core tests pass without DAGMakie** in default `[targets] test`.
4. **No `[sources]`** in `Project.toml` (path deps are CDCS-only).

## Downstream

- **CausalMediation.jl** **0.1.2** is on General; requires `CausalDynamics = "0.4"` (uses `moc` / mediation strategies).
- **CausalTargeted.jl** **0.3.29** is on General and requires CausalDynamics **0.4.7+** for `CDMProvenance`.
