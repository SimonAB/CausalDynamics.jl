# CausalDynamics.jl

[![Build Status](https://github.com/SimonAB/CausalDynamics.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/SimonAB/CausalDynamics.jl/actions/workflows/CI.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21703325.svg)](https://doi.org/10.5281/zenodo.21703325)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://simonab.github.io/CausalDynamics.jl/dev/)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/invenia/BlueStyle)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Part of the [Causal Dynamics of Complex Systems (CDCS)](https://simonab.github.io/cdcs/) Julia package ecosystem. An early draft of [*Causal Dynamics of Complex Systems*](https://simonab.github.io/causal-dynamics-book/) uses the packages as a pedagogical implementation.

CausalDynamics provides causal graph operations and identification for structural and discrete-time dynamical models: d-separation, adjustment criteria, structural simulation, interventions, and counterfactuals. The algorithms are Julia-native implementations of published methods. Method details, worked examples, and the API live in the [documentation](https://simonab.github.io/CausalDynamics.jl/dev/).

**Design principles:** [DESIGN.md](DESIGN.md) · [BOUNDARIES.md](BOUNDARIES.md) · [ecosystem](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md)

> On the Julia **General** registry (`Pkg.add("CausalDynamics")`). Requires Julia **1.13+**.

## Installation

```julia
using Pkg
Pkg.add("CausalDynamics")
```

Development tip of `main`:

```julia
Pkg.add(url="https://github.com/SimonAB/CausalDynamics.jl.git")
```

From a local clone:

```julia
Pkg.develop(path="path/to/CausalDynamics.jl")
```

API changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Quick start

```julia
using CausalDynamics

scm = @scm begin
    Z := u
    X := 0.5Z + u
    Y := 0.3Z + 0.8X + u
end

d_separated(scm, :X, :Y, [:Z])        # false: the direct X → Y path remains open
backdoor_adjustment_set(scm, :X, :Y)  # Set([:Z])
```

Structure-only diagrams use DAGMakie's `@dag`. Further walk-throughs are in [Getting started](https://simonab.github.io/CausalDynamics.jl/dev/getting-started/).

## Documentation

- [Documenter site](https://simonab.github.io/CausalDynamics.jl/dev/)
- [Getting started](https://simonab.github.io/CausalDynamics.jl/dev/getting-started/)
- [Case studies](https://simonab.github.io/CausalDynamics.jl/dev/showcases/)
- [References](https://simonab.github.io/CausalDynamics.jl/dev/references/)
- [CDCS book](https://simonab.github.io/causal-dynamics-book/)

## Acknowledgements

Developed in the [CDCS Julia package set](https://github.com/SimonAB/causal-dynamics-book/tree/main/packages). Maintainer: [Simon A. Babayan](https://orcid.org/0000-0002-4949-1117).

Native graphical identification uses Graphs.jl. Reference tests compare separation and adjustment against [CausalInference.jl](https://github.com/mschauer/CausalInference.jl). Closest R companions are [dagitty](https://cran.r-project.org/package=dagitty) and [ggdag](https://cran.r-project.org/package=ggdag).

## Related literature

Selected papers implemented here are listed below. The full list is in [References](https://simonab.github.io/CausalDynamics.jl/dev/references/).

- Pearl (2009). *Causality* (2nd ed.). Cambridge University Press — d-separation, `do(·)`, adjustment
- Shpitser & Pearl (2006). Identification of joint interventional distributions. *AAAI*
- van der Zander, Liśkiewicz & Textor (2019). Separators and adjustment sets. *Artificial Intelligence*. [arXiv:1803.00116](https://arxiv.org/abs/1803.00116)
- Wienöbst, van der Zander & Liśkiewicz (2024). Linear-time front-door adjustment. *AAAI*. [arXiv:2211.16468](https://arxiv.org/abs/2211.16468)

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
