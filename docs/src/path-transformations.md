# Eliminating immune memory

Does an assay of present activity determine the contribution of immune
memory to subsequent activity? In [the encounter model](dscm-solver.md)
the equation for memory has the solution

```math
M_t = 0.25 e^{-t} + \int_0^t e^{s-t} I_s\,ds .
```

Two identical present values can conceal different histories. The
substitution in [Boeken and Mooij, Definition 6](https://arxiv.org/html/2607.12140v3)
preserves this contribution. Deleting the term would change the biology.

```@example memory
using CausalDynamics, Random
m = dscm_example()
s = solve_dscm(m; rng=MersenneTwister(37))
r = marginalise(m, :M)
kept = solve_dscm(r; replay=s.replay)
@assert kept.values == s.values[[1,2,4],:]
(kept.names, certificate_status(path_certificate(r)))
```

This lazy reduction propagates hidden state internally. Its projected
graph is conservative about cancellations and shared inputs. Projection
alone neither constructs a solution operator nor integrates over the
distribution of unobserved randomness. Intervene on `M` before reduction.
Policies on retained variables may use only retained information.

```@example memory
memory(t,h,p) = 0.25exp(-t) + history_integral(h, (r,u) -> exp(u-t)*r(:I,u), 0, t; panels=64)
approximation = marginalise(m, :M; solutions=(M=memory,), route=:numerical)
alternative = solve_dscm(approximation; replay=s.replay)
maximum(abs.(kept.values - alternative.values))
```

The integral identity is exact. Quadrature along interpolated paths and
stepping the original differential equation give different approximations.
Reserve `route=:analytic` for supplied analytic solutions. Their validity and
essential unique solvability remain obligations, even when a trajectory agrees.

### Splitting a path or sampling it

```@example memory
grid = [0.0, 2.0, 5.0, 8.0]
pieces = time_split(s, grid)
@assert collapse(pieces).values ≈ s.values
visits = subsample(s, grid)
assay = observe_dscm(m, s, :Y, 2.0, (0.1,-0.05))
(visits.values[1:2,2], assay, CausalDynamics.path_graph(time_split(m,grid)).labels)
```

The split preserves joint increments. A jump at 2 belongs to the second
piece and its size is measured from the preceding left limit. The last
piece includes time 8. Visits retain only evaluations, and the assay adds
measurement error. Before applying [path rules](path-calculus.md), specify
which of these laws is available.

```@docs
CausalDynamics.PathGraph
CausalDynamics.path_graph
marginalise
path_certificate
time_split
subsample
collapse
```
