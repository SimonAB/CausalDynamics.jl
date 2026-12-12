# Between visits

Can two assays taken a day apart reveal whether immune activity changed
parasite burden during the day? Consider deviations from a reference state.
The first row of the drift says that immune activity depresses parasite
burden. The second says that burden stimulates the immune response. Treat
these coefficients as hypotheses. The linear approximation permits negative
deviations and would be unsuitable for raw counts near zero.

```@example visits
using CausalDynamics, Graphs
coords = [:P, :I]
A = [-0.4 -0.6; 0.8 -0.3]
L = [0.2 0; 0 0.1]
views = diffusion_graphs(coords, A, L, [0, 1])
@assert ne(views.process.directed) == 2 && isempty(views.process.bidirected)
@assert ne(views.split.directed) == 6
@assert views.sampled.bidirected == [(3, 4)]
[(views.sampled.nodes[src(e)].name, views.sampled.nodes[dst(e)].name)
 for e in edges(views.sampled.directed)]
```

Read each pair from day zero to day one. Assume independent initial states.
Although the two Brownian drivers are independent too, a fluctuation in
either process can reach both endpoints. The bidirected pair marks that
possibility. To check its size we need the actual transition law.

[Boeken & Mooij, Definitions 10–13](https://arxiv.org/html/2406.01161v4#S5)
split paths at selected times, marginalise intervening segments for sampling,
and concatenate adjacent segments for collapse. Here the complete state is
Markov and paths are continuous. Each segment starts from its own coordinate's
initial value and determines its endpoint by continuity. The two segments
are coupled. The process view reads the original drift directly. Rejoining
the segments preserves the intervening history, whereas the visit graph
alone cannot reconstruct it.

## What is lost at a visit?

For elapsed time ``h``, the conditional mean is ``F x + c`` and the fresh
noise has covariance ``Q``. With a constant input ``u``, these are

```math
F=e^{Ah},\qquad c=\int_0^h e^{As}Bu\,ds,\qquad
Q=\int_0^h e^{As}LL^\top e^{A^\top s}\,ds.
```

The implementation evaluates a scaled block exponential and doubles the
interval as needed, adapting [Van Loan (1978)](https://doi.org/10.1109/TAC.1978.1101743).
The result integrates out the intervening noise. It requires no solver step.

```@example visits
day = linear_sde_transition(A, L, 1)
@assert day.Q[1,2] > 0
round.(day.Q; digits=5)
```

The off-diagonal entry is positive for these coefficients. Reachability
alone cannot establish its sign or even exclude cancellation. Compare the
[rotation example](SCIML_INTEGRATION.md) where two untreated mechanisms
agree at integer visits. An assay with error would require a further
observation model even if the transition were known.

## Which intervention?

Set immune activity to one at the start of the day. Does it matter whether
we maintain that level? Starting from the reference state, the offsets below
give mean changes in burden. The second entry reports residual immune variance.

```@example visits
reset = linear_sde_transition(coords, A, L, 1, do_ic(:I, 1))
held = linear_sde_transition(coords, A, L, 1, do_pin(:I, 1))
pulse = piecewise_linear_sde_transition(A, L, [0.25, 0.5, 0.25],
    [[0.0], [1.0], [0.0]]; B=reshape([0.0, 1.0], 2, 1))
@assert held.Q[2,2] == 0 && reset.Q[2,2] > 0
@assert pulse.Q ≈ day.Q
[(t.offset[1], t.Q[2,2]) for t in (reset, held, pulse)]
```

The pin removes the immune coordinate's stochastic forcing and drift while
its outgoing effect continues. The pulse adds one unit per day to immune
drift for the middle half-day. It leaves the covariance unchanged in this
additive linear system. To release a pin, continue from the state it produced.

```@example visits
half = linear_sde_transition(A, L, 0.5)
recovery = compose_transitions(held, half)
@assert recovery.Q[2,2] > 0
recovery.offset
```

These calculations propagate specified mechanisms. Neither a successful
simulation nor a directed route establishes identification from records.
The path-level separation and intervention results in
[Boeken & Mooij (2026), §§5–7](https://arxiv.org/html/2607.12140v3)
require additional hypotheses. These functions do not implement cyclic
do-calculus or infer a drift matrix from a sampled law.

## API

```@docs
diffusion_graphs
LinearSDETransition
linear_sde_transition
compose_transitions
piecewise_linear_sde_transition
```
