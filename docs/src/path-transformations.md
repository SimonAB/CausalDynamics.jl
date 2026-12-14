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

### Testing a memoryless approximation under a pulse

Consider a deterministic model with visible activity ``X``, hidden memory
``M`` and externally assigned input ``A``. Both states start at one half.
The input equals one for ``0\le t<1`` and zero thereafter.

```math
\dot X=A-X+M,\qquad \dot M=X-M .
```

Solving the second equation gives

```math
M_t=\tfrac12e^{-t}+\int_0^t e^{s-t}X_s\,ds .
```

The first term carries the initial memory, and the integral weights earlier
activity. The quasi-steady approximation sets ``\dot M=0`` and substitutes
``M=X``. In that approximation ``\dot X=A``, so activity stays at its
pulse-end value after switch-off.

```@example pulse
using CausalDynamics

input = PathMechanism(:A)
model = DynamicSCM([
    input,
    PathMechanism(:X; initial=0.5, parents=[:A, :X, :M],
                  drift=(t, h, p) -> h(:A) - h(:X) + h(:M)),
    PathMechanism(:M; initial=0.5, parents=[:X, :M],
                  drift=(t, h, p) -> h(:X) - h(:M)),
], (0, 2))
pulse = do_path(:A, (t, h, p) -> t < 1 ? 1.0 : 0.0;
                breakpoints=(1.0,), left=(t, h, p) -> t <= 1 ? 1.0 : 0.0)

function substitute_memory(panels)
    memory(t, h, p) = 0.5 * exp(-t) +
        history_integral(h, (r, s) -> exp(s - t) * r(:X, s), 0, t; panels)
    return marginalise(model, :M; solutions=(M=memory,), route=:numerical)
end

memoryless = DynamicSCM([
    input,
    PathMechanism(:X; initial=0.5, parents=[:A], drift=(t, h, p) -> h(:A)),
], (0, 2))
nothing # hide
```

For an independent reference, the sum ``X+M`` integrates the pulse, and
the difference ``X-M`` satisfies ``\frac{d}{dt}(X-M)=A-2(X-M)``.
With ``u=\min(t,1)`` and ``v=\max(t-1,0)``, their half-sum gives

```math
X_t=\tfrac12+\tfrac12 u+\tfrac14(1-e^{-2u})e^{-2v}.
```

Compare activity against this solution at times `0:1/8:2`. For the
history substitution, refine the time step with 128 quadrature panels
throughout, then compare 4 and 128 panels on the finer mesh.

```@example pulse
reference(t) = 0.5 + min(t, 1) / 2 +
    (-expm1(-2 * min(t, 1))) * exp(-2 * max(t - 1, 0)) / 4
times = 0:1/8:2
run_pulse(m, dt) = solve_dscm(m; dt, interventions=pulse, saveat=times)
path_error(s) = maximum(abs, s.saved[2, :] .- reference.(times))

full = run_pulse(model, 1/64)
lazy = run_pulse(marginalise(model, :M), 1/64)
@assert lazy.saved == full.saved[1:2, :]

history_model = substitute_memory(128)
retained_history = run_pulse(history_model, 1/64)
closure = run_pulse(memoryless, 1/64)
(
    full_mesh_errors=(path_error(run_pulse(model, 1/8)), path_error(full)),
    history_mesh_errors=(path_error(run_pulse(history_model, 1/8)),
                         path_error(retained_history)),
    history_panel_errors=(path_error(run_pulse(substitute_memory(4), 1/64)),
                           path_error(retained_history)),
    terminal_activity=(reference=reference(2),
                       history=path_value(retained_history, :X, 2),
                       memoryless=path_value(closure, :X, 2)),
)
```

At the finer settings, the full and history-based solutions each come within
0.003 of the reference on the comparison grid. The memoryless approximation
ends at 1.5, about 0.471 above the reference, at either time step. A criterion
of 0.003 for terminal activity under this pulse would therefore accept the
history-based solution at the finer settings and reject the memoryless
approximation. The lazy projection agrees with the full simulation because
it carries ``M`` internally. The substitution recovers its contribution from
the history of ``X`` and the prescribed initial memory.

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
