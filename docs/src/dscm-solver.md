# Nonlinear dynamics with common inputs

Would lowering exposure reduce burden in this host? In the synthetic
`dscm_example()`, each encounter increases both an exposure count `N` and
a continuous burden index `P`. Immune activity `I` responds to burden,
and a memory variable `M` integrates activity. Only the count is constrained
to integer values. The Gaussian perturbations can take the indices below zero.

Following [Boeken and Mooij (2024), `3](https://arxiv.org/html/2406.01161v4),
we specify mechanisms on paths. A declared parent is a possible input.
Read checks can detect a forbidden call on one trajectory. They cannot prove
functional non-anticipation for every input or establish unique solvability.
Use deterministic callbacks with explicit parameters and exogenous drivers.
Change `semantics_id` when external data or callback semantics change.

### What changes with the intervention?

```@example encounters
using CausalDynamics, Random
model = dscm_example()
observed = solve_dscm(model; rng=MersenneTwister(37), saveat=0:2:8)
lower = solve_dscm(model; replay=observed.replay,
                   interventions=do_intensity(:exposure, 0.2))
@assert all(e -> any(f -> f.time == e.time, observed.events), lower.events)
(length(observed.events), length(lower.events), path_value(lower, :P, 8))
```

Each candidate in a bounded Poisson random measure has a time, height
and uniform mark. Each regime accepts candidates below its own incoming
intensity. Here the rates are constant, so lower exposure produces a
subset of encounters. With feedback, the two intensities can cross.
The dominating bound must hold in both regimes. The simulated coupling
does not recover the unobserved drivers of an actual host.

```@example encounters
pin = do_path(:I, 1.0; interval=(2.0, 5.0))
comparison = dscm_refinement(model; replay=observed.replay, interventions=pin)
@assert path_value(comparison.fine, :I, 3) == 1
audit = path_certificate(comparison.fine)
@assert certificate_status(audit) == :conditional
(audit.context.changed, audit.context.unchanged, comparison.max_abs_error)
```

A pin suppresses the target's own increments while other coordinates
continue to respond. Release at time 5 inherits that history. For a reset
use `do_ic(:I, 1.0)` at baseline. For a policy specify `information_set`
and, when applicable, `trigger=(t,h,p) -> h(:P) > 1`. Detection is at accepted
mesh points, so refine the mesh when crossing times matter.

### A delayed response

```@example history
using CausalDynamics
lagged = DynamicSCM([
    PathMechanism(:A; initial=1, parents=[:A], prehistory=t -> 1.0,
                  drift=(t,h,p) -> h(:A,t-1)),
], (0, 2))
s = solve_dscm(lagged; dt=0.005)
@assert isapprox(path_value(s, :A, 2), 3.5; atol=0.005)
s.diagnostics
```

The response is linear up to time 1. Integrating that first segment gives
the quadratic second segment. The default Euler–Maruyama method has no
rejected trials. It interpolates between accepted right values and subsequent
left limits. Scheduled times and candidate events enter the mesh. Assay
times enter `saveat` separately. Compare resolutions and separately refine
quadrature for distributed delays. A small discrepancy is no error bound.

### Choosing a SciML route

Loading SciMLBase enables `sciml_problem`. Declare `history=:current` for
ordinary or Itô stochastic equations. Supply `constant_lags` for DDEs or
SDDEs, with the history supplied by the native integrator. JumpProcesses
adds native current-state jump problems. DiffEqNoiseProcess permits a
Brownian noise grid on supported problems. For example, in an environment
with OrdinaryDiffEq installed,

```julia
using CausalDynamics, OrdinaryDiffEq
m = DynamicSCM([PathMechanism(:X; initial=1, parents=[:X],
    history=:current, drift=(t,h,p) -> -h(:X)^2)], (0, 1))
sol = solve_dscm(m, Tsit5(); abstol=1e-9, reltol=1e-9)
@assert isapprox(sol.u[end][1], 0.5; atol=1e-7)
```

Native algorithms return a SciML solution and support baseline resets and
sustained constant pins. For general scheduled policies, combined history
and jumps, or coupled Poisson replay, use `solve_dscm(model; ...)` without
a positional algorithm. The distinction matters when comparing regimes.

```@docs
DynamicSCM
PathMechanism
JumpDriver
DSCMIntervention
do_path
do_drift
do_diffusion
do_intensity
DSCMHistory
history_integral
DSCMCandidate
DSCMReplay
dscm_replay
DSCMSolution
DSCMSolverError
solve_dscm
sciml_problem
path_value
observe_dscm
dscm_refinement
dscm_example
```
