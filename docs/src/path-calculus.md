## Separation and identification of path laws

Consider immune activity ``I`` and parasite burden ``P`` as entire
trajectories. If activity alters subsequent burden and burden stimulates
subsequent activity, the process graph has a directed cycle. Each mechanism
can still use only its current inputs and history. The graph describes
dependence between whole processes.

### Conditioning in a cycle

A directed mixed graph has directed arrows for declared process dependence
and bidirected edges for possible common exogenous influence. Along an open
σ-walk a collider must have a directed descendant in the conditioning set,
counting itself. A conditioned noncollider can pass the walk when each tail
on that occurrence of the vertex points within its strongly connected
component. A conditioned endpoint always blocks the walk. These rules are
from Mooij and Claassen (2020), Definition 1, building on the cyclic causal
models of Forré and Mooij. [Mooij and Claassen (2020)](https://arxiv.org/abs/2005.00610).
[Forré and Mooij (2020)](https://proceedings.mlr.press/v115/forre20a.html).

```@example path-sigma
using CausalDynamics
using Graphs: DiGraph, add_edge!

feedback = DiGraph(3)               # 1 = exposure, 2 = immunity, 3 = burden
add_edge!(feedback, 1, 2)
add_edge!(feedback, 2, 3)
add_edge!(feedback, 3, 2)
report = sigma_separation_report(feedback, 1, 3, [2])
(report.separated, report.walk, only(report.triples).reason)
```

The open walk reaches burden through conditioned immunity because the
outgoing tail stays within the feedback component. The edge marks and triple
explanations can be verified with `replay_sigma_witness(feedback, report)`.
With `acyclify(feedback)`, the immunity–burden component becomes a
bidirected clique and the exposure arrow is copied to both vertices.
M-separation on this surrogate agrees with σ-separation on the original
graph. The copied arrow is evidence about separation and has no mechanism
attached to it. [Mooij and Claassen (2020), Definition 3 and Proposition 2](https://arxiv.org/abs/2005.00610).

### An adjustment formula for entire paths

Take a different process graph in which a preceding exposure history
``Z`` influences both immune activity and burden. Immune activity also
influences burden. All three complete paths are available in the
observational law in this example. The aim is the distribution of the
burden path under a prescribed immune path.

```@example path-proof
using CausalDynamics
using Graphs: DiGraph, add_edge!

g = DiGraph(3)
for (from, to) in [(1,2), (1,3), (2,3)]
    add_edge!(g, from, to)
end
paths = CausalDynamics.PathGraph(g, (), [:Z,:I,:P])
query = PathEffectQuery(outcome=:P, intervention=:I)
proof = derive_do_formula(paths, query)
(Tuple(step.rule for step in proof.steps), certificate_status(proof.certificate))
```

The law of total probability introduces an integral over the path ``Z``
under intervention. Rule 2 exchanges the action on ``I`` for observation of
that path while conditioning on ``Z``. Rule 3 drops the action from the
distribution of ``Z``. The formula is

```math
\int \Pr(dP \mid I=i, Z=z)\,\Pr_Z(dz).
```

The graph for Rules 2 and 3 appends an intervention variable with an arrow
into ``I``. In this augmented graph, the intervention variable and burden
are σ-separated given ``I,Z``, and the intervention variable and exposure are
σ-separated with empty conditioning. Rule 1 drops an observation when the
corresponding variables are σ-separated in the original graph. The conditions
apply to the causal SDE class, with essential unique solvability for every
subsystem and nondegenerate exogenous noise for whole paths. For split paths,
the parent system must satisfy Assumption 1 and the partition must have the
specified left-closed interval semantics. Fresh Brownian increments are one
way to establish the noise condition. [Boeken and Mooij (2026), Definition 7 and Theorems 12 and 15](https://arxiv.org/html/2607.12140v3).

The following audit shows the premises attached to the result.

```@example path-proof
replayed = replay_derivation(paths, proof)
[(o.key, o.state) for o in replayed.obligations]
```

For Rule 2 the forward domination compares ``\Pr(Z\mid I=i)`` with
``\Pr(Z\mid do(I=i))``. The theorem's equality is under the first law.
Reusing the observational kernel under the full interventional conditioning
law additionally requires the reverse domination. Rule 3 makes the analogous
comparison using ``\Pr(Z)`` where ``Z`` denotes its conditioning set.
When the conditioning set is empty, the law of the empty tuple makes both
directions automatic. Rule 2 concerns eligible observational-almost-sure
target paths. If the query supplies a named path in `value`, such as
`:constant_immune_path`, discharging `:rule2_target_scope` requires an
independent argument that covers that prescription. A successful separation
check cannot supply it. [Boeken and Mooij (2026), Theorem 12](https://arxiv.org/html/2607.12140v3#S6).

A `PathObligation` records a key, an evidence state, the justification, the
source and the scope. The rule check supplies the exact scope for each
requirement. Evidence can be passed to both search and replay through
`obligations`. Use `:established` for a proved or independently verified
premise, `:assumed` for an explicit modelling premise, `:unresolved` when
the evidence is missing, and `:contradicted` when the premise fails. The
example remains conditional because only the graph was specified. Search
exhaustion reports that the bounded procedure found no formula. A formula
with only established premises identifies a functional of the stated
process law. Estimation from visit records would require a separate argument
that those records recover the relevant process-law kernels.

```@docs
SigmaEdge
SigmaTriple
SigmaSeparationReport
SigmaAcyclification
AbstractPathExpression
PathKernel
PathProduct
PathIntegral
PathMarginalisation
PathRuleCheck
PathProofStep
PathDerivation
sigma_separated
sigma_separation_report
acyclify
replay_sigma_witness
PathEffectQuery
PathObligation
PathCertificate
check_do_rule
derive_do_formula
replay_derivation
```
