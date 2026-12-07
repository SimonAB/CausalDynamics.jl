# Represent irregular follow-up as transitions

```@meta
CurrentModule = CausalDynamics
```

An animal examined on days 0, 1 and 4 contributes two observed transitions,
lasting one and three days. Treating these as equal-duration steps confuses
observation order with elapsed time. This example constructs the analysis
records before choosing an estimator.

## State the unit of analysis

Let `a` be treatment recorded at each visit and `y` a health score. A transition
row pairs consecutive observed visits within an animal. For a question about
treatment at the earlier visit and health at the later visit, the relevant
columns are `a_prev` and `y`. This records temporal order; a causal interpretation
still requires an intervention definition and a defensible causal graph.

```@example transition-tutorial
using CausalDynamics
observations = [
    (animal = "A", day = 0, a = "0", y = 2.0),
    (animal = "A", day = 1, a = "1", y = 3.0),
    (animal = "A", day = 4, a = "0", y = 4.0),
    (animal = "B", day = 0, a = "1", y = 1.0),
    (animal = "B", day = 2, a = "0", y = 2.5),
]
spec = TransitionPanelSpec(id_col = :animal, time_col = :day,
    state_cols = [:a, :y])
panel = build_transition_rows(observations, spec)
@assert panel.n_units == 2 && panel.n_transitions == 3
@assert [row.delta_t for row in panel.rows] == [1, 3, 2]
panel.rows
```

The first animal contributes `0 → 1` and `1 → 4`; the second contributes
`0 → 2`. No intermediate visits are imputed. `transition_index` numbers the
retained transitions within a unit; `time_prev`, `time_curr` and `delta_t`
preserve their actual timing. Day 0 is baseline, independently of Julia's
one-based row indices.

## Inspect the consequences of a gap restriction

```@example transition-tutorial
short_gaps = TransitionPanelSpec(id_col = :animal, time_col = :day,
    state_cols = [:a, :y], max_gap = 2)
restricted = build_transition_rows(observations, short_gaps)
@assert restricted.n_transitions == 2 && restricted.skipped_gaps == 1
restricted.rows
```

The three-day transition is excluded. This is a restriction of the records
entering the analysis, not a reconstruction of unobserved daily states.
If long gaps depend on health or treatment, excluding them can introduce
selection; compare the [selection tutorial](tutorial-selection.md).

## Define the causal target before pooling

A pooled contrast over observed transitions differs from a contrast at a common
follow-up day or under a sustained treatment policy. Animals with more visits
also contribute more rows. State whether the target weights animals,
transitions or a specified duration distribution, and check that the estimator
implements that target. Repeated rows from one animal are dependent.

Elapsed time can enter an outcome model as a covariate. A count accumulated over
an interval may instead justify a log-duration offset under an explicit rate
model; a health score measured at a visit does not acquire that interpretation
merely because follow-up is irregular. General longitudinal identification
requires assumptions about treatment and covariate histories, as developed by
[Hernán & Robins (2020)](https://www.hernanrobins.com/whatif).
The row builder supplies none of those assumptions automatically.

The [panels API](api/panels.md) specifies column mapping. Continue with
[CausalTargeted's transition planning example](https://simonab.github.io/CausalTargeted.jl/dev/tutorial-observation/#Plan-an-irregular-transition-analysis)
to inspect how an estimator uses these records.
