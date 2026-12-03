# Adjustment for a total causal effect

```@meta
CurrentModule = CausalDynamics
```

Covariate adjustment estimates what would happen under an intervention by
comparing outcomes at different exposure levels within groups of comparable
units. The causal graph determines which groups make the comparison valid. The
[parasite load tutorial](tutorial-adjustment.md) works through this reasoning in
Julia. The [identification specification](api/identification.md) describes what
the software checks and how to interpret the result.

## Define the intervention and the target population

Let ``A`` be baseline parasite burden, ``Y`` indicate survival to day 30 and
``W`` denote baseline age class. Write ``Y^a`` for survival under an intervention
that sets burden to level ``a``. For the animals enrolled at baseline, the total
effect on the risk-difference scale is

```math
\Delta = \mathbb{E}[Y^{\mathrm{low}}] - \mathbb{E}[Y^{\mathrm{high}}].
```

A positive value favours low burden. A total effect includes changes in survival
that operate through the subsequent immune response. Specify the intervention
precisely enough to justify the potential outcome: if two ways of achieving low
burden have different direct effects on survival, their effects can differ.

## Why age can be sufficient

In the tutorial graph, ``A \leftarrow W \rightarrow Y`` is open before
adjustment. Conditioning on age blocks this path and the path through the immune
marker ``M``, ``A \leftarrow W \rightarrow M \rightarrow Y``. The causal path
``A \rightarrow M \rightarrow Y`` remains open.

- **The immune marker ``M``** is downstream of burden. Conditioning on it blocks
  a pathway that contributes to the total effect.
- **Capture ``C``** at day 30 is affected by burden and by survival status once
  the endpoint is determined. On ``A \rightarrow C \leftarrow Y``, capture is
  a collider. Restricting the sample to recaptured animals conditions on that
  collider and can induce selection bias even within age classes. The tutorial
  assumes that vital status is ascertained independently of recapture. If
  outcomes are missing for animals that were not recaptured, consult the
  [missingness guide](missingness.md) before estimating the effect.

For the original backdoor criterion, see
[Pearl (1995)](https://doi.org/10.1093/biomet/82.4.669). For a more general
criterion for covariate adjustment, see
[Shpitser, VanderWeele & Robins (2010)](https://arxiv.org/abs/1203.3515).

## From a graphical result to an observed-data formula

The graph supports conditional exchangeability, ``Y^a \perp A \mid W``, for the
specified intervention under the stated causal model. The standardisation formula
also requires consistency (``Y=Y^a`` for individuals observed at ``A=a``, under
the specified intervention) and positivity (both levels of ``A`` occur with
positive probability in each age class represented in the target population).
The tutorial treats outcomes as depending on each animal's own intervention.

```math
\begin{aligned}
\mathbb{E}[Y^a]
  &= \sum_w \mathbb{E}[Y^a \mid W=w]\,\Pr(W=w) \\
  &= \sum_w \mathbb{E}[Y^a \mid A=a,W=w]\,\Pr(W=w) \\
  &= \sum_w \mathbb{E}[Y \mid A=a,W=w]\,\Pr(W=w).
\end{aligned}
```

The first line averages over the target population's age distribution. The
second uses exchangeability, with positivity ensuring that the required strata
of the observed distribution exist. The third uses consistency. Apply the
formula at each burden level using the **same** age weights. The crude observed
risk difference generally uses different age weights at the two levels. For a
fuller treatment, see Hernán & Robins (2020) in [References](references.md) and
[Identification in the CDCS book](https://simonab.github.io/causal-dynamics-book/part-structural/05-identification.html).

## Decide what the result supports

[`identify`](@ref) searches the supplied graph for a backdoor adjustment set for
a [`TotalEffectQuery`](@ref). Check that each variable in the returned set is
available and adequately measured. If the graph includes an unmeasured common
cause ``U`` of burden and survival, it may return ``U`` as a required covariate.
The formula conditional on ``(W,U)`` then requires quantities absent from the
observed data. Dropping ``U`` reopens the confounding path.

If the search reports failure, interpret it in the scope of the method. The
backdoor search does not run a general symbolic identification algorithm.
Front-door identification, for instance, requires its own graphical conditions.
In this example the direct edge ``A \rightarrow Y`` means the immune marker
does not intercept all directed paths, so a simple front-door argument through
that marker is unavailable. See [Pearl (1995)](https://doi.org/10.1093/biomet/82.4.669) and
[template-based versus symbolic identification](https://simonab.github.io/causal-dynamics-book/part-structural/05-identification.html#template-based-vs-symbolic-identification).

Once the effect is identified and the required variables are available, choose
an estimator for the observed-data formula. The tutorial uses empirical risks
in age-by-burden cells. With sparse strata or many covariates, modelling and
inference require additional choices. Examine overlap and make the uncertainty
explicit when reporting the estimate. [Petersen et al. (2012)](https://doi.org/10.1177/0962280210386207)
study the implications of limited support for estimation. For a point-treatment analysis,
[TMLE.jl's `ATE` interface](https://targene.github.io/TMLE.jl/stable/user_guide/estimation/)
lets you supply the two intervention levels and the adjustment variables
explicitly. Here the low level is the case, the high level is the control and
age is the treatment confounder.
