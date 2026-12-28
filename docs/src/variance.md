# Variance in causal and dynamical calculations

A variance is meaningful only after specifying the random quantity, the law
under which it varies, and the information held constant. This chapter uses
``\operatorname{Var}_D`` for variation over repeated datasets and
``\operatorname{Var}_{\theta\mid D}`` for posterior variation conditional on
one observed dataset. These answer different questions and are not interchangeable.

## Two intervention means and their difference

Let the target population be a cohort of ``n`` independently sampled units
``i=1,\ldots,n``. For each unit define potential outcomes ``Y_i^1`` and
``Y_i^0`` under two specified interventions over the same time horizon. The
finite-population cohort means are ``\mu_a=n^{-1}\sum_iY_i^a`` and the cohort
contrast is ``\tau=\mu_1-\mu_0``. The superpopulation estimand is
``\psi=\mathbb E(Y^1-Y^0)``. State which is intended: the former conditions on
the sampled cohort; the latter averages over the population law.

An estimator may use both arms on the same observed cohort. Across repetitions
of the sampling design, the units and their outcomes vary, while the target
population, intervention definitions, horizon, assignment and observation
protocol, and estimator are held constant. If random assignment or fitting
uses additional randomness, state whether it too is repeated. In a simulation where both potential
outcomes are generated under a declared coupling, we can form paired
observations ``Z_i=Y_i^1-Y_i^0``,
``\widehat\psi=n^{-1}\sum_i Z_i`` and
``\operatorname{Var}_D(\widehat\psi)=\operatorname{Var}(Z_i)/n`` under iid
sampling. In an ordinary parallel trial we observe only the assigned outcome.
Use aligned estimator contributions there, since the within-unit covariance
of the potential outcomes is generally unidentified. In the simulation the empirical estimate is ``s_Z^2/n``. Pairing retains the within-unit
covariance; estimating the two means separately and discarding their covariance
does not.

For example, compare two interventions maintained from baseline through visit 8, using the terminal response. Suppose across units ``\operatorname{Var}(Y^1)=4``,
``\operatorname{Var}(Y^0)=9`` and ``\operatorname{Cov}(Y^1,Y^0)=3``. Then
``\operatorname{Var}(Y^1-Y^0)=4+9-2(3)=7`` and with ``n=100`` the sampling
variance of the paired mean contrast is ``0.07`` (standard error about ``0.265``).
If the means were identical unit by unit, the paired contrast variance would
be zero even though each mean varied substantially.

## Eight quantities that are often called uncertainty

1. **Sampling variance**, ``\operatorname{Var}_D(\widehat\tau)``: the variance
   of an estimator across repeated datasets from a declared sampling and
   assignment design. In the example above this is ``0.07``. A standard error
   estimates its square root; it is not the variance of individual effects.
2. **Posterior variance**, ``\operatorname{Var}(\tau\mid D)``: uncertainty about
   an estimand under a posterior distribution after observing ``D``. If
   ``\tau\mid D\sim N(2,0.25)``, this variance is ``0.25`` and posterior SD is
   ``0.5``. This conditions on the realised data, unlike repeated-sampling
   variance.
3. **Effect heterogeneity**, ``\operatorname{Var}_i(\tau_i)``: dispersion of
   unit-level effects under a specified joint model and target population. If
   effects are ``(0,1,2,3)`` with equal mass, the population variance is
   ``1.25``. This is variation between units, not uncertainty about their mean.
4. **Interventional predictive variance**, ``\operatorname{Var}(Y^\pi\mid D)``:
   predictive dispersion for an outcome under policy ``\pi`` after fitting to
   data. With posterior mean conditional outcome variance ``1`` and posterior
   variance of its conditional mean ``0.25``, total predictive variance is
   ``1.25``. It includes outcome noise as well as posterior uncertainty.
5. **Filtering variance**, ``\operatorname{Var}(X_t\mid Y_{0:t})``: state
   uncertainty using observations only through time ``t``. For a scalar prior
   ``X_t\sim N(0,1)`` and observation ``Y_t=X_t+V_t``, ``V_t\sim N(0,1)``, the
   filtered variance is ``1/2``.
6. **Smoothing variance**, ``\operatorname{Var}(X_t\mid Y_{0:T})`` for ``T>t``:
   state uncertainty after later observations are also used. In the simple
   static-state example with two independent unit-variance observations of the
   same state, it is ``1/3``, smaller than the one-observation filtered
   variance ``1/2``. See [exact linear Gaussian state inference](linear_bayesian_states.md).
7. **Algorithmic variation**, ``\operatorname{Var}_S(\widehat\tau\mid D)``:
   variation across declared random fitting choices (for example data splits)
   on the same data. If two equally likely split seeds return ``1.8`` and
   ``2.2``, variance over that two-point design is ``0.04``. It is conditional
   on this dataset and does not itself estimate sampling variance.
8. **Monte Carlo variance**, ``\operatorname{Var}_{MC}(\widehat\tau)``: variation
   of a numerical estimator over its random draws, conditional on its target
   inputs and computational design. For ``M`` iid draws of a unit-variance
   quantity, the sample-mean estimator has Monte Carlo variance ``1/M``;
   with ``M=400`` this is ``0.0025``. This numerical error is distinct from
   uncertainty in the scientific estimand.

An estimator should label which quantity it reports, its conditioning set,
sampling unit, and whether the value is exact, estimated or approximated. The
package currently exposes filtering, smoothing and trajectory covariance for
known-parameter state models; these do not include parameter-estimation
uncertainty. For instance, ``state_crosscovariance`` and
``trajectory_covariance`` retain dependence across occasions. The nonlinear
state API is a local Gaussian approximation, as described in
[its limitations](nonlinear_states.md). Sampling estimators and treatment
estimands belong to their owning packages; no generic result type should imply
they are interchangeable.

## Decomposing uncertainty by conditioning

For square-integrable ``Z`` and information ``W``, write
``Z-\mathbb E Z=(Z-\mathbb E[Z\mid W])+ (\mathbb E[Z\mid W]-\mathbb E Z)``.
The first term has conditional mean zero, so its covariance with any function
of ``W`` is zero. Squaring and taking expectations gives the law of total
variance:

``\operatorname{Var}(Z)=\mathbb E[\operatorname{Var}(Z\mid W)]+
\operatorname{Var}(\mathbb E[Z\mid W])``.

For a vector ``Z`` the same expansion gives
``\operatorname{Cov}(Z)=\mathbb E[\operatorname{Cov}(Z\mid W)]+
\operatorname{Cov}(\mathbb E[Z\mid W])``. The order matters: the first term is
average residual covariance within conditioning strata; the second is
covariance of stratum means. They are positive semidefinite matrices, but
individual off-diagonal entries can have either sign.

For parameters and data, conditioning on observed ``D`` leaves posterior
variation. For future outcomes under policy ``\pi``:

``\operatorname{Var}(Y^\pi\mid D)=
\mathbb E_{\theta\mid D}[\operatorname{Var}(Y^\pi\mid\theta,D)]+
\operatorname{Var}_{\theta\mid D}[\mathbb E(Y^\pi\mid\theta,D)].``

The first term includes future process and observation noise conditional on
parameters; the second is variation in the conditional mean across posterior
parameter values. If latent history ``X`` is also uncertain, condition first on
``(\theta,X)`` and then on ``\theta``. This produces expected future-noise
variance, expected variance of the conditional mean over latent histories,
and variance of its latent-history average over parameters. Cross-covariances
must be retained when quantities share parameter or state draws; independent
noise assumptions may remove only the corresponding conditional covariance,
not posterior dependence induced by shared history.

Repeated sampling can be decomposed similarly by conditioning on a data-derived
quantity only when the sampling law and target are specified. Variation over
splits on the same ``D`` is a conditional computational component, not an
additional independent term to add mechanically to every sampling variance.
Sensitivity ranges, alternative structural models and unidentified quantities
are not probability variances unless a probability law over them is explicitly
posited. Keep those conclusions separate.

## Contrasts and transformed quantities

For a vector ``T`` with covariance ``\Sigma`` and a contrast vector ``a``,
``\tau=a^\top T`` has variance
``\operatorname{Var}(\tau)=a^\top\Sigma a``. For two means this is
``\sigma_1^2+\sigma_0^2-2\sigma_{10}``. If the two entries are identical,
``a=(1,-1)`` yields zero variance. If their variances are both one and their
correlation is ``-0.5``, the difference variance is ``1+1-2(-0.5)=3``. If
cross-covariance is unavailable, the contrast variance is unavailable too:
assuming zero covariance is an extra model assumption, not a neutral default.

For differentiable vector function ``g`` and a random vector concentrated near
mean ``m``, first-order Taylor expansion gives
``g(T)\approx g(m)+J_g(m)(T-m)`` and therefore the delta approximation
``\operatorname{Cov}(g(T))\approx J_g(m)\Sigma J_g(m)^\top``. In one dimension,
``g(x)=2x`` and ``\operatorname{Var}(X)=0.25`` give transformed variance
``4(0.25)=1`` exactly. For nonlinear ``g`` the expression is local: curvature
can change both mean and variance, and thresholds or maxima may not be well
represented by a derivative at the mean. Preserve joint draws or covariance
when available and compare approximations with simulation in such cases.

For trajectories, use the joint covariance in time-major coordinates. A
weighted burden ``B=\sum_t w_tX_t`` has variance
``\sum_{s,t}w_sw_t\operatorname{Cov}(X_s,X_t)``; marginal variances alone omit
cross-time terms. The known-parameter linear state implementation documents
this distinction and its validation against a dense Gaussian reference in
[linear Bayesian states](linear_bayesian_states.md).

## Working with joint estimates

For the paired simulation, each row below represents one independent subject.
The columns are unit-level contributions to the two means. Centring these rows
and dividing their sample covariance by the number of subjects estimates
the sampling covariance of the means.

```@example variance
using CausalDynamics, Statistics
X = [1.0 3.0; 2.0 5.0; 3.0 4.0; 4.0 6.0]
context = (population=:study, unit=:subject, conditioning=:baseline, pairing=:run1)
u = joint_uncertainty([:control, :policy], vec(mean(X; dims=1));
    kind=:sampling, context, source=:influence, rows=X, ids=1:4, retain=true)
effect = contrast_uncertainty(u, (policy=1, control=-1))
@assert only(joint_covariance(effect)) ≈ var(X[:, 2] - X[:, 1]) / 4
(effect.estimate, joint_covariance(effect))
```

When an estimator defines an uncentred sandwich, pass `center=false` with
`source=:influence`. For ``G`` independent rows the result is ``X^T X/[G(G-1)]``.
Aggregate within each independent site and apply the estimator's scaling first.
Linear contrasts preserve this choice. Combining estimates requires compatible
centring and matching identifiers in addition to the same sampling unit.

For a bootstrap supply the original estimate and one paired refit per row.
The covariance is the sample covariance of refits, without a second division
by the number of replicates. For posterior simulation use equal-weight draws.
The following small fixture tests the calculation for independent draws.

```@example variance
p = joint_uncertainty([:control, :policy], nothing;
    kind=:posterior, context, source=:draws, rows=X, ids=1:4, retain=true, iid=true)
ratio = propagate_uncertainty(x -> x[2] / x[1], p; labels=[:ratio], method=:monte_carlo)
@assert only(ratio.estimate) ≈ mean(X[:, 2] ./ X[:, 1])
(joint_covariance(ratio), mean_mcse(ratio))
```

For filtering, smoothing and prediction, supply the corresponding
`:filtering`, `:smoothing` or `:predictive` moments. Use `:heterogeneity`
for variation across individual effects generated under an explicit coupling,
`:algorithmic` for repeated fitting choices on the same data and
`:monte_carlo` for the variance of a numerical estimator over independent runs.
These labels describe the inputs supplied by the caller. No observation noise,
parameter variance or missing cross-covariance is inferred from a label.

A matrix of row IDs checks alignment across columns. To join separately
recorded results, retain their rows and use the same explicit pairing identifier
only when the design establishes correspondence. Reuse of an integer seed or
a set of row numbers alone cannot establish this.

`propagate_uncertainty` supports six propagation modes covering linear,
curvature-corrected, quadrature, and simulation propagation:

- `:delta` uses a supplied `jacobian` matrix or callable at `u.estimate` to form
  ``J\Sigma J^\top`` (or linearised influence rows when retained).
- `:second_order` adds Gaussian second-order Taylor curvature corrections using
  both `jacobian` and `hessian` (either a matrix for scalar outputs, a vector of
  ``p\times p`` matrices for vector outputs, or a callable at `u.estimate`):
  ``\mu_i = f_i(u.\mathrm{estimate}) + \tfrac{1}{2}\operatorname{tr}(H_i\Sigma)``
  and
  ``\Sigma_{ij} = J_i\Sigma J_j^\top + \tfrac{1}{2}\operatorname{tr}(H_i\Sigma H_j\Sigma)``.
- `:unscented` propagates ``2p+1`` deterministic sigma points around Gaussian
  ``(u.\mathrm{estimate}, u.\mathrm{covariance})`` via the scaled unscented
  transform with tuning parameters `alpha=1.0`, `beta=2.0`, and `kappa=0.0`
  (Julier & Uhlmann 1997; Wan & van der Merwe 2000).
- `:quadrature` evaluates tensor-product probabilist's Gauss–Hermite quadrature
  on Gaussian ``(u.\mathrm{estimate}, u.\mathrm{covariance})`` using nodes and
  weights from the Golub–Welsch eigendecomposition (Golub & Welsch 1969;
  default `order=9`, `max_dim=4`).
- `:linear` transforms retained `:draws` or `:bootstrap` rows directly when
  available, and falls back to linear propagation via `jacobian` when `u` has
  `:analytic` covariance, `retain=false`, or `:influence` rows. Supply `point`
  to override the propagated point estimate explicitly.
- `:monte_carlo` (alias `:mc`) either transforms retained `:draws` or `:bootstrap` rows
  directly through `f` (using the transformed draw mean for `:draws` and
  `f(u.estimate)` for `:bootstrap`), or, when `relative_mcse` is supplied,
  runs an explicit budgeted Monte Carlo simulation. Budgeted propagation draws
  batches of size `batch_size` (starting at `min_draws`, capped at `max_draws`)
  from a supplied `sampler(rng, n_batch)` or Cholesky-factored Gaussian draws
  around ``(u.\mathrm{estimate}, u.\mathrm{covariance})`` until every output
  coordinate satisfies
  ``\mathrm{MCSE}_j \le \max(\text{relative\_mcse}\cdot\mathrm{sd}_j,\ \text{abs\_tol})``
  or the draw budget is reached. The resulting `diagnostics` record
  `stopping_criterion_met`, `budget_exhausted`, `n_draws`, `achieved_mcse`,
  `achieved_relative_mcse`, `relative_mcse_target`, `abs_tol`, and
  `max_draws`.

### Method selection and limitations

Each propagation rule carries explicit validity boundaries:

- **Smoothness and Gaussianity breakdown:** `:delta`, `:second_order`,
  `:unscented`, and `:quadrature` assume smooth maps and approximate Gaussian
  input uncertainty. Derivative and moment expansions fail on discontinuities,
  threshold indicators, path maxima, piecewise kinks, and event times (where
  never-reached events must be represented explicitly rather than coerced into
  differentiable scalars). Even for smooth maps, extreme skewness or curvature
  can leave higher-order cumulants uncaptured by `:second_order` and can induce
  substantial bias under default `:unscented` sigma-point scaling. Use retained
  draws or budgeted `:monte_carlo` for non-smooth or strongly nonlinear maps.
- **Dimension guard on tensor-product quadrature:** `:quadrature` requires
  ``\mathrm{order}^p`` function evaluations and enforces `p <= max_dim`
  (default `max_dim=4`, throwing an `ArgumentError` above that limit) to guard
  against exponential growth in dimension.
- **Simulation budgets and variance reduction:** budgeted `:monte_carlo` halts
  at `max_draws` and records `stopping_criterion_met=false` alongside
  `budget_exhausted=true` rather than hiding precision shortfalls. When no
  custom `sampler` is supplied, budgeted draws sample from the Gaussian law
  ``\mathcal{N}(u.\mathrm{estimate}, u.\mathrm{covariance})``. For expensive
  dynamical or mechanistic models, pairing, control variates, and multifidelity
  coupling can reduce variance at matched computational cost (Peherstorfer,
  Willcox & Gunzburger 2018); note that variance-reduction schemes calibrated
  for means must not be reused unadjusted for variances, cross-covariances, or
  tail probabilities.

Without retained rows, linear contrasts still use the joint covariance.
Missing covariance yields `:unknown_covariance`. Pass the source estimator's
refusal as `status` when it has withheld inference. For dependent chains or
weighted samples, use a method-specific Monte Carlo diagnostic. Do not set
`iid=true`.

## Content-addressed uncertainty cache

Repeated covariance factorisations, posterior draws, and lazy trajectory
operators can be memoised and invalidated along declared dependency edges:

- `uncertainty_cache_key(; data_hash, mechanism, estimand, intervention, conditioning, config, seed, package_version)`
  computes a deterministic SHA-256 hex digest covering the data, model,
  estimand, intervention, conditioning set, configuration, randomisation seed,
  and package version.
- `UncertaintyCache()` stores cached values together with entry tags, directed
  dependency pairs (`parent => child`), and `hits` / `misses` counters.
- `cache_get!(compute, cache, key; tags=Symbol[], dependencies=Pair{Symbol, Symbol}[])`
  returns a cached result on hit or evaluates `compute()`, stores the result,
  and registers `tags` and `dependencies`.
- `invalidate!(cache, node)` removes every cached entry tagged with `node` or
  any transitive descendant reachable from `node`, returning the number of
  evicted entries while leaving independent entries intact.

```@example variance
key = uncertainty_cache_key(; data_hash="d1", mechanism=:ode, estimand=:ate,
    intervention=:do1, conditioning=:baseline, config=(; order=9), seed=1,
    package_version="0.10.3")
cache = UncertaintyCache()
val = cache_get!(cache, key; tags=[:M, :Y], dependencies=[:X => :M, :M => :Y]) do
    sum(abs2, [1.0, 2.0])
end
evicted = invalidate!(cache, :X)
@assert val == 5.0 && evicted == 1 && isempty(cache.entries)
```

## Joint variance API

```@docs
joint_uncertainty
joint_covariance
contrast_uncertainty
propagate_uncertainty
uncertainty_components
mean_mcse
uncertainty_cache_key
UncertaintyCache
cache_get!
invalidate!
```

## References

- [Gelman et al., *Bayesian Data Analysis*, 3rd ed.](http://www.stat.columbia.edu/~gelman/book/)
- [Särkkä and Svensson, *Bayesian Filtering and Smoothing* (2023)](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf)
- [Casella and Berger, *Statistical Inference*, 2nd ed.](https://www.cengage.com/c/statistical-inference-2e-casella/)
- Julier, S. J. & Uhlmann, J. K. (1997). New extension of the Kalman filter to nonlinear systems. *Proceedings of SPIE 3068: Signal Processing, Sensor Fusion, and Target Recognition VI*, 182–193. [doi:10.1117/12.280797](https://doi.org/10.1117/12.280797)
- Wan, E. A. & van der Merwe, R. (2000). The unscented Kalman filter for nonlinear estimation. *IEEE Adaptive Systems for Signal Processing, Communications, and Control Symposium*, 153–158. [doi:10.1109/ASSPCC.2000.882463](https://doi.org/10.1109/ASSPCC.2000.882463)
- Golub, G. H. & Welsch, J. H. (1969). Calculation of Gauss quadrature rules. *Mathematics of Computation*, *23*(106), 221–230. [doi:10.1090/S0025-5718-69-99647-1](https://doi.org/10.1090/S0025-5718-69-99647-1)
- Peherstorfer, B., Willcox, K. & Gunzburger, M. (2018). Survey of multifidelity methods in uncertainty propagation, inference, and optimization. *SIAM Review*, *60*(3), 550–591. [doi:10.1137/16M1082469](https://doi.org/10.1137/16M1082469)
