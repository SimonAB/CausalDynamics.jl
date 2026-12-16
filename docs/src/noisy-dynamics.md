# Noisy measurements and counterfactual dynamics

A fluorescence assay gives a noisy readout of the activity of a cell culture.
A missed assay leaves a gap in that record. To reconstruct the activity at a
given visit, use a state-space smoother. To ask what would have happened to
the **same culture** under a different dose schedule, reconstruct the initial
state and process innovations jointly, then replay the trajectory under the
alternative schedule. To judge whether the assay schedule can distinguish
unknown kinetic parameters, examine parameter sensitivities or profile the
observation likelihood. These are three separate inferential questions.

## Replay an alternative dose in a linear model

Suppose activity persists from one visit to the next, and a dose changes it
additively. Model time ``t=0`` is baseline and observation column `t + 1`
measures the state at time ``t``. Dose entry `u[t]` acts on the transition
into time ``t``. With known model parameters, forward filtering followed by
backward sampling gives joint Gaussian trajectory draws conditional on the
assays. Each draw supplies a baseline and the implied innovations, which are
shared by the factual and counterfactual runs. [Carter and Kohn (1994)](https://doi.org/10.1093/biomet/81.3.541), [Frühwirth-Schnatter (1994)](https://doi.org/10.1111/j.1467-9892.1994.tb00184.x).

```@example noisy-linear
using CausalDynamics, Random

assays = [0.42, 0.35, missing, 0.31, 0.26]
factual_dose = zeros(4)
alternative_dose = [0.0, 0.0, 1.0, 1.0]

linear = abduct_linear_gaussian(
    assays, 0.8, 1.0, 0.04, 0.09, 0.5, 0.16;
    B = -0.2, u_factual = factual_dose, u_cf = alternative_dose,
    n_draws = 500, rng = MersenneTwister(101),
)

@assert linear.effect_mean[1, end] ≈ -0.36
(
    terminal_activity = linear.cf_mean[1, end],
    activity_interval = (linear.cf_lower[1, end], linear.cf_upper[1, end]),
    terminal_effect = linear.effect_mean[1, end],
)
```

The alternative activity has a posterior interval because the assays leave
the state uncertain. The paired contrast follows
``\Delta_t = 0.8\Delta_{t-1} - 0.2(u_t^{\mathrm{cf}}-u_t^{\mathrm{factual}})``,
so its value is the same in every draw. This follows from holding the
transition matrix, initial state and innovations constant across the paired
runs. The calculation assumes the process innovations and measurement errors
are independent Gaussian draws over time and that the alternative dose changes
only the stated input. The reported intervals are pointwise posterior
intervals conditional on those mechanisms and their parameter values.

## Replay when the response saturates

For a saturating response, the dose can change how strongly a given
innovation propagates through later states. A bootstrap particle filter and
backward simulation approximate the joint state posterior. The backward draw
weights each candidate predecessor by its filtering weight times its
transition density to the next state on the sampled path. This is the
backward step in Section 3, equation (4), of [Godsill, Doucet and West (2004)](https://doi.org/10.1198/016214504000000151).

In the example the innovation enters additively after saturation. Subtract
the deterministic transition mean to recover it from each adjacent state
pair. The same residual determines the Gaussian transition density used in
the backward pass.

```@example noisy-nonlinear
using CausalDynamics, Random

assays = [0.42, 0.35, missing, 0.31, 0.26]
factual_dose = zeros(4)
alternative_dose = [0.0, 0.0, 1.0, 1.0]
σ_w, σ_v = 0.2, 0.3

transition_mean(x, dose) = tanh(0.8 * x - 0.3 * dose)
factual_mean(x, t) = transition_mean(x, factual_dose[t])
factual(x, t, w) = factual_mean(x, t) + w
alternative(x, t, w) = transition_mean(x, alternative_dose[t]) + w
gaussian_logdensity(e, σ) = -0.5 * (log(2π * σ^2) + (e / σ)^2)

particle = abduct_nonlinear_smc(
    assays, factual, (y, x, t) -> gaussian_logdensity(y - x, σ_v),
    rng -> 0.5 + 0.4 * randn(rng);
    noise_sampler = (rng, t) -> σ_w * randn(rng),
    transition_logdensity = (next, prev, t) -> gaussian_logdensity(next - factual_mean(prev, t), σ_w),
    abduct_noise = (rng, next, prev, t) -> next - factual_mean(prev, t),
    cf_transition = alternative,
    n_particles = 600, n_draws = 200, rng = MersenneTwister(102),
)

@assert particle.factual_draws[:, 1, :] == particle.cf_draws[:, 1, :]
(
    min_filter_ess = particle.min_ess,
    terminal_effect = particle.effect_mean[1, end],
    effect_interval = (particle.effect_lower[1, end], particle.effect_upper[1, end]),
)
```

The observations constrain the draws of the factual state. The causal
interpretation additionally depends on the choice to share the innovations
between dose schedules. For a many-to-one innovation map, supply
`abduct_noise` as a sampler from the conditional innovation law given adjacent
factual states. A state-transition density alone does not determine this law.
Omitting the density fits a local Gaussian kernel from simulated innovations.
Omitting the innovation callback uses numerical reconstruction for
reconnected paths. Both defaults can be inadequate for strongly non-Gaussian
or multimodal transitions. Check the minimum filtering effective sample size
and repeat with more particles and several seeds. The interval measures
state and innovation uncertainty under the specified model.

## Smooth two coupled states

For a nonlinear model with additive Gaussian disturbances, the unscented
Kalman filter propagates sigma points to approximate the state and observation
moments. The unscented Rauch–Tung–Striebel smoother then uses later assays to
update earlier estimates. Its output is a mean and covariance at each time.
[Wan and van der Merwe (2000)](https://doi.org/10.1109/ASSPCC.2000.882463), [Särkkä (2008)](https://doi.org/10.1109/TAC.2008.919531).

Here activation depends on an unobserved recovery state, while two assays
provide distinct readouts. The two rows of `assays` correspond to the channels
and the first column is baseline. The observation callback receives the
one-based column index `k`. Its model time is `k - 1`. The transition
callback receives `k` for the transition from column `k` into column `k + 1`.

```@example noisy-ukf
using CausalDynamics, LinearAlgebra

assays = [0.61 0.52 missing 0.35 0.25; 0.28 missing missing 0.21 0.17]
f(x, k) = [0.8 * x[1] - 0.12 * tanh(x[2]), 0.7 * x[2] + 0.1 * x[1]]
h(x, k) = [x[1], x[2] + 0.1 * x[1]^2]

states = ukf_filter_smooth(
    assays, f, h, Diagonal([0.02, 0.01]), Diagonal([0.04, 0.04]),
    [0.5, 0.25], Diagonal([0.1, 0.1]),
)

(
    missed_visit_filtered = states.filtered_mean[:, 3],
    missed_visit_smoothed = states.smoothed_mean[:, 3],
    smoothed_state_sd = sqrt.(diag(states.smoothed_cov[3])),
)
```

At the missed visit the filter propagates the dynamic model. The smoother
also uses subsequent assay values. The Gaussian approximation can obscure
multiple plausible states and its innovation log-likelihood is approximate.
All the examples treat visits as ignorable once conditioned on the model.
If the chance of an assay depends on latent activity, model that observation
process as part of the evidence. For partial observations, the Gaussian
routines use the observed subvector. The particle filter passes the partial
column to the supplied likelihood.

## Diagnose weak parameter information

Suppose the mean assay signal is the product of baseline activity and an
unknown assay gain, followed by a known exponential decay. The two unknowns
affect the signal through their product. With parameter-independent Gaussian
observation covariance, sensitivities of the mean after whitening give the
Fisher information. Inspect its weak directions in scientifically meaningful
coordinates. A likelihood profile reoptimises all nuisance parameters for
each proposed value of the parameter under study. [Gutenkunst et al. (2007)](https://doi.org/10.1371/journal.pcbi.0030189), [Raue et al. (2009)](https://doi.org/10.1093/bioinformatics/btp358).

```@example noisy-parameters
using CausalDynamics

times = collect(0:0.5:3)
decay = exp.(-0.6 .* times)
expected(θ) = exp(sum(θ)) .* decay   # θ gives log activity and log assay gain
θ₀ = log.([2.0, 1.5])
σ = 0.1
assays = expected(θ₀) .+ [0.02, -0.01, 0.03, -0.02, 0.01, 0.0, -0.02]
nll(θ) = 0.5 * sum(abs2, (assays .- expected(θ)) ./ σ)

information = fisher_information_sensitivity(
    expected, θ₀, σ^2; param_names = [:log_activity, :log_gain],
)
profile = profile_likelihood_grid(nll, θ₀, 1, range(-1.0, 2.0; length = 13))

@assert information.identifiable_rank == 1
@assert profile.flat_profile
(
    weak_direction = information.sloppy_directions[:, 1],
    largest_profile_deviance = maximum(profile.delta_nll),
)
```

Increasing log activity and decreasing log gain by the same amount preserves
the expected assays. The weak eigenvector therefore has opposite entries,
up to arbitrary sign. A separately calibrated gain could resolve this
ambiguity. For other models, a weak Fisher direction can depend on the units,
the parameter values and the observation schedule. A profile can also be
sensitive to its grid and to local optimisation. The reported deviance is
relative to the best profiled value on that grid and `flat_profile` compares
its maximum to a nominal chi-squared cutoff. Check both tails from an
independently optimised likelihood before interpreting a confidence interval.
Neither diagnostic establishes graphical identification of a causal effect.

## API

```@docs
abduct_linear_gaussian
abduct_nonlinear_smc
ukf_filter_smooth
fisher_information_sensitivity
profile_likelihood_grid
```
