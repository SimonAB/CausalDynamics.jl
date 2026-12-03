# Case Studies

Each case study verifies numerical parity against an upstream reference implementation on identical inputs and records warmed in-memory benchmarks on arm64. We then embed the problem in a `DiscreteTimeCDM` to make structural assumptions, feedback, and interventional counterfactuals explicit.

## [Sugihara et al. (2012) — Reconstructing dynamics and testing interventions](@id sugihara)

*Primary paper:* Sugihara, G., May, R., Ye, H., Hsieh, C.-h., Deyle, E., Fogarty, M., & Munch, S. (2012). Detecting causality in complex ecosystems. *Science*, 338(6106), 496–500. [doi:10.1126/science.1227079](https://doi.org/10.1126/science.1227079).

This study reproduces convergent cross mapping (CCM) from the California sardine–anchovy–Newport sea-surface temperature dataset (`n = 78`, embedding dimension 3, lag 1, prediction offset 0) against [`cppEDM`](https://github.com/SugiharaLab/cppEDM) v1.15.4 (commit `49d514a`), and extends the comparison to synthetic record-length scaling (`n = 128, 256, 512`) and matched interventional models.

- **Numerical parity:** Across 31 warmed calls on identical inputs and traced library draws, maximum `|C++ - Julia|` was `5.27e-16` on sequential fisheries (`10:5:75`, 28 skills), `5.55e-17` on random fisheries (`10:10:70`, 30 draws, 14 skills), and `1.11e-16` to `2.78e-16` across synthetic scaling (`n = 128` to `512`).
- **Warmed benchmarks (arm64, 31 calls, single-threaded Julia vs serial `cppEDM`):** Julia achieved `2.80×` speedup on sequential fisheries (`1.13 ms` vs `3.17 ms`), `2.87×` on random fisheries (`16.00 ms` vs `45.97 ms`), and `2.59–2.71×` across synthetic scaling (`27.41` vs `74.37 ms` at `n = 128`; `56.48` vs `146.54 ms` at `n = 256`; `113.13` vs `296.27 ms` at `n = 512`).
- **Dynamical extension (`DiscreteTimeCDM`):** Two `n = 320` models (direct coupling vs a shared latent driver) produce identical factual ``(X_t, Y_t)`` trajectories to `4.44e-16` and therefore yield identical observational diagnostics (one-lag Granger ``X \to Y`` slope `0.556`, ``p = 4.27 \times 10^{-27}``, reverse ``p = 0.319``; CCM at ``L = 70`` gives `0.338` vs `-0.035`). Under the unit pulse ``\operatorname{do}(X_{160} := X_{160} + 1)``, `CausalDynamics.counterfactual` recovers a lag-1 response of `0.560` decaying as ``0.56 \times 0.45^{k-1}`` under direct coupling and `0.000` at every lag under the shared driver.

![Two-slice temporal graphs for the direct-coupling and shared-driver models in CausalDynamics.jl](assets/showcases/sugihara_temporal_graphs.svg)

Reproducible scripts live in [`scripts/showcases/sugihara`](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases/sugihara) in the CDCS repository.

## [Miguel & Kremer (2004) — Deworming audit and transmission dynamics](@id miguel-kremer)

*Primary paper:* Miguel, E., & Kremer, M. (2004). Worms: identifying impacts on education and health in the presence of treatment externalities. *Econometrica*, 72(1), 159–217. [doi:10.1111/j.1468-0262.2004.00481.x](https://doi.org/10.1111/j.1468-0262.2004.00481.x). *Replication audit:* Aiken, A. M., Davey, C., Hargreaves, J. R., & Hayes, R. J. (2015), *International Journal of Epidemiology*, 44(5), 1572–1580, [doi:10.1093/ije/dyv127](https://doi.org/10.1093/ije/dyv127). *Public data:* Harvard Dataverse v2.1, [doi:10.7910/DVN/28038](https://doi.org/10.7910/DVN/28038).

This study reproduces the updated 2014 Table IX school-participation regressions (`N = 56,496`, 75 school clusters), audits the original 2004 coding bug (`N = 56,487`, where `pop_36k_original` copied `pop1_3km_original` in Year 1), and embeds the trial's baseline parameterisation in a five-year transmission model.

- **Numerical parity and replication audit:** On identical arrays and a fixed `75 × 999` Rademacher matrix (`seed = 2026`), Julia 1.13.4 matches R 4.6.1 (`sandwich::vcovCL` Stata-HC1) to `1.45e-13` on Column 3 coefficients, `5.78e-14` on HC1 standard errors, `1.27e-14` on wild cluster bootstrap (WCB) standard errors, and `3.24e-13` on WCB 95% quantiles. Correcting the 2004 `pop_36k_original` bug leaves direct first-year attendance similar (`+6.02` vs `+6.23` pp) while reversing the average spillover (`+2.00` pp, SE `1.35` pp vs `−1.68` pp, SE `3.00` pp) and shifting the total effect (`+7.46` vs `+3.84` pp).
- **Warmed benchmarks (arm64, R 4.6.1 vs Julia 1.13.4):** For WLS + 75-cluster HC1 variance estimation (31 runs), single-threaded Julia achieved `2.53×` speedup (`24.06 ms`, IQR `23.60–24.76 ms` vs `61.00 ms`, IQR `60.77–63.97 ms`). For the QR-precomputed 999-draw WCB (11 runs), Julia achieved `23.85×` on 1 thread (`128.60 ms`, IQR `126.86–132.74 ms` vs `3,066.95 ms`, IQR `3,064.97–3,078.11 ms`) and `29.56×` across 20 threads (`103.75 ms`, IQR `93.81–107.83 ms`).
- **Dynamical extension (`DiscreteTimeCDM`):** A semi-annual (6-month step, `horizon = 10` = 5 years) `DiscreteTimeCDM` calibrated to Table VII baselines (`52.0%` moderate-to-heavy helminth prevalence in Group 2, `26.97%` in Group 1 after Year 1, `75.0%` participation) simulates `2,000` paired shared-`U` trajectories (`seed = 2026`). A single Year-1 pulse cuts prevalence by `−10.15 ± 0.006` pp at Year 1 (`+3.65 ± 0.002` pp participation) before rebounding `+9.66 ± 0.132` pp by Year 5 (`−0.32 ± 0.000` pp vs endemic). Uncoordinated annual local treatment cycles around `−7.41 ± 0.011` pp prevalence (`+3.06 ± 0.004` pp participation) at Year 5, whereas coordinated biannual mass drug administration reduces the shared reservoir by `−34.71` pp, prevalence by `−39.42 ± 0.023` pp, and lifts participation by `+13.78 ± 0.008` pp. Under a stepped-wedge schedule, prevalence falls `−9.45 ± 0.007` pp by Year 2 before local treatment starts.

![Two-slice temporal transition graph for the deworming transmission CDM](assets/showcases/miguel_kremer_temporal_graph.svg)

![Five-year paired shared-U counterfactual trajectories across five MDA schedules](assets/showcases/miguel_kremer_cdm_trajectories.png)

Reproducible scripts live in [`scripts/showcases/miguel_kremer`](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases/miguel_kremer) in the CDCS repository.

## [Bracho-Estévanez et al. (2026) — Migratory seed dispersal in song thrushes](@id bracho-estevanez)

*Primary paper:* Bracho-Estévanez, C. A., González-Moreno, P., Onrubia, A., Rösner, S., Morales, J. M., & González-Varo, J. P. (2026). Migrant frugivorous birds assist plants in tracking climate change: a first spatially explicit approach. *Journal of Ecology*, 114(11), e70483. [doi:10.1111/1365-2745.70483](https://doi.org/10.1111/1365-2745.70483). *Movement and retention study:* Bracho-Estévanez et al. (2025), *Proceedings of the Royal Society B*, 292(2059), 20251545, [doi:10.1098/rspb.2025.1545](https://doi.org/10.1098/rspb.2025.1545). *Archived data:* Figshare v1, [doi:10.6084/m9.figshare.31190359.v1](https://doi.org/10.6084/m9.figshare.31190359.v1).

This study reproduces the *Smilax aspera* SSP5-8.5 range-filling calculation (without land-cover sensitivity) on `685,926` aligned WGS84 raster cells, checks the archived seed-timing equations on seven explicit test cases, and models ingestion-timing counterfactuals across flight and multi-year establishment.

- **Numerical parity:** On the same aligned arrays, R 4.6.1 and Julia 1.13.4 yield identical counts (`10,705` future-suitable, `6,558` newly suitable, `1,149` reached cells) and identical percentages under both denominators (`17.5206%` over newly suitable cells as in archived script 6; `10.7333%` over all future-suitable cells as described in the manuscript). An unresolved 124-cell difference persists between this local `raster`/`terra` replay (`1,149` reached) and the archived species CSV (`15.6298%`, implying `1,025` reached cells). All seven explicit seed-timing test cases agree exactly.
- **Warmed benchmarks (arm64, 31 runs on aligned arrays):** Single-threaded Julia 1.13.4 evaluated the classification and reduction kernel in `0.420 ms` (IQR `0.413–0.450 ms`) versus `9.79 ms` (IQR `9.68–10.93 ms`) in R 4.6.1, a `23.3×` speedup on the reduction step (R's separate GIS projection and resampling stage took `4.38 s`).
- **Dynamical extension (`DiscreteTimeCDM`):** Across `20,000` paired draws on a 60 km flight leg (`15 km` per step), `8,936` draws met the stopover eligibility rule; delaying ingestion from step 1 to step 2 increased deposition away from the stopover by step 12 from `45.8%` to `60.8%` (`+14.97` pp, paired Monte Carlo SE `0.42` pp). A follow-on demographic CDM driven by Figshare predictive timing draws (`81,553` eligible pairs on a synthetic 120 km route; `10,000` paired annual draws per scenario) shifts 20-year distant-site maturation probability by `+0.05` to `+2.40` pp under direct dispersal alone and `+0.07` to `+8.36` pp when mature intermediate stepping-stone plants contribute onward seeds.

![Two-slice temporal graph for the migratory seed-dispersal CDM](assets/showcases/morales_temporal_graph.svg)

Reproducible scripts live in [`scripts/showcases/morales`](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases/morales) in the CDCS repository.
