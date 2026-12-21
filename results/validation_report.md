# Final validation of GBM and Merton jump-diffusion

**The most reliable result is Merton’s higher average log score on these four stocks.** Its advantage over GBM stayed above zero for every block length. The evidence for updating Merton is less consistent for Nvidia. The rare-event comparisons and fitted jump rates warrant narrower claims.

## 1. How much uncertainty surrounds the likelihood gains?

[Table 8 · Five-day intervals](validation_likelihood.csv) · [Ten- and twenty-day sensitivity checks](validation_block_sensitivity.csv)

![Figure 10. Mean paired log-score improvements with 95% bootstrap intervals. Only Nvidia’s update interval crosses zero at the baseline block length.](../figures/10_likelihood_intervals.png)

**Merton versus GBM.** We used the 350 Phase 2 trading days from July 31, 2025 to December 18, 2026. All 12 intervals across four stocks and three block lengths were positive. GameStop had the largest mean daily gain, 0.5401. Nvidia’s interval was particularly wide. One observation on November 23, 2026 contributed 20.14 of its 40.49 total log-score gain, so the magnitude depends heavily on a single day.

**Updated versus older Merton.** The fits through 2025 and 2023 scored the same 243 trading days from January 2 to December 18, 2026. All four sample means were positive. TSLA, GME and ED had positive intervals at all three block lengths. Nvidia’s result depended on the length.

| Nvidia update | Mean daily gain | 95% percentile interval | Includes zero? |
|:---|---:|---:|:---|
| 5 trading days | 0.0118 | [−0.0018, 0.0334] | Yes |
| 10 trading days | 0.0118 | [−0.0015, 0.0310] | Yes |
| 20 trading days | 0.0118 | [0.0015, 0.0299] | No |

The five-day baseline leaves the Nvidia update unresolved. Including zero does not establish equality. These intervals address the average improvement across **all days**. They do not establish that Phase 3’s negative extreme-day totals will recur.

**Method.** For each date we subtracted the two log densities before resampling. Each replicate draws overlapping blocks uniformly with replacement from the $n-b+1$ valid starts, concatenates them without wrapping around the sample end, and trims the last block to obtain $n$ dates. The interval uses the 2.5th and 97.5th percentiles of 2,000 replicate means. Seed 20261221, sample size and block length determine the draw sequence. Stocks on the same calendar share the same resampling indices.

The intervals are conditional on the frozen fits and assume the observed dependence is representative. They omit estimation uncertainty and are individual intervals without a multiple-comparison correction. The test windows overlap and the four selected stocks share trading dates. They cannot be treated as independent replications.

## 2. Which model assigned better probabilities to extreme days?

[Table 9 · Counts, probabilities and Brier scores](validation_brier.csv)

![Figure 11. Brier scores on a common scale for all 12 stock and cutoff combinations.](../figures/11_brier_scores.png)

Merton scored lower for all four stocks at the 90th percentile. At the 95th it scored lower for GameStop and ED, while GBM scored lower for Tesla and Nvidia. At the 99th GBM scored lower for all four. The strongest difference was at GameStop’s 90th percentile. Its observed rate was 0.86%, compared with Merton’s 9.90% and GBM’s 26.29%. Both substantially overpredicted it.

We kept each stock’s Phase 2 training cutoffs fixed. With $X_t=1$ when $|r_t|>u$ and zero otherwise, $X_t^2=X_t$. For a constant predicted probability $p$,

$$
BS=\frac1n\sum_t(p-X_t)^2=p^2-2p\bar X+\bar X
=(p-\bar X)^2+\bar X(1-\bar X).
$$

The last term is common to both models. The proper score therefore reproduces the earlier distance ranking exactly. It supplies no independent confirmation and cannot evaluate the timing of events under these constant forecasts.

**Rare-event caution.** In 350 days the 99th-percentile counts were TSLA 1, NVDA 3, GME 0 and ED 0. Nvidia’s Brier difference was only 0.000009 in GBM’s favor. One additional exceedance would reverse its ranking. With zero events the score is simply $p^2$, so even an almost-zero forecast can win without demonstrating reliable rare-event prediction.

## 3. How precisely is the jump rate identified?

[Table 10 · Profile diagnostics and exact dates](validation_identifiability.csv) · [Full grid and fitted nuisance parameters](validation_profile_grid.csv)

We selected 2022–23 and 2024–25 because they had the largest difference in estimated jump intensity among the three two-year samples for both stocks. We also profiled the two expanding samples used for the Phase 4 attribution. Each curve fixes the expected number of jumps per trading day, $\lambda$, and refits $m,\sigma,\mu_J,\sigma_J$.

![Figure 12. Profile losses for the two historical windows and the two Phase 4 training windows.](../figures/12_intensity_profiles.png)

The loss is $D(\lambda)=2[\ell(\hat\theta)-\ell_p(\lambda)]$. The table shows the lowest and highest **sampled** rates with $D\le3.84$. The last column evaluates each sample at its paired period’s fitted rate, reoptimizing the other parameters.

| Stock | Sample | Fitted rate | Grid span below reference | Loss at paired rate |
|:---|:---|---:|---:|---:|
| TSLA | 2022–23 | 1.766 | 0.866–4.870 | 15.35 |
| TSLA | 2024–25 | 0.092 | 0.037–0.237 | 15.29 |
| GME | 2022–23 | 0.394 | 0.056–1.000 | 1.24 |
| GME | 2024–25 | 0.124 | 0.087–0.178 | 39.36 |
| TSLA | 2020–23 | 0.873 | 0.365–1.540 | 5.89 |
| TSLA | 2020–25 | 0.270 | 0.148–0.562 | 6.66 |
| GME | 2020–23 | 0.109 | 0.071–0.163 | 2.90 |
| GME | 2020–25 | 0.159 | 0.119–0.207 | 6.18 |

**Tesla.** The two-year fits penalized each other’s rates, yet the 2022–23 profile had a second low point near 4.00. Its log-likelihood was only 0.45 below the maximum at 1.766. Brownian volatility fell from 1.247% to the imposed floor of 0.0385% at that alternative. This makes the second solution sensitive to the constraint. The expanding profiles also permit a range of rates, although substituting one period’s estimate into the other raised the loss above 3.84 in both directions.

**GameStop.** The 2022–23 profile was much flatter than 2024–25. Its below-reference grid spanned a factor of 17.8 versus 2.1. The earlier sample accommodated the later rate with little penalty. The reverse substitution had a much larger penalty. This asymmetry argues against reading both point estimates as equally precise.

**Connection to Phase 4.** On Tesla’s straight parameter path, the change in jump intensity contributed +37.33 log-likelihood units on ordinary days and −7.98 on extreme days. Other parameters offset much of each contribution. For GameStop, Brownian volatility was the largest contributor and jump intensity partly offset it. The [decomposition](phase4_attribution.csv) reconstructs the score change for the chosen fits and path. Alternative nearly equivalent fits can redistribute contributions. The profiles do not establish a causal effect or a change in the physical count of jumps. We did not profile NVDA or ED.

All eight profiles crossed the reference on both sides. **Use 3.84 only as a descriptive guide.** Mixture irregularities, parameter bounds, sample selection and weak identification prevent us from treating these grid spans as calibrated 95% confidence intervals. The expanding samples overlap, so the rate comparisons alone cannot establish a change.

## Numerical checks and reproducibility

All 17 tests passed. A repeat run reproduced the five validation CSVs and three figures byte for byte. Checksums confirmed that all 72 earlier files checked were unchanged.

- The Phase 2 and 3 log scores reproduced the stored values. All daily update differences matched Phase 4. The largest Brier identity discrepancy was $4.58\times10^{-16}$.
- The original eight-start estimator supplied each unrestricted fit. The grid covered approximately 0.00316 to 10 jumps per day, with extra points near each optimum, the paired rate and the irregular Tesla profiles. Fixed-rate fits reused the original scaled likelihood, analytic score, scale floors and L-BFGS-B tolerances. Forward and backward passes used neighboring solutions, free estimates and alternative variance allocations. At high rates we also initialized narrow Brownian components near clusters of returns.
- **Five of 3,840 fixed-rate starts terminated abnormally.** These occurred at TSLA 2022–23 (4.1), TSLA 2024–25 (0.01778), TSLA 2020–23 (0.01), TSLA 2020–25 (0.40486) and GME 2020–23 (0.01155). Every one of the 678 grid points retained at least four converged fits. The best converged likelihood never exceeded its unrestricted benchmark beyond the $10^{-6}$ tolerance. Multiple starts reduce the risk of local optima without guaranteeing the global maximum.
- Only Tesla 2022–23 had selected scale-floor fits below the 3.84 reference. Additional local minima above the reference occurred in Tesla’s two-year profiles and GameStop 2022–23. Table 10 lists their locations. The grid file marks bound proximity and failed starts, including points outside the figure’s visible range.

Run the [validation code](../validation.py) in the existing [project environment](../README.md#reproduce), followed by the [verification tests](../tests/test_validation.py).

```sh
python validation.py
python -m unittest discover -s tests -v
```
