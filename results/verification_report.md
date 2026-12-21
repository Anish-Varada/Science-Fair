# Final verification

**A wide range of fitted jump rates can give similar probabilities for moderately large moves. That agreement can break down in the far tail.** Updating Merton also improved the score on ordinary days much more consistently than it hurt the score on extreme days.

## How much do the predictions change?

[Table 11 · Prediction stability across near-equivalent fits](verification_prediction_stability.csv) · [Figure 13](../figures/13_prediction_stability.png)

All 678 rows of the [saved profiles](validation_profile_grid.csv) contained the five parameters. We evaluated $T(u;\theta)=P_\theta(|r|>u)$ directly using each row. We compared fits **within** each of four samples per stock (2022–23, 2024–25, 2020–23 and 2020–25). Each stock’s 90th, 95th and 99th percentile cutoffs came from absolute returns in 2020–23, as in Phases 3 and 4. These are retrospective comparisons at common cutoffs.

For each profile we retained rows with $D=2(\ell_{\rm best}-\ell_{\rm profile})$ at most 1, 2 or 3.84. The benchmark is the best free-rate fit found under the original constraints. Table 11 gives the count, endpoints, percentage-point spread and maximum divided by minimum for each comparison. The cutoffs on $D$ describe fit quality. They have no assumed confidence level.

| Sample | Maximum D | Fits | Jumps per day | Probability above 90th cutoff | Probability above 99th cutoff |
|:--|--:|--:|:--|:--|:--|
| TSLA 2022–23 | 1 | 20 | 1.324–4.000 | 7.231–8.068% | 0.301–0.535% |
| GME 2022–23 | 3.84 | 43 | 0.056–1.000 | 4.684–6.674% | 0.000166–0.017683% |

At **each** tolerance, the probability ratio was smaller than the intensity ratio for all eight profiles at the 90th and 95th cutoffs and six of eight at the 99th. The exceptions were GME 2022–23 and 2020–25. In GME 2022–23 at $D\le3.84$, rates varied 17.8-fold and the 90th-cutoff probability varied 1.42-fold. For moves larger than 41.05% in absolute log return, predictions varied **106-fold**. Both probabilities were tiny, so the absolute difference was only **0.0175 percentage points**. Even at $D\le1$, this probability varied 11.7-fold.

![Figure 13. Fitted exceedance probabilities and likelihood gaps for Tesla and GameStop.](../figures/13_prediction_stability.png)

Phase 3’s changes in fitted rates cannot establish how often actual jumps occurred. Phase 4 reconstructs the score difference for the selected endpoints. Another near-equivalent fit could change the attribution. We examined one selected nuisance-parameter solution per sampled rate. The grid can miss other solutions and does not bound all possible predictions. [The mathematics audit](../docs/math_audit.md) discusses the Tesla floor constraint.

## How reliable is the ordinary-day gain?

[Table 12 · Ordinary and extreme likelihood contributions with uncertainty](verification_contributions.csv) · [Figure 14](../figures/14_contribution_intervals.png)

We compared Merton fits through 2025 and 2023 on the same 243 trading days in 2026. Let $d_t$ be updated minus older log density, and $X_t$ indicate an absolute return above the fixed 2020–23 90th percentile. We averaged $d_t(1-X_t)$ and $d_t X_t$ over **all 243 days**. These two contributions add to the mean gain. Table 12 also gives the observed means within each group. For example, Tesla lost 0.2015 log units per extreme day. Its eight such days contributed $-0.2015\times8/243\approx-0.00663$ per test day.

| Stock | Extreme days | Ordinary contribution [95% interval] | Extreme contribution [95% interval] |
|:--|--:|--:|--:|
| TSLA | 8 | +0.02346 [0.01201, 0.03308] | −0.00663 [−0.01385, −0.00050] |
| NVDA | 16 | +0.01207 [0.00851, 0.01551] | −0.00025 [−0.01298, 0.02116] |
| GME | 3 | +0.12241 [0.10481, 0.13637] | −0.00164 [−0.00834, 0.00336] |
| ED | 7 | +0.01610 [0.01494, 0.01712] | −0.00212 [−0.00511, −0.00028] |

The table uses five-day blocks. Each of 2,000 resamples draws contiguous blocks uniformly with replacement from overlapping valid starts, without wrapping, and trims to 243 observations. Dates, gains and event indicators travel together. We used seed 20261221 and the 2.5th and 97.5th percentiles, repeating with 10 and 20 days. Group counts can change. GME had 88, 121 and 118 resamples respectively with no extremes. Their extreme contribution was zero. No conditional mean was assigned to an empty group.

![Figure 14. Moving-block confidence intervals for both contributions across four stocks.](../figures/14_contribution_intervals.png)

- **Ordinary gains** excluded zero on the positive side for every stock at all three lengths.
- **Extreme losses** excluded zero for ED at all three lengths. Tesla’s intervals excluded zero at 5 and 10 days but reached zero at 20. NVDA and GME included zero throughout.
- **Overall gains** remained positive in the sample. Nvidia’s interval included zero at 5 and 10 days, consistent with [initial validation](validation_report.md).

The four negative extreme contributions describe this sample. The evidence for a recurring loss across all four stocks is weak. These individual intervals condition on the fitted parameters and historical thresholds, assume representative dependence and omit adjustment for multiple comparisons. Resampling cannot supply rare events absent from the test window.
