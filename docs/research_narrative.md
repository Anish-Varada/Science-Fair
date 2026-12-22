# Why can jumps improve likelihood without improving extreme-event frequencies?

## Introduction

A Gaussian model can assign very little probability to a large daily move. Adding jumps allows more such moves, but it also changes the density of small and intermediate returns. The central question is **which of those changes helped on future observations, and whether that success carries over to estimating how often extremes occur**.

## Phase 1 — Model development

For a daily adjusted-close log return $r$, geometric Brownian motion (GBM) implies a Gaussian density $f_G$. Merton adds independent Gaussian jumps with a Poisson count $K$. Writing $\phi(r;a,v)$ for a normal density of mean $a$ and variance $v$ gives

$$
f_G(r)=\phi(r;m_G,\sigma_G^2),\qquad
f_M(r)=\sum_{k=0}^{\infty}e^{-\lambda}\frac{\lambda^k}{k!}
\phi(r;m+k\mu_J,\sigma^2+k\sigma_J^2).
$$

The [Tesla pilot](../results/tsla_2025/initial_findings.md) used maximum likelihood on 1,205 training returns. Five large moves accounted for Merton’s advantage over the next 302 days. Would the same explanation hold in another window and for other stocks?

## Phase 2 — Cross-stock comparison

The [four-stock comparison](../results/phase2_findings.md) froze both models after 1,400 returns through July 30, 2025. Each model scored the same 350 subsequent days through December 18, 2026. Phases 3 and 4 below reuse these estimates and each stock’s original percentiles of absolute training returns.

Merton had higher average test log density for all four stocks. Its predicted exceedance rate was closer to the observed frequency for **four of four** stocks at the 90th percentile, **two of four** at the 95th and **none** at the 99th. The highest cutoff yielded only 1, 3, 0 and 0 events in the order shown below. The ranking at that cutoff is fragile.

## Phase 3 — Likelihood decomposition

Each observed return contributes $d_t=R(r_t)=\log[f_M(r_t)/f_G(r_t)]$. Positive values favor Merton. Split the sum at the stock’s fixed 90th-percentile cutoff $u$ for absolute returns.

$$
D_O=\sum_{|r_t|\le u}d_t,\qquad D_E=\sum_{|r_t|>u}d_t,\qquad
\frac{D_O+D_E}{350}=\mathrm{NLL}_G-\mathrm{NLL}_M.
$$

[Table 13 · Group totals and means](../results/advantage_decomposition.csv) · [Figure 15](../figures/15_likelihood_contributions.png)

| Stock | Ordinary days | Extreme days | Ordinary sum | Extreme sum | Total | Mean per ordinary day | Mean per extreme day |
|:--|--:|--:|--:|--:|--:|--:|--:|
| TSLA | 339 | 11 | +27.28 | −0.62 | +26.66 | +0.080 | −0.056 |
| NVDA | 333 | 17 | +19.29 | +21.20 | +40.49 | +0.058 | +1.247 |
| GME | 347 | 3 | +193.17 | −4.14 | +189.03 | +0.557 | −1.378 |
| ED | 341 | 9 | +28.44 | −6.99 | +21.46 | +0.083 | −0.776 |

Ordinary returns supplied the entire net improvement for Tesla, GameStop and ED, overcoming losses on extremes. **Nvidia was different.** Its extreme days contributed 52% of the total gain. Merton beat GBM on just 4 of the 17 extremes, and one day accounted for 20.14 of the 21.20 extreme log units. A few unusually large gains can outweigh many small losses.

## Phase 4 — Mathematical explanation

### Where each model assigns more density

![Figure 16. Log-density ratios with cutoff lines and individual testing returns.](../figures/16_log_density_advantage.png)

The curves cross zero four times per stock over the plotted domains. Merton assigns greater density near zero and beyond the two outer crossings. GBM assigns greater density in the intervening bands. The ticks show where the 350 test returns fell. The vertical scale compresses large ratios while preserving signs and zero crossings.

| Stock | Central interval favoring Merton | Days inside | Outer crossings | Days beyond either outer crossing |
|:--|--:|--:|--:|--:|
| TSLA | −2.88% to +3.17% | 243 | −10.24%, +10.52% | 4 |
| NVDA | −2.21% to +3.04% | 259 | −8.40%, +9.25% | 4 |
| GME | −5.68% to +4.76% | 336 | −23.33%, +22.16% | 0 |
| ED | −1.08% to +1.28% | 243 | −4.13%, +4.36% | 0 |

**Every 90th-percentile boundary lies in a band favoring GBM.** For ED, an absolute return above 2.23% counts as extreme. The outer regions favoring Merton begin below −4.13% or above +4.36%. All nine ED extremes fell between these boundaries and the training cutoff. This explains how having heavier far tails could still cost likelihood on every observed ED extreme.

### Why the center becomes sharper

The no-jump component has weight $p_0=e^{-\lambda}$. Its contribution at zero relative to GBM is $A_0=p_0\phi(0;m,\sigma^2)/f_G(0)$. The full variance is $\sigma^2+\lambda(\mu_J^2+\sigma_J^2)$.

[Distribution diagnostics · Variances, ratios, crossings and counts](../results/advantage_shape.csv)

| Stock | GBM SD | Brownian SD | Jumps/day | Zero jumps | Total variance¹ | Total SD | $A_0$ | $f_M(0)/f_G(0)$ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| TSLA | 4.27% | 2.83% | 0.324 | 72.33% | 0.001811 | 4.26% | 1.09 | 1.27 |
| NVDA | 3.41% | 2.61% | 0.194 | 82.33% | 0.001149 | 3.39% | 1.07 | 1.18 |
| GME | 8.62% | 3.87% | 0.153 | 85.78% | 0.006797 | 8.24% | 1.91 | 1.97 |
| ED | 1.54% | 1.06% | 0.117 | 88.98% | 0.000225 | 1.50% | 1.29 | 1.34 |

¹ Variance uses squared decimal log returns. SD denotes daily standard deviation.

Even after weighting by $p_0$, the narrower no-jump term alone exceeds GBM at zero in all four fits. The jump terms add further density and allow substantial total variance. This explains the fitted central peak. It does not identify actual jump days or assign the entire ordinary gain to one component. The log of a sum cannot be split into a sum of component logs.

### Density and event probability answer different questions

Let $E=\{r:|r|>u\}$ and $p_j=P_j(E)$. Of the $n=350$ returns, $n_E$ exceeded the cutoff in magnitude. For each return let $A_t$ be the region containing it, either $E$ or $E^c$. Since $f_j(r_t)=P_j(A_t)f_j(r_t\mid A_t)$, the full gain splits exactly into

$$
D=\underbrace{n_E\log\frac{p_M}{p_G}+(n-n_E)\log\frac{1-p_M}{1-p_G}}_{\text{event occurrence}}
+\underbrace{\sum_{t=1}^n\log\frac{f_M(r_t\mid A_t)}{f_G(r_t\mid A_t)}}_{\text{conditional density}}.
$$

The first term compares Bernoulli log scores across **all days**, including non-events. With constant probabilities it depends only on the event count, so it cannot assess timing. The second compares the sizes and signs of returns within each region. Changing the cutoff reallocates the gain between terms while preserving the total. All 12 sums matched the Phase 3 totals to within $1.2\times10^{-13}$ log units.

[Score decomposition at all three cutoffs](../results/advantage_occurrence.csv) · [Table 14 · Absolute frequency errors and extreme log scores](../results/advantage_tails.csv)

**At the 90th percentile**, Merton improved the event score for all four stocks. Both models overpredicted exceedances, and Merton assigned more probability to the many ordinary days. Conditional density accounted for 81.5% of Tesla’s gain, 88.4% of Nvidia’s and 64.7% of GameStop’s. ED differed. Event occurrence accounted for 88.0% of its gain.

Nvidia’s largest gain on November 23, 2026 illustrates the separation. Its event contribution was −0.204 and its conditional contribution was +20.347. Together they supplied 20.143 of the 21.199 extreme-day log units (95.0%). Omitting just that score leaves a positive overall gain of 20.348 across 349 days.

**At the 95th and 99th cutoffs**, conditional density contributed most of the gain for every stock. The event score favored Merton only for GME and ED at the 95th (4, 7, 1 and 2 events in TSLA, NVDA, GME and ED), and only for NVDA at the 99th (1, 3, 0 and 0). For NVDA, GBM’s 0.338% was closer to the observed 0.857% than Merton’s 1.457%. The log score penalized GBM more for assigning so little probability to the three events. Merton’s +0.464 event gain becomes −0.996 if the largest day is omitted. With zero events, the occurrence score favors the smaller probability automatically. These sparse counts cannot establish reliable far-tail calibration.

## Statistical validation

[Table 15 · All intervals](../results/advantage_intervals.csv) · [Figure 17](../figures/17_advantage_intervals.png)

These intervals concern the ordinary and extreme groups in Phase 3. We resampled paired daily gains and indicators together in overlapping blocks of 5, 10 or 20 trading days. Each length used 2,000 replicates with seed 20261221. The individual 95% percentile intervals below use five-day blocks. Each group sum is divided by **350**, so the two point estimates add to the overall daily gain. Table 13 instead reports means within each group.

| Stock | Ordinary contribution [95% interval] | Extreme contribution [95% interval] |
|:--|--:|--:|
| TSLA | +0.0780 [0.0591, 0.0986] | −0.0018 [−0.0147, 0.0153] |
| NVDA | +0.0551 [0.0397, 0.0714] | +0.0606 [−0.0168, 0.2055] |
| GME | +0.5519 [0.5236, 0.5751] | −0.0118 [−0.0270, 0.0000] |
| ED | +0.0813 [0.0572, 0.1031] | −0.0200 [−0.0352, −0.0077] |

All three block lengths gave positive ordinary and overall intervals for every stock. Only ED’s extreme interval excluded zero, on the negative side. GameStop had just three extreme days. In 92 of 2,000 five-day resamples there were none, giving zero extreme contribution. These intervals condition on the fitted models and thresholds. They omit estimation uncertainty and multiple-comparison adjustment. The stocks share market dates.

## Additional findings

[Profile analysis](../results/verification_report.md) found that similar training likelihoods can support very different jump rates. In GameStop’s 2022–23 profile at a descriptive likelihood gap of at most 3.84, rates varied 17.8-fold. Predictions at the historical 99th cutoff varied 106-fold, a spread of just 0.0175 percentage points. That separate exercise used 2020–23 thresholds. The sampled profiles give neither global bounds nor calibrated confidence regions.

The original [parameter updating](../results/phase3_findings.md) and [sensitivity and attribution](../results/phase4_findings.md) studies belong in the appendix. They compare two Merton fits over 243 days in 2026. Their estimates and cutoffs differ from those used here.

## Supplement — Cross-Sector Robustness

The [expanded comparison](../results/robustness/findings.md) kept the original test dates and methods. Across 33 deliberately selected stocks, three per GICS sector, Merton improved the average test log score in all 11 sectors. It won for 30 stocks. HD, PG and JNJ favored GBM. Ordinary contributions were positive for all 33 stocks and in every training-volatility group. Only eight stocks gained on extreme days.

All 33 core fits showed the same four density crossings in the examined ranges. Yet Merton came closer to observed frequencies for 28 stocks at the 90th cutoff, 16 at the 95th and eight at the 99th. Twelve had no 99th-cutoff events. The mixture’s shape generalized more consistently than its frequency accuracy. The synchronized five-day bootstrap interval for the equal-sector mean gain was [+0.0583, +0.1002] per day. These stocks share dates and three were in the original investigation. GME and SPY remain separate references.

## Conclusion

The mixture can concentrate density around small moves while retaining substantial probability for very large moves. The frequent central observations supplied the most consistent gain. Whether the altered tails improved event frequencies depended on the cutoff and the returns that actually occurred. Better overall likelihood alone cannot establish better extreme-event prediction.
