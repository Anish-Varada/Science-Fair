# Why did updating Merton help overall but hurt on extreme days?

**The updated model put more probability inside each stock’s ordinary range.** Ordinary days accounted for 227 to 240 of 243 observations per stock. Their combined gains outweighed the loss on larger returns in every case. The parameter responsible for most of that trade-off differed by stock.

We reused the [Phase 3 fits](phase3_performance.csv) through December 2023 and December 2025. Both scored the same January 2–December 18, 2026 returns. Each stock’s cutoffs came from its absolute 2020–23 log returns. An extreme day here strictly exceeds the **90th percentile** in magnitude. This group is broader than the 99th-percentile comparison in Phase 2.

## Where the overall gain came from

Changes are updated minus old log density, summed or averaged over days. Positive totals mean lower mean negative log-likelihood.

| Stock | Ordinary days | Sum | Per day | Extreme days | Sum | Per day | Total |
|:---|---:|---:|---:|---:|---:|---:|---:|
| TSLA | 235 | +5.701 | +0.0243 | 8 | −1.612 | −0.2015 | +4.089 |
| NVDA | 227 | +2.932 | +0.0129 | 16 | −0.060 | −0.0037 | +2.873 |
| GME | 240 | +29.745 | +0.1239 | 3 | −0.398 | −0.1328 | +29.347 |
| ED | 236 | +3.913 | +0.0166 | 7 | −0.516 | −0.0737 | +3.396 |

[Table 6 · Totals, means and conditional scores](phase4_likelihood.csv) · [Daily calculations](phase4_daily.csv)

**Tesla illustrates why frequency and likelihood can disagree.** Eight days out of 243 crossed its 6.97% cutoff (3.29%). The predicted probability fell from 10.35% to 8.35%, closer to the observed frequency. That reduction cost $8\log(0.083506/0.103463)\approx-1.714$ log-likelihood units on the eight extreme days. The updated fit gained 0.102 on the sizes and signs of returns conditional on crossing the cutoff. The net loss was 1.612.

Nvidia’s conditional gain of 2.354 nearly canceled its 2.414 loss from assigning less probability to the extreme group. Its remaining loss was small. For GameStop, 29.167 of the 29.745 ordinary-day gain came from fitting the distribution **within** the ordinary range more closely.

## Which estimates mattered?

![Figure 9. Per-day parameter contributions to the change in log density, with separate scales for the two groups.](../figures/09_likelihood_attribution.png)

[Table 7 · Contributions by parameter](phase4_attribution.csv)

Along the straight path between the two estimates, **lower jump intensity** contributed the largest ordinary-day gain and largest extreme-day loss for Tesla, Nvidia and ED. For Nvidia, the rate contribution on extreme days totaled −14.325. Higher jump-size volatility and Brownian volatility offset it by +10.900 and +3.507.

**GameStop was different.** Its fitted Brownian volatility fell from 4.55% to 3.63%. This contributed +36.516 on ordinary days and −1.309 on extreme days. The fitted jump rate rose and partly offset both effects.

## How much could local sensitivity predict?

![Figure 8. Exact and first-order tail changes for three fixed cutoffs per stock.](../figures/08_tail_sensitivity.png)

[Table 5 · Probabilities, gradients, parameter changes and errors](phase4_sensitivity.csv)

Across the 12 comparisons, mean absolute first-order error grew from **0.014 percentage points** at one-tenth of the update to **0.403** at half and **1.775** at the full update. The approximation reversed the sign for Tesla and Nvidia at both the 90th and 95th percentiles. Their rates fell about 69% and 68%, while jump-size volatility rose about 45% and 46%. The old gradient gave too much weight to the jump-size increase and too little to the rate decrease. ED’s mean absolute error was just 0.011 percentage points.

Integrating sensitivities along the actual parameter step put jump intensity first by absolute contribution in **11 of 12** cases. GameStop’s 99th-percentile probability was most affected by jump-size volatility. For Tesla and Nvidia, the rate decrease dominated at the 90th percentile. At the 99th, larger jumps nearly offset that effect, and the increase in Brownian volatility helped push the net change above zero.

These results support shifting fitted parameters as one explanation for Phase 3. Contributions depend on the chosen path. Several rates were [weakly identified](phase3_findings.md), and the data do not reveal the actual jump counts. Only 1, 3, 0 and 0 days crossed the respective 99th-percentile cutoffs. These observations cannot establish which model generally predicts rare events better.

## Verification

An initial calculation with a changing Poisson truncation index missed the $10^{-10}$ daily tolerance for Nvidia on November 23 (error $2.83\times10^{-10}$). Keeping a common count limit along each likelihood path resolved it without changing endpoint scores or relaxing the tolerance. **All 13 tests passed.** The largest absolute errors were as follows.

| Check | Maximum error |
|:---|---:|
| Tail derivatives vs. centered differences | $1.13\times10^{-9}$ or less |
| Log-density derivatives vs. centered differences | $8.08\times10^{-8}$ or less |
| Ordinary plus extreme vs. total log-likelihood change | $8.88\times10^{-16}$ |
| Five contributions vs. direct daily change | $2.25\times10^{-12}$ |
| Group contribution sum vs. direct group change | $2.30\times10^{-12}$ |
| 32 vs. 64 quadrature nodes, per likelihood contribution | $2.22\times10^{-15}$ |
| Integrated vs. direct tail change, percentage points | $2.50\times10^{-13}$ |

[Mathematical derivations](phase4_derivations.md) · [Python implementation](../phase4.py) · [Tests](../tests/test_phase4.py)

From the repository root with the [project environment](../README.md#reproduce) active, run `python phase4.py` and `python -m unittest discover -s tests -v`. The analysis reads frozen inputs and performs no estimation. The tests separately check the earlier estimation windows. A second run reproduced the four CSVs and two figures byte for byte.
