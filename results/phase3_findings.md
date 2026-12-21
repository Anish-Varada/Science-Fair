# Phase 3 · Do newer parameter estimates improve forecasts?

**Updated Merton estimates improved overall 2026 likelihood for all four stocks.** The gains came from days inside each stock’s 90th-percentile cutoff. On larger moves combined, the older fit scored better every time.

## 1. How much did the parameters change?

[Table 3 · Historical estimates](phase3_parameters.csv) covers three nonoverlapping samples of 504, 501 and 502 daily log returns. Each return belongs to the date of its closing price.

![Figure 6. Two-year estimates of Brownian volatility, jump intensity and jump-size volatility by stock.](../figures/06_parameter_stability.png)

- **Tesla** had the largest absolute change in jump intensity. From 2022–23 to 2024–25, it fell from 1.766 to 0.092 jumps per day while Brownian volatility rose from 1.25% to 3.14%.
- **GameStop** had the largest range in jump-size volatility, from 6.29% to 23.68%. Its estimated total daily volatility ranged from 5.38% to 11.24%.
- **Nvidia’s** highest jump rate was 37 times its lowest. The 2022–23 rate was poorly identified. Raising it by 50% and refitting the other parameters reduced total log-likelihood by just 0.011.

For each stock, jump intensity varied more proportionally than Brownian volatility. Jumps are latent. Similar fits can imply very different numbers of jumps.

### Why volatility can fall as jump intensity rises

The variance of a daily log return is

$$
\operatorname{Var}(r_t)=\underbrace{\sigma^2}_{\text{Brownian variance}}
+\underbrace{\lambda(\mu_J^2+\sigma_J^2)}_{\text{jump variance}}.
$$

For **Consolidated Edison**, jump intensity rose from 0.136 to 1.557 per day between the first and last periods. Jump-size volatility fell from 4.34% to 0.80%, enough to reduce jump variance from 2.58 to 1.01 squared percentage points. Brownian volatility also fell. Total daily volatility dropped from 1.95% to 1.15%.

At fixed 2020–23 cutoffs, larger jump variance corresponded to higher exceedance probabilities in **28 of 36** retrospective comparisons (three period pairs × four stocks × three cutoffs). Tesla illustrates an exception. Between the last two periods, jump variance fell from 13.40 to 5.81 squared percentage points, yet the probability of exceeding its 99th-percentile cutoff rose from 0.47% to 1.17%. The fitted jumps became larger and less frequent.

## 2. Did updating help in 2026?

We fitted both models to [adjusted daily prices](../data/daily.csv) starting in 2020, using returns through 2023 (1,005) or 2025 (1,507). We froze the estimates for the same **243 trading days from January 2 to December 18, 2026**. Lower mean negative log-likelihood (NLL) is better. Scores use decimal log returns.

[Table 4 · Test scores and variance components](phase3_performance.csv)

![Figure 7. Mean test NLL for both training windows and the reduction from updating.](../figures/07_parameter_updating.png)

Merton improved most for GameStop. The update gained 29.75 log-likelihood units across 240 days inside the 90th-percentile cutoff and lost 0.40 across the three days outside it. GBM improved for three stocks and worsened slightly for Nvidia.

### Extreme-return errors

The [48 comparisons](phase3_extremes.csv) use strict two-sided exceedances of each stock’s 2020–23 absolute-return percentiles. We computed probabilities directly from the fitted distributions. Below, arrows show how updating changed mean absolute error across stocks, in percentage points.

| Model | 90th | 95th | 99th | Smaller errors |
|:---|---:|---:|---:|---:|
| GBM | 12.68 → 10.35 | 5.39 → 3.87 | 0.300 → 0.295 | 10 of 12 |
| Merton | 6.26 → 4.96 | 4.13 → 3.59 | 0.879 → 0.730 | 9 of 12 |

At the 99th percentile, both models improved for GME and ED and worsened for TSLA and NVDA. Counts were **TSLA 1, NVDA 3, GME 0 and ED 0**. A single day changes the observed rate by 0.41 percentage points.

**Phase 2’s overprediction may partly reflect older estimates.** Updating lowered GameStop’s predicted daily volatility from 8.84% to 7.91%, still far above the observed 2.75%. Updated Merton predicted 8.99% of days beyond the 10.17% cutoff. Only 1.23% crossed it. The training windows differ in size and market conditions, and the test dates overlap Phase 2. These comparisons cannot establish causation or statistical significance.

## Reproduction and diagnostics

Run `python phase3.py` and `python -m unittest discover -s tests -v` in the [project environment](../README.md#reproduce). The [optimizer checks](phase3_diagnostics.csv) cover all 20 Merton fits. All 160 starts converged, with 155 within 0.000001 of the best log-likelihood for their sample. No selected estimate came within 1% of a numerical bound.
