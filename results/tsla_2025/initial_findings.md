# Do Poisson jumps improve the fit to Tesla’s extreme returns?

**Merton scored better overall on the 302 held-out days. Five unusually large moves accounted for the gain.** Above the training 99th-percentile cutoff, Tesla recorded five exceedances. Merton predicted 3.35 in expectation and GBM predicted 0.55. At the 95th percentile, GBM came closer.

## Data and models

[Yahoo Finance](https://finance.yahoo.com/quote/TSLA/history/) supplied 1,508 split- and dividend-adjusted TSLA closes for January 2020 through December 2025. Each daily return is $r_t=\ln(S_t/S_{t-1})$. The first 1,205 returns (Jan 3, 2020–Oct 16, 2024) determined all fits and cutoffs. The last 302 (Oct 17, 2024–Dec 31, 2025) formed the test set.

GBM gives $r_t=m+\sigma Z_t$ with standard normal $Z_t$. Merton adds $\sum_{i=1}^{N_t}Y_i$, where $N_t\sim\mathrm{Poisson}(\lambda)$ and $Y_i\sim N(\mu_J,\sigma_J^2)$. Innovations, counts and jump sizes are mutually independent across and within days.

| Training estimates | $m$ | $\sigma$ | $\lambda$ per day | $\mu_J$ | $\sigma_J$ | Train NLL | Test NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| GBM | 0.001696 | 0.041836 | 0 | — | — | −1.7551 | −1.7596 |
| Merton | 0.001693 | 0.023978 | 0.549922 | 0.00000495 | 0.045803 | −1.8143 | **−1.8065** |

Mean negative log-likelihood (NLL) uses decimal returns and natural logs. Lower is better. Merton gained 16.137 total log-likelihood units on the five largest absolute test returns and lost 1.974 on the other 297, for a net gain of 14.163.

## How well did each model capture the tails?

Each cutoff $u$ is a training quantile of absolute returns. Frequencies use strict exceedance, $|r_t|>u$. The last two columns show model minus test absolute-return quantiles in percentage points (pp).

| Level | Cutoff | Train rate | Test rate | GBM probability | Merton probability | Test quantile | GBM error (pp) | Merton error (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 90% | 6.697% | 10.04% | 7.62% (23) | 10.97% | 10.20% | 5.942% | +0.945 | +0.816 |
| 95% | 8.657% | 5.06% | 2.98% (9) | 3.87% | 5.41% | 7.722% | +0.484 | +1.168 |
| 99% | 13.056% | 1.08% | 1.66% (5) | 0.18% | 1.11% | 15.369% | −4.584 | −2.045 |

Both models overpredicted exceedances at the first two cutoffs and underpredicted them at the highest. With only five events beyond 13.056%, the comparison is sensitive to individual days.

**How certain is the jump rate?** All eight starts converged to the same interior solution under the [estimation bounds](../../README.md#estimation-and-checks). Fixing $\lambda$ at 0.275 or 0.825 and refitting the other parameters reduced training log-likelihood by only 1.34 or 0.37. The data weakly distinguish frequent small jumps from less frequent larger ones. An extreme day does not establish a jump. Neither model captures time-varying volatility or clustering of arrivals.

## Figures

1. [Gaussian fit](../../figures/tsla_2025/01_gbm.png) — The central bar contains 14.1% of training days. GBM assigns 9.5% probability to that same interval, from −0.5% to +0.5%.
2. [Daily extremes](../../figures/tsla_2025/02_extremes.png) — The 8.657% cutoff flags 61 training and nine test days. The vertical line separates the periods.
3. [Density and tails](../../figures/tsla_2025/03_models.png) — Merton tracks the central peak and the frequency of large moves more closely. Each tick down the right panel divides the probability by ten.
4. [Exceedance rates](../../figures/tsla_2025/04_exceedances.png) — Compare each model with the solid black test point. Merton is closer at the 90th and 99th percentiles, GBM at the 95th.
