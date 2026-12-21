# Does adding Poisson jumps improve the fit to extreme returns?

**Merton fit the full test distribution better for all four stocks. GBM came closer to the observed frequency of the most extreme moves for all four.** The difference matters because most days contribute to the overall score without crossing an extreme-return cutoff.

## Design

We used [Yahoo Finance daily adjusted closes](../README.md#data-and-split) for Tesla (TSLA), Nvidia (NVDA), GameStop (GME) and Consolidated Edison (ED). The requested window ran from Jan 1, 2020 through Dec 18, 2026. Each stock had 1,751 prices beginning Jan 2, 2020. We calculated $r_t=\ln(S_t/S_{t-1})$ between consecutive trading days.

- **Training** covered Jan 3, 2020–Jul 30, 2025 (1,400 days). Each stock supplied its own model estimates and cutoffs.
- **Testing** covered Jul 31, 2025–Dec 18, 2026 (350 days). Both models stayed fixed throughout testing.

GBM gives $r_t=m+\sigma Z_t$ with standard normal $Z_t$. Merton adds $\sum_{i=1}^{N_t}Y_i$, with independent daily Poisson counts of mean $\lambda$ and independent normal jump sizes of mean $\mu_J$ and standard deviation $\sigma_J$. Counts, sizes and Brownian innovations are mutually independent.

### Daily maximum likelihood estimates

Drifts and scales use decimal log returns. Merton's $m$ is the continuous drift. Its total mean is $m+\lambda\mu_J$.

| Stock | GBM m | GBM σ | Merton m | Merton σ | λ per day | μ_J | σ_J |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSLA | 0.001721 | 0.042653 | 0.001555 | 0.028345 | 0.323878 | 0.000510 | 0.055766 |
| NVDA | 0.002430 | 0.034073 | 0.003142 | 0.026066 | 0.194455 | −0.003664 | 0.049006 |
| GME | 0.001897 | 0.086236 | −0.003299 | 0.038682 | 0.153377 | 0.033878 | 0.182795 |
| ED | 0.000246 | 0.015426 | 0.000641 | 0.010643 | 0.116807 | −0.003381 | 0.030701 |

## Overall fit versus extreme-event accuracy

Mean negative log-likelihood (NLL) scores the density assigned to every return. Lower is better. Positive test ΔNLL (GBM minus Merton) favors Merton. Compare models within each stock.

| Stock | Train GBM | Train Merton | Test GBM | Test Merton | Test ΔNLL | Training excess kurtosis |
|---|---:|---:|---:|---:|---:|---:|
| TSLA | −1.7357 | −1.7942 | −1.9830 | −2.0592 | +0.0762 | 3.24 |
| NVDA | −1.9603 | −2.0063 | −2.0592 | −2.1749 | +0.1157 | 3.93 |
| GME | −1.0317 | −1.4125 | −1.4875 | −2.0276 | +0.5401 | 29.41 |
| ED | −2.7528 | −2.8931 | −3.0049 | −3.0662 | +0.0613 | 19.00 |

For each training percentile $q$, we counted test days with $|r_t|>Q_q(|r_{\rm train}|)$. Merton was closer in absolute probability error for all four stocks at the 90th percentile and for GME and ED at the 95th. GBM was closer for all four at the 99th.

| Stock | 99th cutoff | Observed in 350 days | GBM probability | Merton probability |
|---|---:|---:|---:|---:|
| TSLA | 13.76% | 1 (0.29%) | 0.13% | 1.11% |
| NVDA | 10.01% | 3 (0.86%) | 0.34% | 1.46% |
| GME | 38.86% | 0 (0.00%) | 0.0007% | 0.69% |
| ED | 4.79% | 0 (0.00%) | 0.19% | 1.66% |

The [signed quantiles](quantiles.csv) tell a similar story. For every stock, Merton was closer to the observed 5th and 95th percentiles, while GBM was closer at the 1st and 99th. Both models placed the outer quantiles farther from zero than observed.

## What drove the differences?

- **GameStop** had the largest NLL gain. Its daily standard deviation fell from 8.62% in training to 2.56% in testing. On 347 days at or below the 9.66% cutoff, Merton gained 193.17 total log-likelihood units. On the three larger moves it lost 4.14. Its narrower central peak explains the overall advantage.
- **Nvidia** gained on both sides of its 90th-percentile cutoff. Its 17 larger moves contributed 21.20 of 40.49 total log-likelihood units. **Tesla** gained 27.28 units below or at its cutoff and lost 0.62 above it.
- **Consolidated Edison** had the smallest training standard deviation and second-highest training excess kurtosis. Ten of its 14 largest absolute training returns occurred in March 2020. It showed the smallest test improvement. Kurtosis emphasizes unusually large deviations relative to a stock's own scale. Four selected stocks cannot establish a general relationship.

## Limits and checks

All 32 free fits converged, with eight starts agreeing per stock. The [fixed-rate checks](optimization.csv) show uncertainty in the jump parameters. For NVDA, halving the estimated rate reduced total training log-likelihood by just 0.27 after refitting the other parameters. For GME the corresponding loss was 7.92. Fitted rates do not establish actual price discontinuities. Both models assume independent days and omit volatility changes and arrival clustering.

Only zero to three test days per stock crossed the highest cutoff. One day changes a rate by 0.286 percentage points. The ranking at that cutoff is fragile. The training sample includes January 2021 for GME and 2023–24 for NVDA, so the test does not evaluate predictions made before those periods. [GameStop's noncash warrant distribution](https://investor.gamestop.com/news-releases/news-details/2025/GameStop-Announces-the-Distribution-of-Warrants-to-Shareholders/default.aspx) is absent from the provider's cash adjustments. Excluding Oct 3, 2025 from scoring changed GME's ΔNLL from +0.5401 to +0.5427.

[Training distributions](../figures/01_distributions.png) · [Exceedance probabilities](../figures/02_exceedances.png) · [Test scores](../figures/03_scores.png) · [Kurtosis](../figures/04_kurtosis.png) · [Historical periods](../figures/S1_history.png) · [Absolute-return tails in training](../figures/S2_absolute_tails.png)

[Original Tesla results through 2025](tsla_2025/initial_findings.md) use an earlier split. The extended study refits Tesla on the same dates as the other stocks.
