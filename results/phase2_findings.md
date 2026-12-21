# Does Tesla’s result hold for three other stocks?

**Tesla’s main finding held for all four stocks.** Merton assigned higher likelihood to the full set of test returns for each stock. GBM came closer to the observed frequency of the rarest moves for all four. The models split the results at the intermediate cutoff.

## Table 1. Overall model performance

Mean negative log-likelihood (NLL) uses daily log returns in decimal units. Lower values indicate a better fit to the 350 held-out returns. Compare the models within each row.

| Stock | Training observations | Testing observations | GBM NLL | Merton NLL |
|:---|---:|---:|---:|---:|
| TSLA | 1,400 | 350 | -1.9830 | **-2.0592** |
| NVDA | 1,400 | 350 | -2.0592 | **-2.1749** |
| GME | 1,400 | 350 | -1.4875 | **-2.0276** |
| ED | 1,400 | 350 | -3.0049 | **-3.0662** |

**GameStop had the largest improvement in mean NLL (0.5401), while Consolidated Edison had the smallest (0.0613).** Their daily training volatilities were 8.62% and 1.54%, respectively. GameStop’s volatility fell to 2.56% in testing.

For GameStop, Merton’s entire advantage came from the 347 days within its 90th-percentile cutoff. GBM scored better on the three larger moves combined. For Nvidia, the 17 days above its own cutoff contributed about half of Merton’s total log-likelihood gain.

![Figure 5. Observed and predicted exceedance percentages at the three training cutoffs for each stock](../figures/05_extreme_predictions.png)

## Table 2. Extreme-return prediction accuracy

A day counts whenever the absolute daily log return strictly exceeds the stock’s training cutoff. Actual is the observed percentage of 350 test days. GBM and Merton give the fitted probabilities of crossing the same cutoff in either direction.

| Stock | Percentile | Cutoff | Actual | GBM | Merton | Days above cutoff |
|:---|---:|---:|---:|---:|---:|---:|
| TSLA | 90th | 6.7187% | 3.1429% | 11.5501% | 9.7607% | 11 |
| TSLA | 95th | 8.6437% | 1.1429% | 4.2879% | 5.4114% | 4 |
| TSLA | 99th | 13.7643% | 0.2857% | 0.1262% | 1.1135% | 1 |
| NVDA | 90th | 5.3325% | 4.8571% | 11.8503% | 9.6618% | 17 |
| NVDA | 95th | 6.7486% | 2.0000% | 4.8194% | 5.0356% | 7 |
| NVDA | 99th | 10.0106% | 0.8571% | 0.3383% | 1.4568% | 3 |
| GME | 90th | 9.6564% | 0.8571% | 26.2929% | 9.8986% | 3 |
| GME | 95th | 14.2228% | 0.2857% | 9.9171% | 6.6148% | 1 |
| GME | 99th | 38.8560% | 0.0000% | 0.0007% | 0.6916% | 0 |
| ED | 90th | 2.2250% | 2.5714% | 14.9231% | 8.8225% | 9 |
| ED | 95th | 2.8214% | 0.5714% | 6.7431% | 5.0833% | 2 |
| ED | 99th | 4.7865% | 0.0000% | 0.1919% | 1.6627% | 0 |

- **90th percentile.** Merton came closer for every stock by absolute percentage-point error. Both models still overestimated all four rates. For GameStop, even Merton predicted about 35 days above the cutoff, compared with just 3 observed.
- **95th percentile.** GBM came closer for Tesla and Nvidia. Merton came closer for GameStop and Consolidated Edison.
- **99th percentile.** GBM came closer for all four, but only zero to three days per stock crossed the cutoff. One more such day for Nvidia would have raised its rate from 0.86% to 1.14% and reversed its ranking. These counts give little evidence about which model will do better in another period.

## Method and reproduction

The [adjusted closes](../data/daily.csv) start January 2, 2020. For each stock, the first 1,400 daily log returns (January 3, 2020–July 30, 2025) determined the maximum likelihood estimates and the three absolute-return cutoffs. Both stayed fixed for July 31, 2025–December 18, 2026. Merton probabilities sum both Gaussian tails over the fitted Poisson jump counts. The January 2021 GameStop surge falls in training here. The [separate stress test](../figures/S3_gme_january_2021.png) holds it out.

With the [project environment](../README.md#reproduce) active, run `python phase2.py` from the repository root. It reads the saved Tesla [scores](summary.csv) and [probabilities](tails.csv), runs the existing analysis on the other three stocks, and writes [Table 1](phase2_performance.csv), [Table 2](phase2_extremes.csv) and [Figure 5](../figures/05_extreme_predictions.png). The [earlier likelihood breakdown](tails.csv) records the contributions above and below each cutoff.
