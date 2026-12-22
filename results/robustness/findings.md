# Cross-Sector Robustness

**Merton improved the mean test log score in all 11 sectors and for 30 of 33 core stocks (90.9%). Ordinary returns contributed positively for every stock. The advantage in predicting extreme-event frequencies weakened as the threshold rose.**

Each asset used the original 1,400 training and 350 testing days. Each sector contributes one eleventh of the main result, split equally across its three stocks. Equal-stock weighting therefore gives the same answer. GME and SPY are separate references. [Selection, inputs and audit](../../docs/robustness_data.md) · [Training statistics](asset_manifest.csv)

## Where the gain came from

[Figure 18 · Stock scores](../../figures/18_sector_likelihood.png) · [Model estimates](model_performance.csv) · [Sector summaries](sector_summary.csv)

The mean Merton minus GBM log score was **+0.0769 per day**, with a stock median of +0.0762. Sector means ranged from +0.0078 for Consumer Staples to +0.1591 for Information Technology. GBM scored higher for PG (−0.0388), JNJ (−0.0168) and HD (−0.0028). For each, losses on extreme days outweighed ordinary gains. Each of their five-day bootstrap intervals included zero.

[Figure 19 · Contributions](../../figures/19_volatility_contributions.png) · [Group results](volatility_summary.csv) · [Stock decompositions and crossings](likelihood_contributions.csv)

| Training volatility | Stocks | Sectors | Merton wins | Ordinary | Extreme | Total |
|:--|--:|--:|--:|--:|--:|--:|
| Lower | 11 | 8 | 9 | +0.0847 | −0.0390 | +0.0457 |
| Middle | 11 | 7 | 10 | +0.0987 | −0.0243 | +0.0744 |
| Higher | 11 | 6 | 11 | +0.0839 | +0.0268 | +0.1107 |
| Core | 33 | 11 | 30 | +0.0891 | −0.0122 | +0.0769 |

Each contribution divides its group sum by **all 350 test days**, then averages across stocks. An extreme day exceeds that stock’s 90th percentile of absolute training returns. The stock file also reports means within each group. Ordinary returns supplied the entire net gain for 22 stocks. Eight (24.2%) had positive extreme contributions. In the higher-volatility group the extreme estimate fell from +0.0268 to +0.0020 without INTC.

All 35 fitted pairs showed four sign changes in the [examined domains](../../docs/robustness_data.md). Merton had higher density near zero and in the two outer regions. GBM led in between. Only 171 of 1,058 core stock-day exceedances fell where Merton had greater density. Many returns crossed the empirical cutoff before reaching Merton’s outer advantage.

## Frequency and density can disagree

[Figure 20 · Absolute frequency errors](../../figures/20_extreme_calibration.png) · [Probabilities, event counts and log scores](extreme_calibration.csv)

| Training cutoff | Merton closer | GBM mean error (pp) | Merton mean error (pp) | Merton better event log score |
|:--|--:|--:|--:|--:|
| 90th | 28/33 | 7.84 | 4.22 | 28/33 |
| 95th | 16/33 | 3.28 | 2.79 | 16/33 |
| 99th | 8/33 | 0.56 | 0.92 | 17/33 |

Mean error averages the absolute distance between a model probability and each stock’s observed frequency, in percentage points. Positive error gain favors Merton. At the 95th percentile Merton reduced the mean error even though GBM was closer for more stocks. At the 99th, GBM had lower mean error in all three groups. **Twelve stocks had zero events and 28 had at most three.** With zero events the smaller probability automatically wins. A Bernoulli log score penalizes assigning extremely small probabilities to observed events more sharply than absolute error does.

The exact occurrence and conditional-density split reconstructed all 105 totals. At the 90th cutoff, conditional density contributed more than occurrence for 22 of the 30 Merton winners. This partition differs from grouping days by return magnitude. **Intel illustrates why.** It had the largest overall gain (+0.2855 per day). Yet 119 of 350 days exceeded its cutoff (34.0%), compared with 16.26% predicted by GBM and 9.89% by Merton. Merton lost 42.26 log units on occurrence and gained 142.18 on conditional density.

## How much survives sensitivity checks?

[Bootstrap intervals](diagnostics/block_intervals.csv) · [Leave-one-out results](diagnostics/leave_one_out.csv)

The synchronized 95% interval for the core mean was **[+0.0583, +0.1002]** with five-day blocks, [+0.0569, +0.0997] with ten and [+0.0572, +0.0982] with twenty. Ordinary contributions stayed above zero in every volatility group at each length. The aggregate extreme interval included zero at all three lengths. Extreme intervals were negative for the lower and middle groups and included zero for the higher group.

At five days, 20 individual stock intervals and ten sector intervals excluded zero on the positive side. Consumer Staples was the uncertain sector. Omitting one stock at a time left the equal-sector gain between +0.0712 and +0.0816. Omitting a sector left it between +0.0687 and +0.0838. Removing Intel or Information Technology produced the respective minima. We reweighted the remaining constituents within each sector and held training cutoffs fixed.

Each of 2,000 paired moving-block replicates per length used the same trading dates for all assets (seed 20261221). We sampled overlapping blocks with replacement without wrapping and trimmed to 350 dates. Averaging by date before resampling preserves co-movement. The percentile intervals condition on the fitted models and assume representative dependence. They are individual intervals without multiple-testing corrections.

**Separate references.** GME gained +0.5401 per day with three 90th-cutoff events. SPY gained +0.1388 with 14. Both lost on the extreme subset and had zero 99th-cutoff events.

The evidence supports a recurring ordinary-return advantage in this selected panel and period. The companies share market shocks, the core includes three original stocks, and the test dates are unchanged. The exercise cannot establish a market-wide success rate, a causal effect of sector or volatility, or reliable calibration of the rarest events.
