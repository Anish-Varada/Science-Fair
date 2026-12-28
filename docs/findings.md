# Where Merton gained likelihood


**October 30, 2026 cutoff.** This retrospective rerun was performed on December 27, 2026, after the original December 18 cutoff analysis. Both windows use 1,400 training and 350 test returns per stock. The 34-session shift changed the overall mean gain from +0.0769 to +0.0825 and the number of positive stocks from 30 to 32. The windows share 316 test dates. [Study design](methodology.md)

## 1. Does the jump model improve overall fit?

Merton earned a higher held-out log score for **32 of 33 stocks**. All 11 sector means were positive. The equal-stock advantage was **0.0825 log units per day** with a synchronized five-day block 95% interval of 0.0600 to 0.0993. GBM led for PG, whose individual interval included zero.

[Figure 2 · Stock estimates and intervals](../figures/main/02_sector_likelihood.png) · [Scores](../results/tables/model_performance.csv)

## 2. Which observations supplied the improvement?

We grouped test returns by their absolute size relative to each stock’s 1,400 training returns. The median and 90th percentile separate small, intermediate and large moves. We chose this three-way split and examined deciles **after seeing earlier results on the overlapping December window**. These are exploratory findings.

| Size | Stock-days | Summed gain | Mean within band | Per stock-day | 95% interval per stock-day | Merton wins |
|---|---:|---:|---:|---:|---:|---:|
| Small | 5,787 | +1,553.61 | +0.2685 | +0.1345 | +0.1291 to +0.1401 | 33/33 |
| Intermediate | 4,802 | −463.72 | −0.0966 | −0.0401 | −0.0445 to −0.0356 | 1/33 |
| Large | 961 | −136.69 | −0.1422 | −0.0118 | −0.0299 to +0.0012 | 8/33 |
| Overall | 11,550 | +953.20 | +0.0825 | +0.0825 | +0.0600 to +0.0993 | 32/33 |

The within-band mean measures the score on a typical observation in that band. The per-stock-day column multiplies that mean by the band’s observed frequency. Contributions add before rounding. Intermediate moves were more than four times as frequent as large moves and cost Merton more in total.

**Small moves supplied more than the entire net gain.** Removing just their scores left −600.41 log units, or −0.0520 per original stock-day (95% interval −0.0717 to −0.0369). Only two stocks still favored Merton. This calculation keeps every fitted parameter and the original denominator fixed.

[Figure 3 · Size bands](../figures/main/03_magnitude.png) · [Stock and group results](../results/tables/magnitude.csv) · [Block intervals](../results/supplementary/magnitude_intervals.csv)

### What the median split hides

![Daily contributions and Merton wins in each decile](../figures/main/04_deciles.png)

The advantage extended past the median. In the 50th–60th band, Merton led for all 33 companies, then for 23 in the 60th–70th band. GBM led for all 33 in both the 70th–80th and 80th–90th bands. The largest aggregate loss came in the **80th–90th band** (−0.0441 per stock-day). In the top decile, a few very large gains reduced the net loss. Its interval includes zero.

Moving the small cutoff to the 40th or 60th percentile left 33 positive small-band sums. Intermediate wins changed to six and zero, respectively. With five-, ten- and twenty-day blocks, the small interval stayed positive, the intermediate interval stayed negative and the large interval spanned zero. The intervals in Figures 3–5 are pointwise 95% intervals from synchronized five-day blocks. The ten comparisons use the same companies and dates.

Omitting each stock in turn left the small contribution between +0.1313 and +0.1362. The ten largest absolute scores in the band accounted for 0.32% of its total absolute score, compared with 20.1% for large moves. The small contribution was positive across all three training volatility groups. Only the higher-volatility group showed a positive large contribution.

[Cutoff sensitivity and influence checks](methodology.md#return-size-comes-from-the-training-data)

## 3. From the numerical result to a proof

The test scores raise a question about the fitted curves. Why might a model that allows jumps assign more density to small moves? We can isolate the effect of mixing by holding total variance fixed and centering every component at zero.

A single Gaussian spreads the effect of large training deviations across the whole curve. In a fitted mixture, jumps can account for some variance while the Brownian component stays narrow. Under equal total variance and common centered components, [Jensen’s inequality](mathematics.md) proves a higher central density and a convexity argument gives four crossings.

## 4. Checking the proof’s prediction against the fits

The actual fits allowed asymmetry and unequal variances. All 33 had a smaller Brownian standard deviation than GBM, higher density at zero and four numerical crossings within the search domain. The fitted curves favored Merton centrally and in the far tails, with GBM higher on the two shoulders in between. This fixes the signs. The test observations determine the **magnitudes**.

[Figure 1 · Training distributions](../figures/main/01_training.png) · [Frozen estimates](../data/fits.csv)

### How the crossings explain the scores

![Fitted Tesla densities above the aggregate gain by region](../figures/main/05_density_regions.png)

[Paired intervals](../results/supplementary/region_intervals.csv)

| Region | Stock-days | Share | Sum | Mean within region | Per stock-day | 95% interval per stock-day |
|---|---:|---:|---:|---:|---:|---:|
| Center | 7,894 | 68.35% | +1,789.74 | +0.2267 | +0.1550 | +0.1495 to +0.1603 |
| Shoulders | 3,505 | 30.35% | −1,341.51 | −0.3827 | −0.1161 | −0.1253 to −0.1070 |
| Far tails | 151 | 1.31% | +504.97 | +3.3442 | +0.0437 | +0.0261 to +0.0567 |
| Total | 11,550 | 100% | +953.20 | +0.0825 | +0.0825 | +0.0600 to +0.0993 |

A far-tail observation earned about 15 times the average central gain. Central observations were about 52 times as frequent. The center supplied **78.0% of pooled gross gains** (95% interval 73.0% to 85.7%). Shoulder losses absorbed 58.5% of the combined positive gains. Calculations use unrounded entries.

The center exceeded the tails by +0.1112 per stock-day (95% interval +0.0964 to +0.1311). This difference stayed positive throughout the 10- and 20-day block intervals. The center supplied more than the tails in 31 stocks. INTC and VZ were the exceptions. Giving each stock’s own center fraction equal weight gave 83.8%. The pooled share weights stocks by their gross gains.

### How the two partitions fit together

Columns group observations by historical size. Rows describe the fitted curves. Each cell gives the count and summed gain.

| Fitted region | Small | Intermediate | Large |
|---|---:|---:|---:|
| Center | 5,787 · +1,553.61 | 2,107 · +236.13 | 0 · 0 |
| Shoulders | 0 · 0 | 2,695 · −699.85 | 810 · −641.66 |
| Far tails | 0 · 0 | 0 · 0 | 151 · +504.97 |

**How much was predictable before scoring?** For each of the 33 stocks, the training median of absolute returns was closer to zero than both inner crossings. Every possible small move therefore favored Merton. Likewise, the entire 80th–90th band lay on the shoulders for all 33 stocks. These relationships emerged from the fitted curves and training data. The 33 positive small-band sums follow whenever each stock has a small observation. They should not be counted as 33 independent confirmations of the hypothesis.

The empirical question was whether enough small moves occurred to outweigh losses elsewhere. There were 2,107 intermediate moves inside the center, which explains why ignoring the entire center leaves fewer winning stocks than ignoring just small moves. Among large moves, **810 of 961 (84.3%)** landed on the shoulders. Their losses outweighed the gains from 151 far-tail observations.

Combining the first two columns recovers the original ordinary contribution of +0.0944 per stock-day. The last column recovers the original 90th-percentile exceedance contribution of −0.0118.

[Nine joint cells](../results/tables/magnitude_regions.csv) · [Cutoffs and crossings](../results/supplementary/training_deciles.csv)

### Which stocks and observations mattered?

Excluding the center left **one** positive sum, INTC, and a pooled loss of 836.54 log units. Excluding the far tails left **24** positive sums and a pooled gain of 448.23. These are subtractions from the observed totals. The fits and denominators stay fixed. No causal or refitted comparison follows.

| Training volatility | Center per day | Shoulders | Far tails | Pooled center share | Wins excluding center | Wins excluding tails |
|---|---:|---:|---:|---:|---:|---:|
| Lower | +0.1595 | −0.1411 | +0.0343 | 82.3% | 0/11 | 6/11 |
| Middle | +0.1661 | −0.1145 | +0.0396 | 80.7% | 0/11 | 8/11 |
| Higher | +0.1393 | −0.0929 | +0.0573 | 70.9% | 1/11 | 10/11 |

The center exceeded the tails in ten of 11 sectors. Information Technology was the exception, with only 39.9% of its gross gain in the center. Each sector has just three companies.

Ten stock-days supplied 45.7% of far-tail gains, compared with 0.27% for the ten largest central gains. Intel alone supplied 30.0% of far-tail gains. Six stocks had no far-tail observations. When each stock was omitted in turn, the pooled center share ranged from 77.0% to 83.2%. The center’s aggregate lead survived every omission.

[Regional calculations](methodology.md#partitions-and-denominators)

## 5. Does better fit mean better frequency estimates?

A daily log score evaluates density at the observed return. A threshold forecast integrates both tails. The two comparisons can disagree.

| Training cutoff | Merton closer | GBM mean absolute error | Merton mean absolute error | Merton event log-score wins |
|---|---:|---:|---:|---:|
| 90th | 28/33 | 8.26 pp | 4.24 pp | 27/33 |
| 95th | 18/33 | 3.41 pp | 2.80 pp | 18/33 |
| 99th | 9/33 | 0.50 pp | 0.94 pp | 16/33 |

Errors are percentage points. At the 99th cutoff, thirteen stocks had zero exceedances. A single additional event changes the measured rate by 0.286 percentage points. The frequency comparison is sensitive to sparse counts and the scoring rule.

Intel illustrates the distinction. At the 90th cutoff Merton expected about 35 extremes and GBM about 58. There were 106. Merton lost 36.25 log units on occurrence but gained 135.66 within the two categories, for a net gain of 99.41.

[Figure 6 · Frequency errors](../figures/main/06_extreme_calibration.png) · [Probabilities and event scores](../results/tables/extreme_calibration.csv)

## 6. Impact and limits

For full-distribution modeling, repeated small gains can drive model choice. For monitoring, compare the predicted and observed event rate at the threshold actually used. A risk evaluation focused on losses needs evidence about downside probability and severity. This study combines gains and losses and cannot certify either downside measure.

Both fixed models assign the same probability every day for a given stock and cutoff. Neither adapts its forecast to recent shocks or identifies when events will cluster. The selected companies share calendar dates, and the intervals condition on the fitted parameters. The evidence supports central concentration as the main source of the observed gain in this sample. It cannot establish a universal advantage or isolate a causal effect of adding jumps.
