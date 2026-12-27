# Where Merton gained likelihood

## 1. Does the jump model improve overall fit?

Merton earned a higher held-out log score for **30 of 33 stocks**. All 11 sector means were positive. The equal-stock advantage was **0.0769 log units per day** with a synchronized five-day block 95% interval of 0.0583 to 0.1002. GBM led for HD, PG and JNJ. Their individual intervals included zero.

[Figure 2 · Stock estimates and intervals](../figures/main/02_sector_likelihood.pdf) · [Scores](../results/tables/model_performance.csv) · [Sector results](../results/tables/sector_summary.csv)

## 2. Which observations supplied the improvement?

We grouped test returns by their absolute size relative to each stock’s 1,400 training returns. The median and 90th percentile separate small, intermediate and large moves. We chose this three-way split and examined deciles **after seeing earlier results on this test period**. These are exploratory findings.

| Size | Stock-days | Summed gain | Mean within band | Per stock-day | 95% interval per stock-day | Merton wins |
|---|---:|---:|---:|---:|---:|---:|
| Small | 5,663 | +1,499.52 | +0.2648 | +0.1298 | +0.1244 to +0.1358 | 33/33 |
| Intermediate | 4,829 | −470.64 | −0.0975 | −0.0407 | −0.0449 to −0.0362 | 2/33 |
| Large | 1,058 | −140.60 | −0.1329 | −0.0122 | −0.0281 to +0.0078 | 8/33 |
| Overall | 11,550 | +888.27 | +0.0769 | +0.0769 | +0.0583 to +0.1002 | 30/33 |

The within-band mean measures the score on a typical observation in that band. The per-stock-day column multiplies that mean by the band’s observed frequency. Contributions add before rounding. Intermediate moves were more than four times as frequent as large moves and cost Merton more in total.

**Small moves supplied more than the entire net gain.** Removing just their scores left −611.24 log units, or −0.0529 per original stock-day (95% interval −0.0701 to −0.0312). Only five stocks still favored Merton. This calculation keeps every fitted parameter and the original denominator fixed.

[Figure 3 · Size bands](../figures/main/03_magnitude.pdf) · [Stock and group results](../results/tables/magnitude.csv) · [Block intervals](../results/supplementary/magnitude_intervals.csv)

### What the median split hides

![Daily contributions and Merton wins in each decile](../figures/main/04_deciles.png)

The advantage extended past the median. In the 50th–60th band, Merton led for all 33 companies, then for 23 in the 60th–70th band. GBM led for all 33 in both the 70th–80th and 80th–90th bands. The largest aggregate loss came in the **80th–90th band** (−0.0445 per stock-day). In the top decile, a few very large gains reduced the net loss. Its interval includes zero.

Moving the small cutoff to the 40th or 60th percentile left 33 positive small-band sums. Intermediate wins changed to four and one, respectively. With five-, ten- and twenty-day blocks, the small interval stayed positive, the intermediate interval stayed negative and the large interval spanned zero. The intervals in Figures 3–5 are pointwise 95% intervals from synchronized five-day blocks. The ten comparisons use the same companies and dates.

Omitting each stock in turn left the small contribution between +0.1268 and +0.1314. The ten largest absolute scores in the band accounted for 0.32% of its total absolute score, compared with 18.8% for large moves. The small contribution was positive across all three training volatility groups. Only the higher-volatility group showed a positive large contribution.

[Figure 4 · Deciles](../figures/main/04_deciles.pdf) · [Decile results](../results/tables/deciles.csv) · [Cutoff sensitivity](../results/supplementary/magnitude_sensitivity.csv) · [Influence](../results/supplementary/magnitude_influence.csv)

## 3. From the numerical result to a proof

The test scores raise a question about the fitted curves. Why might a model that allows jumps assign more density to small moves? We can isolate the effect of mixing by holding total variance fixed and centering every component at zero.

A single Gaussian spreads the effect of large training deviations across the whole curve. In a fitted mixture, jumps can account for some variance while the Brownian component stays narrow. Under equal total variance and common centered components, [Jensen’s inequality](mathematics.md) proves a higher central density and a convexity argument gives four crossings.

## 4. Checking the proof’s prediction against the fits

The actual fits allowed asymmetry and unequal variances. All 33 had a smaller Brownian standard deviation than GBM, higher density at zero and four numerical crossings within the search domain. The fitted curves favored Merton centrally and in the far tails, with GBM higher on the two shoulders in between. This fixes the signs. The test observations determine the **magnitudes**.

[Figure 1 · Training distributions](../figures/main/01_training.pdf) · [Frozen estimates](../data/fits.csv)

### How the crossings explain the scores

![Fitted Tesla densities above the aggregate gain by region](../figures/main/05_density_regions.png)

[Figure 5 · Vector version](../figures/main/05_density_regions.pdf) · [Regional totals](../results/tables/regions.csv) · [Paired intervals](../results/supplementary/region_intervals.csv)

| Region | Stock-days | Share | Sum | Mean within region | Per stock-day | 95% interval per stock-day |
|---|---:|---:|---:|---:|---:|---:|
| Center | 7,754 | 67.13% | +1,728.82 | +0.2230 | +0.1497 | +0.1442 to +0.1557 |
| Shoulders | 3,625 | 31.39% | −1,391.38 | −0.3838 | −0.1205 | −0.1308 to −0.1100 |
| Far tails | 171 | 1.48% | +550.84 | +3.2213 | +0.0477 | +0.0312 to +0.0686 |
| Total | 11,550 | 100% | +888.27 | +0.0769 | +0.0769 | +0.0583 to +0.1002 |

A far-tail observation earned about 14 times the average central gain. Central observations were about 45 times as frequent. The center supplied **75.8% of pooled gross gains** (95% interval 68.2% to 83.0%). The remaining 24.2% came from the tails. Shoulder losses absorbed **61.0%** of those combined gains. All calculations use unrounded entries.

The center exceeded the tails by +0.1020 per stock-day (95% interval +0.0789 to +0.1212). This difference stayed positive throughout the 10- and 20-day block intervals. The center supplied more than the tails in 30 stocks. INTC, CAT and VZ were the exceptions. Giving each stock’s own center fraction equal weight gave 81.6%. The pooled share weights stocks by their gross gains.

### How the two partitions fit together

Columns group observations by historical size. Rows describe the fitted curves. Each cell gives the count and summed gain.

| Fitted region | Small | Intermediate | Large |
|---|---:|---:|---:|
| Center | 5,663 · +1,499.52 | 2,091 · +229.30 | 0 · 0 |
| Shoulders | 0 · 0 | 2,738 · −699.94 | 887 · −691.44 |
| Far tails | 0 · 0 | 0 · 0 | 171 · +550.84 |

**How much was predictable before scoring?** For each of the 33 stocks, the training median of absolute returns was closer to zero than both inner crossings. Every possible small move therefore favored Merton. Likewise, the entire 80th–90th band lay on the shoulders for all 33 stocks. These relationships emerged from the fitted curves and training data. The 33 positive small-band sums follow whenever each stock has a small observation. They should not be counted as 33 independent confirmations of the hypothesis.

The empirical question was whether enough small moves occurred to outweigh losses elsewhere. There were 2,091 intermediate moves inside the center, which explains why ignoring the entire center leaves fewer winning stocks than ignoring just small moves. Among large moves, **887 of 1,058 (83.8%)** landed on the shoulders. Their losses outweighed the gains from 171 far-tail observations.

Combining the first two columns recovers the original ordinary contribution of +0.0891 per stock-day. The last column recovers the original 90th-percentile exceedance contribution of −0.0122.

[Nine joint cells](../results/tables/magnitude_regions.csv) · [Cutoffs and crossings](../results/supplementary/training_deciles.csv)

### Which stocks and observations mattered?

Excluding the center left **two** positive sums, NVDA and INTC, and a pooled loss of 840.54 log units. Excluding the far tails left **21** positive sums and a pooled gain of 337.44. These are subtractions from the observed totals. The fits and denominators stay fixed. No causal or refitted comparison follows.

| Training volatility | Center per day | Shoulders | Far tails | Pooled center share | Wins excluding center | Wins excluding tails |
|---|---:|---:|---:|---:|---:|---:|
| Lower | +0.1544 | −0.1419 | +0.0332 | 82.3% | 0/11 | 6/11 |
| Middle | +0.1536 | −0.1052 | +0.0261 | 85.5% | 0/11 | 7/11 |
| Higher | +0.1410 | −0.1142 | +0.0838 | 62.7% | 2/11 | 8/11 |

The center exceeded the tails in ten of 11 sectors. Information Technology was the exception, with only 34.0% of its gross gain in the center. Utilities had the largest center share at 99.0%. Each sector has just three companies.

Ten stock-days supplied 42.4% of far-tail gains, compared with 0.28% for the ten largest central gains. Intel alone supplied 28.7% of far-tail gains. Five stocks had no far-tail observations. When each stock was omitted in turn, the pooled center share ranged from 74.7% to 81.2%. The center’s aggregate lead survived every omission.

[Stocks](../results/tables/region_stocks.csv) · [Groups](../results/tables/region_groups.csv) · [Influence](../results/supplementary/influence.csv) · [Stock omissions](../results/supplementary/region_omissions.csv)

## 5. Does better fit mean better frequency estimates?

A daily log score evaluates density at the observed return. A threshold forecast integrates both tails. The two comparisons can disagree.

| Training cutoff | Merton closer | GBM mean absolute error | Merton mean absolute error | Merton event log-score wins |
|---|---:|---:|---:|---:|
| 90th | 28/33 | 7.84 pp | 4.22 pp | 28/33 |
| 95th | 16/33 | 3.28 pp | 2.79 pp | 16/33 |
| 99th | 8/33 | 0.56 pp | 0.92 pp | 17/33 |

Errors are percentage points. At the 95th cutoff Merton had lower mean error despite winning fewer individual comparisons. At the 99th, twelve stocks had zero exceedances. A single additional event changes the measured rate by 0.286 percentage points. The frequency comparison is sensitive to sparse counts and the scoring rule.

Intel illustrates the distinction. At the 90th cutoff Merton expected about 35 extremes and GBM about 57. There were 119. Merton lost 42.26 log units on occurrence but gained 142.18 within the two categories, for a net gain of 99.92.

[Figure 6 · Frequency errors](../figures/main/06_extreme_calibration.pdf) · [Probabilities and event scores](../results/tables/extreme_calibration.csv) · [Group errors](../results/tables/volatility_summary.csv)

## 6. Impact and limits

For full-distribution modeling, repeated small gains can drive model choice. For monitoring, compare the predicted and observed event rate at the threshold actually used. A risk evaluation focused on losses needs evidence about downside probability and severity. This study combines gains and losses and cannot certify either downside measure.

Both fixed models assign the same probability every day for a given stock and cutoff. Neither adapts its forecast to recent shocks or identifies when events will cluster. The selected companies share calendar dates, and the intervals condition on the fitted parameters. The evidence supports central concentration as the main source of the observed gain in this sample. It cannot establish a universal advantage or isolate a causal effect of adding jumps.
