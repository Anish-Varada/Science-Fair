# Study design and reproducibility

## Sample and dates

**Retrospective rerun, December 27, 2026.** The initial study ended on December 18, 2026. After examining those results, we shifted the window back 34 sessions to check the effect of an October 30 endpoint while keeping the same sample sizes. We refitted both models and recalculated all cutoffs. The windows overlap, so this is a sensitivity check on the original study.

Local table paths are relative to `results/` after running the local study script.

The local manifest (`tables/asset_manifest.csv`) identifies three deliberately selected companies per GICS sector, 33 in all. The classification reference date is July 30, 2025. The selection was retrospective and may reflect survivorship bias. Separate stress and benchmark rows are retained for historical verification only. All regional calculations, rankings, figure selections, cutoffs between volatility groups and main averages use the 33 core stocks.

The [frozen inputs](../data/README.md) supply 1,751 common closing prices per stock for the analysis window. The loader checks file hashes, chronological alignment, positive prices, corporate actions and adjusted-close ratios. Consecutive adjusted closes give 1,750 daily log returns. There are no filled dates or rolling updates.

| Window | Dates inclusive | Returns per stock | Use |
|---|---|---:|---|
| Training | November 13, 2019 – June 10, 2025 | 1,400 | Parameters, extreme cutoffs and volatility groups |
| Testing | June 11, 2025 – October 30, 2026 | 350 | Fixed-model evaluation |

The training sample standard deviation (divisor 1,399) determines volatility tertiles. The daily cut points are 1.781189% and 2.111819%, with equality assigned to the lower group. Each group contains 11 companies. Figure 1 uses the median training standard deviation within each group. Figure 5 uses the median held-out mean gain, rank 17 of 33, for illustration only. These choices never enter fitting.

## Fixed parameters and scores

The [frozen fits](../data/fits.csv) are the full-precision training estimates from the October-cutoff rerun. The original GBM likelihood uses divisor 1,400. Merton’s five parameters maximize the numerical mixture log likelihood over the original candidate fits. The [archived searches](../results/supplementary/optimization.csv) include eight free-rate starts per asset, plus fixed-rate diagnostics. The local study script checks the estimates against training moments and the best converged free or zero-rate training likelihood. The scoring script uses the new estimates as fixed inputs.

Daily log gains use natural logarithms of densities in decimal return units. A common change of units cancels in their difference. For each stock define $u_q$ by linear interpolation of the training absolute returns at $q=0.90,0.95,0.99$. Strict exceedances count as events. Equality stays ordinary. The [calibration table](../results/tables/extreme_calibration.csv) contains probability errors and the separate Bernoulli and conditional score terms for all three cutoffs.

## Return size comes from the training data

The primary presentation uses three bands. Their boundaries are **study definitions**. We developed this breakdown and the decile analysis after examining the earlier scores. The specific cutoff values come only from the 1,400 training returns. The evaluation is exploratory because the earlier test period overlaps this one.

For each company, take the absolute daily log returns in training. Compute nine empirical quantiles $u_q$ at multiples of 0.10 from 0.10 to 0.90. Interpolate adjacent order statistics at zero-based position $1399q$. Assign a test observation to decile $1+\sum_q \mathbf{1}\{|r|>u_q\}$. Equality stays in the lower band. The first and last bins extend to zero and infinity, respectively. Test counts can differ across bins.

| Size | Absolute log return | Deciles |
|---|---|---|
| Small | At or below the training median | 1–5 |
| Intermediate | Above the median through the 90th percentile | 6–9 |
| Large | Above the 90th percentile | 10 |

We chose the median to separate the lower half of historical magnitudes and retained the original upper decile for comparability. The sensitivity table (local `supplementary/magnitude_sensitivity.csv`) moves only the lower cutoff to the 40th or 60th percentile. The original ordinary group combines small and intermediate observations. Its extreme group equals the large band.

The [implementation](../src/magnitude.py) reports [bands](../results/tables/magnitude.csv) and deciles (local `tables/deciles.csv`) for each stock, sector, volatility group and the full sample. A win means a strictly positive stock sum in that band. Zero and empty sums count for neither model. The `daily` column divides by all group stock-days, while `within` divides by the band count. Influence checks (local `supplementary/magnitude_influence.csv`) omit one stock at a time and measure the ten largest absolute scores as a fraction of the band’s total absolute score. The `without_small` row keeps the original denominator.

## How the fitted curves explain the size results

[Implementation](../src/decomposition.py) · [Roots in percentage points](../results/tables/likelihood_contributions.csv) · [Derivation](mathematics.md)

The search uses only saved parameter pairs. Its fixed domain $[-2,2]$ in decimal log returns covers price ratios from about 0.135 to 7.39. This broad common range removes sample-specific endpoints. The pipeline separately verifies that all observed training and test returns are inside. The search uses the new parameter estimates for each stock.

1. Start with 512 cells. The truncated density ratio is $\sum_k\exp(q_k(r))$ where $q_k$ is the log weighted component density minus the GBM log density. Each $q_k$ is quadratic. On a cell of midpoint $z$ and half-width $h$, its deviation from $q_k(z)$ is bounded by $h|q'_k(z)|+h^2|q''_k|/2$. The derivative deviates from $q'_k(z)$ by at most $h|q''_k|$.
2. Exponentiate the bounds and add to exclude cells whose ratio cannot reach one. Bound the derivative of the ratio by summing interval bounds for $q'_k\exp(q_k)$. A common exponential scaling avoids overflow. On cells with strictly signed derivative the ratio is monotone, so endpoint signs decide whether one root exists. Bisect other possible cells. Unresolved cells stop the analysis.
3. Refine brackets by Brent’s method on the log difference (absolute tolerance $10^{-14}$). Independently repeat the sign search on 4,096 and 16,384 intervals. Require agreement within $10^{-10}$ decimal return units and root residuals below $10^{-9}$. Tests check another 32,000 intervals and an independent sum through 100 jumps.
4. Check the signs between roots and at every observation. The solver accepts variable root counts. The three-region analysis requires four ordered roots and the observed sequence Merton, GBM, Merton, GBM, Merton. A deviation triggers investigation.

These are floating-point checks of the numerical mixture within the stated window. They do not certify the entire real line or use exact interval arithmetic.

## Partitions and denominators

For $c_1<c_2<c_3<c_4$, the center spans $[c_2,c_3)$, the two shoulders span $[c_1,c_2)$ and $[c_3,c_4)$, and the far tails contain the remainder. Exact boundaries go to the right and retain their near-zero scores. No test observation equaled a root.

The [training cutoffs](../results/supplementary/training_deciles.csv) and crossing locations let us check whether a whole band favors one model before counting test cases. The [nine joint cells](../results/tables/magnitude_regions.csv) then show the actual counts and gains. In the tables, `band=intermediate` describes a percentile range. The original label `region=intermediate` describes the two shoulders between density crossings. These columns have different definitions.

- Regions (local `tables/regions.csv`) and [joint cells](../results/tables/magnitude_regions.csv) report counts, percent of all observations, summed gain, contribution per overall stock-day and mean within the cell. Empty conditional means are blank. The tests reconstruct the original ordinary and extreme totals by combining the small and intermediate columns and retaining the large column.
- Stock (local `tables/region_stocks.csv`) and group (local `tables/region_groups.csv`) summaries use sums. The center and offset shares divide by combined center and far-tail gain. Gross sums at or below $10^{-10}$ yield blank ratios. Stock means omit undefined shares. Exclusions subtract region totals without changing parameters or rescaling.
- With equal windows, dividing a group sum by $350$ times its number of stocks equals the mean of individual daily contributions. The balanced sector and stock means coincide in the full study. Pooled fractions and mean stock fractions generally differ.
- Influence (local `supplementary/influence.csv`) ranks absolute contributions within each signed region. Regional omissions (local `supplementary/region_omissions.csv`) retain equal stock weights for remaining observations. The original sector-balanced omissions (local `supplementary/leave_one_out.csv`) separately reweight surviving companies within each sector.

## Uncertainty

The [bootstrap](../src/validation.py) averages contributions across stocks by date, then samples overlapping contiguous date blocks with replacement. All stocks and regions use the same draws. Blocks never wrap. Concatenation stops at 350 dates, trimming the last block. NumPy uses the seed sequence `[20261221, 350, block_length]` for 2,000 replicates per length. Five days is primary, with ten and twenty for sensitivity.

[Magnitude intervals](../results/supplementary/magnitude_intervals.csv) resample the same dates for all ten deciles and all three bands. They estimate contributions per overall stock-day, including zeros outside a band. The small minus large difference and the sum excluding small moves are computed on the same resampled dates. Interval endpoints are pointwise and do not account for exploratory selection of the bands.

For each replicate, compute regional differences and the pooled center fraction before taking 2.5th and 97.5th percentiles. [Regional intervals](../results/supplementary/region_intervals.csv) and original intervals (local `supplementary/block_intervals.csv`) preserve common shocks and some short-run dependence. They condition on the selected stocks, trained parameters and cutoffs. They assume representative date blocks and have no simultaneous coverage adjustment.

## Appendix · Numerical estimation conventions

The [estimator](../src/merton.py) scales by training standard deviation $s$, then uses L-BFGS-B with analytic scores and logarithmic positive parameters. It compares the best converged start against a separate zero-rate candidate. Bounds are $\sigma\ge0.01s$, $\tau\ge0.0001s$ and $10^{-7}\le\lambda\le10$ for positive rates. Means are free. The lower scale bound prevents a no-jump density from collapsing onto a single training point. Multiple starts cannot certify a global maximum.

Mixture log densities use log-sum-exp. We tightened the omitted Poisson mass tolerance from $10^{-14}$ for the rerun to improve accuracy on large moves. The retained Poisson support omits at most $10^{-17}$ probability mass. That bound alone does not guarantee relative density accuracy. Independent Poisson sums in the [tests](../tests/) check test log scores, roots and tail probabilities. The code keeps decimal log-return units throughout except for explicitly labeled display fields.
