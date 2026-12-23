# Study design and reproducibility

## Sample and dates

The [manifest](../results/tables/asset_manifest.csv) identifies three deliberately selected companies per GICS sector, 33 in all. The classification reference date is July 30, 2025. The selection was retrospective and may reflect survivorship bias. Separate stress and benchmark rows are retained for historical verification only. All regional calculations, rankings, figure selections, cutoffs between volatility groups and main averages use the 33 core stocks.

The [frozen inputs](../data/README.md) supply 1,751 common trading dates per stock. The loader checks file hashes, chronological alignment, positive prices, corporate actions and adjusted-close ratios. Consecutive adjusted closes give 1,750 daily log returns. There are no filled dates or rolling updates.

| Window | Dates inclusive | Returns per stock | Use |
|---|---|---:|---|
| Training | January 3, 2020 – July 30, 2025 | 1,400 | Parameters, extreme cutoffs and volatility groups |
| Testing | July 31, 2025 – December 18, 2026 | 350 | Fixed-model evaluation |

The training sample standard deviation (divisor 1,399) determines volatility tertiles. The daily cut points are 1.780975% and 2.127454%, with equality assigned to the lower group. Each group contains 11 companies. Figure 1 uses the median training standard deviation within each group. Figure 4 uses the median held-out mean gain, rank 17 of 33, for illustration only. These choices never enter fitting.

## Fixed parameters and scores

The [frozen fits](../data/fits.csv) are the full-precision training estimates recorded at commit `bab5f2a`. The original GBM likelihood uses divisor 1,400. Merton’s five parameters maximize the numerical mixture log likelihood over the original candidate fits. The [archived searches](../results/supplementary/optimization.csv) include eight free-rate starts per asset, plus fixed-rate diagnostics. Each run of `python reproduce.py` checks the estimates against training moments and the best converged free or zero-rate training likelihood. No parameter is reoptimized.

Daily log gains use natural logarithms of densities in decimal return units. A common change of units cancels in their difference. For each stock define $u_q$ by linear interpolation of the training absolute returns at $q=0.90,0.95,0.99$. Strict exceedances count as events. Equality stays ordinary. The main size partition uses $q=0.90$. The [calibration table](../results/tables/extreme_calibration.csv) contains probability errors and the separate Bernoulli and conditional score terms for all three cutoffs.

## Finding every sign region in the search window

[Implementation](../src/decomposition.py) · [Roots in percentage points](../results/tables/likelihood_contributions.csv) · [Derivation](mathematics.md)

The search uses only saved parameter pairs. Its fixed domain $[-2,2]$ in decimal log returns covers price ratios from about 0.135 to 7.39. This broad common range removes sample-specific endpoints. The pipeline separately verifies that all observed training and test returns are inside. Compared with the archived variable search range, only the domain field changed. Reported roots and signs remained the same.

1. Start with 512 cells. The truncated density ratio is $\sum_k\exp(q_k(r))$ where $q_k$ is the log weighted component density minus the GBM log density. Each $q_k$ is quadratic. On a cell of midpoint $z$ and half-width $h$, its deviation from $q_k(z)$ is bounded by $h|q'_k(z)|+h^2|q''_k|/2$. The derivative deviates from $q'_k(z)$ by at most $h|q''_k|$.
2. Exponentiate the bounds and add to exclude cells whose ratio cannot reach one. Bound the derivative of the ratio by summing interval bounds for $q'_k\exp(q_k)$. A common exponential scaling avoids overflow. On cells with strictly signed derivative the ratio is monotone, so endpoint signs decide whether one root exists. Bisect other possible cells. Unresolved cells stop the analysis.
3. Refine brackets by Brent’s method on the log difference (absolute tolerance $10^{-14}$). Independently repeat the sign search on 4,096 and 16,384 intervals. Require agreement within $10^{-10}$ decimal return units and root residuals below $10^{-9}$. Tests check another 32,000 intervals and an independent sum through 100 jumps.
4. Check the signs between roots and at every observation. The solver accepts variable root counts. The three-region analysis requires four ordered roots and the observed sequence Merton, GBM, Merton, GBM, Merton. A deviation triggers investigation.

These are floating-point checks of the numerical mixture within the stated window. They do not certify the entire real line or use exact interval arithmetic.

## Partitions and denominators

For $c_1<c_2<c_3<c_4$, the center spans $[c_2,c_3)$, the intermediate region spans $[c_1,c_2)$ and $[c_3,c_4)$, and the far tails contain the remainder. Exact boundaries go to the right and retain their near-zero scores. No test observation equaled a root.

- [Regions](../results/tables/regions.csv) and [joint cells](../results/tables/cross_tab.csv) report counts, percent of all observations, summed gain, contribution per overall stock-day and mean within the cell. Empty conditional means are blank. Every row and column margin is reconciled to the original stock scores.
- [Stock](../results/tables/region_stocks.csv) and [group](../results/tables/region_groups.csv) summaries use sums. The center and offset shares divide by combined center and far-tail gain. Gross sums at or below $10^{-10}$ yield blank ratios. Stock means omit undefined shares. Exclusions subtract region totals without changing parameters or rescaling.
- With equal windows, dividing a group sum by $350$ times its number of stocks equals the mean of individual daily contributions. The balanced sector and stock means coincide in the full study. Pooled fractions and mean stock fractions generally differ.
- [Influence](../results/supplementary/influence.csv) ranks absolute contributions within each signed region. [Regional omissions](../results/supplementary/region_omissions.csv) retain equal stock weights for remaining observations. The original [sector-balanced omissions](../results/supplementary/leave_one_out.csv) separately reweight surviving companies within each sector.

## Uncertainty

The [bootstrap](../src/validation.py) averages contributions across stocks by date, then samples overlapping contiguous date blocks with replacement. All stocks and regions use the same draws. Blocks never wrap. Concatenation stops at 350 dates, trimming the last block. NumPy uses the seed sequence `[20261221, 350, block_length]` for 2,000 replicates per length. Five days is primary, with ten and twenty for sensitivity.

For each replicate, compute regional differences and the pooled center fraction before taking 2.5th and 97.5th percentiles. [Regional intervals](../results/supplementary/region_intervals.csv) and [original intervals](../results/supplementary/block_intervals.csv) preserve common shocks and some short-run dependence. They condition on the selected stocks, trained parameters and cutoffs. They assume representative date blocks and have no simultaneous coverage adjustment.

## Appendix · Numerical estimation conventions

The original [estimator](../src/merton.py) scales by training standard deviation $s$, then uses L-BFGS-B with analytic scores and logarithmic positive parameters. It compares the best converged start against a separate zero-rate candidate. Bounds are $\sigma\ge0.01s$, $\tau\ge0.0001s$ and $10^{-7}\le\lambda\le10$ for positive rates. Means are free. The lower scale bound prevents a no-jump density from collapsing onto a single training point. Multiple starts cannot certify a global maximum.

Mixture log densities use log-sum-exp. The retained Poisson support omits at most $10^{-14}$ probability mass. That bound alone does not guarantee relative density accuracy. Independent Poisson sums in the [tests](../tests/) check test log scores, roots and tail probabilities. The code keeps decimal log-return units throughout except for explicitly labeled display fields.
