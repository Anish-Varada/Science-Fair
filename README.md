# Where do jumps improve the fit?

**Small returns supplied the largest positive contribution in all three test periods.** Across 33 stocks in 11 sectors, Merton earned a higher overall log score than geometric Brownian motion (GBM) in each period. Extreme returns earned the largest gain per observation, but they were rare.

| Period | Training | Testing | Overall | Small | Intermediate | Large | Extreme |
|---|---|---|---:|---:|---:|---:|---:|
| Earlier 1 | 2017-02-02 – 2022-08-24 | 2022-08-25 – 2024-01-17 | +0.0643 | +0.1444 | -0.0610 | -0.0542 | +0.0352 |
| Earlier 2 | 2018-06-25 – 2024-01-17 | 2024-01-18 – 2025-06-10 | +0.1244 | +0.1441 | -0.0404 | -0.0368 | +0.0575 |
| Primary | 2019-11-13 – 2025-06-10 | 2025-06-11 – 2026-10-30 | +0.0825 | +0.1345 | -0.0401 | -0.0492 | +0.0374 |

Each entry is the log density difference, Merton minus GBM, per stock-day. The four contributions sum to the overall gain before rounding. The test periods are disjoint. Adjacent training windows overlap by 1,050 days and the first and last by 700.

![Overall gain with 95% bootstrap intervals](figures/temporal/01_overall.png)

![Contributions by return size across three test periods](figures/temporal/02_magnitude.png)

## Why small returns mattered

Each stock's training percentiles of absolute log returns define the categories. Small is below the 50th percentile, intermediate spans the 50th through 90th, large is above the 90th through 99th, and extreme is above the 99th. We used the fitted density crossings afterward to explain the scores.

Across 34,650 stock-days, 17,227 of 17,316 small returns fell in the center, where Merton assigned higher density. The remaining 89 fell on the shoulders in the earlier periods. Most intermediate and large returns fell on the shoulders, where GBM assigned higher density. All 221 extreme returns fell in the far tails.

![Pooled density regions with counts and log scores](figures/temporal/03_regions_pooled.png)

[Earlier 1](figures/temporal/03_regions_earlier_1.png) · [Earlier 2](figures/temporal/03_regions_earlier_2.png) · [Primary](figures/temporal/03_regions_primary.png)

## Methods and evidence

Each window uses 1,400 training returns and 350 test returns. Both models were fitted independently by maximum likelihood for each stock and window. The primary window uses the archived fits. The 95% intervals use 2,000 synchronized five-day block bootstrap draws. All overall and category intervals excluded zero, including sensitivity checks with ten- and twenty-day blocks.

The stock selection and four-bin breakdown are retrospective. The four-bin split was chosen after inspecting earlier results. The mathematical proof assumes symmetry and equal total variance. The fitted curves were checked numerically, with four crossings in all 99 stock-period pairs within the search range.

[Scores and intervals](results/temporal/scores.csv) · [Region counts](results/temporal/region_summary.csv) · [Crossings](results/temporal/crossings.csv)

[Mathematics](docs/mathematics.md) · [Methodology](docs/methodology.md) · [Primary results and training-length check](docs/findings.md) · [Data provenance](data/README.md)

## Reproduction

Use Python 3.14 with NumPy 2.5.1, SciPy 1.18.1 and Matplotlib 3.11.0. The raw snapshots are private. With the inputs described in the data notes, run from the repository root.

```sh
python -m src.temporal_robustness
python -m src.temporal_figures
python -m unittest discover -s tests
```

The runner writes to `output/temporal/`. The optional downloader (`python -m src.download_temporal`, yfinance 1.9.0) refreshes missing historical prices. Exact replication requires matching the archived checksums.
