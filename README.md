# Brownian jump-diffusion models for extreme financial fluctuations

Do independent Poisson jumps improve the distribution of daily TSLA log returns relative to geometric Brownian motion? [Initial findings](results/initial_findings.md) summarizes the 2020–2025 comparison. The active experiment covers GBM and Merton only.

## Reproduce

From the repository root, set up Python once (macOS or Linux).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

With that environment active, run the experiment and the separate numerical checks.

```sh
python main.py
python -m unittest discover -s tests -v
```

The analysis runs offline. The reference run used Python 3.14.6, NumPy 2.5.1, SciPy 1.18.1 and Matplotlib 3.11.0. Optimizer rounding and font rendering can vary by version.

- [Parameters and mean negative log-likelihood](results/parameters.csv) separate training and test scores. A continuous density can exceed one, so mean NLL can be negative.
- [Tail comparisons](results/tails.csv) use decimal log returns and probabilities. Quantile differences are model minus test. The last two columns sum Merton minus GBM test log densities above and at or below each cutoff.
- [Optimization runs](results/optimization.csv) give the eight free fits in start order and four fits with fixed jump rates.
- [Figures](figures/) contains the four 360-dpi PNGs. The command regenerates these and the three CSV tables. The Markdown findings are a written interpretation of the frozen experiment.

## Data and split

[TSLA.csv](data/TSLA.csv) contains the daily USD adjusted closes from this [Yahoo Finance query](https://query1.finance.yahoo.com/v8/finance/chart/TSLA?period1=1577836800&period2=1767225600&interval=1d&events=div%2Csplits&includeAdjustedClose=true), retrieved December 19, 2026. Each row pairs the US trading date with the unrounded `indicators.adjclose[0].adjclose` value. The end timestamp is exclusive. [Yahoo's adjustment convention](https://finance.yahoo.com/quote/TSLA/history/) accounts for splits and distributions. The response includes the August 2020 and August 2022 splits and no cash dividends, consistent with [Tesla's 2025 Form 10-K, Item 5](https://ir.tesla.com/_flysystem/s3/sec/000162828026003952/tsla-20251231-gen.pdf#page=32). No second adjustment was applied.

The snapshot has 1,508 unique trading dates, Jan 2, 2020 through Dec 31, 2025, with no missing adjusted closes. The loader checks endpoints, order, weekdays, yearly counts and positive finite prices. It rejects incomplete years and never fills weekends or holidays. The first close supplies the denominator for the first return. Successive closes give 1,507 observations of $r_t=\ln(S_t/S_{t-1})$.

The first $\lfloor0.8n\rfloor$ returns determine the parameters and linearly interpolated 90th, 95th and 99th percentiles of $|r|$. The event rule is strict exceedance. No return is classified as a jump for fitting. Model quantiles solve $P(|r|>u)=1-q$ by root finding. Empirical test quantiles enter only when scoring.

## Estimation and checks

GBM uses the training mean and standard deviation with divisor $n$. For Merton, $r\mid N=k$ is Gaussian with mean $m+k\mu_J$ and variance $\sigma^2+k\sigma_J^2$. The code combines component log densities and Poisson log weights by log-sum-exp. The omitted count probability is at most $10^{-14}$ (through $k=13$ at the fit). This controls omitted probability mass, not pointwise relative density error.

**Why constrain the search?** With $m$ at one observation and $\sigma$ approaching zero, the no-jump density there diverges while jump terms still cover other observations. The unrestricted likelihood is unbounded. We report a constrained numerical maximum. For training standard deviation $s$, we impose $\sigma\ge0.01s$, $\sigma_J\ge0.0001s$ and $10^{-7}\le\lambda\le10$ per day, plus the exact $\lambda=0$ GBM solution. The selected fit is interior. L-BFGS-B uses an analytic gradient, log scales and returns divided by $s$. All reported densities and scores use original decimal units.

The profile check fixes the intensity at 50%, 75%, 125% and 150% of its estimate and reoptimizes the other four parameters. This probes sensitivity without supplying a confidence interval. Tests integrate the density and recover $E[r]=m+\lambda\mu_J$ and $\mathrm{Var}(r)=\sigma^2+\lambda(\sigma_J^2+\mu_J^2)$. They also check the gradient, truncation, constraints, tail probabilities, zero-rate limit and isolation of test returns.

## Previous research

The project before this change is preserved in Git at `c89760a`. Local, Git-ignored copies are in `archive/Science-Fair-c89760a.zip` (tracked files) and `archive/previous-c89760a/` (also includes previously ignored research materials). The new split and threshold calculation adapts the earlier training-only event rule.
