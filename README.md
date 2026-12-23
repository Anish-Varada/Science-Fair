# What jumps change in daily stock returns

**Why does adding jumps to geometric Brownian motion improve predictive likelihood, and how much of the improvement comes from ordinary fluctuations?**

A Gaussian model uses one scale for quiet days and large moves. Merton’s model combines Brownian fluctuations with a random number of jumps. The mixture can put more density near zero and far out in the tails, leaving less in between. How often returns fall in each region determines which model scores higher.

[Findings](docs/findings.md) · [Mathematics](docs/mathematics.md) · [Methodology](docs/methodology.md) · [Figure gallery](figures/main/)

![The median stock’s fitted densities and the contributions of the three regions across 33 stocks](figures/main/04_density_regions.png)

## Evidence

We compared frozen maximum likelihood fits on **33 stocks across 11 sectors**. Each stock supplied 1,400 training returns followed by 350 unseen returns. We added the daily log density differences, Merton minus GBM, using two partitions of the same observations.

- **Overall**, Merton led for 30 stocks. Its mean gain was 0.0769 log units per stock-day (synchronized 95% block interval 0.0583 to 0.1002).
- **By size**, ordinary days contributed positively for all 33 stocks. Extreme days, beyond the training 90th percentile of absolute returns, contributed positively for eight.
- **By density crossings**, the center supplied 75.8% of gross positive gains. Intermediate moves erased 61.0% of gross gains. Excluding the center left only two positive stock totals. Excluding the far tails left 21.
- **By event frequency**, Merton was closer for 28, 16 and eight stocks at the 90th, 95th and 99th percentiles respectively.

A model selected for overall density fit still needs a separate check at the threshold used for monitoring. The sample was deliberately selected, the stocks share one test period, and the rarest counts are sparse.

## Reproduce

The [input guide](data/README.md) lists the required authorized local snapshots. Redistribution restrictions keep raw quotes outside Git. All aggregate results, figures and frozen estimates are included.

With Python 3.14 and the snapshots in place, create the environment once.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the complete offline evaluation from the repository root.

```sh
python reproduce.py
```

The command verifies input hashes, reconstructs scores from archived fits without refitting, regenerates the tables and five figures, and runs the tests. It writes to the published output paths. Run tests separately with `python -m unittest discover -s tests -v`.

## Repository

| Location | Contents |
|---|---|
| [data](data/) | Input instructions, checksums and frozen parameters |
| [src](src/) | Data checks, models, scoring, region analysis, bootstrap and plotting |
| [results/tables](results/tables/) | Stock and group results, including the [joint breakdown](results/tables/cross_tab.csv) |
| [results/supplementary](results/supplementary/) | Archived optimization records, intervals, influence and audit checks |
| [figures/main](figures/main/) | Five vector PDFs and matching 360 dpi PNGs |
| [docs](docs/) and [tests](tests/) | Technical account and verification suite |
