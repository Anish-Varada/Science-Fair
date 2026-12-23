# What jumps change in daily stock returns

**Why does adding jumps to geometric Brownian motion improve predictive likelihood, and how does the gain vary with the size of a daily move?**

Merton’s jump model earned a higher test log score for **30 of 33 stocks** across 11 sectors. Small moves supplied more than the entire net gain. Excluding them from the score left Merton ahead for just **five** stocks.

[Findings](docs/findings.md) · [Mathematics](docs/mathematics.md) · [Methodology](docs/methodology.md) · [Six figures](figures/main/)

![Test log-score contributions by decile of absolute training returns](figures/main/04_deciles.png)

## Where the gain came from

We used 1,400 daily log returns per stock to estimate the models and define size cutoffs, then scored both frozen models on the next 350 days. Size depends only on each stock’s historical absolute returns. Each contribution divides the summed log density difference, Merton minus GBM, by all 11,550 stock-days.

| Move size | Training percentile | Stock-days | Contribution | Stocks favoring Merton |
|---|---|---:|---:|---:|
| Small | Up to 50th | 5,663 | +0.1298 | 33/33 |
| Intermediate | Above 50th through 90th | 4,829 | −0.0407 | 2/33 |
| Large | Above 90th | 1,058 | −0.0122 | 8/33 |
| Overall | All | 11,550 | **+0.0769** | **30/33** |

The overall 95% block interval was +0.0583 to +0.1002. The large-move interval included zero. The [deciles](results/tables/deciles.csv) show that Merton’s largest average loss occurred in the 80th–90th percentile band.

### Why the curves matter

Merton can assign some variability to jumps and fit a narrower Brownian component. For all 33 stocks, the entire small band fell inside the [fitted central region](figures/main/05_density_regions.pdf) where Merton assigned higher density. That explains the direction of the small-move scores. The test data tell us how often those moves occurred and whether their gains outweighed losses elsewhere.

Overall fit and event frequency are different objectives. Merton came closer to the observed frequency for 28, 16 and eight stocks at the 90th, 95th and 99th cutoffs. A model used for monitoring needs a separate check at the relevant threshold.

The three-band and decile analyses are **exploratory**. They were developed after examining earlier results on this same test period. The companies were deliberately selected, share trading dates and have few observations at the highest cutoffs.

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

The command verifies input hashes, reconstructs scores from archived fits without refitting, regenerates the tables and six figures, and runs the tests. It writes to the published output paths. Run tests separately with `python -m unittest discover -s tests -v`.

## Repository

| Location | Contents |
|---|---|
| [data](data/) | Input instructions, checksums and frozen parameters |
| [src](src/) | Data checks, models, scoring, region analysis, bootstrap and plotting |
| [results/tables](results/tables/) | [Size bands](results/tables/magnitude.csv), deciles, [joint breakdown](results/tables/magnitude_regions.csv) and original scores |
| [results/supplementary](results/supplementary/) | Archived optimization records, intervals, influence and audit checks |
| [figures/main](figures/main/) | Six vector PDFs and matching 360 dpi PNGs |
| [docs](docs/) and [tests](tests/) | Technical account and verification suite |
