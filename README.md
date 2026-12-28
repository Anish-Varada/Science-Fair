# What jumps change in daily stock returns

**Why does adding jumps to geometric Brownian motion improve predictive likelihood, and how does the gain vary with the size of a daily move?**

Merton’s jump model earned a higher test log score for **30 of 33 stocks** across 11 sectors. Small moves supplied more than the entire net gain. Excluding them from the score left Merton ahead for just **five** stocks.

[Findings](docs/findings.md) · [Mathematics](docs/mathematics.md) · [Methodology](docs/methodology.md) · [Six figures](figures/main/)

## Where the gain came from

We used 1,400 daily log returns per stock to estimate the models and define size cutoffs, then scored both frozen models on the next 350 days. Size depends only on each stock’s historical absolute returns. Each contribution divides the summed log density difference, Merton minus GBM, by all 11,550 stock-days.

| Move size | Training percentile | Stock-days | Contribution | Stocks favoring Merton |
|---|---|---:|---:|---:|
| Small | Up to 50th | 5,663 | +0.1298 | 33/33 |
| Intermediate | Above 50th through 90th | 4,829 | −0.0407 | 2/33 |
| Large | Above 90th | 1,058 | −0.0122 | 8/33 |
| Overall | All | 11,550 | **+0.0769** | **30/33** |

The overall 95% block interval was +0.0583 to +0.1002. The large-move interval included zero. The decile analysis show that Merton’s largest average loss occurred in the 80th–90th percentile band.

## Research roadmap

1. **Measure the gain.** Fit both models on training data. For each test return $r$, calculate $d(r)=\log(f_M(r)/f_G(r))$. A taller Merton curve gives a positive score. Sum these differences by historical return size. The table above shows how small moves outweighed losses elsewhere. [Experiment](docs/methodology.md) · [Results](docs/findings.md)
2. **Ask why the curve is taller.** The numerical results motivate a mathematical question. Can a mixture of bell curves have a higher peak than a single bell curve with the same total variance? In the symmetric, equal-variance case, Jensen’s inequality proves that it does. Convexity of the density ratio as a function of $r^2$ then gives exactly four crossings. [Proof](docs/mathematics.md)
3. **Check the fitted curves.** The actual fits allow unequal variances and asymmetric jumps. We found four crossings numerically for every stock in the examined range. At each crossing $d(r)=0$. For all 33 stocks, the two inner crossings enclosed the entire small-move band. This explains the positive signs. The test observations determine the size of the gain. [Crossings](figures/main/05_density_regions.png) · [Cutoff comparison](results/supplementary/training_deciles.csv)
4. **Check event frequencies separately.** A threshold probability uses the area beyond a cutoff. Merton came closer to the observed frequency for 28, 16 and eight stocks at the 90th, 95th and 99th cutoffs. [Calibration](figures/main/06_extreme_calibration.png)

The three-band and decile analyses are **exploratory**. They were developed after examining earlier results on this same test period. The companies were deliberately selected and share trading dates. Exceedances of the highest cutoffs were rare.

## Reproduce

The [input guide](data/README.md) lists the required authorized local snapshots. Redistribution restrictions keep raw quotes outside Git. The repository includes the main results, six figures and frozen estimates.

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

The command verifies input hashes, scores the frozen fits and runs the tests. It writes 23 tables and six figures in PNG and PDF formats locally. Run tests separately with `python -m unittest discover -s tests -v`.

## Files

- [Figures](figures/main/) contains six PNGs for viewing and slides. Reproduction also exports vector PDFs alongside them.
- [Core results](results/tables/) includes the [stock scores](results/tables/model_performance.csv), [size bands](results/tables/magnitude.csv), [crossing points](results/tables/likelihood_contributions.csv), [joint breakdown](results/tables/magnitude_regions.csv) and [event forecasts](results/tables/extreme_calibration.csv).
- [Supporting files](results/supplementary/) contains the training cutoffs, bootstrap intervals and frozen optimizer record. The full run regenerates the remaining diagnostics and group summaries locally.
- [Data guide](data/README.md) · [Analysis code](src/) · [Tests](tests/)
