# Brownian Jump-Diffusion Models for Extreme Financial Fluctuations

**Why does introducing jumps into geometric Brownian motion improve overall predictive likelihood without consistently improving extreme-return frequency estimates?**

[Research narrative](docs/research_narrative.md) · [Statistical validation](results/validation_report.md) · [Data audit](docs/data_audit.md) · [Mathematics audit](docs/math_audit.md) · [Reproduce](#reproduce)

The fitted Merton model assigned more density to small moves and to very large moves, while GBM assigned more to intermediate moves. **Ordinary returns contributed a positive gain for every stock.** On Tesla, GameStop and ED, that gain outweighed losses on extreme days. Nvidia gained in both groups, with one day contributing 20.14 of its 21.20 extreme log units.

![Figure 16. Log-density advantage with test observations and absolute-return cutoffs for all four stocks](figures/16_log_density_advantage.png)

The colored curves compare density at a particular return. The probability of crossing a cutoff depends on all the area beyond it. Merton came closer to the observed frequency for all four stocks at the 90th percentile, two at the 95th and none at the 99th. Only 1, 3, 0 and 0 days crossed those highest thresholds for TSLA, NVDA, GME and ED.

## Four phases for the paper

| Phase | Question and evidence | Code |
|:--|:--|:--|
| 1 · Model development | Can jumps improve GBM? [Tesla pilot](results/tsla_2025/initial_findings.md) and [training fits](figures/01_distributions.png) | `phase1.py`, `main.py` |
| 2 · Cross-stock comparison | Does the result hold for four stocks? [Tables 1–2](results/phase2_findings.md) and [Figure 5](figures/05_extreme_predictions.png) | `phase2.py` |
| 3 · Likelihood decomposition | Which observations explain the gain? [Table 13](results/advantage_decomposition.csv) and [Figure 15](figures/15_likelihood_contributions.png) | `advantage.py` |
| 4 · Mathematical explanation | How does the mixture change the center and tails? [Table 14](results/advantage_tails.csv), [event and conditional scores](results/advantage_occurrence.csv), [density diagnostics](results/advantage_shape.csv) and [Figure 16](figures/16_log_density_advantage.png) | `advantage.py` |

[Table 15](results/advantage_intervals.csv) and [Figure 17](figures/17_advantage_intervals.png) show paired moving-block bootstrap intervals. The ordinary and overall contributions were positive across all three block lengths for each stock. Only ED’s extreme contribution consistently excluded zero, on the negative side.

## Cross-Sector Robustness

The [supplement](results/robustness/findings.md) repeats the same test on 33 core stocks across all 11 GICS sectors. GME and SPY are separate references. Merton gained on ordinary days for all 33 and overall for 30. Its absolute frequency error was smaller for 28, 16 and eight stocks at the 90th, 95th and 99th cutoffs. See the [sample and data audit](docs/robustness_data.md) for the historical classification checks, volatility groups and sampling limits.

[Figure 18 · Stock scores](figures/18_sector_likelihood.pdf) · [Figure 19 · Volatility groups](figures/19_volatility_contributions.pdf) · [Figure 20 · Frequency errors](figures/20_extreme_calibration.pdf)

## Supporting evidence and original experiments

[Jump-rate profiles](results/validation_report.md) and [prediction stability](results/verification_report.md) show how poorly identified parameters can affect far-tail estimates. In GameStop’s 2022–23 profile, nearly equivalent fits gave a 106-fold range of probabilities at the highest cutoff, a difference of only 0.0175 percentage points.

All original scripts, tables, figures and reports keep their historical names and numbering. The paper reorganizes their roles. These two comparisons use different samples, thresholds and baselines.

| Comparison | Test period | Threshold source | Files |
|:--|:--|:--|:--|
| Main analysis · Merton minus GBM | 350 days from July 31, 2025 | First 1,400 returns | `advantage.py`, Tables 13–15, Figures 15–17 |
| Appendix · Updated minus older Merton | 243 days from January 2, 2026 | 2020–23 returns | `phase3.py`, `phase4.py`, Tables 3–7 and 12, Figures 6–9 and 14 |

The appendix retains [historical stability and updating](results/phase3_findings.md), [derivatives, Taylor approximations and path attribution](results/phase4_findings.md) and [derivations](results/phase4_derivations.md). `validation.py` and `verification.py` reproduce the earlier uncertainty and identifiability analyses.

## Reproduce

The pipeline runs offline after setup. **A clone requires authorized local copies of the two original price snapshots.** Follow the [input instructions and checksums](data/README.md). The program stops on missing or changed data and never downloads replacement quotes.

Reference environment on macOS with Python 3.14.6, from the repository root

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the original investigation with the environment active

```sh
python reproduce.py
```

To include **Cross-Sector Robustness** in the same isolated run, supply the [additional frozen inputs](docs/robustness_data.md) and use the following command. It verifies the 53 original outputs and [16 supplement outputs](docs/robustness.sha256), including vector PDFs with deterministic metadata.

```sh
python reproduce.py --robustness
```

Allow several minutes for the 3,840 profile starts and figure rendering. The command runs the pilot, four-stock phases, [GameStop supplement](figures/S3_gme_january_2021.png), validation, verification, the paper analysis and tests in a fresh `.reproduction/run-*` directory. Each run retains local input copies and all regenerated outputs. Running individual stage scripts directly can overwrite their outputs.

The [manifest](docs/reference.sha256) covers 29 CSVs and 24 PNGs. The runner checks reference hashes, output names and figure rendering. If regenerated bytes differ, it requires matching labels and numeric CSV values within relative tolerance `1e-7` or absolute tolerance `1e-9`, or identical RGB pixels for plots. The unshared daily export must match its hash when no local reference exists. Optimizer and font differences across systems may trigger a mismatch. Inspect the retained run before drawing conclusions.

To regenerate only the new analysis with the original local inputs and saved results, run `python advantage.py`. It reads the frozen Phase 2 estimates without refitting and writes only `results/advantage_*.csv` and Figures 15–17. The historical stages of the full reproduction still fit their models inside the isolated directory.

To rerun tests independently in a completed run directory, use `python -m unittest discover -s tests -v`. The same command works in the project root when all local inputs and the daily export are present.

## Data and split

The four-stock experiment uses 1,400 daily adjusted-close log returns per stock from January 3, 2020 through July 30, 2025 for estimation, then 350 through December 18, 2026 for testing. The updating experiment scores fits through 2023 and 2025 on the same 243 days in 2026. Both use fixed historical thresholds. The [data audit](docs/data_audit.md) records the separate pilot and supplement dates, corporate actions and provenance limitations.

## Estimation and checks

GBM gives Gaussian daily log returns $r=m+\sigma Z$ with standard normal $Z$. Merton adds a sum of independent Gaussian jumps with mean $\mu_J$ and standard deviation $\sigma_J$ per jump. The daily count is Poisson with mean $\lambda$. Conditional on $k$ jumps, the return has mean $m+k\mu_J$ and variance $\sigma^2+k\sigma_J^2$.

Maximum likelihood selects parameters that maximize the sum of training log densities under the [documented bounds](docs/math_audit.md). A forecast $P(|r|>u)$ counts moves in either direction beyond the fixed absolute-return cutoff. It supplies a probability per day without predicting the timing of a jump.

## Repository guide

- [src](src/) contains data checks, model functions and plotting code. [tests](tests/) covers numerical identities, estimation windows, resampling and reproduction.
- [results](results/) contains tables, reports and mathematical derivations. [figures](figures/) contains Figures 1–20 and S1–S3. Both retain the original pilot under `tsla_2025/`.
- [docs](docs/) contains audits and reference hashes. [data](data/) describes the frozen snapshots. Earlier reports retain local links to quotes and the per-day return export.

## Limitations

The historical periods overlap and the four stocks share market dates. The rarest events are sparse. Block intervals condition on the fitted parameters. Weakly identified jump rates can give competing explanations for similar returns. Profile tolerances are descriptive, and mathematical attribution depends on the chosen path between estimates. These results establish neither causation nor a general advantage in predicting extremes.
