# Identifying Self-Excitation in Extreme Financial Events

This computational mathematics project tests whether a discrete-time Bernoulli
Hawkes model can distinguish genuine self-excitation from other mechanisms that
produce clustered extreme returns.

## Experiment

The study compares five synthetic data-generating processes:

1. independent normal log returns;
2. a discrete-time Bernoulli Hawkes process;
3. GARCH(1,1) returns;
4. fractional long-memory volatility;
5. a two-state hidden Markov return model.

Each simulated path contains 4,000 observations. The first 3,000 are used to
define extreme events and estimate Hawkes parameters. The remaining 1,000 are
reserved for out-of-sample forecast evaluation. Independent simulation sets are
used for parameter matching, null calibration, and final evaluation.

The analysis reports Monte Carlo p-values for apparent excitation, detection
rates with Wilson confidence intervals, Fisher exact comparisons with Holm
correction, multi-scale Fano factors, and out-of-sample Brier skill.

## Main result

The Hawkes model detected genuine Hawkes excitation, but it also reported
significant apparent excitation for most GARCH, fractional-volatility, and
hidden-Markov sequences. In this experiment, the model identified temporal
clustering but did not reliably identify its underlying mechanism.

## Repository structure

- `src/`: generators, Hawkes estimation, and statistical methods
- `scripts/`: reproducible experiment stages
- `tests/`: automated tests
- `config/`: frozen generator parameters
- `results/`: numerical results and summary tables
- `figures/`: final and exploratory figures

## Reproducing the analysis

Install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the tests:

```bash
python3 -m unittest discover -s tests -v
```

Run the experiment in order:

```bash
python3 scripts/02_validate_generators.py
python3 scripts/04_validate_matched_parameters.py
python3 scripts/05_calibrate_independent_null.py
python3 scripts/06_run_final_evaluation.py
```
