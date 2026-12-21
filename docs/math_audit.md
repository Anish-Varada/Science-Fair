# Mathematical consistency audit

**Outcome.** The regenerated phase tables, diagnostics and plots agree with the recorded numerical outputs. We found no substantive calculation error requiring a change to the original estimates. The estimates depend on numerical constraints and the search can miss alternative fits.

## One daily model across phases

[GBM](../src/gbm.py) and [Merton](../src/merton.py) use daily decimal log returns. For GBM the maximum likelihood estimates are the training mean and standard deviation with divisor $n$. Under Merton, conditional on $K=k$ jumps,

$$
r\mid k \sim N(a_k,s_k^2),\qquad a_k=m+k\mu_J,\quad s_k^2=\sigma^2+k\sigma_J^2,\qquad
w_k=e^{-\lambda}\lambda^k/k!.
$$

Here $m$ is the no-jump mean, $E[r]=m+\lambda\mu_J$ and $\operatorname{Var}(r)=\sigma^2+\lambda(\sigma_J^2+\mu_J^2)$. The rate counts expected jumps per day. It can exceed one. Gaussian routines take standard deviations. For each return the mixture density is summed **before** taking the log, evaluated by log-sum-exp. The zero-rate case is exactly GBM. Scaling by the training standard deviation adds a parameter-independent constant to the training objective. Scores use the original units.

At each fixed absolute cutoff $u$, both tails enter the calculation,

$$
T(u)=\sum_{k\ge0}w_k\{\Phi((-u-a_k)/s_k)+\Phi((a_k-u)/s_k)\}.
$$

Signed quantiles use the signed CDF. Percentage columns convert decimal quantities by a factor of 100. A difference of probabilities expressed in percent is measured in percentage points. The Poisson support omits at most $10^{-14}$ in mass, which does not control the relative density error at a particular return. The [final tests](../tests/test_verification.py) independently reconstruct Table 11 with SciPy probabilities for counts 0 through 100.

## Bounds and competing fits

The unconstrained likelihood is unbounded. Center the no-jump term at one observation and send its scale to zero while positive jump components still give the other observations positive density. With training standard deviation $s$, the existing search imposes $\sigma\ge0.01s$, $\sigma_J\ge0.0001s$ and $10^{-7}\le\lambda\le10$, separately checking zero. Both means are free.

- All 160 free-rate starts in the [Phase 3 diagnostics](../results/phase3_diagnostics.csv) converged. Of these, 155 were within $10^{-6}$ log units of their sample’s best fit. No selected free-rate estimate came within 1% of a bound.
- The [eight profiles](../results/validation_identifiability.csv) cover approximately 0.00316 to 10 jumps per day. All cross the descriptive gap of 3.84 on both sides of the best fit. Five of 3,840 starts terminated abnormally. Every rate retained at least four converged starts and no selected profile fit improved on the free benchmark by more than $10^{-6}$.
- Tesla 2022–23 illustrates constraint sensitivity. At 4 jumps per day the loss was only 0.45 log units relative to the best fit at 1.766. The diffusion scale fell from 1.247% to the floor near 0.0385%. GameStop’s broad 2022–23 profile also supports quite different rates. [Table 11](../results/verification_prediction_stability.csv) measures the resulting prediction ranges.

The rate cap shows no sign of cutting off the best sampled region in these profiles. The floor demonstrably affects a secondary solution. This audit retains the original bounds and cannot exclude better local solutions, alternative behavior outside the grid or sensitivity to changing constraints. The reported fits are constrained numerical optima.

## Score and sensitivity checks

The pilot and four-stock comparisons use the same density conventions. Lower negative log-likelihood means better fit. The signed gain is the candidate log density minus the baseline log density. Phase 2 compares Merton to GBM. Phases 3–4 compare updated and older fits on a different fixed test window. See the [sample definitions](data_audit.md).

For a straight path from the older to the updated parameter vector, each coordinate contributes its parameter change times its integrated partial derivative. The sum recovers the endpoint change by the fundamental theorem of calculus. Log-density integration uses one common Poisson count limit along each path. The [Phase 4 report](../results/phase4_findings.md) records an earlier moving-limit error of $2.83\times10^{-10}$ and the correction already present in the archived analysis.

| Numerical check | Largest recorded absolute discrepancy |
|:--|--:|
| Tail gradient against centered differences | 1.13e−9 |
| Log-density gradient against centered differences | 8.08e−8 |
| Ordinary plus extreme against total gain | 8.88e−16 |
| Five integrated terms against daily gain | 2.25e−12 |
| 32 versus 64 nodes per log-density contribution | 2.22e−15 |
| Integrated versus direct tail change | 2.50e−13 percentage points |
| Constant-probability Brier identity | 4.58e−16 |

[Derivations](../results/phase4_derivations.md) · [Phase 4 tests](../tests/test_phase4.py) · [Validation tests](../tests/test_validation.py) · [Output checksums](reference.sha256)

The first-order approximation can even reverse sign for large changes. Integrated contributions reconstruct the totals but depend on the chosen path and fitted endpoints. They cannot establish causation. For Table 12, dividing both group sums by the full sample size preserves additivity for every resample, including those with no extreme days. Conditional group means have different denominators. The [verification report](../results/verification_report.md) separates these quantities and explains the uncertainty limits.
