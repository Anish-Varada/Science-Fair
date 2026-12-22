# Cross-sector data and audit

The [35-asset manifest](../results/robustness/asset_manifest.csv) fixes the requested symbols, sector assignments, sample roles and training statistics. **All 35 passed the date and price checks.** No substitutions, forward fills, shortened windows or exclusions were used.

## Selection and history

We use July 30, 2025, the last training date, as the historical classification reference. The sample was deliberately selected retrospectively, after the original four-stock study. This introduces potential selection and survivorship bias. Three stocks per sector give equal representation without making this a probability sample.

- Sector names and codes follow the [February 2025 GICS methodology](https://www.msci.com/indexes/documents/methodology/1_MSCI_Global_Industry_Classification_Standard_GICS_Methodology_20250220.pdf#page=5). All 33 core symbols and sector names matched the [July 24, 2025 constituent snapshot](https://github.com/datasets/s-and-p-500-companies/blob/b805436a73144020c699a6e671ef805ba795f51b/data/constituents.csv), the last revision of that file through July 30. This is a secondary historical cross-check. We did not obtain a licensed point-in-time GICS database.
- [GameStop](https://www.sec.gov/Archives/edgar/data/1326380/000132638025000035/gme-20250503_htm.xml) is the stress case. [SPY](https://www.sec.gov/Archives/edgar/data/884394/000175272425211156/NPORT_J905_80793218_0625.htm) is a broad-market ETF holding many of the same companies. Neither enters the core weights or volatility boundaries.
- The provider links historical prices across [FB’s June 2022 change to META](https://investor.atmeta.com/investor-news/press-release-details/2022/Meta-Platforms-Inc.-to-Change-Ticker-Symbol-to-META-on-June-9/default.aspx) and [Linde’s 2023 reorganization](https://assets.linde.com/-/media/global/corporate/corporate/documents/investors/full-year-financial-reports/2023-directors-report-and-financial-statement.pdf#page=46). We checked continuity on the shared calendar and ticker metadata. These checks cannot authenticate every historical security identifier or revision.

## Frozen inputs

The [original snapshots](../data/README.md) supply TSLA, NVDA, ED and GME. The other 30 stocks and SPY use intact Yahoo Finance chart responses retrieved December 21, 2026 Pacific time (December 22 UTC). The following query was used once per additional symbol.

```text
https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1=1577836800&period2=1797638400&interval=1d&events=div%2Csplits&includeAdjustedClose=true
```

The [31 response hashes](../data/robustness.sha256) specify the exact local paths under `data/robustness/`. Original response bytes are read-only locally. Quotes remain outside Git under the [source restrictions](https://help.yahoo.com/kb/SLN2310.html). A clone needs authorized copies of these files and the [two original CSVs](../data/SHA256SUMS). Re-querying may yield different metadata or values. The offline runner checks the hashes and refuses replacements. From the root, run `python reproduce.py --robustness` in the [project environment](../README.md#reproduce).

## Price and action checks

Each series contained the same 1,751 distinct trading dates from January 2, 2020 through December 18, 2026. Session timestamps map to those US trading dates in UTC. We required USD equity or ETF metadata for the new responses. We used only the requested daily observations and corporate actions. Live quote metadata played no role.

For each asset we used the log ratio of consecutive adjusted closes. The first 1,400 returns end July 30, 2025. The 350 tests start July 31. Every adjusted and split-adjusted close was positive and finite. Across 61,250 returns, the largest absolute discrepancy from $\log[C_t/(C_{t-1}-D_t)]$ was $8.33\times10^{-7}$ or less, below the original $10^{-6}$ tolerance. Here $C$ is split-adjusted close and $D$ is the provider’s cash dividend. No action was applied twice.

- The [action log](../results/robustness/diagnostics/audit.csv) counts 899 in-window dividend dates across assets. Realty Income’s response also included December 31, 2019, before the first price. That entry cannot affect any return here.
- Beyond the [original splits](data_audit.md), provider factors matched the announced ratios for [ISRG](https://isrg.intuitive.com/news-releases/news-release-details/intuitive-board-directors-approves-three-one-stock-split), [NEE](https://www.investor.nexteraenergy.com/news-and-events/news-releases/2020/09-14-2020-211533503) and [WMT](https://stock.walmart.com/stock-data/stock-split-history). None showed a mechanical price division. Realty Income’s 1.032 factor coincides with the [Orion spin-off](https://www.realtyincome.com/investors/press-releases/realty-income-completes-spin-orion-office-reit). Its adjusted log move was about +0.93%. GME’s original series omits separate warrant value.
- We flagged all 61 absolute log moves of at least 20% for date, action and price-ratio checks. None coincided with a recorded split. As additional spot checks, independent reports support the scale and direction of the [October 30 Intel decline](https://stockanalysis.com/stocks/intc/history/), [November 23 Nvidia rise](https://www.nasdaq.com/articles/stock-market-today-nov-23-nvidia-surges-31-adding-nearly-1-trillion-market-value-jensen) and [January 27 UnitedHealth decline](https://weissratings.com/en/instant-news-alerts/unitedhealth-group-incorporated-unh-down-19-6-pull-the-plug) in 2026. Reported simple moves correspond to $100(\exp(r)-1)$ percent. We retained every observation. Internal consistency and selective checks do not independently verify every quote.

## Training classifications and model checks

Sample SD of daily training log returns uses divisor 1,399 and annualizes by $\sqrt{252}$. The GBM likelihood retains divisor 1,400. Skewness and Fisher excess kurtosis are bias-corrected. The core SD tertile boundaries were 1.780975% and 2.127454% per day, computed before scoring. Values on a boundary join the lower group. GME and SPY receive descriptive labels only. Volatility measures scale, while kurtosis measures standardized tail weight. MCD had lower SD than TSLA (1.46% versus 4.27%) and much higher excess kurtosis (31.79 versus 3.24).

We reused the original four models and their optimization records. All new models used the unchanged [Phase 2 estimator](../src/merton.py). The [diagnostic file](../results/robustness/diagnostics/optimization.csv) retains every attempted fit. All 280 free and 140 fixed-rate starts converged, including the historical starts. This cannot guarantee a unique global optimum.

For the log-density ratio, the symmetric search radius is the larger of six GBM standard deviations and 1.05 times the largest observed absolute return. This display and diagnostic range uses the full sample only after fitting. Sign-changing roots were bracketed independently on grids of 4,096 and 16,384 intervals and refined by Brent’s method. Roots agreed within $10^{-10}$ in decimal return units. We checked residuals, signs between roots and a third grid in the tests. These checks concern detected crossings in the stated range. They cannot exclude tangent contacts, unresolved root pairs or additional roots outside it.
