# Offline inputs

The project uses historical daily adjusted closes from Yahoo Finance. The original source restrictions apply. Keep the raw quotes, provider responses and individual daily returns private. Git contains aggregate estimates, diagnostics and hashes. Rebuilding the study requires the local runner and authorized copies of the exact price snapshots. Repeating a query may produce different metadata, revisions or adjustments.

## Required files

| Relative to this folder | Content | Integrity record |
|---|---|---|
| `TSLA.csv` | 1,508 adjusted closes from January 2, 2020 through December 31, 2025, for calendar and overlap checks | [SHA256SUMS](SHA256SUMS) |
| `daily.csv` | 1,751 prices and corporate actions per symbol through December 18, 2026 for TSLA, NVDA, ED and GME | [SHA256SUMS](SHA256SUMS) |
| `robustness/{symbol}.json` | 31 complete Yahoo chart responses, one per additional symbol | [Paths and hashes](robustness.sha256) |
| `earlier/{symbol}.json` | 35 historical chart responses spanning November 2019 through January 2020 | [Paths and hashes](earlier.sha256) |
| [fits.csv](fits.csv) | Frozen training parameters extracted at full precision from the original model performance file | [Estimation hashes](estimation.sha256) |

The [rerun optimizer record](../results/supplementary/optimization.csv) is also a frozen input. Preserve line endings and filenames. The local study runner verifies the inputs and rebuilds the outputs. Paths in SHA256SUMS are relative to this folder. The two other manifests use repository-relative paths.

## Provenance and checks

Project records date the CSV extracts to December 19, 2026 and the JSON downloads to December 21 Pacific time. The original CSV fields in order are `date, adjusted_close_usd` and `ticker, date, adjusted_close_usd, split_adjusted_close_usd, cash_dividend_usd, split_factor`. Missing dividends are zero and missing split factors are one. CSV source responses were not retained.

On December 27, 2026, we retrieved the earlier responses for the retrospective October 30 cutoff. The query used Unix start 1572566400 and exclusive end 1579046400. We used the November 12, 2019 close as the base for the first return and added 34 returns through January 2, 2020. From January 3 onward we used the original returns through October 30, 2026. Each return uses consecutive adjusted closes within a single snapshot. The eight overlapping returns through January 14 agree within $2\times10^{-6}$ in decimal units for all series. We checked the added returns against split-adjusted closes and dividends at the same tolerance.

The original chart query used daily observations beginning at Unix time 1577836800, exclusive end 1797638400 (1767225600 for the shorter calendar file), dividends, splits and adjusted close. JSON files retain provider metadata. Only the historical series and in-window corporate actions enter the calculations.

The local manifest (`results/tables/asset_manifest.csv`) identifies 33 companies and two separate reference assets. Sector codes follow the February 2025 GICS methodology. The original audit checked the core assignments against the July 24, 2025 constituent snapshot of `datasets/s-and-p-500-companies` at revision `b805436a73144020c699a6e671ef805ba795f51b`. This secondary check cannot authenticate every point-in-time identifier. Provider histories link FB to META and span Linde’s reorganization. Realty Income has a recorded distribution factor associated with the Orion spin-off. The GameStop reference omits separate warrant value.

The [loader](../src/data.py) checks all 35 series against the same US session dates, uses adjusted prices once and compares each log return to $\log(C_t/(C_{t-1}-D_t))$ with tolerance $10^{-6}$ for the original snapshots and $2\times10^{-6}$ for the earlier data. Here $C$ is split-adjusted close and $D$ is cash dividend. The original snapshot action audit (`results/supplementary/audit.csv`) records counts, factors and dates flagged for large moves. The tests verify byte integrity and internal consistency. They cannot establish the accuracy of every vendor quote.

## Temporal extension

The earlier windows use private `data/temporal/{ticker}.csv` snapshots for the same 33 stocks, retrieved with yfinance 1.9.0 using unmodified adjusted closes from February 1, 2017 through November 22, 2019. [SHA-256 checksums](temporal.sha256) identify the exact extracts. Each series contains 709 closes. The final eight log returns overlap the frozen panel. The largest absolute difference was 9.44 × 10⁻⁷, below the 2 × 10⁻⁶ tolerance. We use the first 700 returns and then the original panel, with no cross-source price ratio. A later download may differ from these vintages.
