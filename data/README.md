# Frozen inputs

The analyses require the two original, locally held CSV files listed in [SHA256SUMS](SHA256SUMS). The [Yahoo Finance redistribution policy](https://help.yahoo.com/kb/SLN2310.html) prohibits sharing the underlying quotes. A clone supplies the code, aggregate results and figures. Full offline reproduction also requires an authorized copy of each exact snapshot. Keep the files unmodified, including line endings, in this directory. The program refuses mismatched inputs and never refreshes data.

| File | Fields in order | Coverage |
|:--|:--|:--|
| `TSLA.csv` | `date,adjusted_close_usd` | 1,508 Tesla closes, January 2, 2020–December 31, 2025 |
| `daily.csv` | `ticker,date,adjusted_close_usd,split_adjusted_close_usd,cash_dividend_usd,split_factor` | 1,751 closes per stock through December 18, 2026 |

The contemporaneous project notes record Yahoo Finance chart data retrieved December 19, 2026. Session dates use the US trading date. The adjusted-close field came from `indicators.adjclose[0].adjclose`. Missing corporate actions use zero cash dividend and a split factor of one. No provider JSON responses or independent attestations were retained.

The original queries used the Yahoo chart endpoint `/v8/finance/chart/{ticker}` with daily frequency, dividends, splits and adjusted close enabled. Both used Unix start 1577836800 and exclusive ends 1767225600 for the Tesla pilot and 1797638400 for the four-stock panel. A new query could give revised values. See the [integrity audit](../docs/data_audit.md) for checks and caveats.

The daily return and attribution file `results/phase4_daily.csv` is also local. Phase 4 recreates it inside each reproduction run. Earlier reports retain their original local file links.
