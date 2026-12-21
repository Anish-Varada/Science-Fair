# Data integrity audit

## Verified against the frozen files

We checked both [input checksums](../data/SHA256SUMS), the column definitions and the [loader](../src/data.py). The USD price column for returns is `adjusted_close_usd` throughout. The [snapshot record](../data/README.md) identifies Yahoo Finance as the source. All rows have strictly increasing, distinct dates within each series and finite positive closing prices. No prices were filled, removed or replaced.

| Series | First close | Last close | Prices | Returns | Split events | Cash dividends |
|:--|:--|:--|--:|--:|--:|--:|
| TSLA pilot | 2020-01-02 | 2025-12-31 | 1,508 | 1,507 | 2 in panel | 0 in panel |
| TSLA | 2020-01-02 | 2026-12-18 | 1,751 | 1,750 | 2 | 0 |
| NVDA | 2020-01-02 | 2026-12-18 | 1,751 | 1,750 | 2 | 28 |
| GME | 2020-01-02 | 2026-12-18 | 1,751 | 1,750 | 1 | 0 |
| ED | 2020-01-02 | 2026-12-18 | 1,751 | 1,750 | 0 | 28 |

All four series shared the same calendar. No differences appeared in a separate weekday and exchange-closure calendar check, including January 9, 2025. The automated checks use the pilot dates through 2025 and explicit 2026 holidays. Pilot and panel Tesla returns matched exactly throughout the overlap.

### Adjustments

Let $A_t$ be adjusted close, $C_t$ the provider’s split-adjusted close and $D_t$ the cash dividend. All 7,000 log returns $\log(A_t/A_{t-1})$ matched $\log A_t-\log A_{t-1}$ to within $10^{-15}$. The largest discrepancy from $\log[C_t/(C_{t-1}-D_t)]$ was zero for TSLA and GME, $5.19\times10^{-7}$ or less for NVDA and $5.85\times10^{-7}$ or less for ED. Dividend and split factors were applied only by the provider. The code uses the action fields to check the prices.

The five split dates and factors agree with issuer announcements. No split produced a mechanical division of the price series.

- Tesla had a [5-for-1 split on August 31, 2020](https://ir.tesla.com/press-release/tesla-announces-five-one-stock-split) and [3-for-1 on August 25, 2022](https://ir.tesla.com/press-release/tesla-announces-three-one-stock-split).
- Nvidia had [4-for-1 on July 20, 2021](https://nvidianews.nvidia.com/news/nvidia-announces-four-for-one-stock-split-pending-stockholder-approval-at-annual-meeting-set-for-june-3) and [10-for-1 on June 10, 2024](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-first-quarter-fiscal-2025).
- GameStop had [4-for-1 on July 22, 2022](https://investor.gamestop.com/news-releases/news-details/2022/GameStop-Announces-Four-for-One-Stock-Split-07-06-2022/default.aspx).

### Chronology and thresholds

Returns use the later trading date. The first return in a new period uses the preceding close. No return belongs to both training and testing within a comparison. Models within each comparison score the identical ordered test dates.

| Experiment | Estimation returns | Test returns | Absolute-return cutoff source |
|:--|:--|:--|:--|
| Tesla pilot | 2020-01-03 to 2024-10-16 (1,205) | 2024-10-17 to 2025-12-31 (302) | Pilot training only |
| Four stocks | 2020-01-03 to 2025-07-30 (1,400) | 2025-07-31 to 2026-12-18 (350) | Each stock’s first 1,400 returns |
| January surge supplement | GME 2020 (252) | January 2021 (19) | 2020 only |
| Three historical fits | 2020–21, 2022–23, 2024–25 (504, 501, 502) | Descriptive comparison | Fixed 2020–23 reference |
| Updating and attribution | 2020–23 or 2020–25 (1,005 or 1,507) | 2026-01-02 to 2026-12-18 (243) | Fixed 2020–23 reference |

Tests check the actual estimation arrays in Phase 3, recompute cutoffs, and match model scores, dates and event counts. Phase 4 reads frozen fits. The final profiles reuse historical samples only. Historical tail comparisons use a common retrospective reference, including when that reference extends beyond a two-year sample. They are descriptive rather than forward predictions. Different phases reuse dates, so agreement across phases does not constitute independent replication.

## Warnings

[GameStop distributed warrants](https://investor.gamestop.com/news-releases/news-details/2025/GameStop-Announces-the-Distribution-of-Warrants-to-Shareholders/default.aspx) in 2025. The cached series omits their separate value. Omitting October 3 from Phase 2 scoring alone moved the average Merton gain from 0.5401 to 0.5427. The main analysis retains the original quote. The January 2021 stress window was selected retrospectively.

## Unresolved issues

The checks establish internal consistency. The original raw provider responses, revisions and every dividend amount cannot be authenticated independently from the saved files. The pilot alone contains no corporate-action fields. We verified its overlap using the panel. The files stay local under the [source’s redistribution restriction](https://help.yahoo.com/kb/SLN2310.html).

## Errors requiring correction

None found in the checked data, return calculations or sample assignments. No original input or result was changed.
