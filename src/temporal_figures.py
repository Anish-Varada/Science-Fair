"""Reconstruct the temporal fits and render standalone slide figures."""
import csv

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src import temporal_robustness as study
from src import gbm, merton
from src.decomposition import advantage, classify, crossings
from src.evaluation import fitted, read
from src.magnitude import SIZES, magnitude_codes
from src.visualization import plt

OUT = study.OUT / "slides"
PERIODS = study.PERIODS
COLORS = ("#205C99", "#ED912E", "#912636")
DATES = ("Aug 2022 – Jan 2024", "Jan 2024 – Jun 2025", "Jun 2025 – Oct 2026")


def load_scores():
    with (study.OUT / "scores.csv").open() as file:
        return {(r["period"], r["band"]): r for r in csv.DictReader(file) if r["block_days"] == "5"}


def reconstruct(scores):
    dates, series, _ = study.panel()
    base = study.base_dates()
    calendar = np.r_[base, dates[:8]]
    full_dates = np.r_[base[1:], dates]
    full = {s: np.r_[study.history(s, calendar, series[s]), series[s]] for s in study.CORE}
    results, audit = {}, []
    for i, period in enumerate(PERIODS):
        start = i * study.TEST
        end = start + study.TRAIN + study.TEST
        window = full_dates[start:end]
        ref = scores[period, "overall"]
        assert_array_equal(window[[0, study.TRAIN-1, study.TRAIN, -1]].astype(str),
                           [ref[k] for k in ("train_start", "train_end", "test_start", "test_end")])
        samples = {s: study.split_returns(x[start:end]) for s, x in full.items()}
        models = fitted({s: x[0] for s, x in samples.items()}) if period == "Primary" else {}
        counts = np.zeros((4, 3), dtype=int)
        totals = np.zeros(4)
        for s, (train, test, _) in samples.items():
            g, m = models[s][:2] if s in models else (gbm.fit(train), merton.fit(train)[0])
            roots, pattern = crossings(g, m, 2.0)
            if pattern != "MGMGM" or len(roots) != 4 or not roots[1] < 0 < roots[2]:
                raise ValueError(f"{period} {s}: unexpected crossing structure {pattern} {roots}")
            d = advantage(test, g, m)
            regions = classify(test, roots, d)
            bands = magnitude_codes(train, test)
            np.add.at(counts, (bands, regions), 1)
            np.add.at(totals, bands, d)
            audit.append(dict(period=period, stock=s, pattern=pattern,
                              **{f"c{j}_pct": 100*r for j, r in enumerate(roots, 1)}))
        for j, band in enumerate(SIZES):
            ref = scores[period, band]
            assert counts[j].sum() == int(ref["count"])
            assert_allclose(totals[j], float(ref["total_llr"]), atol=1e-8, rtol=0)
        assert_allclose(totals.sum(), float(scores[period, "overall"]["total_llr"]), atol=1e-8)
        results[period] = counts, totals
        print(period, counts.tolist(), flush=True)
    original = [r for r in read("tables/magnitude_regions") if r["group"] == "All"]
    assert_array_equal(results["Primary"][0], np.array([int(r["count"]) for r in original]).reshape(4, 3))
    results["Pooled"] = tuple(sum(items) for items in zip(*results.values(), strict=True))
    return results, audit


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)



def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=400, facecolor="white")
    plt.close(fig)


def estimates(scores, band):
    rows = [scores[p, band] for p in PERIODS]
    return np.array([[float(r[k]) for k in ("daily", "low", "high")] for r in rows]).T


def overall(scores):
    fig, ax = plt.subplots(figsize=(8, 3.15))
    fig.subplots_adjust(left=.145, right=.97, bottom=.23, top=.83)
    ax.axvline(0, color="black", lw=1)
    y, low, high = estimates(scores, "overall")
    for i, color in enumerate(COLORS):
        ax.errorbar(y[i], i, xerr=[[y[i]-low[i]], [high[i]-y[i]]], fmt="o",
                    color=color, capsize=4, lw=2, markersize=7)
        ax.annotate(f"{y[i]:+.4f}", (y[i], i), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=12)
    ax.set_yticks(range(3), [date.replace(" – ", " –\n") for date in DATES])
    ax.set_ylim(2.45, -.55)
    ax.set_xlim(-.01, .17)
    ax.set_xticks(np.arange(0, .17, .04))
    ax.set_title("Overall log-score gain (Merton minus GBM)", fontsize=15, pad=10)
    ax.set_xlabel("Gain per stock-day (95% bootstrap intervals)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "01_overall")


def grouped(scores):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    fig.subplots_adjust(left=.13, right=.98, top=.79, bottom=.16)
    fig.suptitle("Contribution by return magnitude (Merton minus GBM)", fontsize=15, y=.975)
    for i, (date, color) in enumerate(zip(DATES, COLORS, strict=True)):
        y, low, high = np.array([estimates(scores, band)[:, i] for band in SIZES]).T
        ax.bar(np.arange(4)+(i-1)*.24, y, .24, color=color, label=date,
               yerr=[y-low, high-y], capsize=3, error_kw={"lw": 1.2})
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(4), [b.title() for b in SIZES])
    ax.set_ylabel("Contribution per stock-day", fontsize=12)
    ax.set_xlabel("Return magnitude (95% bootstrap intervals)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=3, frameon=False,
              fontsize=10.5, handlelength=1.1, columnspacing=1.3, handletextpad=.5)
    save(fig, "02_magnitude")


def regions(period, counts, totals):
    n = counts.sum(axis=1)
    shares = 100*counts/n[:, None]
    assert_allclose(shares.sum(axis=1), 100)
    fig, ax = plt.subplots(figsize=(9, 5.65))
    fig.subplots_adjust(left=.13, right=.98, bottom=.295, top=.8)
    label = DATES[PERIODS.index(period)] if period != "Pooled" else "All three periods"
    fig.suptitle(f"Density Regions by Return Size · {label}", fontsize=16, y=.975)
    bottom = np.zeros(4)
    for name, color, values in zip(("Center", "Shoulders", "Far tails"), COLORS, shares.T, strict=True):
        ax.bar(range(4), values, bottom=bottom, width=.68, color=color, label=name)
        for j, v in enumerate(values):
            if v == 0:
                continue
            txt = "100%" if v == 100 else f"{v:.1f}%"
            if v < 5:
                ax.annotate(txt, (j, 100), xytext=(0, 3), textcoords="offset points",
                            fontsize=11, ha="center", color="#8A4400")
            else:
                ax.text(j, bottom[j]+v/2, txt, ha="center", va="center", fontsize=14,
                        color="#181818" if name == "Shoulders" else "white")
        bottom += values
    ax.set_xticks(range(4), [b.title() for b in SIZES])
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20), [f"{k}%" for k in range(0, 101, 20)])
    ax.set_ylabel("Percentage of test returns in each region", fontsize=11.5, labelpad=9)
    ax.tick_params(length=0, labelsize=12, pad=7)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.07), ncol=3, frameon=False,
              fontsize=12, handlelength=1.15, handletextpad=.45)
    for j, (count, total) in enumerate(zip(n, totals, strict=True)):
        labels = (f"n = {count:,}", f"Mean LLR  {total/count:+.4f}", f"Total LLR  {total:+,.2f}")
        for y, txt in zip((.19, .132, .074), labels, strict=True):
            ax.text(j, (y-.295)/.505, txt.replace("-", "−"), transform=ax.get_xaxis_transform(),
                    ha="center", va="center", fontsize=11.5, color="#18232d")
    fig.canvas.draw()
    for text in fig.findobj(plt.Text):
        box = text.get_window_extent()
        if text.get_visible() and text.get_text() and not (0 <= box.x0 and box.x1 <= fig.bbox.width
                                                           and 0 <= box.y0 and box.y1 <= fig.bbox.height):
            raise ValueError(f"Clipped label {text.get_text()}")
    save(fig, "03_regions_" + period.lower().replace(" ", "_"))
    for i, band in enumerate(SIZES):
        yield dict(period=period, band=band, count=n[i], mean_llr=totals[i]/n[i], total_llr=totals[i],
                   **dict(zip(("center", "shoulders", "far_tails"), counts[i], strict=True)),
                   **dict(zip(("center_pct", "shoulders_pct", "far_tails_pct"), shares[i], strict=True)))


def main():
    scores = load_scores()
    results, audit = reconstruct(scores)
    OUT.mkdir(parents=True, exist_ok=True)
    overall(scores)
    grouped(scores)
    rows = [r for period, data in results.items() for r in regions(period, *data)]
    write_csv("region_summary.csv", rows)
    write_csv("crossings.csv", audit)


if __name__ == "__main__":
    main()
