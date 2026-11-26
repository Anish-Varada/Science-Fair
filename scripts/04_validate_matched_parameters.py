#!/usr/bin/env python3
"""Validate candidate generator matching without fitting Hawkes.

Selection uses only the prespecified event-rate and F(20) criteria. The script
does not inspect fitted excitation, which prevents choosing settings based on
the desired scientific outcome.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MPL_CACHE = PROJECT_ROOT / "tmp" / "matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / "tmp" / "cache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import (  # noqa: E402
    simulate_bernoulli_hawkes,
    simulate_fractional_volatility,
    simulate_garch11,
    simulate_independent_normal_returns,
    simulate_two_state_hmm,
    threshold_absolute_returns,
)
from src.experiment_config import CANDIDATE_CONFIG, load_parameter_config  # noqa: E402
from src.fano import fano_curve  # noqa: E402


GENERATORS = (
    ("Independent", simulate_independent_normal_returns),
    ("True Hawkes", simulate_bernoulli_hawkes),
    ("GARCH(1,1)", simulate_garch11),
    ("Fractional volatility", simulate_fractional_volatility),
    ("Two-state HMM", simulate_two_state_hmm),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--seed", type=int, default=202_611_250)
    parser.add_argument("--config", type=Path, default=CANDIDATE_CONFIG)
    return parser.parse_args()


def events_from_simulation(simulation) -> np.ndarray:
    if simulation.events is not None:
        return simulation.events
    return threshold_absolute_returns(simulation.returns).events


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    rows: list[dict[str, object]], config: dict
) -> list[dict[str, object]]:
    target_values = np.array(
        [float(row["F20"]) for row in rows if row["generator"] == "True Hawkes"]
    )
    target = float(np.mean(target_values))
    rate_low, rate_high = config["matching_rule"]["acceptable_mean_event_rate"]
    maximum_difference = config["matching_rule"]["maximum_relative_difference"]

    summary: list[dict[str, object]] = []
    for name, _ in GENERATORS:
        selected = [row for row in rows if row["generator"] == name]
        rates = np.array([float(row["event_rate"]) for row in selected])
        fanos = np.array([float(row["F20"]) for row in selected])
        mean_fano = float(np.mean(fanos))
        fano_se = float(np.std(fanos, ddof=1) / np.sqrt(len(fanos)))
        relative_difference = abs(mean_fano - target) / target
        rate_pass = bool(rate_low <= float(np.mean(rates)) <= rate_high)
        fano_pass = name == "Independent" or relative_difference <= maximum_difference
        summary.append(
            {
                "generator": name,
                "replicates": len(selected),
                "mean_event_rate": float(np.mean(rates)),
                "event_rate_sd": float(np.std(rates, ddof=1)),
                "mean_F20": mean_fano,
                "F20_sd": float(np.std(fanos, ddof=1)),
                "F20_mean_ci_low": mean_fano - 1.96 * fano_se,
                "F20_mean_ci_high": mean_fano + 1.96 * fano_se,
                "relative_F20_difference_from_hawkes": relative_difference,
                "event_rate_pass": rate_pass,
                "F20_pass": fano_pass,
                "overall_pass": rate_pass and fano_pass,
            }
        )
    return summary


def create_plot(path: Path, summary: list[dict[str, object]]) -> None:
    labels = ["Independent", "True\nHawkes", "GARCH", "Fractional\nvolatility", "HMM"]
    colors = ["#64748b", "#2563eb", "#f59e0b", "#10b981", "#a855f7"]
    positions = np.arange(len(summary))
    fano_means = np.array([float(row["mean_F20"]) for row in summary])
    fano_errors = np.array(
        [
            [
                float(row["mean_F20"]) - float(row["F20_mean_ci_low"]),
                float(row["F20_mean_ci_high"]) - float(row["mean_F20"]),
            ]
            for row in summary
        ]
    ).T
    event_rates = np.array([float(row["mean_event_rate"]) for row in summary])
    target = float(summary[1]["mean_F20"])

    fig, (ax_fano, ax_rate) = plt.subplots(1, 2, figsize=(12, 5.5))
    ax_fano.bar(positions, fano_means, color=colors, alpha=0.75)
    ax_fano.errorbar(
        positions, fano_means, yerr=fano_errors, fmt="none", color="black", capsize=4
    )
    ax_fano.axhline(target, color="#1d4ed8", linestyle="--", linewidth=1.5)
    ax_fano.axhspan(0.9 * target, 1.1 * target, color="#bfdbfe", alpha=0.35)
    ax_fano.set_xticks(positions, labels)
    ax_fano.set_ylabel("Mean F(20)")
    ax_fano.set_title("20-day burstiness matching")
    ax_fano.grid(axis="y", alpha=0.25)

    ax_rate.bar(positions, 100.0 * event_rates, color=colors, alpha=0.75)
    ax_rate.axhspan(4.5, 5.5, color="#bbf7d0", alpha=0.4)
    ax_rate.axhline(5.0, color="#15803d", linestyle="--", linewidth=1.5)
    ax_rate.set_xticks(positions, labels)
    ax_rate.set_ylabel("Mean event rate (%)")
    ax_rate.set_title("Event-rate matching")
    ax_rate.grid(axis="y", alpha=0.25)

    fig.suptitle("Candidate Generator Matching Validation", fontsize=16)
    fig.text(
        0.5,
        0.91,
        "100 calibration sequences per generator; separate from final experiment",
        ha="center",
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.replicates <= 1:
        raise ValueError("--replicates must be greater than one.")
    config = load_parameter_config(args.config)
    rows: list[dict[str, object]] = []

    total = len(GENERATORS) * args.replicates
    completed = 0
    for generator_index, (name, generator) in enumerate(GENERATORS):
        parameters = config["generators"][name]
        for replicate in range(args.replicates):
            seed = args.seed + generator_index * 100_000 + replicate
            simulation = generator(seed=seed, **parameters)
            events = events_from_simulation(simulation)
            fanos = fano_curve(events)
            rows.append(
                {
                    "generator": name,
                    "replicate": replicate + 1,
                    "seed": seed,
                    "event_rate": float(np.mean(events)),
                    "F5": fanos[5],
                    "F10": fanos[10],
                    "F20": fanos[20],
                    "F40": fanos[40],
                    "F80": fanos[80],
                }
            )
            completed += 1
            if completed % 25 == 0 or completed == total:
                print(f"[{completed:3d}/{total}] calibration sequences generated")

    summary = summarize(rows, config)
    raw_path = PROJECT_ROOT / "results" / "matched_parameter_calibration.csv"
    summary_path = PROJECT_ROOT / "results" / "matched_parameter_calibration_summary.csv"
    figure_path = PROJECT_ROOT / "figures" / "matched_parameter_validation.png"
    write_csv(raw_path, rows)
    write_csv(summary_path, summary)
    create_plot(figure_path, summary)

    passed = all(bool(row["overall_pass"]) for row in summary)
    report = {
        "candidate_config": str(args.config.relative_to(PROJECT_ROOT)),
        "replicates_per_generator": args.replicates,
        "calibration_seed_base": args.seed,
        "all_matching_rules_passed": passed,
        "summary": summary,
    }
    report_path = PROJECT_ROOT / "results" / "matched_parameter_calibration_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    print("\nMatching summary")
    for row in summary:
        print(
            f"{row['generator']:23s} rate={row['mean_event_rate']:.4f}  "
            f"F20={row['mean_F20']:.3f}  "
            f"difference={100*row['relative_F20_difference_from_hawkes']:.1f}%  "
            f"pass={row['overall_pass']}"
        )
    print(f"\nAll rules passed: {passed}")
    print(f"Raw results: {raw_path}")
    print(f"Summary:     {summary_path}")
    print(f"Report:      {report_path}")
    print(f"Figure:      {figure_path}")

    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
