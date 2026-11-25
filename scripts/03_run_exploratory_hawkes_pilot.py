#!/usr/bin/env python3
"""Fit Hawkes to 20 preliminary replicates from each generator.

These are exploratory results before burstiness matching and null calibration.
They must not be reported as the final experiment.
"""

from __future__ import annotations

import argparse
import csv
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
from src.fano import fano_curve  # noqa: E402
from src.fit_hawkes import fit_bernoulli_hawkes  # noqa: E402


GENERATORS = (
    ("Independent", simulate_independent_normal_returns),
    ("True Hawkes", simulate_bernoulli_hawkes),
    ("GARCH(1,1)", simulate_garch11),
    ("Fractional volatility", simulate_fractional_volatility),
    ("Two-state HMM", simulate_two_state_hmm),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20_261_125)
    return parser.parse_args()


def event_sequence(simulation) -> tuple[np.ndarray, float, int]:
    if simulation.events is not None:
        events = simulation.events
        train_size = int(0.75 * len(events))
        return events, float("nan"), train_size
    converted = threshold_absolute_returns(simulation.returns)
    return converted.events, converted.threshold, converted.train_size


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for name, _ in GENERATORS:
        selected = [row for row in rows if row["generator"] == name]
        masses = np.array([float(row["E60_hat"]) for row in selected])
        fanos = np.array([float(row["F20"]) for row in selected])
        summary.append(
            {
                "generator": name,
                "replicates": len(selected),
                "successful_fits": sum(bool(row["converged"]) for row in selected),
                "median_E60_hat": float(np.median(masses)),
                "mean_E60_hat": float(np.mean(masses)),
                "E60_q025": float(np.quantile(masses, 0.025)),
                "E60_q975": float(np.quantile(masses, 0.975)),
                "mean_F20": float(np.mean(fanos)),
            }
        )
    return summary


def create_plot(path: Path, rows: list[dict[str, object]]) -> None:
    values = [
        [float(row["E60_hat"]) for row in rows if row["generator"] == name]
        for name, _ in GENERATORS
    ]
    labels = ["Independent", "True\nHawkes", "GARCH", "Fractional\nvolatility", "HMM"]
    colors = ["#64748b", "#2563eb", "#f59e0b", "#10b981", "#a855f7"]

    fig, ax = plt.subplots(figsize=(10, 6))
    box = ax.boxplot(values, tick_labels=labels, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    rng = np.random.default_rng(84_021)
    for position, (group, color) in enumerate(zip(values, colors, strict=True), start=1):
        jitter = rng.uniform(-0.10, 0.10, len(group))
        ax.scatter(position + jitter, group, color=color, edgecolor="white", s=35, zorder=3)

    ax.set_ylabel(r"Fitted finite excitation mass $\widehat{E}_{60}$")
    ax.set_xlabel("Known data-generating mechanism")
    fig.suptitle(
        "Exploratory Hawkes Fits Before Burstiness Matching",
        fontsize=16,
        y=0.98,
    )
    ax.set_title(
        "20 pilot sequences per generator; not final experimental results",
        fontsize=10,
        color="#475569",
        pad=12,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(bottom=0.0)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.replicates <= 0:
        raise ValueError("--replicates must be positive.")

    rows: list[dict[str, object]] = []
    total = len(GENERATORS) * args.replicates
    completed = 0
    for generator_index, (name, generator) in enumerate(GENERATORS):
        for replicate in range(args.replicates):
            seed = args.seed + 10_000 * generator_index + replicate
            simulation = generator(seed=seed)
            events, threshold, train_size = event_sequence(simulation)
            training = events[:train_size]
            test = events[train_size:]
            fit = fit_bernoulli_hawkes(training)
            fanos = fano_curve(events)
            rows.append(
                {
                    "generator": name,
                    "replicate": replicate + 1,
                    "seed": seed,
                    "threshold": threshold,
                    "training_event_rate": float(np.mean(training)),
                    "test_event_rate": float(np.mean(test)),
                    "F5": fanos[5],
                    "F10": fanos[10],
                    "F20": fanos[20],
                    "F40": fanos[40],
                    "F80": fanos[80],
                    "mu_hat": fit.mu,
                    "a_hat": fit.a,
                    "rho_hat": fit.rho,
                    "E60_hat": fit.excitation_mass,
                    "log_likelihood": fit.log_likelihood,
                    "converged": fit.converged,
                    "successful_starts": fit.successful_starts,
                    "attempted_starts": fit.attempted_starts,
                    "iterations": fit.iterations,
                    "optimizer_message": fit.message,
                }
            )
            completed += 1
            print(f"[{completed:3d}/{total}] {name}, replicate {replicate + 1}")

    raw_path = PROJECT_ROOT / "results" / "exploratory_hawkes_pilot.csv"
    summary_path = PROJECT_ROOT / "results" / "exploratory_hawkes_pilot_summary.csv"
    figure_path = PROJECT_ROOT / "figures" / "exploratory_excitation_by_generator.png"
    write_csv(raw_path, rows)
    summary = summarize(rows)
    write_csv(summary_path, summary)
    create_plot(figure_path, rows)

    print("\nExploratory summary (not matched; not final)")
    for row in summary:
        print(
            f"{row['generator']:23s} "
            f"fits={row['successful_fits']:2d}/{row['replicates']:2d}  "
            f"median E60={row['median_E60_hat']:.3f}  "
            f"mean F20={row['mean_F20']:.3f}"
        )
    print(f"\nRaw results: {raw_path}")
    print(f"Summary:     {summary_path}")
    print(f"Figure:      {figure_path}")


if __name__ == "__main__":
    main()
