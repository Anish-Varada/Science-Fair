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

from src.experiment_design import (  # noqa: E402
    GENERATORS,
    event_sequence,
    experiment_seed,
)
from src.fano import fano_curve  # noqa: E402
from src.experiment_config import (  # noqa: E402
    CANDIDATE_CONFIG,
    FROZEN_CONFIG,
    load_parameter_config,
)
from src.fit_hawkes import fit_bernoulli_hawkes  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional legacy seed base; omit to use the collision-proof pilot namespace.",
    )
    parser.add_argument(
        "--parameter-set", choices=("initial", "candidate", "frozen"), default="initial"
    )
    return parser.parse_args()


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


def create_plot(
    path: Path, rows: list[dict[str, object]], *, parameter_set: str
) -> None:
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
    matching_label = "Before" if parameter_set == "initial" else "After"
    fig.suptitle(
        f"Exploratory Hawkes Fits {matching_label} Burstiness Matching",
        fontsize=16,
        y=0.98,
    )
    ax.set_title(
        "20 fresh pilot sequences per generator; not final experimental results",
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

    if args.parameter_set == "initial":
        parameter_config = {name: {} for name, _ in GENERATORS}
    else:
        config_path = CANDIDATE_CONFIG if args.parameter_set == "candidate" else FROZEN_CONFIG
        parameter_config = load_parameter_config(config_path)["generators"]

    rows: list[dict[str, object]] = []
    total = len(GENERATORS) * args.replicates
    completed = 0
    for generator_index, (name, generator) in enumerate(GENERATORS):
        for replicate in range(args.replicates):
            seed = (
                experiment_seed("pilot", generator_index, replicate)
                if args.seed is None
                else args.seed + 100_000 * generator_index + replicate
            )
            simulation = generator(seed=seed, **parameter_config[name])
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
                    "rho_identified": fit.rho_identified,
                    "E60_hat": fit.excitation_mass,
                    "zero_excitation_boundary": fit.zero_excitation_boundary,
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

    suffix = "" if args.parameter_set == "initial" else f"_{args.parameter_set}"
    raw_path = PROJECT_ROOT / "results" / f"exploratory_hawkes_pilot{suffix}.csv"
    summary_path = (
        PROJECT_ROOT / "results" / f"exploratory_hawkes_pilot{suffix}_summary.csv"
    )
    figure_path = (
        PROJECT_ROOT / "figures" / f"exploratory_excitation_by_generator{suffix}.png"
    )
    write_csv(raw_path, rows)
    summary = summarize(rows)
    write_csv(summary_path, summary)
    create_plot(figure_path, rows, parameter_set=args.parameter_set)

    summary_label = (
        "before matching" if args.parameter_set == "initial" else "after matching"
    )
    print(f"\nExploratory summary ({summary_label}; not final)")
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
