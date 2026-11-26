#!/usr/bin/env python3
"""Build the frozen 999-sequence independent null for E60_hat."""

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

from src import fit_bernoulli_hawkes, threshold_absolute_returns  # noqa: E402
from src.evaluation import monte_carlo_cutoff  # noqa: E402
from src.experiment_design import experiment_seed  # noqa: E402
from src.simulate_brownian import simulate_independent_normal_returns  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=999)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_figure(path: Path, masses: np.ndarray, cutoff: float) -> None:
    fig, (ax_hist, ax_ecdf) = plt.subplots(1, 2, figsize=(12, 5.2))
    ax_hist.hist(masses, bins=35, color="#64748b", edgecolor="white", alpha=0.9)
    ax_hist.axvline(cutoff, color="#b91c1c", linewidth=2, linestyle="--")
    ax_hist.set_xlabel(r"Null fitted excitation $\widehat{E}_{60}$")
    ax_hist.set_ylabel("Number of independent sequences")
    ax_hist.set_title("Independent-null distribution")
    ax_hist.grid(axis="y", alpha=0.2)

    ordered = np.sort(masses)
    cumulative = np.arange(1, len(ordered) + 1) / len(ordered)
    ax_ecdf.step(ordered, cumulative, where="post", color="#2563eb", linewidth=2)
    ax_ecdf.axhline(0.95, color="#b91c1c", linewidth=1.5, linestyle="--")
    ax_ecdf.axvline(cutoff, color="#b91c1c", linewidth=2, linestyle="--")
    ax_ecdf.set_xlabel(r"Null fitted excitation $\widehat{E}_{60}$")
    ax_ecdf.set_ylabel("Empirical cumulative probability")
    ax_ecdf.set_title("Null empirical CDF")
    ax_ecdf.grid(alpha=0.2)

    fig.suptitle(
        f"Monte Carlo Null Calibration (B={len(masses)}; plotted 95% cutoff={cutoff:.3f})",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.replicates < 19:
        raise ValueError("Use at least 19 null replicates; the frozen design uses 999.")

    rows: list[dict[str, object]] = []
    for replicate in range(args.replicates):
        seed = experiment_seed("null", 0, replicate)
        simulation = simulate_independent_normal_returns(seed=seed)
        converted = threshold_absolute_returns(simulation.returns)
        fit = fit_bernoulli_hawkes(converted.train_events)
        rows.append(
            {
                "replicate": replicate + 1,
                "seed": seed,
                "threshold": converted.threshold,
                "training_event_rate": float(np.mean(converted.train_events)),
                "mu_hat": fit.mu,
                "a_hat": fit.a,
                "rho_hat": fit.rho if fit.rho_identified else "",
                "rho_identified": fit.rho_identified,
                "E60_hat": fit.excitation_mass,
                "zero_excitation_boundary": fit.zero_excitation_boundary,
                "log_likelihood": fit.log_likelihood,
                "converged": fit.converged,
                "successful_starts": fit.successful_starts,
                "attempted_starts": fit.attempted_starts,
                "optimizer_message": fit.message,
            }
        )
        if (replicate + 1) % 50 == 0 or replicate + 1 == args.replicates:
            print(f"[{replicate + 1:4d}/{args.replicates}] independent null fits")

    masses = np.array([float(row["E60_hat"]) for row in rows])
    cutoff = monte_carlo_cutoff(masses)
    raw_path = PROJECT_ROOT / "results" / "independent_null_calibration.csv"
    report_path = PROJECT_ROOT / "results" / "independent_null_calibration_report.json"
    figure_path = PROJECT_ROOT / "figures" / "independent_null_calibration.png"
    write_csv(raw_path, rows)
    report = {
        "status": "frozen_null_reference" if args.replicates == 999 else "development_run",
        "replicates": args.replicates,
        "seed_namespace": "null",
        "minimum": float(np.min(masses)),
        "median": float(np.median(masses)),
        "mean": float(np.mean(masses)),
        "order_statistic_95_percent_cutoff_for_plotting": cutoff,
        "zero_excitation_boundary_count": int(
            sum(bool(row["zero_excitation_boundary"]) for row in rows)
        ),
        "converged_count": int(sum(bool(row["converged"]) for row in rows)),
        "decision_rule": "Use exact p_MC=(1+count(null>=observed))/(B+1); p_MC<=0.05.",
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    create_figure(figure_path, masses, cutoff)
    print(f"\nNull median E60: {np.median(masses):.4f}")
    print(f"Plotted 95% order-statistic cutoff: {cutoff:.4f}")
    print(f"Raw results: {raw_path}")
    print(f"Report:      {report_path}")
    print(f"Figure:      {figure_path}")


if __name__ == "__main__":
    main()
