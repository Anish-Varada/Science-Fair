#!/usr/bin/env python3
"""Run the prespecified final 100-sequence-per-generator evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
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

from src.evaluation import (  # noqa: E402
    bootstrap_mean_interval,
    fisher_detection_p_value,
    forecast_scores,
    holm_adjust,
    monte_carlo_cutoff,
    monte_carlo_p_value,
    risk_difference_interval,
    wilson_interval,
)
from src.experiment_config import FROZEN_CONFIG, load_parameter_config  # noqa: E402
from src.experiment_design import (  # noqa: E402
    GENERATORS,
    assert_unique_seeds,
    event_sequence,
    experiment_seed,
)
from src.fano import DEFAULT_WINDOWS, fano_curve  # noqa: E402
from src.fit_hawkes import bernoulli_log_likelihood, fit_bernoulli_hawkes  # noqa: E402


COLORS = {
    "Independent": "#64748b",
    "True Hawkes": "#2563eb",
    "GARCH(1,1)": "#f59e0b",
    "Fractional volatility": "#10b981",
    "Two-state HMM": "#a855f7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument(
        "--null-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "independent_null_calibration.csv",
    )
    return parser.parse_args()


def read_null_masses(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    masses = np.array([float(row["E60_hat"]) for row in rows])
    if len(masses) != 999:
        raise ValueError(
            f"The frozen final design requires exactly 999 null values; found {len(masses)}."
        )
    return masses


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_sequences(replicates: int, null_masses: np.ndarray) -> list[dict[str, object]]:
    config = load_parameter_config(FROZEN_CONFIG)
    rows: list[dict[str, object]] = []
    seeds: list[int] = []
    total = len(GENERATORS) * replicates
    completed = 0

    for generator_index, (name, generator) in enumerate(GENERATORS):
        parameters = config["generators"][name]
        for replicate in range(replicates):
            seed = experiment_seed("evaluation", generator_index, replicate)
            seeds.append(seed)
            base_row: dict[str, object] = {
                "generator": name,
                "replicate": replicate + 1,
                "seed": seed,
                "fit_failure": False,
                "failure_reason": "",
            }
            try:
                simulation = generator(seed=seed, **parameters)
                events, threshold, train_size = event_sequence(simulation)
                training = events[:train_size]
                fit = fit_bernoulli_hawkes(training)
                p_mc = monte_carlo_p_value(fit.excitation_mass, null_masses)
                detected = int(p_mc <= 0.05)
                fanos = fano_curve(events)
                hawkes_bs, baseline_bs, skill = forecast_scores(events, fit, train_size)
                constant_probability = float(np.mean(training))
                constant_ll = bernoulli_log_likelihood(
                    training, np.full(len(training), constant_probability)
                )
                likelihood_ratio = max(0.0, 2.0 * (fit.log_likelihood - constant_ll))
                base_row.update(
                    {
                        "threshold": threshold,
                        "training_event_rate": float(np.mean(training)),
                        "test_event_rate": float(np.mean(events[train_size:])),
                        **{f"F{window}": fanos[window] for window in DEFAULT_WINDOWS},
                        "mu_hat": fit.mu,
                        "a_hat": fit.a,
                        "rho_hat": fit.rho if fit.rho_identified else "",
                        "rho_identified": fit.rho_identified,
                        "E60_hat": fit.excitation_mass,
                        "zero_excitation_boundary": fit.zero_excitation_boundary,
                        "log_likelihood": fit.log_likelihood,
                        "likelihood_ratio": likelihood_ratio,
                        "converged": fit.converged,
                        "successful_starts": fit.successful_starts,
                        "attempted_starts": fit.attempted_starts,
                        "optimizer_message": fit.message,
                        "p_MC": p_mc,
                        "detected": detected,
                        "hawkes_brier": hawkes_bs,
                        "baseline_brier": baseline_bs,
                        "brier_difference": hawkes_bs - baseline_bs,
                        "brier_skill": skill,
                    }
                )
            except Exception as error:  # preserve every failed experimental unit
                base_row["fit_failure"] = True
                base_row["failure_reason"] = f"{type(error).__name__}: {error}"
            rows.append(base_row)
            completed += 1
            if completed % 25 == 0 or completed == total:
                print(f"[{completed:4d}/{total}] final evaluation sequences")

    assert_unique_seeds(seeds)
    return rows


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for generator_index, (name, _) in enumerate(GENERATORS):
        group = [row for row in rows if row["generator"] == name]
        successful = [row for row in group if not bool(row["fit_failure"])]
        failures = len(group) - len(successful)
        detections = sum(int(row["detected"]) for row in successful)
        masses = np.array([float(row["E60_hat"]) for row in successful])
        skills = np.array([float(row["brier_skill"]) for row in successful])
        differences = np.array([float(row["brier_difference"]) for row in successful])

        if failures == 0:
            detection_rate = detections / len(group)
            ci_low, ci_high = wilson_interval(detections, len(group))
        else:
            detection_rate = float("nan")
            ci_low = ci_high = float("nan")
        skill_low, skill_high = bootstrap_mean_interval(
            skills, seed=810_000_000 + generator_index
        )
        difference_low, difference_high = bootstrap_mean_interval(
            differences, seed=820_000_000 + generator_index
        )
        summary.append(
            {
                "generator": name,
                "replicates": len(group),
                "successful_fits": len(successful),
                "fit_failures": failures,
                "detections": detections,
                "detection_rate": detection_rate,
                "detection_wilson_low": ci_low,
                "detection_wilson_high": ci_high,
                "detection_rate_lower_failure_bound": detections / len(group),
                "detection_rate_upper_failure_bound": (detections + failures) / len(group),
                "median_E60_hat": float(np.median(masses)),
                "mean_E60_hat": float(np.mean(masses)),
                "E60_q025": float(np.quantile(masses, 0.025)),
                "E60_q975": float(np.quantile(masses, 0.975)),
                "mean_brier_skill": float(np.mean(skills)),
                "mean_brier_skill_bootstrap_low": skill_low,
                "mean_brier_skill_bootstrap_high": skill_high,
                "mean_brier_difference": float(np.mean(differences)),
                "mean_brier_difference_bootstrap_low": difference_low,
                "mean_brier_difference_bootstrap_high": difference_high,
                **{
                    f"mean_F{window}": float(
                        np.mean([float(row[f"F{window}"]) for row in successful])
                    )
                    for window in DEFAULT_WINDOWS
                },
            }
        )
    return summary


def comparisons(summary: list[dict[str, object]]) -> list[dict[str, object]]:
    lookup = {str(row["generator"]): row for row in summary}
    families = {
        "versus_independent": [
            (name, "Independent") for name, _ in GENERATORS if name != "Independent"
        ],
        "specificity_versus_true_hawkes": [
            (name, "True Hawkes")
            for name in ("GARCH(1,1)", "Fractional volatility", "Two-state HMM")
        ],
    }
    output: list[dict[str, object]] = []
    for family, pairs in families.items():
        raw_p_values: list[float] = []
        family_rows: list[dict[str, object]] = []
        for name_a, name_b in pairs:
            a, b = lookup[name_a], lookup[name_b]
            if int(a["fit_failures"]) or int(b["fit_failures"]):
                raise RuntimeError("Pairwise tests require zero total fit failures.")
            detected_a, total_a = int(a["detections"]), int(a["replicates"])
            detected_b, total_b = int(b["detections"]), int(b["replicates"])
            raw_p = fisher_detection_p_value(
                detected_a, total_a, detected_b, total_b
            )
            difference, lower, upper = risk_difference_interval(
                detected_a, total_a, detected_b, total_b
            )
            raw_p_values.append(raw_p)
            family_rows.append(
                {
                    "family": family,
                    "generator_a": name_a,
                    "generator_b": name_b,
                    "detection_rate_a_minus_b": difference,
                    "risk_difference_ci_low": lower,
                    "risk_difference_ci_high": upper,
                    "fisher_exact_p_raw": raw_p,
                }
            )
        adjusted = holm_adjust(raw_p_values)
        for row, adjusted_p in zip(family_rows, adjusted, strict=True):
            row["fisher_exact_p_holm"] = float(adjusted_p)
            output.append(row)
    return output


def grouped_values(rows: list[dict[str, object]], field: str) -> list[list[float]]:
    return [
        [
            float(row[field])
            for row in rows
            if row["generator"] == name
            and not bool(row["fit_failure"])
            and row.get(field, "") != ""
        ]
        for name, _ in GENERATORS
    ]


def style_boxplot(ax, values: list[list[float]]) -> None:
    box = ax.boxplot(values, patch_artist=True, showfliers=False)
    for patch, (name, _) in zip(box["boxes"], GENERATORS, strict=True):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.65)


def create_figures(
    rows: list[dict[str, object]],
    summary: list[dict[str, object]],
    null_masses: np.ndarray,
) -> None:
    labels = ["Independent", "True\nHawkes", "GARCH", "Fractional\nvolatility", "HMM"]
    positions = np.arange(1, len(labels) + 1)
    cutoff = monte_carlo_cutoff(null_masses)
    rng = np.random.default_rng(840_021)

    excitation = grouped_values(rows, "E60_hat")
    fig, ax = plt.subplots(figsize=(10, 6))
    style_boxplot(ax, excitation)
    for position, values, (name, _) in zip(positions, excitation, GENERATORS, strict=True):
        jitter = rng.uniform(-0.11, 0.11, len(values))
        ax.scatter(position + jitter, values, color=COLORS[name], s=20, alpha=0.75)
    ax.axhline(cutoff, color="#b91c1c", linestyle="--", linewidth=2,
               label=f"Null 95% order-statistic cutoff ({cutoff:.3f})")
    ax.set_xticks(positions, labels)
    ax.set_ylabel(r"Fitted excitation $\widehat{E}_{60}$")
    ax.set_title("Final Excitation Estimates by Known Mechanism")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "figures" / "final_excitation_by_generator.png", dpi=200)
    plt.close(fig)

    rates = np.array([float(row["detection_rate"]) for row in summary])
    lower = np.array([float(row["detection_wilson_low"]) for row in summary])
    upper = np.array([float(row["detection_wilson_high"]) for row in summary])
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.bar(positions, rates, color=[COLORS[name] for name, _ in GENERATORS], alpha=0.78)
    ax.errorbar(positions, rates, yerr=np.vstack((rates - lower, upper - rates)),
                fmt="none", color="black", capsize=5)
    ax.axhline(0.05, color="#b91c1c", linestyle="--", label="Nominal 5% null level")
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Significant apparent-excitation rate")
    ax.set_title("Detection, Power, and Misidentification Rates")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "figures" / "final_detection_rates.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, _ in GENERATORS:
        group = [row for row in rows if row["generator"] == name and not row["fit_failure"]]
        matrix = np.array([[float(row[f"F{w}"]) for w in DEFAULT_WINDOWS] for row in group])
        mean = np.mean(matrix, axis=0)
        low, high = np.quantile(matrix, [0.025, 0.975], axis=0)
        ax.plot(DEFAULT_WINDOWS, mean, marker="o", linewidth=2, color=COLORS[name], label=name)
        ax.fill_between(DEFAULT_WINDOWS, low, high, color=COLORS[name], alpha=0.10)
    ax.axhline(0.95, color="black", linestyle=":", label="Independent population benchmark")
    ax.set_xscale("log", base=2)
    ax.set_xticks(DEFAULT_WINDOWS, [str(w) for w in DEFAULT_WINDOWS])
    ax.set_xlabel("Window width w (days)")
    ax.set_ylabel("Fano factor F(w)")
    ax.set_title("Multi-Scale Event Clustering")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "figures" / "final_fano_curves.png", dpi=200)
    plt.close(fig)

    skills = grouped_values(rows, "brier_skill")
    fig, ax = plt.subplots(figsize=(10, 6))
    style_boxplot(ax, skills)
    ax.axhline(0.0, color="#b91c1c", linestyle="--", label="Constant-rate baseline")
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Out-of-sample Brier skill")
    ax.set_title("Does Hawkes Improve Probability Forecasts?")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "figures" / "final_brier_skill.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, _ in GENERATORS:
        group = [row for row in rows if row["generator"] == name and not row["fit_failure"]]
        ax.scatter(
            [float(row["E60_hat"]) for row in group],
            [float(row["brier_skill"]) for row in group],
            color=COLORS[name], alpha=0.7, s=28, label=name,
        )
    ax.axvline(cutoff, color="#b91c1c", linestyle="--", linewidth=1.5)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.5)
    ax.set_xlabel(r"Fitted apparent excitation $\widehat{E}_{60}$")
    ax.set_ylabel("Out-of-sample Brier skill")
    ax.set_title("Apparent Excitation Versus Forecasting Usefulness")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "figures" / "final_excitation_vs_brier_skill.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.replicates <= 1:
        raise ValueError("--replicates must exceed one; the frozen design uses 100.")
    null_masses = read_null_masses(args.null_path)
    rows = run_sequences(args.replicates, null_masses)
    summary = summarize(rows)
    pairwise = comparisons(summary)

    raw_path = PROJECT_ROOT / "results" / "final_evaluation.csv"
    summary_path = PROJECT_ROOT / "results" / "final_evaluation_summary.csv"
    comparison_path = PROJECT_ROOT / "results" / "final_detection_comparisons.csv"
    report_path = PROJECT_ROOT / "results" / "final_evaluation_report.json"
    write_csv(raw_path, rows)
    write_csv(summary_path, summary)
    write_csv(comparison_path, pairwise)
    create_figures(rows, summary, null_masses)

    report = {
        "status": "final_prespecified_evaluation" if args.replicates == 100 else "development_run",
        "replicates_per_generator": args.replicates,
        "null_replicates": len(null_masses),
        "seed_namespace": "evaluation",
        "null_plot_cutoff": monte_carlo_cutoff(null_masses),
        "primary_decision": "p_MC=(1+count(null>=E60_hat))/1000 <= 0.05",
        "summary": summary,
        "comparisons": pairwise,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    print("\nFinal summary")
    for row in summary:
        print(
            f"{str(row['generator']):23s} "
            f"detect={float(row['detection_rate']):.3f} "
            f"[{float(row['detection_wilson_low']):.3f}, "
            f"{float(row['detection_wilson_high']):.3f}]  "
            f"median E60={float(row['median_E60_hat']):.3f}  "
            f"mean skill={float(row['mean_brier_skill']):.4f}"
        )
    print(f"\nRaw results: {raw_path}")
    print(f"Summary:     {summary_path}")
    print(f"Comparisons: {comparison_path}")
    print(f"Report:      {report_path}")
    print(f"Figures:     {PROJECT_ROOT / 'figures'}")


if __name__ == "__main__":
    main()
