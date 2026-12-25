"""Calibration charts: when a model says "20% risk", do about 20% have heart disease?

Reads the reliability tables and predictions saved by evaluate.py / train.py.

Figures:
  calibration_reliability        predicted risk vs. actual rate in 10 risk bins, raw
                                 scores (light) vs. calibrated (dark), one panel per model
  calibration_risk_distribution  the best model's calibrated risk for people with vs.
                                 without heart disease, and where the cutoff falls

The calibrator is refit here exactly as in evaluate.py (isotonic, fit on the OOF
training predictions, applied to the test set); it is deterministic, so the risks
match the evaluated ones.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.config import load_config
from src.evaluation.calibration import calibrate, fit_calibrator
from src.visualization.eda import wilson_interval
from src.visualization.performance import default_results_dir
from src.visualization.style import (
    AFTER,
    BEFORE,
    CONTEXT,
    INK,
    INK_SECONDARY,
    MODEL_COLORS,
    REFERENCE,
    SURFACE,
    model_label,
    new_figure,
    save_figure,
    set_titles,
)

MIN_BAND_PEOPLE = 50  # risk bands with fewer people are shown hollow (too noisy to trust)
BAND_WIDTH = 0.05     # width of the risk bands in the distribution figure


def load_calibration_inputs(results_dir: str | Path | None = None) -> dict:
    """Read everything the calibration figures need from a results folder."""
    results_dir = Path(results_dir) if results_dir is not None else default_results_dir()
    ev = results_dir / "evaluation"
    table = pd.read_csv(ev / "calibration.csv")
    best = json.loads((ev / "run_info.json").read_text())["best_model_by_cv"]
    return {
        "models": [m for m in MODEL_COLORS if m in set(table["model"])],
        "best": best,
        "table": table,
        "metrics": pd.read_csv(ev / "test_metrics.csv"),
        "thresholds": json.loads((ev / "thresholds.json").read_text())["models"],
        "oof": pd.read_csv(results_dir / "predictions" / f"{best}_oof.csv"),
        "test": pd.read_csv(results_dir / "predictions" / f"{best}_test.csv"),
    }


def _ece(metrics: pd.DataFrame, model: str, scores: str) -> float:
    row = metrics[(metrics["model"] == model) & (metrics["metric"] == "ece")
                  & (metrics["scores"] == scores)]
    return float(row["estimate"].iloc[0])


def plot_reliability(inputs: dict):
    table, metrics, models = inputs["table"], inputs["metrics"], inputs["models"]
    # Two panels per row (one for a single model); 4 models -> 2x2
    ncols = min(len(models), 2)
    nrows = -(-len(models) // ncols)  # ceiling division
    fig, axes = new_figure(nrows, ncols, width=9.5 if ncols == 2 else 5.2,
                           height=0.6 + 4.5 * nrows, sharex=True, sharey=True, squeeze=False)

    for ax, m in zip(axes.flat, models):
        ax.plot([0, 1], [0, 1], color=REFERENCE, lw=1, zorder=1)
        for scores, color, z in [("raw", BEFORE, 2), ("calibrated", AFTER, 3)]:
            t = table[(table["model"] == m) & (table["scores"] == scores)]
            x, n = t["mean_predicted"].to_numpy(), t["count"].to_numpy()
            rate = t["observed_rate"].to_numpy()
            lower, upper = wilson_interval((rate * n).round(), n)
            ax.errorbar(x, rate, yerr=[rate - lower, upper - rate], fmt="none", ecolor=color,
                        elinewidth=1, zorder=z)
            # Bands with few people are noisy: show them hollow and leave them out of the
            # line, so the line follows only the reliable bands
            big = n >= MIN_BAND_PEOPLE
            ax.plot(x[big], rate[big], "-o", color=color, ms=6, mec=SURFACE, mew=1.5, zorder=z)
            ax.plot(x[~big], rate[~big], "o", ms=6, mfc=SURFACE, mec=color, mew=1.5, zorder=z)
        # Raw points sit below the diagonal (lower right), so the note goes upper left
        ax.text(0.03, 0.97, f"Calibration error (ECE)\nraw {_ece(metrics, m, 'raw'):.3f} → "
                f"calibrated {_ece(metrics, m, 'calibrated'):.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK,
                linespacing=1.4)
        ax.set_title(model_label(m))
        ax.set_xlim(0, 1.03)  # room so points at 100% aren't cut off by the edge
        ax.set_ylim(0, 1.03)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax in axes.flat[len(models):]:  # odd number of models: hide the empty panel
        ax.set_visible(False)
    for col in range(ncols):  # x labels on the lowest panel actually shown in each column
        ax = axes.flat[max(i for i in range(len(models)) if i % ncols == col)]
        ax.set_xlabel("Predicted risk (average in bin)")
        ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Actually have heart disease")

    fig.legend(handles=[
        Line2D([], [], color=BEFORE, marker="o", ms=6, mec=SURFACE, label="Raw model score"),
        Line2D([], [], color=AFTER, marker="o", ms=6, mec=SURFACE, label="Calibrated risk"),
        Line2D([], [], ls="", marker="o", ms=6, mfc=SURFACE, mec=INK_SECONDARY, mew=1.5,
               label=f"Band with < {MIN_BAND_PEOPLE} people"),
        Line2D([], [], color=REFERENCE, lw=1, label="Perfect calibration"),
    ], loc="outside lower center", ncols=4 if ncols == 2 else 2)
    set_titles(fig, "Calibration turns inflated scores into accurate risks",
               "Test set, people grouped into 10 bands of predicted risk; each dot compares the "
               "average prediction with the\nactual rate (95% intervals). Raw scores of the "
               "class-weighted models overstate risk; the few people above ~70% are too few to judge.")
    return fig


def plot_risk_distribution(inputs: dict):
    best, test, oof = inputs["best"], inputs["test"], inputs["oof"]
    method = load_config()["evaluation"]["calibration_method"]
    risk = calibrate(fit_calibrator(oof["y_true"], oof["y_prob"], method), test["y_prob"])
    y = test["y_true"].to_numpy().astype(bool)
    cutoff = inputs["thresholds"][best]
    flagged = test["y_prob"].to_numpy() >= cutoff["threshold"]

    # Isotonic calibration outputs a limited set of values (a step function), so narrow
    # bands can come out empty. 5-point bands avoid fake gaps; one band edge sits exactly
    # at the cutoff's risk so the cutoff line falls on a band boundary.
    risk_cut = cutoff["calibrated_risk_at_threshold"]
    first = -np.ceil(risk_cut / BAND_WIDTH)
    bins = risk_cut + BAND_WIDTH * np.arange(first, first + np.ceil(1 / BAND_WIDTH) + 2)
    fig, ax = new_figure(width=9, height=4.6)
    for group, color, label in [(~y, CONTEXT, "No heart disease"), (y, AFTER, "Has heart disease")]:
        weights = np.full(group.sum(), 1 / group.sum())  # share of the group, so sizes compare
        ax.hist(risk[group], bins=bins, weights=weights, histtype="stepfilled", color=color,
                alpha=0.12, zorder=2)
        ax.hist(risk[group], bins=bins, weights=weights, histtype="step", color=color, lw=1.5,
                zorder=3)
        ax.plot([], [], color=color, lw=1.5, label=f"{label} (median risk "
                f"{np.median(risk[group]):.0%})")

    # Shares come from the actual yes/no decisions (raw score >= cutoff). A few people share
    # the cutoff's calibrated value without being flagged (ties in the step function).
    ax.axvline(risk_cut, color=INK_SECONDARY, lw=1, zorder=4)
    ax.annotate(f"Cutoff (≈{risk_cut:.0%} risk): people at or above it are flagged\n"
                f"→ {flagged[y].mean():.0%} of people with heart disease, "
                f"{flagged[~y].mean():.0%} of healthy people",
                (risk_cut, 1), xycoords=("data", "axes fraction"), xytext=(6, -2),
                textcoords="offset points", ha="left", va="top", fontsize=8.5, color=INK,
                linespacing=1.4)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(f"Calibrated risk of heart disease ({model_label(best)})")
    ax.set_ylabel("Share of the group")
    ax.legend(loc="center right")
    set_titles(fig, "People with heart disease get higher risk estimates, but the groups overlap",
               f"{model_label(best)}, test set, {len(y):,} people · each outline shows how its "
               f"group is spread across {BAND_WIDTH:.0%}-point risk bands")
    return fig


def make_calibration_figures(results_dir: str | Path | None = None,
                             out_dir: str | Path | None = None) -> list[Path]:
    """Create and save every calibration figure from a results folder."""
    inputs = load_calibration_inputs(results_dir)
    return [
        save_figure(plot_reliability(inputs), "calibration_reliability", out_dir),
        save_figure(plot_risk_distribution(inputs), "calibration_risk_distribution", out_dir),
    ]


if __name__ == "__main__":
    for path in make_calibration_figures():
        print(f"Saved {path}")
