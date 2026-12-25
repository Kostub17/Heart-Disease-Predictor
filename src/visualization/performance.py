"""Model performance charts on the test set.

Reads files written by train.py and evaluate.py; computes nothing that changes a
model or a cutoff.

Figures:
  performance_roc_pr            ROC and precision-recall curves for every model
  performance_model_comparison  test scores with 95% intervals, CV scores, and paired
                                differences vs. the best model
  performance_tradeoff          share flagged and precision when the cutoff targets
                                70 / 80 / 90 / 95% sensitivity

The four models' curves nearly coincide (ROC-AUC 0.824-0.837), so curves are identified
by the legend (with each model's score) rather than by labels on the lines, and the
differences are shown where they are readable: the comparison figure.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import PROJECT_ROOT, load_config
from src.visualization.style import (
    AXIS,
    INK,
    INK_SECONDARY,
    MODEL_COLORS,
    REFERENCE,
    SURFACE,
    model_color,
    model_label,
    new_figure,
    save_figure,
    set_titles,
)

OTHER_MODELS = AXIS  # light gray for the "other models" context lines


def default_results_dir() -> Path:
    return PROJECT_ROOT / load_config()["output"]["results_dir"]


def load_performance_inputs(results_dir: str | Path | None = None) -> dict:
    """Read everything the performance figures need from a results folder."""
    results_dir = Path(results_dir) if results_dir is not None else default_results_dir()
    ev = results_dir / "evaluation"
    metrics = pd.read_csv(ev / "test_metrics.csv")
    models = [m for m in MODEL_COLORS if m in set(metrics["model"])]  # fixed color order
    return {
        "models": models,
        "best": json.loads((ev / "run_info.json").read_text())["best_model_by_cv"],
        "metrics": metrics,
        "comparisons": pd.read_csv(ev / "comparisons.csv"),
        "operating_points": pd.read_csv(ev / "operating_points.csv"),
        "thresholds": json.loads((ev / "thresholds.json").read_text())["models"],
        "summary": pd.read_csv(results_dir / "summary.csv"),
        "predictions": {m: pd.read_csv(results_dir / "predictions" / f"{m}_test.csv")
                        for m in models},
    }


def _metric(metrics: pd.DataFrame, model: str, metric: str, scores: str = "raw") -> pd.Series:
    row = metrics[(metrics["model"] == model) & (metrics["metric"] == metric)
                  & (metrics["scores"] == scores)]
    return row.iloc[0]


def _interval_text(r) -> str:
    return f"{r['estimate']:.3f} [{r['lower']:.3f}, {r['upper']:.3f}]"


def plot_roc_pr(inputs: dict):
    models, best, metrics = inputs["models"], inputs["best"], inputs["metrics"]
    preds = inputs["predictions"]
    y_best = preds[best]["y_true"].to_numpy()
    prevalence = float(y_best.mean())

    fig, (ax_roc, ax_pr) = new_figure(1, 2, width=11, height=5.0)
    # Draw the best model last so it sits on top where curves overlap
    for m in sorted(models, key=lambda m: m == best):
        y, p = preds[m]["y_true"], preds[m]["y_prob"]
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        ax_roc.plot(fpr, tpr, color=model_color(m),
                    label=f"{model_label(m)}  {_interval_text(_metric(metrics, m, 'roc_auc'))}")
        ax_pr.plot(recall, precision, color=model_color(m),
                   label=f"{model_label(m)}  {_interval_text(_metric(metrics, m, 'pr_auc'))}")

    # No-skill references
    ax_roc.plot([0, 1], [0, 1], color=REFERENCE, lw=1, zorder=1)
    ax_roc.annotate("No skill", (0.62, 0.62), xytext=(4, -12), textcoords="offset points",
                    fontsize=8.5, color=INK_SECONDARY)
    ax_pr.axhline(prevalence, color=REFERENCE, lw=1, zorder=1)
    ax_pr.annotate(f"No skill ({prevalence:.1%} have heart disease)", (0.02, prevalence),
                   xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=INK_SECONDARY)

    # The best model's actual cutoff (chosen on training data), measured on the test set
    y = y_best.astype(bool)
    flagged = preds[best]["y_prob"].to_numpy() >= inputs["thresholds"][best]["threshold"]
    tpr_c = (flagged & y).sum() / y.sum()
    fpr_c = (flagged & ~y).sum() / (~y).sum()
    prec_c = (flagged & y).sum() / flagged.sum()
    arrow = {"arrowstyle": "-", "color": INK_SECONDARY, "lw": 0.75, "shrinkB": 5}
    for ax, xy, text, xytext in [
        # Narrow note in the empty band between the curve and the no-skill diagonal
        (ax_roc, (fpr_c, tpr_c),
         f"{model_label(best)} cutoff:\ncatches {tpr_c:.0%} of cases,\n"
         f"flags {fpr_c:.0%} of\nhealthy people", (0.36, 0.72)),
        (ax_pr, (tpr_c, prec_c),
         f"{model_label(best)} cutoff:\ncatches {tpr_c:.0%} of cases;\n"
         f"{prec_c:.0%} of those flagged have it", (0.45, 0.55)),
    ]:
        ax.plot(*xy, "o", ms=8, color=model_color(best), mec=SURFACE, mew=1.5, zorder=5)
        ax.annotate(text, xy, xytext=xytext, textcoords="data", fontsize=8.5, color=INK,
                    arrowprops=arrow, va="center")

    ax_roc.set(title="ROC curve", xlabel="False positive rate (healthy people flagged)",
               ylabel="Sensitivity (cases caught)", xlim=(0, 1), ylim=(0, 1.01))
    ax_pr.set(title="Precision-recall curve", xlabel="Recall = sensitivity (cases caught)",
              ylabel="Precision (flagged people who have it)", xlim=(0, 1), ylim=(0, 1.01))
    for ax in (ax_roc, ax_pr):
        ax.set_aspect("equal")
    # Legends list models in the fixed color order
    order = {m: i for i, m in enumerate(models)}
    for ax, title, loc in [(ax_roc, "ROC-AUC [95% CI]", "lower right"),
                           (ax_pr, "PR-AUC [95% CI]", "upper right")]:
        handles, labels = ax.get_legend_handles_labels()
        ranked = sorted(zip(handles, labels, sorted(models, key=lambda m: m == best)),
                        key=lambda t: order[t[2]])
        legend = ax.legend([h for h, _, _ in ranked], [lab for _, lab, _ in ranked],
                           title=title, loc=loc, alignment="left")
        legend.get_title().set_color(INK_SECONDARY)

    set_titles(fig, "All four models rank people almost equally well",
               f"Test set, {len(y_best):,} people · each model's curve over every possible "
               f"cutoff; the dot is the cutoff chosen on training data for 80% sensitivity")
    return fig


def _interval_rows(ax, rows: pd.DataFrame, value_fmt: str, label_rows: bool = True) -> None:
    """Dot-and-interval rows (one per model), top to bottom, with the value labeled."""
    ypos = np.arange(len(rows))[::-1]
    for yp, r in zip(ypos, rows.itertuples()):
        color = model_color(r.model)
        ax.plot([r.lower, r.upper], [yp, yp], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r.value, yp, "o", ms=8, color=color, mec=SURFACE, mew=1.5, zorder=3)
        ax.annotate(format(r.value, value_fmt), (r.upper, yp), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ypos, [model_label(m) for m in rows["model"]] if label_rows else [])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


def plot_model_comparison(inputs: dict):
    models, best = inputs["models"], inputs["best"]
    metrics, comparisons = inputs["metrics"], inputs["comparisons"]
    cv = inputs["summary"].set_index("model")["cv_score_mean"]
    others = [m for m in models if m != best]

    fig, axes = new_figure(2, 2, width=11, height=6.2,
                           gridspec_kw={"height_ratios": [len(models), len(others)]})

    for ax, metric, title in [(axes[0, 0], "pr_auc", "PR-AUC on the test set"),
                              (axes[0, 1], "roc_auc", "ROC-AUC on the test set")]:
        rows = pd.DataFrame([{"model": m, "value": _metric(metrics, m, metric)["estimate"],
                              "lower": _metric(metrics, m, metric)["lower"],
                              "upper": _metric(metrics, m, metric)["upper"]} for m in models])
        _interval_rows(ax, rows, ".3f", label_rows=(metric == "pr_auc"))
        ax.set_title(title)
        if metric == "pr_auc":  # CV was scored with PR-AUC only
            ypos = np.arange(len(models))[::-1]
            for yp, m in zip(ypos, models):
                ax.plot(cv[m], yp - 0.28, "o", ms=6, mfc=SURFACE, mec=model_color(m), mew=1.5,
                        zorder=3)
            ax.legend(handles=[
                Line2D([], [], ls="", marker="o", ms=8, color=INK_SECONDARY, mec=SURFACE,
                       label="Test set (95% CI)"),
                Line2D([], [], ls="", marker="o", ms=6, mfc=SURFACE, mec=INK_SECONDARY, mew=1.5,
                       label="Cross-validation (training)"),
            ], loc="upper left")  # the lowest-scoring model's row fills the lower left

    for ax, metric, title in [(axes[1, 0], "pr_auc", f"{model_label(best)} minus each model: PR-AUC"),
                              (axes[1, 1], "roc_auc", f"{model_label(best)} minus each model: ROC-AUC")]:
        c = comparisons[(comparisons["metric"] == metric) & (comparisons["model_a"] == best)]
        c = c.set_index("model_b").loc[others].reset_index()
        rows = pd.DataFrame({"model": c["model_b"], "value": c["difference"],
                             "lower": c["lower"], "upper": c["upper"]})
        _interval_rows(ax, rows, "+.4f", label_rows=(metric == "pr_auc"))
        ax.axvline(0, color=REFERENCE, lw=1, zorder=1)
        ax.set_xlim(min(0, rows["lower"].min()) - 0.002, rows["upper"].max() * 1.35)
        ax.set_title(title)
        ax.annotate(f"{model_label(best)} better →", (1, 1), xycoords="axes fraction",
                    xytext=(0, 2), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8.5, color=INK_SECONDARY)

    set_titles(fig, f"{model_label(best)} is best by a small but consistent margin",
               f"Top: test score (dot) with 95% bootstrap interval; hollow dot = cross-validation "
               f"PR-AUC on training data. Axes are zoomed in (no-skill PR-AUC = "
               f"{inputs['predictions'][best]['y_true'].mean():.3f}).\n"
               f"Bottom: paired bootstrap difference on the same test resamples; "
               f"an interval that excludes 0 means the gap is not luck.")
    return fig


def plot_tradeoff(inputs: dict):
    ops, best, models = inputs["operating_points"], inputs["best"], inputs["models"]
    prevalence = float(inputs["predictions"][best]["y_true"].mean())
    target = load_config()["evaluation"]["target_sensitivity"]

    fig, (ax_flag, ax_prec) = new_figure(1, 2, width=11, height=4.4)
    # Value labels go on the side away from the other models' lines: they flag MORE
    # people (lines above) and have LOWER precision (lines below)
    for ax, column, label_dy in [(ax_flag, "test_flagged_rate", -9), (ax_prec, "test_precision", 8)]:
        for m in models:
            if m == best:
                continue
            o = ops[ops["model"] == m]
            ax.plot(o["test_sensitivity"], o[column], "-o", color=OTHER_MODELS, ms=4, lw=1,
                    mec=SURFACE, mew=1, zorder=2)
        o = ops[ops["model"] == best]
        ax.plot(o["test_sensitivity"], o[column], "-o", color=model_color(best), ms=7, zorder=3)
        for x, yv in zip(o["test_sensitivity"], o[column]):
            ax.annotate(f"{yv:.0%}", (x, yv), xytext=(0, label_dy), textcoords="offset points",
                        ha="center", va="top" if label_dy < 0 else "bottom",
                        fontsize=8.5, color=INK)
        ax.axvline(target, color=REFERENCE, lw=1, zorder=1)
        ax.annotate(f"Chosen target ({target:.0%})", (target, 0), xycoords=("data", "axes fraction"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8.5, color=INK_SECONDARY)
        ax.set_xlim(0.66, 0.98)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Sensitivity on the test set (cases caught)")

    ax_flag.set_ylim(0, 0.68)
    ax_flag.set(title="Share of all people flagged", ylabel="Flagged")
    ax_prec.axhline(prevalence, color=REFERENCE, lw=1, zorder=1)
    ax_prec.annotate(f"Flagging people at random ({prevalence:.0%})", (1, prevalence),
                     xycoords=("axes fraction", "data"), xytext=(0, -4), textcoords="offset points",
                     ha="right", va="top", fontsize=8.5, color=INK_SECONDARY)
    ax_prec.set_ylim(0, 0.31)
    ax_prec.set(title="Precision: flagged people who have heart disease", ylabel="Precision")
    ax_prec.legend(handles=[
        Line2D([], [], color=model_color(best), marker="o", ms=7, mec=SURFACE, label=model_label(best)),
        Line2D([], [], color=OTHER_MODELS, marker="o", ms=4, lw=1, mec=SURFACE,
               label="Other three models"),
    ], loc="upper right")

    set_titles(fig, "Catching more cases means flagging many more people",
               f"Cutoffs chosen on training data to catch 70 / 80 / 90 / 95% of cases, then "
               f"applied to the test set ({len(inputs['predictions'][best]):,} people)")
    return fig


def make_performance_figures(results_dir: str | Path | None = None,
                             out_dir: str | Path | None = None) -> list[Path]:
    """Create and save every performance figure from a results folder."""
    inputs = load_performance_inputs(results_dir)
    return [
        save_figure(plot_roc_pr(inputs), "performance_roc_pr", out_dir),
        save_figure(plot_model_comparison(inputs), "performance_model_comparison", out_dir),
        save_figure(plot_tradeoff(inputs), "performance_tradeoff", out_dir),
    ]


if __name__ == "__main__":
    for path in make_performance_figures():
        print(f"Saved {path}")
