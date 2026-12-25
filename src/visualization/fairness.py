"""Fairness charts: does the model work equally well for different groups of people?

Reads results/evaluation/fairness.csv (per-group metrics with bootstrap intervals,
written by evaluate.py).

Figures:
  fairness_error_rates        best model, per sex / race / age group: heart disease rate,
                              sensitivity, and false positive rate at the shared cutoff
  fairness_calibration_models best model's calibration gap per group, and women vs. men
                              sensitivity and ROC-AUC for every model

Filled dots: the group's 95% interval excludes the gray reference line (a real
difference). Hollow dots: consistent with it. Small groups have wide intervals.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.visualization.performance import default_results_dir
from src.visualization.style import (
    GRID,
    INK,
    INK_SECONDARY,
    MODEL_COLORS,
    REFERENCE,
    SURFACE,
    apply_style,
    model_color,
    model_label,
    new_figure,
    save_figure,
    set_titles,
)

ATTRIBUTE_TITLES = {"Sex": "Sex", "Race": "Race / ethnicity", "AgeCategory": "Age"}
GROUP_LABELS = {"American Indian/Alaskan Native": "American Indian / Alaska Native"}
HEADER_GAP = 0.5  # extra space before each attribute's header row
MINUS = "−"  # typographic minus sign, as matplotlib uses on its axes


def load_fairness_inputs(results_dir: str | Path | None = None) -> dict:
    results_dir = Path(results_dir) if results_dir is not None else default_results_dir()
    ev = results_dir / "evaluation"
    fairness = pd.read_csv(ev / "fairness.csv")
    return {
        "fairness": fairness,
        "models": [m for m in MODEL_COLORS if m in set(fairness["model"])],
        "best": json.loads((ev / "run_info.json").read_text())["best_model_by_cv"],
        "thresholds": json.loads((ev / "thresholds.json").read_text())["models"],
    }


def _dot(ax, x, y, color: str, filled: bool) -> None:
    """Filled dot with a thin white ring, or a hollow dot outlined in the color."""
    ax.plot(x, y, "o", ms=7, zorder=3, mfc=color if filled else SURFACE,
            mec=SURFACE if filled else color, mew=1.0 if filled else 1.5)


def _dot_handle(color: str, filled: bool, label: str) -> Line2D:
    return Line2D([], [], ls="", marker="o", ms=7, mfc=color if filled else SURFACE,
                  mec=SURFACE if filled else color, mew=1.0 if filled else 1.5, label=label)


def _group_layout(fairness: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Row positions, top to bottom: a header row per attribute, then its groups.

    Returns (rows: attribute, group, n_positive, y) and headers: [(y, title)].
    """
    groups = fairness.drop_duplicates(["attribute", "group"])
    rows, headers, y = [], [], 0.0
    for attribute in groups["attribute"].unique():
        if headers:
            y += HEADER_GAP
        headers.append((y, ATTRIBUTE_TITLES.get(attribute, attribute)))
        y += 1
        for r in groups[groups["attribute"] == attribute].itertuples():
            rows.append({"attribute": attribute, "group": r.group,
                         "n_positive": r.n_positive, "y": y})
            y += 1
    return pd.DataFrame(rows), headers


def _row_guides(ax, rows: pd.DataFrame) -> None:
    """Light horizontal guide per group row (not on headers); no y ticks or y grid."""
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    for y in rows["y"]:
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
    ax.set_ylim(rows["y"].max() + 0.7, -0.7)  # top to bottom


def _set_group_ticks(ax, rows: pd.DataFrame, headers: list) -> None:
    """Group names (with case counts) as tick labels; attribute names as bold headers."""
    ticks = [y for y, _ in headers] + rows["y"].tolist()
    labels = [title for _, title in headers] + [
        f"{GROUP_LABELS.get(r.group, r.group)}  ({r.n_positive:,} cases)" for r in rows.itertuples()]
    ax.set_yticks(ticks, labels)
    for label in ax.get_yticklabels()[:len(headers)]:
        label.set_fontweight("semibold")
        label.set_color(INK)


def _group_panel(ax, data: pd.DataFrame, rows: pd.DataFrame, color: str,
                 reference: float, reference_label: str) -> None:
    """Dot + 95% interval per group; filled if the interval excludes the reference line."""
    merged = rows.merge(data, on=["attribute", "group"])
    for r in merged.itertuples():
        ax.plot([r.lower, r.upper], [r.y, r.y], color=color, lw=2, zorder=2)
        _dot(ax, r.estimate, r.y, color, filled=r.upper < reference or r.lower > reference)
    ax.axvline(reference, color=REFERENCE, lw=1, zorder=1)
    ax.annotate(reference_label, (reference, 0), xycoords=("data", "axes fraction"),
                xytext=(4, 3), textcoords="offset points", ha="left", va="bottom",
                fontsize=8.5, color=INK_SECONDARY)
    _row_guides(ax, rows)


def plot_error_rates(inputs: dict):
    best, fairness = inputs["best"], inputs["fairness"]
    data = fairness[fairness["model"] == best]
    rows, headers = _group_layout(data)
    color = model_color(best)

    fig, axes = new_figure(1, 3, width=12.5, height=7.0, sharey=True)
    for ax, metric, title in [
        (axes[0], "observed_rate", "Heart disease rate in the group"),
        (axes[1], "sensitivity", "Sensitivity: cases caught"),
        (axes[2], "false_positive_rate", "False positive rate: healthy people flagged"),
    ]:
        m = data[data["metric"] == metric]
        overall = float(m["overall"].iloc[0])
        _group_panel(ax, m, rows, color, overall, f"Everyone {overall:.0%}")
        ax.set_title(title)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _set_group_ticks(axes[0], rows, headers)
    fig.legend(handles=[
        _dot_handle(color, True, "Differs from everyone (interval excludes the gray line)"),
        _dot_handle(color, False, "Consistent with everyone"),
        Line2D([], [], color=REFERENCE, lw=1, label="Value for everyone"),
    ], loc="outside lower center", ncols=3)

    risk = inputs["thresholds"][best]["calibrated_risk_at_threshold"]
    set_titles(fig, "One shared cutoff catches fewer cases in groups with lower heart disease rates",
               f"{model_label(best)} at its cutoff (≈{risk:.0%} risk), test set; dots with 95% "
               f"bootstrap intervals. In lower-rate groups predicted risks sit lower, so fewer "
               f"people cross the cutoff:\nfewer cases are caught and fewer healthy people are "
               f"flagged. Groups with few cases have wide intervals.")
    return fig


def _women_vs_men(ax, fairness: pd.DataFrame, models: list, metric: str, gap_fmt) -> None:
    """Per model: women (hollow) and men (filled) with intervals, and the gap labeled."""
    sex = fairness[(fairness["attribute"] == "Sex") & (fairness["metric"] == metric)]
    for i, m in enumerate(models):
        color = model_color(m)
        rows = sex[sex["model"] == m].set_index("group")
        women, men = rows.loc["Female"], rows.loc["Male"]
        for r, dy, filled in [(women, -0.13, False), (men, 0.13, True)]:
            ax.plot([r.lower, r.upper], [i + dy, i + dy], color=color, lw=2, zorder=2)
            _dot(ax, r.estimate, i + dy, color, filled)
        ax.annotate(f"gap {gap_fmt(abs(men.estimate - women.estimate))}",
                    (max(women.upper, men.upper), i), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(models)), [model_label(m) for m in models])
    ax.set_ylim(len(models) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.25)  # room for the gap labels


def _points(value: float, _pos=None) -> str:
    """Tick label in percentage points: 0.005 -> '+0.5', -0.01 -> '−1.0'."""
    if abs(value) < 1e-12:
        return "0"
    return f"{value * 100:+.1f}".replace("-", MINUS)


def plot_calibration_and_models(inputs: dict):
    best, fairness, models = inputs["best"], inputs["fairness"], inputs["models"]
    data = fairness[fairness["model"] == best]
    rows, headers = _group_layout(data)

    apply_style()
    fig = plt.figure(figsize=(12.5, 7.0), layout="constrained")
    axd = fig.subplot_mosaic([["calibration", "sensitivity"], ["calibration", "roc_auc"]],
                             width_ratios=[1.1, 1])

    ax = axd["calibration"]
    _group_panel(ax, data[data["metric"] == "calibration_gap"], rows, model_color(best),
                 0.0, "Perfectly calibrated")
    _set_group_ticks(ax, rows, headers)
    ax.xaxis.set_major_formatter(FuncFormatter(_points))
    ax.set_title(f"{model_label(best)}: calibration gap by group")
    ax.set_xlabel("Average predicted risk minus actual rate (percentage points)")

    ax = axd["sensitivity"]
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _women_vs_men(ax, fairness, models, "sensitivity", lambda d: f"{d * 100:.0f} pts")
    ax.set_title("Sensitivity, women vs. men, every model")
    ax.legend(handles=[_dot_handle(INK_SECONDARY, False, "Women"),
                       _dot_handle(INK_SECONDARY, True, "Men")],
              loc="lower left", ncols=2)

    ax = axd["roc_auc"]
    _women_vs_men(ax, fairness, models, "roc_auc", lambda d: f"{d:.3f}")
    ax.set_title("ROC-AUC (ranking quality), women vs. men, every model")

    rate = data[(data["attribute"] == "Sex") & (data["metric"] == "observed_rate")]
    rate = rate.set_index("group")["estimate"]
    set_titles(fig, "Risks are within about 1 point of the actual rate in every group and ranking "
                    "is equal, yet every model catches fewer cases in women",
               f"Left: {model_label(best)}'s average calibrated risk minus the actual rate in each "
               f"group (filled = interval excludes 0). Right: women (hollow) and men (filled), "
               f"95% bootstrap intervals.\nWomen have a lower heart disease rate "
               f"({rate['Female']:.0%} vs. {rate['Male']:.0%}), so with accurate risks fewer of "
               f"them cross the shared cutoff. Changing the model does not remove this gap.")
    return fig


def make_fairness_figures(results_dir: str | Path | None = None,
                          out_dir: str | Path | None = None) -> list[Path]:
    """Create and save every fairness figure from a results folder."""
    inputs = load_fairness_inputs(results_dir)
    return [
        save_figure(plot_error_rates(inputs), "fairness_error_rates", out_dir),
        save_figure(plot_calibration_and_models(inputs), "fairness_calibration_models", out_dir),
    ]


if __name__ == "__main__":
    for path in make_fairness_figures():
        print(f"Saved {path}")
